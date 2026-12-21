from openpilot.starpilot.flm import torque_stages as auto_stages
import math
import numpy as np
from collections import deque

from openpilot.cereal import log
from opendbc.car import structs
from opendbc.car.honda.values import CAR as HONDA_CAR, HondaFlags
from opendbc.car.hyundai.values import CAR, HyundaiFlags
from opendbc.car.lateral import FRICTION_THRESHOLD, get_friction
from opendbc.car.subaru.values import CAR as SUBARU_CAR
from opendbc.car.toyota import legacy_advert_filter
from opendbc.car.toyota.values import CAR as TOYOTA_CAR
from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY, CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.controls.lib.latcontrol import LatControl
from openpilot.common.pid import PIDController
from openpilot.starpilot.lateral.controller_selection import ControllerMode, default_selection, policy_for
from openpilot.starpilot.lateral.torque_shaping import KP as STARPILOT_KP
from openpilot.starpilot.lateral.torque_extension import apply_turn_assist, create_extension, create_turn_assist
from openpilot.starpilot.flm import live as flm

# At higher speeds (25+mph) we can assume:
# Lateral acceleration achieved by a specific car correlates to
# torque applied to the steering rack. It does not correlate to
# wheel slip, or to speed.

# This controller applies torque to achieve desired lateral
# accelerations. To compensate for the low speed effects the
# proportional gain is increased at low speeds by the PID controller.
# Additionally, there is friction in the steering wheel that needs
# to be overcome to move it at all, this is compensated for too.

KP = 0.8
KI = 0.15

INTERP_SPEEDS = [1, 1.5, 2.0, 3.0, 5, 7.5, 10, 15, 30]
KP_INTERP = [250, 120, 65, 30, 11.5, 5.5, 3.5, 2.0, KP]

LP_FILTER_CUTOFF_HZ = 1.2
JERK_LOOKAHEAD_SECONDS = 0.19
JERK_GAIN = 0.3
LAT_ACCEL_REQUEST_BUFFER_SECONDS = 1.0
VERSION = 1


def _mazda_request_slew(CP):
  """Opt-in Mazda TI2 request smoothing (Param MazdaSmoothSteerRequest).

  Limits openpilot's own torque request to the same per-frame rate the Mazda GEN2/GEN3 car
  controller (and panda) already enforce, so the request matches what is actually sent. What
  reaches the wheel is essentially unchanged, but StarPilot Auto Learn can then use those
  moments instead of discarding them as limited. Returns (up, down, max) in CAN counts, or None.
  """
  try:
    if str(CP.brand) != 'mazda':
      return None
    from opendbc.car.mazda.values import CarControllerParams, MazdaSafetyFlags
    if not int(CP.flags) & int(MazdaSafetyFlags.GEN2 | MazdaSafetyFlags.GEN3):
      return None
    from openpilot.common.params import Params
    if not Params().get_bool("MazdaSmoothSteerRequest"):
      return None
    p = CarControllerParams(CP)
    return int(p.STEER_DELTA_UP), int(p.STEER_DELTA_DOWN), int(p.STEER_MAX)
  except Exception:
    return None


# Mazda3 2019 (TI2) extra steering gain for real bends on fast country roads. Measured on this car (drives
# 00000084-000000a1, engaged, no driver torque, bends above 0.5 m/s^2): the car reached 93-94% of the requested
# curvature up to 31 mph, 90% at 31-40 mph and 81-83% above 40 mph. Straight-line and gentle-curve driving
# already felt right, so the extra gain is limited to real bends at speed:
# - speed: 1.0 up to 30 mph (town, roundabouts), full from 45 mph;
# - bend: 1.0 below 0.4 m/s^2 of requested lateral acceleration, so small corrections on straights are never
#   amplified at any speed; full gain from 1.0 m/s^2.
# It multiplies the final torque request, so the torque curve's shape is unchanged; at 1.18 the hardest recorded
# bend still stays below full torque (0.90). Both weights change smoothly, never in steps.
MAZDA_BEND_GAIN = 0.18
MAZDA_BEND_GAIN_SPEED_BP = [30 * CV.MPH_TO_MS, 45 * CV.MPH_TO_MS]
MAZDA_BEND_GAIN_SPEED_W = [0.0, 1.0]
MAZDA_BEND_GAIN_LAT_BP = [0.4, 1.0]
MAZDA_BEND_GAIN_LAT_W = [0.0, 1.0]


def _mazda_speed_gain(CP) -> bool:
  try:
    return str(CP.brand) == 'mazda' and str(CP.carFingerprint) == 'MAZDA_3_2019'
  except Exception:
    return False


# Mazda GEN2 (TI2) friction smoothing. On drives 000000d0-000000d3 (Dec 2026) the torque request kept moving faster
# than the 45-count/frame rate limit allows, so torque sat at the rate limit 55-62% of engaged frames, the
# integrator stayed frozen ~70% of the time and Auto Learn discarded 61-70% of samples as limited. Most of that
# movement was the friction term: its input (error + jerk) sat inside the steep +-0.30 zone 76% of the time, where
# the supplied tune (0.33 x 1.45 / 0.30 ~ 1.6) multiplies frame-to-frame error noise. Steering-angle steps explained
# only ~4%. The friction contribution is passed through a short first-order filter (time constant below), which
# removes the frame-to-frame jitter while still applying friction within a fraction of a second.
MAZDA_FRICTION_TAU_S = 0.08

# Mazda GEN2 turn-in lead. Torque could only rise 45 counts (of 8000) per frame (GEN2 is now 60), so a fast turn-in spent ~1-1.5 s on a
# straight torque ramp; the car then lagged its target by 0.3-0.5 s and overshot as the target fell (56 turn-ins on
# drives 000000d0-000000d3, peak reached ~0.9 of target, overshoot 0.2 m/s^2 median). When the requested lateral
# acceleration is changing quickly, the torque is computed for where the request will be LEAD_S later, so the ramp
# starts earlier and also unwinds earlier. Weighted to zero below 0.5 m/s^3 (straights and gentle bends unchanged)
# and below 8 m/s. The policy already caps the requested jerk at 2.5 m/s^3, so the lead adds at most 0.625 m/s^2.
MAZDA_TURN_LEAD_S = 0.25
MAZDA_TURN_LEAD_JERK_BP = [0.5, 1.5]
MAZDA_TURN_LEAD_JERK_W = [0.0, 1.0]
MAZDA_TURN_LEAD_SPEED_BP = [8.0, 12.0]
MAZDA_TURN_LEAD_SPEED_W = [0.0, 1.0]

# Mazda GEN2 steady steering bias, remembered per speed band. On drives 000000d9-000000dc holding a straight line
# took a steady LEFT torque that grew with speed: ~1400 counts at 25-40 mph, ~2300 at 40-55, ~3000 above 55 (up to
# ~35% of max), carried almost entirely by the integrator (+0.2 / +0.4 / +0.56 m/s^2). The integrator starts at zero
# on every engagement, loses 20% when the driver lets go, resets at low speed and is frozen while torque is
# rate-limited, so the car drifted until it rebuilt. Here the integrator's settled value on straights is slowly moved
# into a per-speed bias that is added to the controller's output (in lateral acceleration, before the torque curve),
# so it is there from the first frame and the integrator only handles what is left. Stored in Param MazdaSteerBias.
MAZDA_BIAS_PARAM = "MazdaSteerBias"
MAZDA_BIAS_SPEEDS = [8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0]  # m/s, 18-72 mph
MAZDA_BIAS_MAX = 0.8          # m/s^2 per band (largest seen: integrator 0.56)
MAZDA_BIAS_TAU_S = 30.0       # learning time constant while the learning conditions hold
MAZDA_BIAS_FADE_BP = [4.0, 8.0]  # m/s: no bias near standstill
MAZDA_BIAS_FADE_W = [0.0, 1.0]
MAZDA_BIAS_LEARN_SETPOINT = 0.3  # m/s^2: learn only on straights and gentle curves
MAZDA_BIAS_LEARN_JERK = 0.3      # m/s^3


def _mazda_bias_parse(raw) -> list[float]:
  """Stored as comma-separated floats, one per MAZDA_BIAS_SPEEDS band. Anything else is ignored."""
  try:
    if isinstance(raw, bytes):
      raw = raw.decode()
    values = [float(x) for x in str(raw).split(',')]
    if len(values) == len(MAZDA_BIAS_SPEEDS) and all(math.isfinite(v) and abs(v) <= MAZDA_BIAS_MAX for v in values):
      return values
  except (TypeError, ValueError, UnicodeDecodeError):
    pass
  return [0.0] * len(MAZDA_BIAS_SPEEDS)


def mazda_bias_format(values) -> str:
  return ','.join(f'{float(v):.4f}' for v in values)


def _mazda_bias_load() -> list[float]:
  try:
    from openpilot.common.params import Params
    return _mazda_bias_parse(Params().get(MAZDA_BIAS_PARAM))
  except Exception:
    return [0.0] * len(MAZDA_BIAS_SPEEDS)


def _mazda_gen2_torque(CP) -> bool:
  try:
    if str(CP.brand) != 'mazda' or CP.steerControlType != structs.CarParams.SteerControlType.torque:
      return False
    from opendbc.car.mazda.values import MazdaSafetyFlags
    return bool(int(CP.flags) & int(MazdaSafetyFlags.GEN2))
  except Exception:
    return False


class LatControlTorque(LatControl):
  def __init__(self, CP, CI, dt, *, controller_mode: ControllerMode | None = None, turn_assist: bool = False):
    super().__init__(CP, CI, dt)
    self.hkg_canfd_torque = bool(
      CP.brand == 'hyundai'
      and CP.flags & HyundaiFlags.CANFD
      and CP.carFingerprint != CAR.HYUNDAI_IONIQ_6
      and CP.steerControlType == structs.CarParams.SteerControlType.torque
      and not CP.flags & HyundaiFlags.CANFD_ANGLE_STEERING
      and not (CP.notCar or CP.passive or CP.dashcamOnly)
    )
    self.kona_se_highway_friction = bool(
      CP.brand == 'hyundai' and CP.carFingerprint == CAR.HYUNDAI_KONA_EV_2023_NON_SCC and
      CP.steerControlType == structs.CarParams.SteerControlType.torque and
      not (CP.notCar or CP.passive or CP.dashcamOnly))
    self.controller_mode = default_selection(CP).mode if controller_mode is None else ControllerMode(controller_mode)
    self.accord_center_friction = (self.controller_mode == ControllerMode.STARPILOT and
                                   CP.carFingerprint == HONDA_CAR.HONDA_ACCORD_9G and CP.openpilotLongitudinalControl and
                                   bool(CP.flags & HondaFlags.GAS_INTERCEPTOR) and not CP.flags & HondaFlags.EPS_MODIFIED)
    self.sienna_center_friction = (self.controller_mode == ControllerMode.STANDARD and
                                  CP.carFingerprint == TOYOTA_CAR.TOYOTA_SIENNA and legacy_advert_filter.enabled(CP))
    self.controller_policy = policy_for(CP)
    if self.controller_mode == ControllerMode.STARPILOT and self.controller_policy is None:
      raise ValueError('No StarPilot torque policy for CarParams')
    self.crosstrek_curve_trim = bool(
      CP.brand == 'subaru' and CP.carFingerprint == SUBARU_CAR.SUBARU_CROSSTREK_2018 and
      CP.pcmCruise and not (CP.openpilotLongitudinalControl or CP.notCar or CP.passive or CP.dashcamOnly) and
      self.controller_mode == ControllerMode.STANDARD)
    self.torque_params = CP.lateralTuning.torque.as_builder()
    self.torque_from_lateral_accel = CI.torque_from_lateral_accel()
    self.lateral_accel_from_torque = CI.lateral_accel_from_torque()
    self.pid = PIDController([INTERP_SPEEDS, KP_INTERP], KI, rate=1 / self.dt)
    self.chronos_active = False
    self.chronos_response = None
    self.mqb_speed_history = None
    if CP.brand == 'volkswagen' and self.controller_mode == ControllerMode.STANDARD:
      from opendbc.car.volkswagen.long_aol import qualified as mqb_long
      from opendbc.car.volkswagen.stock_aol import qualified as mqb_stock
      if mqb_stock(CP, marked_only=True) or mqb_long(CP, marked_only=True):
        count = int(LAT_ACCEL_REQUEST_BUFFER_SECONDS / self.dt)
        self.mqb_speed_history = deque([0.] * count, maxlen=count)
      from openpilot.starpilot.car.volkswagen.torque_response import ChronosTorqueResponse, supported as chronos_torque_supported
      if chronos_torque_supported(CP):
        self.chronos_response = ChronosTorqueResponse(self.dt)
    self.update_limits()
    self.steering_angle_deadzone_deg = self.torque_params.steeringAngleDeadzoneDeg
    self.lat_accel_request_buffer_len = int(LAT_ACCEL_REQUEST_BUFFER_SECONDS / self.dt)
    self.lat_accel_request_buffer = deque([0.0] * self.lat_accel_request_buffer_len, maxlen=self.lat_accel_request_buffer_len)
    self.lookahead_frames = int(JERK_LOOKAHEAD_SECONDS / self.dt)
    self.jerk_filter = FirstOrderFilter(0.0, 1 / (2 * np.pi * LP_FILTER_CUTOFF_HZ), self.dt)
    self.turn_assist = create_turn_assist(CP, turn_assist)
    self.starpilot_extension = create_extension(self, CP, self.controller_mode, self.controller_policy, turn_assist=turn_assist)
    if self.starpilot_extension is not None:
      self.pid._k_p = [[0.0], [STARPILOT_KP]]
    self.flm_source = flm.GmLiveSource(CP, self.controller_mode)
    self.flm_surface = None
    self.manual_flm_effects = None
    self.manual_flm_status = 'not_configured'
    from openpilot.starpilot.flm.runtime_adapter_registry import baseline_values

    self.native_learning_baseline = baseline_values(self)
    self.native_learning_refinement = None
    self.native_learning_provenance = ()
    self.native_learning_last_tick = 0
    self.native_learning_source = None
    # Mazda TI2 request smoothing (see _mazda_request_slew). State is part of the replay snapshot.
    self.request_slew = _mazda_request_slew(CP)
    self.request_slew_last = 0.0
    self.request_slew_limited = False
    self.mazda_speed_gain = _mazda_speed_gain(CP)
    # Mazda GEN2 friction smoothing and turn-in lead. The filter state is part of the replay snapshot (every car
    # carries it, at 0.0 unless Mazda GEN2).
    self.mazda_gen2 = _mazda_gen2_torque(CP)
    self.mazda_friction = 0.0
    # Per-speed steady bias (see MAZDA_BIAS_*). Part of the replay snapshot; every car carries it, all zero unless
    # Mazda GEN2. controlsd persists it (it never writes from replay).
    self.mazda_bias = _mazda_bias_load() if self.mazda_gen2 else [0.0] * len(MAZDA_BIAS_SPEEDS)

  def update_torque_parameters(self, latAccelFactor, latAccelOffset, friction):
    if self.starpilot_extension is not None:
      latAccelFactor, latAccelOffset, friction = self.starpilot_extension.transform_torque_parameters(latAccelFactor, latAccelOffset, friction)
    self.torque_params.latAccelFactor = latAccelFactor
    self.torque_params.latAccelOffset = latAccelOffset
    self.torque_params.friction = friction
    self.update_limits()

  def update_limits(self):
    self.pid.set_limits(self.lateral_accel_from_torque(self.steer_max, self.torque_params), self.lateral_accel_from_torque(-self.steer_max, self.torque_params))

  def friction(self, error, deadzone, threshold, CS, setpoint):
    if (self.hkg_canfd_torque or self.kona_se_highway_friction) and not CS.steeringPressed:
      weight = np.interp(CS.vEgo, [50 * CV.MPH_TO_MS, 65 * CV.MPH_TO_MS], [0.0, 1.0])
      weight *= np.interp(abs(setpoint), [0.25, 0.65], [1.0, 0.0])
      threshold += max(np.interp(CS.vEgo, [65 * CV.MPH_TO_MS, 75 * CV.MPH_TO_MS], [0.65, 0.78]) - threshold, 0.0) * weight
      error = math.copysign(max(abs(error) - 0.04 * weight, 0.0), error)
    friction = get_friction(error, deadzone, threshold, self.torque_params)
    if self.sienna_center_friction and not CS.steeringPressed:
      speed_weight = np.interp(CS.vEgo * CV.MS_TO_MPH, [34., 39., 50., 56.], [0., 1., 1., 0.])
      center_weight = np.interp(abs(setpoint), [0.22, 0.58], [1., 0.])
      friction *= 1.0 - 0.5 * speed_weight * center_weight
    if self.accord_center_friction and not CS.steeringPressed:
      speed_weight = np.interp(CS.vEgo * CV.MS_TO_MPH, [50., 58.], [0., 1.])
      center_weight = np.interp(abs(setpoint), [0.30, 0.60], [1., 0.])
      friction *= 1.0 - 0.80 * speed_weight * center_weight
    if self.mazda_gen2:
      friction = float(friction)
      if math.isfinite(friction):
        self.mazda_friction += (friction - self.mazda_friction) * (self.dt / (MAZDA_FRICTION_TAU_S + self.dt))
        friction = self.mazda_friction
    return friction

  def update(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, curvature_limited, lat_delay):
    # A request held back by the smoothing limit last frame counts as safety-limited (freezes the
    # integrator), exactly as when the car's own limiter held it back.
    if self.request_slew is not None and self.request_slew_limited:
      steer_limited_by_safety = True
    if self.mazda_gen2 and not active:
      self.mazda_friction = 0.0
    self.flm_surface = self.flm_source.sample(active=active, speed=CS.vEgo)
    if self.manual_flm_effects is not None:
      self.manual_flm_effects.begin_frame()
    if getattr(self, 'route_flm_effects', None) is not None:
      self.route_flm_effects.begin_frame(self)
    if self.starpilot_extension is not None:
      result = self.starpilot_extension.update(active, CS, VM, params, steer_limited_by_safety, desired_curvature, curvature_limited, lat_delay)
    else:
      result = self.update_standard(active, CS, VM, params, steer_limited_by_safety, desired_curvature, curvature_limited, lat_delay)
    result = auto_stages.apply_selected_output(
      self, CS, VM, params, desired_curvature, result, active=active, limited=steer_limited_by_safety or curvature_limited, curvature_limited=curvature_limited
    )
    if self.mazda_gen2 and active:
      result = self._steady_bias(CS, result, steer_limited_by_safety or curvature_limited)
    if self.mazda_gen2 and active and not CS.steeringPressed:
      result = self._turn_lead(CS, result)
    if self.mazda_speed_gain and active:
      command, angle, pid_log = result
      desired_lat_accel = abs(float(desired_curvature)) * CS.vEgo ** 2
      gain = 1.0 + MAZDA_BEND_GAIN * (float(np.interp(CS.vEgo, MAZDA_BEND_GAIN_SPEED_BP, MAZDA_BEND_GAIN_SPEED_W)) *
                                      float(np.interp(desired_lat_accel, MAZDA_BEND_GAIN_LAT_BP, MAZDA_BEND_GAIN_LAT_W)))
      result = float(np.clip(float(command) * gain, -self.steer_max, self.steer_max)), angle, pid_log
    return self._apply_request_slew(active, result)

  def _steady_bias(self, CS, result, limited):
    command, angle, pid_log = result
    speed = float(CS.vEgo)
    if not math.isfinite(speed):
      return result
    # Learn first, from this frame's integrator: on straights and gentle curves, with the integrator running
    # (not limited, no driver torque, no blinker), move the active bands' bias toward bias + integrator.
    try:
      setpoint, jerk = float(pid_log.desiredLateralAccel), float(pid_log.desiredLateralJerk)
      integrator = float(self.pid.i)
    except (AttributeError, TypeError, ValueError):
      setpoint = jerk = integrator = float('nan')
    if (not limited and not CS.steeringPressed and not CS.leftBlinker and not CS.rightBlinker and
        speed >= MAZDA_BIAS_SPEEDS[0] and math.isfinite(setpoint) and math.isfinite(jerk) and math.isfinite(integrator) and
        abs(setpoint) < MAZDA_BIAS_LEARN_SETPOINT and abs(jerk) < MAZDA_BIAS_LEARN_JERK):
      position = float(np.interp(speed, MAZDA_BIAS_SPEEDS, range(len(MAZDA_BIAS_SPEEDS))))
      low = int(math.floor(position))
      high = min(low + 1, len(MAZDA_BIAS_SPEEDS) - 1)
      step = integrator * self.dt / MAZDA_BIAS_TAU_S
      bias = list(self.mazda_bias)
      for index, weight in ((low, 1.0 - (position - low)), (high, position - low)):
        if weight > 0.0:
          bias[index] = float(np.clip(bias[index] + step * weight, -MAZDA_BIAS_MAX, MAZDA_BIAS_MAX))
      self.mazda_bias = bias
    offset = float(np.interp(speed, MAZDA_BIAS_SPEEDS, self.mazda_bias)) * float(np.interp(speed, MAZDA_BIAS_FADE_BP, MAZDA_BIAS_FADE_W))
    if offset == 0.0:
      return result
    # The command is the negated controller torque; add the bias in lateral acceleration, as the integrator would.
    lateral_accel = float(self.lateral_accel_from_torque(-float(command), self.torque_params))
    torque = float(self.torque_from_lateral_accel(lateral_accel + offset, self.torque_params))
    return float(np.clip(-torque, -self.steer_max, self.steer_max)), angle, pid_log

  def _turn_lead(self, CS, result):
    command, angle, pid_log = result
    try:
      setpoint, jerk = float(pid_log.desiredLateralAccel), float(pid_log.desiredLateralJerk)
    except (AttributeError, TypeError, ValueError):
      return result
    if not (math.isfinite(setpoint) and math.isfinite(jerk)):
      return result
    lead = MAZDA_TURN_LEAD_S * (float(np.interp(abs(jerk), MAZDA_TURN_LEAD_JERK_BP, MAZDA_TURN_LEAD_JERK_W)) *
                                float(np.interp(CS.vEgo, MAZDA_TURN_LEAD_SPEED_BP, MAZDA_TURN_LEAD_SPEED_W)))
    if lead <= 0.0:
      return result
    extra = (float(self.torque_from_lateral_accel(setpoint + jerk * lead, self.torque_params)) -
             float(self.torque_from_lateral_accel(setpoint, self.torque_params)))
    # The returned command is the negated controller torque (see update_standard).
    return float(np.clip(float(command) - extra, -self.steer_max, self.steer_max)), angle, pid_log

  def _apply_request_slew(self, active, result):
    if self.request_slew is None:
      return result
    if not active:
      self.request_slew_last, self.request_slew_limited = 0.0, False
      return result
    up, down, counts = self.request_slew
    command, angle, pid_log = result
    new = int(round(float(command) * counts))
    last = int(round(self.request_slew_last * counts))
    # Same rule as opendbc apply_driver_steer_torque_limits' rate stage, in CAN counts.
    if last > 0:
      limited = int(np.clip(new, max(last - down, -up), last + up))
    else:
      limited = int(np.clip(new, last - up, min(last + down, up)))
    self.request_slew_limited = limited != new
    self.request_slew_last = limited / counts
    return self.request_slew_last, angle, pid_log

  def update_standard(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, curvature_limited, lat_delay, *, friction_policy=None):
    pid_log = log.ControlsState.LateralTorqueState.new_message()
    pid_log.version = VERSION
    measured_curvature = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg), CS.vEgo, params.roll)
    measurement = measured_curvature * CS.vEgo**2
    future_desired_lateral_accel = desired_curvature * CS.vEgo**2
    self.lat_accel_request_buffer.append(future_desired_lateral_accel)

    roll_compensation = params.roll * ACCELERATION_DUE_TO_GRAVITY
    curvature_deadzone = abs(VM.calc_curvature(math.radians(self.steering_angle_deadzone_deg + flm.deadband(self.flm_surface, CS.vEgo)), CS.vEgo, 0.0))
    lateral_accel_deadzone = curvature_deadzone * CS.vEgo**2
    lateral_accel_deadzone = auto_stages.apply_selected_deadzone(
      self,
      CS,
      VM,
      float(lateral_accel_deadzone),
      desired_curvature,
      active=active,
      limited=steer_limited_by_safety or curvature_limited,
      curvature_limited=curvature_limited,
    )

    delay_frames = int(np.clip(lat_delay / self.dt + 1, 1, self.lat_accel_request_buffer_len))
    setpoint = self.lat_accel_request_buffer[-delay_frames]
    if self.mqb_speed_history is not None:
      self.mqb_speed_history.append(CS.vEgo)
      delayed_speed = self.mqb_speed_history[-delay_frames]
      if CS.brakePressed and 0. <= CS.vEgo < min(delayed_speed, 6.):
        # Keep the curvature delay, but compare acceleration at the current speed as the car slows.
        weight = float(np.interp(CS.vEgo, (3., 6.), (1., 0.)))
        setpoint *= 1. - weight * (1. - (CS.vEgo / delayed_speed)**2)
    error = setpoint - measurement

    lookahead_idx = int(np.clip(-delay_frames + self.lookahead_frames, -self.lat_accel_request_buffer_len + 1, -2))
    raw_lateral_jerk = (self.lat_accel_request_buffer[lookahead_idx + 1] - self.lat_accel_request_buffer[lookahead_idx - 1]) / (2 * self.dt)
    desired_lateral_jerk = self.jerk_filter.update(raw_lateral_jerk)
    gravity_adjusted_future_lateral_accel = future_desired_lateral_accel - roll_compensation
    ff = gravity_adjusted_future_lateral_accel
    # latAccelOffset corrects roll compensation bias from device roll misalignment relative to car roll
    ff -= self.torque_params.latAccelOffset
    threshold = flm.base_threshold(self.flm_surface, CS.vEgo, FRICTION_THRESHOLD)
    ff, threshold = flm.stages(self.flm_surface, CS, setpoint, desired_lateral_jerk, ff, threshold)
    if friction_policy is not None:
      threshold = friction_policy.friction_threshold(CS.vEgo, setpoint, desired_lateral_jerk)
    ff, threshold = auto_stages.apply_stages(
      self,
      CS,
      setpoint,
      desired_lateral_jerk,
      ff,
      threshold,
      active=active,
      limited=steer_limited_by_safety or curvature_limited,
      curvature_limited=curvature_limited,
    )
    selected_friction = self.friction(error + JERK_GAIN * desired_lateral_jerk, lateral_accel_deadzone, threshold, CS, setpoint)
    ff += auto_stages.apply_selected_friction(
      self, CS, setpoint, float(selected_friction), active=active, limited=steer_limited_by_safety or curvature_limited, curvature_limited=curvature_limited
    )

    if self.chronos_response is not None:
      if (self.chronos_active and active and not steer_limited_by_safety and not curvature_limited and
          not (CS.steeringPressed or CS.brakePressed or CS.leftBlinker or CS.rightBlinker) and
          12. < CS.vEgo < 23. and threshold == FRICTION_THRESHOLD and lateral_accel_deadzone == 0. and
          self.flm_surface is None and self.manual_flm_effects is None and self.native_learning_refinement is None and
          self.pid._k_p == [INTERP_SPEEDS, KP_INTERP]):
        gain = float(np.interp(CS.vEgo, INTERP_SPEEDS, KP_INTERP))
        friction = self.torque_params.friction * self.torque_params.latAccelFactor
        ff += self.chronos_response.correction(CS.vEgo, future_desired_lateral_accel, error, gain, friction,
                                               JERK_GAIN * desired_lateral_jerk)
      else:
        self.chronos_response.reset()

    if not active:
      output_torque = 0.0
      pid_log.active = False
    else:
      # do error correction in lateral acceleration space, convert at end to handle non-linear torque responses correctly
      pid_log.error = float(error)

      freeze_integrator = steer_limited_by_safety or CS.steeringPressed or CS.vEgo < 5
      output_lataccel = self.pid.update(pid_log.error, speed=CS.vEgo, feedforward=ff, freeze_integrator=freeze_integrator)
      output_torque = self.torque_from_lateral_accel(output_lataccel, self.torque_params)

      output_torque = apply_turn_assist(self, CS, VM, params, desired_curvature, output_torque)
      output_torque = flm.angle_assist(self.flm_surface, CS, VM, params, desired_curvature, setpoint, desired_lateral_jerk, output_torque)

      # The early Crosstrek overtracked steady curves at road speeds.
      if (self.crosstrek_curve_trim and 14. < CS.vEgo < 27. and not (steer_limited_by_safety or curvature_limited) and
          not (CS.steeringPressed or CS.brakePressed or CS.leftBlinker or CS.rightBlinker) and
          output_torque * setpoint > 0. and setpoint * future_desired_lateral_accel > 0. and abs(desired_lateral_jerk) < .35):
        excess = math.copysign(1., setpoint) * (measurement - setpoint)
        speed_weight = np.interp(CS.vEgo, (14., 17.5, 23.5, 27.), (0., 1., 1., 0.))
        curve_weight = np.interp(abs(setpoint), (.30, .55), (0., 1.))
        excess_weight = np.interp(excess, (.02, .10), (0., 1.))
        jerk_weight = np.interp(abs(desired_lateral_jerk), (.12, .35), (1., 0.))
        output_torque *= 1. - .08 * speed_weight * curve_weight * excess_weight * jerk_weight

      if friction_policy is not None:
        output_torque *= friction_policy.output_scale(setpoint, CS.vEgo)

      pid_log.active = True
      pid_log.p = float(self.pid.p)
      pid_log.i = float(self.pid.i)
      pid_log.d = float(self.pid.d)
      pid_log.f = float(self.pid.f)
      pid_log.output = float(-output_torque)  # TODO: log lat accel?
      pid_log.actualLateralAccel = float(measurement)
      pid_log.desiredLateralAccel = float(setpoint)
      pid_log.desiredLateralJerk = float(desired_lateral_jerk)
      pid_log.saturated = bool(self._check_saturation(self.steer_max - abs(output_torque) < 1e-3, CS, steer_limited_by_safety, curvature_limited))

    # TODO left is positive in this convention
    return -output_torque, 0.0, pid_log
