import threading
from collections import deque
from opendbc.can import CANPacker
from opendbc.car import Bus, structs
from opendbc.car.lateral import apply_driver_steer_torque_limits
from opendbc.car.interfaces import CarControllerBase
from opendbc.car.mazda import mazdacan
from opendbc.car.mazda.stock_aol import gen2_qualified
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.mazda.values import (TI2_FIRST_CONTACT_REQUIRE_WIGGLE, TI2_WIGGLE_TORQUE_P2P)
from opendbc.car.mazda.values import (CarControllerParams, Buttons, MazdaSafetyFlags, TI2_FIRST_CONTACT_SPEED_MPH,
                                      TI2_FIRST_CONTACT_MIN_UPTIME_S)
from openpilot.common.realtime import DT_CTRL
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params

VisualAlert = structs.CarControl.HUDControl.VisualAlert
LongCtrlState = structs.CarControl.Actuators.LongControlState

def _publish_ti2_contacted(contacted: bool) -> None:
  try:
    Params().put_bool("MazdaTi2Contacted", contacted)
  except Exception:
    pass


def _publish_ti2_waiting_wiggle(waiting: bool) -> None:
  try:
    Params().put_bool("MazdaTi2WaitingWiggle", waiting)
  except Exception:
    pass


def _ti2_no_gate() -> bool:
  return TI2_FIRST_CONTACT_SPEED_MPH <= 0 and TI2_FIRST_CONTACT_MIN_UPTIME_S <= 0 and not TI2_FIRST_CONTACT_REQUIRE_WIGGLE


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    self.apply_torque_last = 0
    self.ti_apply_torque_last = 0
    self.ti2_contacted = _ti2_no_gate()
    self.ti2_power_cycles_seen = 0
    self.ti2_torque_window = deque(maxlen=int(1. / DT_CTRL))  # last second of TI2 driver torque
    self.ti2_waiting_wiggle_published = None
    self.ti2_contacted_published = None
    self.packer = CANPacker(dbc_names[Bus.pt])
    self.brake_counter = 0
    self.ccp = CarControllerParams(CP)
    self.hold_timer_frame = 0
    self.hold_delay_frame = 0
    self.resume_timer_frame = 0
    self.acc_filter = FirstOrderFilter(0.0, .1, DT_CTRL, initialized=False)
    self.filtered_acc_last = 0
    self.long_active_last = False
    self.acc_synthesized_last = False
    self.params = Params()
    # CEM state is injected by controlsd each frame (see controlsd.py apply path).
    self.experimental_mode = False



  def update(self, CC, CS, now_nanos):
    _projection = self.learning_projection_observer
    if _projection is not None:
      _projection.begin(CC.actuators.torque, self.frame)
    can_sends = []

    apply_torque = 0
    ti_apply_torque = 0

    # TI2 first contact: say nothing to the TI2 after each power-up until the car first
    # reaches TI2_FIRST_CONTACT_SPEED_MPH (values.py). A TI2 power cycle reported by
    # CarState (engine restarted while the comma stayed on) re-arms the wait.
    ti2_car = bool(self.CP.flags & (MazdaSafetyFlags.GEN2 | MazdaSafetyFlags.GEN3))
    if ti2_car:
      power_cycles = getattr(CS, "ti2_power_cycles", 0)
      if power_cycles != self.ti2_power_cycles_seen:
        self.ti2_power_cycles_seen = power_cycles
        self.ti2_contacted = _ti2_no_gate()
      self.ti2_torque_window.append(CS.out.steeringTorque)
      gates_open = (CS.out.vEgo >= TI2_FIRST_CONTACT_SPEED_MPH * CV.MPH_TO_MS and
                    getattr(CS, "ti2_uptime_s", float("inf")) >= TI2_FIRST_CONTACT_MIN_UPTIME_S)
      wiggling = (len(self.ti2_torque_window) == self.ti2_torque_window.maxlen and
                  max(self.ti2_torque_window) - min(self.ti2_torque_window) >= TI2_WIGGLE_TORQUE_P2P)
      if not self.ti2_contacted and gates_open and (wiggling or not TI2_FIRST_CONTACT_REQUIRE_WIGGLE):
        self.ti2_contacted = True
      waiting_wiggle = bool(not self.ti2_contacted and gates_open and TI2_FIRST_CONTACT_REQUIRE_WIGGLE)
      if waiting_wiggle != self.ti2_waiting_wiggle_published:
        self.ti2_waiting_wiggle_published = waiting_wiggle
        threading.Thread(target=_publish_ti2_waiting_wiggle, args=(waiting_wiggle,), daemon=True).start()
    ti2_silent = ti2_car and not self.ti2_contacted
    if ti2_car and self.ti2_contacted != self.ti2_contacted_published:
      # Tell the on-screen notices (selfdrived) the exact moment of first contact. Written off the
      # control thread, and only when it changes (a few times per drive at most).
      self.ti2_contacted_published = self.ti2_contacted
      threading.Thread(target=_publish_ti2_contacted, args=(self.ti2_contacted,), daemon=True).start()

    # Under the GEN2 AOL policy panda refuses nonzero torque while stopped, and the host
    # only hears of it about 60 ms later through latActive. The TI2 pauses for 10 s when
    # 0x249 stops for about 50 ms, so release before the stop: panda always accepts zero.
    # Releasing on CS.out.standstill was one frame late, because SPEED drops from about
    # 0.66 straight to 0 and panda sees that frame first; see GEN2_STEER_RELEASE_SPEED_RAW.
    # Before TI2 first contact nothing is sent, so nothing is requested either.
    stopping = CS.out.standstill or CS.steer_release_speed
    steer_requested = CC.latActive and not ti2_silent and not (stopping and gen2_qualified(self.CP, marked_only=True))

    if CC.latActive:
      # calculate steer and also set limits due to driver torque
      new_torque = int(round(CC.actuators.torque * self.ccp.STEER_MAX))
      if _projection is not None:
        _projection.input(new_torque, self.ccp.STEER_MAX, self.apply_torque_last, CS.out.steeringTorque, self.ccp, limiter='driver')
      if steer_requested:
        apply_torque = apply_driver_steer_torque_limits(new_torque, self.apply_torque_last,
                                                        CS.out.steeringTorque, self.ccp)
      if self.CP.flags & MazdaSafetyFlags.TORQUE_INTERCEPTOR:
        if CS.ti_lkas_allowed:
          ti_new_torque = int(round(CC.actuators.torque * self.ccp.STEER_MAX))
          ti_apply_torque = apply_driver_steer_torque_limits(ti_new_torque, self.apply_torque_last,
                                                    CS.out.steeringTorque, self.ccp)

    self.apply_torque_last = apply_torque
    self.ti_apply_torque_last = ti_apply_torque

    if self.CP.flags & MazdaSafetyFlags.GEN1:
      if CC.cruiseControl.cancel:
        # If brake is pressed, let us wait >70ms before trying to disable crz to avoid
        # a race condition with the stock system, where the second cancel from openpilot
        # will disable the crz 'main on'. crz ctrl msg runs at 50hz. 70ms allows us to
        # read 3 messages and most likely sync state before we attempt cancel.
        self.brake_counter = self.brake_counter + 1
        if self.frame % 10 == 0 and not (CS.out.brakePressed and self.brake_counter < 7):
          # Cancel Stock ACC if it's enabled while OP is disengaged
          # Send at a rate of 10hz until we sync with stock ACC state
          can_sends.append(mazdacan.create_button_cmd(self.packer, self.CP, CS.crz_btns_counter, Buttons.CANCEL))
      else:
        self.brake_counter = 0
        if CC.cruiseControl.resume and self.frame % 5 == 0:
          # Mazda Stop and Go requires a RES button (or gas) press if the car stops more than 3 seconds
          # Send Resume button when planner wants car to move
          can_sends.append(mazdacan.create_button_cmd(self.packer, self.CP, CS.crz_btns_counter, Buttons.RESUME))

      # send HUD alerts (no FSC means no camera lane-info to drive them)
      if self.frame % 50 == 0 and not (self.CP.flags & MazdaSafetyFlags.NO_FSC):
        ldw = CC.hudControl.visualAlert == VisualAlert.ldw
        steer_required = CC.hudControl.visualAlert == VisualAlert.steerRequired
        # TODO: find a way to silence audible warnings so we can add more hud alerts
        steer_required = steer_required and CS.lkas_allowed_speed
        can_sends.append(mazdacan.create_alert_command(self.packer, CS.cam_laneinfo, ldw, steer_required))

      if self.CP.openpilotLongitudinalControl:
        hold = False
        if CS.out.standstill:
          hold = (self.frame - self.hold_timer_frame) < 600
        else:
          self.hold_timer_frame = self.frame

          stock_acc = CS.crz_info["ACCEL_CMD"]
          op_acc = CC.actuators.accel * 1150
          op_acc = max(-1000, min(op_acc, 1000))

          if self.params.get_bool("BlendedACC"):
            if CC.longActive:
              if not self.long_active_last:
                self.acc_filter.initialized = False
              target_acc = op_acc if bool(self.experimental_mode) else stock_acc
              acc_output = self.acc_filter.update(target_acc)
            else:
              acc_output = stock_acc
          else:
            acc_output = op_acc

          acc_output = max(-1000, min(acc_output, 1000))
          CS.crz_info["ACCEL_CMD"] = acc_output

        if self.frame % 2 == 0:
          can_sends.extend(mazdacan.create_radar_command(self.packer, self.frame, CC.longActive, CS, hold))

    elif self.CP.flags & MazdaSafetyFlags.GEN2:
      # Openpilot modifies 0x220 only while it commands longitudinal, the driver
      # is off the gas and stock ACC is enabled (ACCEL_CMD idles at 4000 when it
      # is not). Everything else relays the stock frame exactly (safety plan 5.3;
      # enforced independently in safety/modes/mazda.h).
      synthesize_long = (mazdacan.synthesizes_longitudinal(self.CP, CC) and not CS.out.gasPressed and
                         bool(CS.acc["ACC_ENABLED"]))
      if synthesize_long:
        stock_acc = CS.acc["ACCEL_CMD"]
        op_acc = (CC.actuators.accel * self.ccp.ACC_ACCEL_SCALE) + self.ccp.ACC_ACCEL_NEUTRAL

        if self.params.get_bool("BlendedACC"):
          if not self.acc_synthesized_last:
            self.acc_filter.initialized = False
          target_acc = op_acc if bool(self.experimental_mode) else stock_acc
          acc_output = self.acc_filter.update(target_acc)
        else:
          acc_output = op_acc

        CS.acc["ACCEL_CMD"] = int(round(min(max(acc_output, self.ccp.ACC_ACCEL_MIN), self.ccp.ACC_ACCEL_MAX)))
      self.acc_synthesized_last = synthesize_long

      resume = False
      hold = False
      if not synthesize_long:
        # Reset on every frame, not only on the 50 Hz send frames: a one-frame
        # disengagement must not let a RESUME pulse survive into the next send.
        self.hold_timer_frame = self.frame
        self.hold_delay_frame = self.frame
        self.resume_timer_frame = self.frame - 1000
      if self.frame % 2 == 0: # send ACC command at 50hz
        if synthesize_long:
          """
          Without this hold/resum logic, the car will only stop momentarily.
          It will then start creeping forward again. This logic allows the car to
          apply the electric brake to hold the car. The hold delay also fixes a
          bug with the stock ACC where it sometimes will apply the brakes too early
          when coming to a stop.
          """
          if CS.out.standstill: # if we're stopped
            if not ((self.frame - self.hold_delay_frame) < 50): # and we have been stopped for more than hold_delay duration. This prevents a hard brake if we aren't fully stopped.
              if ((CC.cruiseControl.resume and CC.actuators.longControlState != LongCtrlState.stopping) or
                  CC.cruiseControl.override or
                  (CC.actuators.longControlState == LongCtrlState.starting) or CS.acc["RESUME"]): # if we are resuming or overriding, we want to release the brake
                self.resume_timer_frame = self.frame # reset the resume timer so its active
              else: # otherwise we're holding
                hold = (self.frame - self.hold_timer_frame) < 600 # hold for 6s. This allows the electric brake to hold the car.

          else: # if we're moving
            self.hold_timer_frame = self.frame # reset the hold timer so its active when we stop
            self.hold_delay_frame = self.frame # reset the hold delay
            self.resume_timer_frame = self.frame - 1000 # moving: the resume pulse has done its job

          resume = (self.frame - self.resume_timer_frame) < 50 # stay on for 0.5s to release the brake. This allows the car to move.
          # The panda only permits HOLD/RESUME at its own standstill (raw SPEED <= 10).
          hold = hold and CS.acc_standstill
          resume = resume and CS.acc_standstill
          can_sends.append(mazdacan.create_acc_cmd(self.packer, CS.acc, hold, resume))
        else:
          # Stock relay, or openpilot longitudinal is inactive: never synthesize
          # HOLD/RESUME. The timers were already reset above.
          can_sends.append(mazdacan.create_acc_passthrough(self.packer, CS.acc))


    # send steering command (nothing to the TI2 before first contact)
    if not ti2_silent:
      can_sends.extend(mazdacan.create_steering_control(
        self.packer, self.CP, self.frame, apply_torque, CS.cam_lkas,
        ti_apply_torque if self.CP.flags & MazdaSafetyFlags.TORQUE_INTERCEPTOR else None))
    if _projection is not None and len(can_sends) > 0:
      # only an actual steering packet counts as steering evidence (a trailing
      # cruise-button or HUD packet must not be mislabeled as such)
      if self.CP.flags & (MazdaSafetyFlags.GEN2 | MazdaSafetyFlags.GEN3):
        if can_sends[-1][0] == 0x249:
          _projection.emit('mazda.EPS_LKAS', apply_torque, steer_requested, can_sends[-1])
      elif not (self.CP.flags & MazdaSafetyFlags.TORQUE_INTERCEPTOR) and can_sends[-1][0] == 0x243:
        _projection.emit('mazda.CAM_LKAS', apply_torque, CC.latActive, can_sends[-1])
      # GEN1 TI has two independent torque paths; a single observation would be
      # ambiguous, so no projection is emitted for that configuration.

    new_actuators = CC.actuators.as_builder()
    new_actuators.torque = apply_torque / self.ccp.STEER_MAX
    new_actuators.torqueOutputCan = apply_torque

    self.long_active_last = CC.longActive
    self.frame += 1
    if _projection is not None:
      _projection.finish(new_actuators.torque)
    return new_actuators, can_sends
