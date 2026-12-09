"""Let the gap breathe: the lead speed the MPC plans with, smoothed while the lead is no threat (Mazda GEN2).

The MPC's desired distance carries the closing term (v^2 - v_lead^2) / (2 * COMFORT_BRAKE), so at highway speed
every 1 m/s the lead's speed moves shifts the distance it wants by 11-13 m. The lead's own speed swings came out
as pedal swings: brake, gas, brake again behind traffic at 55-75 mph (routes 00000044/45, 12-06). The swings
are real, not camera noise (over 6-30 s the camera's lead speed and the gap's own trend agree, correlation
0.97-0.98), so filtering the measurement can't remove them. A driver lets the gap breathe instead.

So while the lead is no threat the MPC plans with its speed low-passed (TAU). It gets the raw speed, never a
faster one, as soon as the lead brakes harder than DECEL_PASS, drops DROP_PASS below the smoothed speed, is
within NEAR_TIME of the follow distance, or is less than TTC_PASS from a collision. A gap jump (another car)
restarts the filter. Below MIN_SPEED, in Traffic Mode, at standstill and under forceDecel the MPC gets
radarState untouched. Only the MPC's copy is smoothed: the approach ceiling and the inside-gap cap read the raw
leads, and the MPC's FCW check only fires at gaps where the raw speed already passes through.

Replayed closed loop (StarPilot planner, GEN2 controls, the CX-30's fitted response) on 17 drives (routes
2b-45, 350 min of op long): brake-gas cycles while following 41.2 -> 34.4 per hour, throttle followed by brake
248 -> 214, brake applications 14.2 -> 13.3 per 10 km, time under 0.8 s headway 67 -> 36 s/h. On the 7 highway
drives (34, 38, 3e, 3f, 40, 41, 44): cycles 43.2 -> 33.1 per hour, closest headway 0.26 -> 0.43 s. Given up:
steady following 1.32 -> 1.41 s, 1.6 m more road per km. TAU 2 s cut less (36 per hour), 3 s no more than
2.5 s and gave up more road. Leads braking at -4 or -6 m/s^2 injected into 8 drives (430 cases): 15 base
collisions became stops and none the other way; of the stops, 78 ended over 0.5 m farther back, 2 closer
(worst 2.9 -> 2.2 m).
"""
from dataclasses import dataclass
import math

from opendbc.car.mazda.values import MazdaSafetyFlags

TAU = 2.5  # s, low-pass on the lead speed while it is safe to let the gap absorb its swings
MIN_SPEED = 12.0  # m/s; stop-and-go stays raw
DROP_PASS = 1.5  # m/s; a lead this much slower than the smoothed speed passes straight through
DECEL_PASS = 0.75  # m/s^2; so does a lead braking harder than this
NEAR_TIME = 0.3  # s at the current speed beyond the follow distance: closer than that, slowing passes through
TTC_PASS = 6.0  # s; and with less time to collision than this


class _SpeedView:
  """A radarState lead with the smoothed speed; every other field is the lead's own."""
  __slots__ = ('_lead', 'vLead')

  def __init__(self, lead, v_lead: float):
    self._lead = lead
    self.vLead = v_lead

  def __getattr__(self, name):
    return getattr(self._lead, name)


@dataclass
class _RadarView:
  leadOne: object
  leadTwo: object


class _LeadFilter:
  def __init__(self, dt: float):
    self.k = dt / (TAU + dt)
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.v: float | None = None
    self.last: tuple[float, float] | None = None

  def update(self, d_rel: float, v_lead: float, a_lead: float, v_ego: float, follow_s: float, stop_distance: float) -> float:
    if self.last is not None and abs(d_rel - (self.last[0] - (v_ego - self.last[1]) * self.dt)) > max(3.0, 0.15 * d_rel):
      self.v = None  # the gap jumped: a different car
    self.last = (d_rel, v_lead)
    if self.v is None:
      self.v = v_lead
      return v_lead
    smoothed = self.v + self.k * (v_lead - self.v)
    closing = v_ego - min(v_lead, smoothed)
    near = d_rel < follow_s * v_lead + stop_distance + NEAR_TIME * v_ego
    ttc = d_rel / closing if closing > 0.1 else math.inf
    if a_lead < -DECEL_PASS or v_lead < smoothed - DROP_PASS or near or ttc < TTC_PASS:
      smoothed = min(smoothed, v_lead)
    self.v = smoothed
    return smoothed


class GapBreathing:
  def __init__(self, dt: float):
    self.filters = (_LeadFilter(dt), _LeadFilter(dt))

  def reset(self) -> None:
    for f in self.filters:
      f.reset()

  def radar_state(self, radar_state, v_ego: float, follow_s: float, stop_distance: float, *, blocked: bool):
    """radarState as the MPC should read it: the leads' speeds smoothed, or radar_state itself."""
    if blocked or not all(math.isfinite(x) for x in (v_ego, follow_s, stop_distance)) or v_ego < MIN_SPEED:
      self.reset()
      return radar_state
    views = []
    for f, lead in zip(self.filters, (radar_state.leadOne, radar_state.leadTwo), strict=True):
      try:
        present = bool(lead.present)
        d_rel, v_lead, a_lead = float(lead.dRel), float(lead.vLead), float(lead.aLeadK)
      except (AttributeError, TypeError, ValueError):
        self.reset()
        return radar_state
      if not present or not all(math.isfinite(x) for x in (d_rel, v_lead, a_lead)):
        f.reset()
        views.append(lead)
        continue
      views.append(_SpeedView(lead, f.update(d_rel, v_lead, a_lead, v_ego, follow_s, stop_distance)))
    return _RadarView(*views)


def owner_for(cp, dt: float) -> GapBreathing | None:
  if cp.brand != 'mazda' or not cp.openpilotLongitudinalControl or not (int(cp.flags) & MazdaSafetyFlags.GEN2.value):
    return None
  return GapBreathing(dt)
