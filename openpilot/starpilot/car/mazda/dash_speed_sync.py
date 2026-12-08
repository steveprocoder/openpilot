"""Mazda GEN2 dash speed sync (test): press SET+/SET- so the stock set speed follows the speed limit.

GEN2 cruise is PCM-owned: openpilot's set speed is the Mazda's own, shown on the dash.
When Speed Limit Control has a target, this presses SET+ or SET- until the Mazda's set
speed equals it, so the dash shows what openpilot is aiming for (and, with Blended ACC
on, the Mazda's own ACC targets it too).

How the Mazda responds (drives 9f and a1, driver presses): a tap moves the set speed by
1 mph. Holding moves it by 1 at once, then to the next multiple of 5 after 0.6 s, then
by 5 every 0.6 s. So:
  * A gap of HOLD_MIN_GAP or more is closed by holding: a pressed copy goes out after
    every stock frame (10 Hz) until the next 5-step would pass the goal. The remainder
    is finished with taps.
  * A smaller gap is closed one tap at a time, waiting for each to register.

Rules:
  * Only a new limit target is adopted. A driver cruise button cancels syncing (and any
    hold) until the next new target, so the driver's own choice always wins.
  * Presses go on the vehicle bus (0): logged taps on the camera bus (2) never moved the
    set speed, while every bus-0 tap did.

The panda (safety/modes/mazda.h) independently permits only a SET+/SET- copy of a fresh
idle stock frame, on bus 0, while openpilot holds longitudinal control.
"""

import math

from opendbc.car.mazda.mazdacan import GEN2_BUTTON_SET_MINUS, GEN2_BUTTON_SET_PLUS
from opendbc.car.mazda.values import MazdaSafetyFlags

KEY = "MazdaDashSpeedSync"

BUS = 0
RESPONSE_TIMEOUT_NS = 1_200_000_000
# A hold steps every 0.6 s; no change for this long means the hold is not registering.
HOLD_STALL_NS = 1_500_000_000
HOLD_MIN_GAP = 5
HOLD_STEP = 5
SETTLE_NS = 400_000_000
DRIVER_HOLDOFF_NS = 2_000_000_000
FAILURE_LIMIT = 4
MIN_SET_MPH, MIN_SET_KPH = 20, 30
MS_TO_MPH, MS_TO_KPH = 2.236936, 3.6


def _log(event, **kwargs):
  try:
    from openpilot.common.swaglog import cloudlog
    cloudlog.event("mazda_dash_speed_sync", sync_event=event, **kwargs)
  except Exception:
    pass


def eligible(cp) -> bool:
  try:
    return bool(cp.brand == "mazda" and int(cp.flags) & int(MazdaSafetyFlags.GEN2) and cp.openpilotLongitudinalControl and
                not cp.notCar and not cp.dashcamOnly)
  except (AttributeError, TypeError, ValueError):
    return False


def _slc_target_ms(card, now_ns):
  """Speed Limit Control's current target in the cruise display coordinate, or None."""
  if not getattr(card, "slc_control_enabled", False):
    return None
  try:
    from openpilot.starpilot.speed_limits.physical_actions import active_ceiling
    if active_ceiling(card.sm, now_ns) is None:
      return None
    state = card.sm["slcState"]
    target = float(state.effectiveClusterTarget)
    return target if state.hasEffectiveClusterTarget and math.isfinite(target) and target > 0 else None
  except (KeyError, AttributeError, TypeError, ValueError):
    return None


def hold_should_release(set_now: int, goal: int, up: bool) -> bool:
  """True when the hold's next step would pass the goal (or it is already reached)."""
  if up:
    return set_now >= goal or (set_now // HOLD_STEP + 1) * HOLD_STEP > goal
  return set_now <= goal or ((set_now - 1) // HOLD_STEP) * HOLD_STEP < goal


class DashSpeedSync:
  def __init__(self):
    self.bus = BUS
    self.confirmed = False
    self.failures = 0
    self.last_target = None
    self.goal = None
    self.pending = None  # tap: (set speed when tapped, tap time)
    self.hold = None     # hold: [command, set speed at last change, time of last change, start set, start time]
    self.next_ns = 0
    self.driver_ns = 0

  def _no_response(self, set_now):
    self.failures += 1
    _log("no_response", bus=self.bus, set_speed=set_now, failures=self.failures)
    if self.failures >= FAILURE_LIMIT:
      # Stop chasing this target; the next new limit tries again.
      self.goal = None
      self.failures = 0

  def _registered(self, set_before, set_now):
    self.failures = 0
    if not self.confirmed:
      self.confirmed = True
      _log("bus_confirmed", bus=self.bus, set_before=set_before, set_after=set_now)

  def _end_hold(self, set_now, now_ns, reason):
    command, _, _, start_set, start_ns = self.hold
    self.hold = None
    self.next_ns = now_ns + SETTLE_NS
    _log("hold_end", reason=reason, command="SET+" if command == GEN2_BUTTON_SET_PLUS else "SET-",
         set_start=start_set, set_end=set_now, goal=self.goal, seconds=round((now_ns - start_ns) / 1e9, 2))

  def step(self, *, ready: bool, driver_button: bool, set_now: int, target: int | None, min_set: int, now_ns: int,
           tap_sent: bool = True) -> int:
    """Return GEN2_BUTTON_SET_PLUS, GEN2_BUTTON_SET_MINUS or 0 for this frame."""
    if driver_button:
      self.driver_ns = now_ns
      if self.goal is not None or self.pending is not None or self.hold is not None:
        _log("driver_override", set_speed=set_now)
      self.goal = None
      self.pending = None
      self.hold = None

    if target is None:
      # No limit: stop chasing, but remember the last one so its brief return does
      # not override a choice the driver made meanwhile.
      self.goal = None
    elif target != self.last_target:
      self.last_target = target
      self.goal = max(target, min_set)
      self.failures = 0

    if self.hold is not None:
      command, set_last, changed_ns, _, _ = self.hold
      up = command == GEN2_BUTTON_SET_PLUS
      if set_now != set_last:
        self._registered(set_last, set_now)
        self.hold[1], self.hold[2] = set_now, now_ns
      if not ready or self.goal is None or hold_should_release(set_now, self.goal, up):
        self._end_hold(set_now, now_ns, "released")
        return 0
      if set_now == set_last and now_ns - changed_ns > HOLD_STALL_NS:
        self._end_hold(set_now, now_ns, "stalled")
        self._no_response(set_now)
        return 0
      return command

    if self.pending is not None:
      set_before, tapped_ns = self.pending
      if set_now != set_before:
        self.pending = None
        self.next_ns = now_ns + SETTLE_NS
        self._registered(set_before, set_now)
      elif now_ns - tapped_ns > RESPONSE_TIMEOUT_NS:
        self.pending = None
        self.next_ns = now_ns + SETTLE_NS
        if tap_sent:
          self._no_response(set_now)
        else:
          _log("tap_not_sent", bus=self.bus, set_speed=set_now)
      return 0

    if (not ready or self.goal is None or set_now == self.goal or now_ns < self.next_ns or
        now_ns - self.driver_ns < DRIVER_HOLDOFF_NS):
      return 0
    command = GEN2_BUTTON_SET_PLUS if self.goal > set_now else GEN2_BUTTON_SET_MINUS
    name = "SET+" if command == GEN2_BUTTON_SET_PLUS else "SET-"
    if abs(self.goal - set_now) >= HOLD_MIN_GAP:
      self.hold = [command, set_now, now_ns, set_now, now_ns]
      _log("hold_start", bus=self.bus, command=name, set_speed=set_now, goal=self.goal)
      return command
    self.pending = (set_now, now_ns)
    _log("tap", bus=self.bus, command=name, set_speed=set_now, goal=self.goal)
    return command


def configure(card):
  try:
    if not eligible(card.CP) or card.CI.CC is None or not card.params.get_bool(KEY):
      return None
  except Exception:
    return None
  _log("enabled")
  return DashSpeedSync()


def update(card, cs, cc, now_ns):
  sync = getattr(card, "mazda_dash_speed_sync", None)
  controller = getattr(card.CI, "CC", None)
  if sync is None or controller is None:
    return
  car_state = card.CI.CS
  imperial = bool(getattr(car_state, "cruise_speed_imperial", False))
  conv, min_set = (MS_TO_MPH, MIN_SET_MPH) if imperial else (MS_TO_KPH, MIN_SET_KPH)
  set_speed = float(cs.cruiseState.speed)
  target_ms = _slc_target_ms(card, now_ns)
  ready = bool(cc.enabled and cc.longActive and cs.cruiseState.enabled and cs.canValid and not cs.canTimeout and
               not cs.gasPressed and not cs.brakePressed and not cs.standstill and math.isfinite(set_speed) and set_speed > 0 and
               cs.vEgo * conv >= min_set)
  set_now = round(set_speed * conv) if math.isfinite(set_speed) else 0
  target = round(target_ms * conv) if target_ms is not None else None
  tap_sent = sync.pending is not None and int(getattr(controller, "dash_sync_sent_ns", 0)) >= sync.pending[1]
  command = sync.step(ready=ready, driver_button=bool(getattr(car_state, "cruise_button_held", False)), set_now=set_now,
                      target=target, min_set=min_set, now_ns=int(now_ns), tap_sent=tap_sent)
  if command:
    controller.dash_sync_command = command
    controller.dash_sync_bus = sync.bus
    controller.dash_sync_command_ns = int(now_ns)
