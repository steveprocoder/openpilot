"""Mazda GEN2 dash speed sync (test): tap SET+/SET- so the stock set speed follows the speed limit.

GEN2 cruise is PCM-owned: openpilot's set speed is the Mazda's own, shown on the dash.
When Speed Limit Control has a target, this presses SET+ or SET- one step at a time
until the Mazda's set speed equals it, so the dash shows what openpilot is aiming for
(and, with Blended ACC on, the Mazda's own ACC targets it too).

Rules:
  * Only a new limit target is adopted. A driver cruise button cancels syncing until
    the next new target, so the driver's own choice always wins.
  * One tap at a time: wait for the set speed to change before the next tap.
  * The bus the Mazda cruise module listens on is not yet known, so each drive probes:
    camera side (bus 2) first, then the vehicle side (bus 0). The first bus whose tap
    moves the set speed is kept for the rest of the drive; if neither does, syncing
    stops for the drive. Each outcome is written to the log.

The panda (safety/modes/mazda.h) independently permits only a single SET+/SET- tap
copied from a fresh idle stock frame while openpilot holds longitudinal control.
"""

import math

from opendbc.car.mazda.mazdacan import GEN2_BUTTON_SET_MINUS, GEN2_BUTTON_SET_PLUS
from opendbc.car.mazda.values import MazdaSafetyFlags

KEY = "MazdaDashSpeedSync"

PROBE_BUSES = (2, 0)
PROBE_TAPS_PER_BUS = 3
RESPONSE_TIMEOUT_NS = 1_200_000_000
SETTLE_NS = 400_000_000
DRIVER_HOLDOFF_NS = 2_000_000_000
LOCKED_FAILURE_LIMIT = 4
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


class DashSpeedSync:
  def __init__(self):
    self.bus_index = 0
    self.bus_locked = False
    self.failures = 0
    self.gave_up = False
    self.last_target = None
    self.goal = None
    self.pending = None  # (set speed when tapped, tap time)
    self.next_ns = 0
    self.driver_ns = 0

  @property
  def bus(self) -> int:
    return PROBE_BUSES[self.bus_index]

  def _no_response(self, set_now):
    self.failures += 1
    _log("no_response", bus=self.bus, set_speed=set_now, failures=self.failures, locked=self.bus_locked)
    if self.bus_locked:
      if self.failures >= LOCKED_FAILURE_LIMIT:
        # Stop chasing this target; the next new limit tries again.
        self.goal = None
        self.failures = 0
    elif self.failures >= PROBE_TAPS_PER_BUS:
      self.failures = 0
      self.bus_index += 1
      if self.bus_index >= len(PROBE_BUSES):
        self.gave_up = True
        self.bus_index = 0
        _log("gave_up")
      else:
        _log("probe_next_bus", bus=self.bus)

  def step(self, *, ready: bool, driver_button: bool, set_now: int, target: int | None, min_set: int, now_ns: int,
           tap_sent: bool = True) -> int:
    """Return GEN2_BUTTON_SET_PLUS, GEN2_BUTTON_SET_MINUS or 0 for this frame."""
    if driver_button:
      self.driver_ns = now_ns
      if self.goal is not None or self.pending is not None:
        _log("driver_override", set_speed=set_now)
      self.goal = None
      self.pending = None

    if target is None:
      # No limit: stop chasing, but remember the last one so its brief return does
      # not override a choice the driver made meanwhile.
      self.goal = None
    elif target != self.last_target:
      self.last_target = target
      self.goal = max(target, min_set)
      if self.bus_locked:
        self.failures = 0

    if self.pending is not None:
      set_before, tapped_ns = self.pending
      if set_now != set_before:
        self.pending = None
        self.failures = 0
        self.next_ns = now_ns + SETTLE_NS
        if not self.bus_locked:
          self.bus_locked = True
          _log("bus_confirmed", bus=self.bus, set_before=set_before, set_after=set_now)
      elif now_ns - tapped_ns > RESPONSE_TIMEOUT_NS:
        self.pending = None
        self.next_ns = now_ns + SETTLE_NS
        if tap_sent:
          self._no_response(set_now)
        else:
          _log("tap_not_sent", bus=self.bus, set_speed=set_now)
      return 0

    if (not ready or self.gave_up or self.goal is None or set_now == self.goal or now_ns < self.next_ns or
        now_ns - self.driver_ns < DRIVER_HOLDOFF_NS):
      return 0
    self.pending = (set_now, now_ns)
    command = GEN2_BUTTON_SET_PLUS if self.goal > set_now else GEN2_BUTTON_SET_MINUS
    _log("tap", bus=self.bus, command="SET+" if command == GEN2_BUTTON_SET_PLUS else "SET-", set_speed=set_now, goal=self.goal)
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
