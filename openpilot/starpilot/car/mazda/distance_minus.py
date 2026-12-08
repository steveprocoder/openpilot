"""Mazda GEN2 DISTANCE- as its own wheel button.

The Mazda wheel has two distance buttons. carstate reports DISTANCE+ as gapAdjustCruise and
DISTANCE- as altButton3. With DistanceMinusButtonControl on "Same as Distance+" (the default)
card turns altButton3 back into gapAdjustCruise, so both buttons share the distance short /
long / very-long actions exactly as before. With any other choice DISTANCE- keeps its own
type and the wheel publisher fires that action on release.
"""

from opendbc.car import structs

ButtonType = structs.CarState.ButtonEvent.Type


def supported(cp) -> bool:
  try:
    from opendbc.car.mazda.values import MazdaSafetyFlags
    return bool(cp.brand == "mazda" and int(cp.flags) & int(MazdaSafetyFlags.GEN2))
  except (AttributeError, TypeError, ValueError):
    return False


def _separate(params) -> bool:
  from openpilot.starpilot.controllers.wheel_actions import DEFAULTS, DISTANCE_MINUS_KEY, SAME_AS_DISTANCE_ACTION
  from openpilot.starpilot.saved_source import read_saved
  raw, readable = read_saved(params, DISTANCE_MINUS_KEY, 8)
  if not readable:
    return False
  try:
    value = DEFAULTS[DISTANCE_MINUS_KEY] if raw is None else int(raw)
  except ValueError:
    return False
  return value != SAME_AS_DISTANCE_ACTION


class DistanceMinusRouter:
  """Decides per press, so a press and its release are always routed the same way."""

  def __init__(self):
    self.separate = False

  def route(self, CS, params):
    events = CS.buttonEvents
    if not any(event.type == ButtonType.altButton3 for event in events):
      return
    routed = []
    for event in events:
      button = event.type
      if button == ButtonType.altButton3:
        if event.pressed:
          self.separate = _separate(params)
        if not self.separate:
          button = ButtonType.gapAdjustCruise
      routed.append(structs.CarState.ButtonEvent(type=button, pressed=bool(event.pressed)))
    CS.buttonEvents = routed


def configure(card):
  return DistanceMinusRouter() if supported(card.CP) else None
