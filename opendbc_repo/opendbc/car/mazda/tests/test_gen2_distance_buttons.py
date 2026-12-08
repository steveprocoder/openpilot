"""GEN2 distance buttons: DISTANCE+ is gapAdjustCruise, DISTANCE- is its own altButton3 (card may merge them)."""
from opendbc.can import CANPacker
from opendbc.car import Bus, structs
from opendbc.car.mazda.carstate import CarState
from opendbc.car.mazda.values import CAR, DBC, MazdaSafetyFlags

ButtonType = structs.CarState.ButtonEvent.Type


class Feed:
  def __init__(self):
    self.CP = structs.CarParams(carFingerprint=CAR.MAZDA_3_2019, brand="mazda", flags=int(MazdaSafetyFlags.GEN2), wheelSpeedFactor=1.0)
    self.car_state = CarState(self.CP)
    self.parsers = CarState.get_can_parsers(self.CP)
    self.packer = CANPacker(DBC[self.CP.carFingerprint][Bus.pt])
    self.t = 1_000_000_000

  def step(self, inc=0, dec=0):
    self.t += 10_000_000
    frames = [self.packer.make_can_msg("CRZ_BTNS", 0, {"DISTANCE_INC": inc, "DISTANCE_DEC": dec}),
              self.packer.make_can_msg("TI_FEEDBACK", 1, {f"CPU_{i}_STATE": 3 for i in range(4)})]
    for parser in self.parsers.values():
      parser.update([self.t, frames])
    return [(e.type, e.pressed) for e in self.car_state.update_gen2(self.parsers).buttonEvents]


def test_each_distance_button_has_its_own_event():
  feed = Feed()
  feed.step()
  assert feed.step(inc=1) == [(ButtonType.gapAdjustCruise, True)]
  assert feed.step() == [(ButtonType.gapAdjustCruise, False)]
  assert feed.step(dec=1) == [(ButtonType.altButton3, True)]
  assert feed.step(dec=1) == []
  assert feed.step() == [(ButtonType.altButton3, False)]
