"""Manual GEN2: a brief roll-back while stopped is not reverse; sustained or faster backward motion is.

MANUAL_GEAR's "reverse" follows the wheels rolling backward. In drive 9f it read reverse for 0.6-0.9 s
three times while stopped in neutral on the brake, and the reverseGear event cleared AOL each time.
"""
from opendbc.can import CANPacker
from opendbc.car import Bus, structs
from opendbc.car.mazda.carstate import CarState, MANUAL_REVERSE_CONFIRM_S
from opendbc.car.mazda.values import CAR, DBC, MazdaSafetyFlags

GearShifter = structs.CarState.GearShifter
FRAME_NS = 10_000_000


class Feed:
  def __init__(self, flags=MazdaSafetyFlags.GEN2 | MazdaSafetyFlags.MANUAL_TRANSMISSION):
    self.CP = structs.CarParams(carFingerprint=CAR.MAZDA_3_2019, brand="mazda", flags=int(flags), wheelSpeedFactor=1.0)
    self.car_state = CarState(self.CP)
    self.parsers = CarState.get_can_parsers(self.CP)
    self.packer = CANPacker(DBC[self.CP.carFingerprint][Bus.pt])
    self.t = 1_000_000_000

  def step(self, gear, kph=0.0, n=1):
    ret = None
    for _ in range(n):
      self.t += FRAME_NS
      frames = [self.packer.make_can_msg("MANUAL_GEAR", 2, {"GEAR": gear}),
                self.packer.make_can_msg("WHEEL_SPEEDS", 2, {w: kph for w in ("FL", "FR", "RL", "RR")}),
                self.packer.make_can_msg("TI_FEEDBACK", 1, {f"CPU_{i}_STATE": 3 for i in range(4)})]
      for parser in self.parsers.values():
        parser.update([self.t, frames])
      ret = self.car_state.update_gen2(self.parsers)
    return ret


def test_stopped_rollback_under_the_confirm_time_stays_drive():
  feed = Feed()
  feed.step(0, n=20)
  for _ in range(int(0.9 / 0.01)):   # longest logged roll-back: 0.92 s
    assert feed.step(2).gearShifter == GearShifter.drive
  assert feed.step(0).gearShifter == GearShifter.drive


def test_sustained_reverse_is_reported_after_the_confirm_time():
  feed = Feed()
  feed.step(0, n=20)
  frames = int(round(MANUAL_REVERSE_CONFIRM_S / 0.01))
  assert all(feed.step(2).gearShifter == GearShifter.drive for _ in range(frames - 1))
  assert feed.step(2, n=2).gearShifter == GearShifter.reverse


def test_reversing_above_walking_pace_is_reported_at_once():
  feed = Feed()
  feed.step(0, n=20)
  ret = feed.step(2, kph=3.0, n=30)   # the speed filter needs a few frames to pass 0.5 m/s
  assert ret.gearShifter == GearShifter.reverse
  assert feed.car_state.manual_reverse_frames * 0.01 < MANUAL_REVERSE_CONFIRM_S


def test_a_forward_reading_restarts_the_count():
  feed = Feed()
  feed.step(2, n=100)
  feed.step(1)
  assert feed.step(2, n=100).gearShifter == GearShifter.drive
