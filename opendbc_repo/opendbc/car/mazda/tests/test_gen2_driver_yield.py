"""GEN2 TI2 yields steering assist to a driver steering against it (port of MoreTore 774f856d4a).

While steeringPressed is set and the driver's torque opposes the request, the target torque
becomes 0 and STEER_DELTA_DOWN ramps the assist out. Torque in the driver's direction, and
torque while the driver is not overriding, are unchanged. Every frame is offered to panda.
"""
from types import SimpleNamespace

from opendbc.car import Bus, structs
from opendbc.car.mazda.tests.test_gen2_acc_controller import CarController, FakeParams
from opendbc.car.mazda.tests.test_gen2_standstill_torque import cp
from opendbc.car.structs import CarParams
from opendbc.safety.tests.common import CANPackerSafety, make_msg
from opendbc.safety.tests.libsafety import libsafety_py

import pytest

GEN2 = 2
TORQUE = 0.5  # 4000 CAN units


class Rig:
  def __init__(self):
    self.ctl = CarController({Bus.pt: "mazda_2019"}, cp(alternative_experience=0))
    self.ctl.learning_projection_observer = None
    self.ctl.params = FakeParams()
    self.packer = CANPackerSafety("mazda_2019")
    self.safety = libsafety_py.libsafety
    self.safety.set_safety_hooks(CarParams.SafetyModel.mazda, GEN2)
    self.safety.init_tests()
    self.t = 0
    for _ in range(10):  # MAZDA_TI_RECOVERY_FRAMES of healthy TI2 feedback before panda allows torque
      self._feedback(0)
    self.safety.set_controls_allowed(1)

  def _feedback(self, driver):
    self.t += 10_000
    self.safety.set_timer(self.t)
    # The full frame: an unset CPU state packs as DISCOVER, which panda treats as unhealthy.
    msg = self.packer.make_can_msg_safety("TI_FEEDBACK", 1, {"STEER_TORQUE_SENSOR": driver, "CPU_0_STATE": 3,
                                                             "CPU_1_STATE": 3, "CPU_2_STATE": 3, "CPU_3_STATE": 3})
    assert self.safety.safety_rx_hook(msg)

  def step(self, *, direction=1, driver=0, pressed=False):
    self._feedback(driver)
    cc = structs.CarControl()
    cc.latActive = True
    cc.actuators.torque = direction * TORQUE
    cs = SimpleNamespace(out=structs.CarState(vEgo=10.0, steeringTorque=driver, steeringPressed=pressed),
                         cam_lkas={}, acc={}, crz_btns=None, crz_btns_counter=0, acc_standstill=False, steer_release_speed=False)
    actuators, sends = self.ctl.update(cc.as_reader(), cs, 0)
    dat = next(bytes(d) for a, d, b in sends if a == 0x249 and b == 1)
    assert self.safety.safety_tx_hook(make_msg(1, 0x249, dat=dat)), "panda refused a yield frame"
    return direction * int.from_bytes(dat[:2], "big", signed=True)


def ramp(rig, direction):
  sent = [rig.step(direction=direction) for _ in range(100)]
  assert sent[-1] == 4000
  return sent


@pytest.mark.parametrize("direction", [-1, 1])
def test_opposing_override_ramps_assist_to_zero(direction):
  rig = Rig()
  ramp(rig, direction)
  down = rig.ctl.ccp.STEER_DELTA_DOWN
  sent = [rig.step(direction=direction, driver=-direction * 3500, pressed=True) for _ in range(60)]
  assert sent[0] == 4000 - down
  assert all(a - b == down for a, b in zip(sent, sent[1:]) if b > 0)  # ramps out at the normal rate
  assert sent[-1] == 0


@pytest.mark.parametrize("direction", [-1, 1])
def test_override_in_the_same_direction_keeps_assist(direction):
  rig = Rig()
  ramp(rig, direction)
  assert all(rig.step(direction=direction, driver=direction * 3500, pressed=True) == 4000 for _ in range(20))


def test_opposing_torque_below_the_override_threshold_is_unchanged():
  # Resting hands (steeringPressed False, inside the 1400 driver allowance) keep full assist.
  rig = Rig()
  ramp(rig, 1)
  assert all(rig.step(driver=-1000, pressed=False) == 4000 for _ in range(20))


def test_assist_returns_after_the_override_ends():
  rig = Rig()
  ramp(rig, 1)
  for _ in range(60):
    rig.step(driver=-3500, pressed=True)
  first = rig.step()
  assert 0 < first <= rig.ctl.ccp.STEER_DELTA_UP
