"""GEN2: carOutput carries the accel the car was sent (BlendedACC's stock share and the clip included).

longlagd learns the gas/brake delays from carOutput.actuatorsOutput.accel, so it must be the command
written to ACCEL_CMD, not the planner's request. Adapted from 27jwong's cf4f51ab37 to this branch's
synthesis path; driven through the real controller with the GEN2 ACC rig.
"""
import pytest

from opendbc.car.mazda.tests.test_gen2_acc_controller import Rig, LongCtrlState


def run(rig, frames, accel, **kwargs):
  reported = []
  update = rig.ctl.update

  def capture(cc, cs, now):
    actuators, sends = update(cc, cs, now)
    reported.append(actuators.accel)
    return actuators, sends

  rig.ctl.update = capture
  try:
    for _ in range(frames):
      rig.step(True, accel=accel, speed_raw=5000, lcs=LongCtrlState.pid, **kwargs)
  finally:
    rig.ctl.update = update
  return reported[-1]


def test_openpilot_command_is_reported_without_blending():
  rig = Rig()
  assert run(rig, 20, 1.0) == pytest.approx(1.0)


def test_clipped_command_is_reported_as_sent():
  rig = Rig()
  # ACC_ACCEL_MAX is 2400, i.e. +2.0 m/s^2: a larger request is reported at the clip
  assert run(rig, 20, 3.0) == pytest.approx(2.0)


def test_stock_share_is_reported_under_blended_acc():
  # BlendedACC outside experimental mode drives the stock MRCC command (1800 -> -1.0 m/s^2)
  rig = Rig(blended=True, experimental=False, stock_accel=1800)
  assert run(rig, 400, 1.0) == pytest.approx(-1.0, abs=0.02)


def test_nothing_is_claimed_before_stock_acc_engages():
  # ACCEL_CMD idles at a 4000 sentinel until stock ACC engages; carOutput keeps the planner's request
  rig = Rig(acc_enabled=0, stock_accel=4000)
  assert run(rig, 20, -1.0) == pytest.approx(-1.0)
