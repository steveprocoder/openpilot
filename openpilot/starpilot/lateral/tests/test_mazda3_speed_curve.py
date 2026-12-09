import pytest

from openpilot.cereal import log
from opendbc.car import structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.mazda.interface import SPEED_TORQUE_CURVES, siglin_torque
from opendbc.car.mazda.values import CAR
from opendbc.car.vehicle_model import VehicleModel
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.starpilot.lateral.controller_selection import ControllerMode

TOWN, HIGHWAY, (BLEND_LOW, BLEND_HIGH) = SPEED_TORQUE_CURVES[CAR.MAZDA_3_2019]


def controller(car, mode):
  cp = interfaces[car].get_non_essential_params(car)
  control = LatControlTorque(cp.as_reader(), interfaces[car](cp), .01, controller_mode=mode)
  control.request_slew = None  # opt-in smoothing (a live Param) would rate-limit the single frame under test
  return control, VehicleModel(cp)


def torque_for(control, vm, speed, lat_accel, monkeypatch):
  # Pin the PID output so the test sees only the lat-accel -> torque conversion the controller applies.
  monkeypatch.setattr(control.pid, 'update', lambda *args, **kwargs: lat_accel)
  state = structs.CarState()
  state.vEgo = speed
  torque, _, pid_log = control.update(True, state, vm, log.VehicleParameters.new_message(), False, 0.0, False, .40)
  return -torque, pid_log


@pytest.mark.parametrize('mode', (ControllerMode.STANDARD, ControllerMode.STARPILOT))
@pytest.mark.parametrize('lat_accel', (-1.5, -0.4, 0.0, 0.2, 1.0))
def test_mazda3_uses_the_town_curve_in_town_and_the_highway_curve_on_the_highway(mode, lat_accel, monkeypatch):
  control, vm = controller(CAR.MAZDA_3_2019, mode)
  town, highway = siglin_torque(lat_accel, TOWN), siglin_torque(lat_accel, HIGHWAY)
  assert torque_for(control, vm, BLEND_LOW - 3.0, lat_accel, monkeypatch)[0] == pytest.approx(town, abs=2e-3)
  assert torque_for(control, vm, BLEND_HIGH + 5.0, lat_accel, monkeypatch)[0] == pytest.approx(highway, abs=2e-3)
  midway = (BLEND_LOW + BLEND_HIGH) / 2
  assert torque_for(control, vm, midway, lat_accel, monkeypatch)[0] == pytest.approx((town + highway) / 2, abs=2e-3)


def test_mazda3_offset_holds_a_straight_line_toward_positive_lateral_accel(monkeypatch):
  # the integrator held +0.21..+0.28 m/s^2 on straights; the curve now sends that torque itself
  control, vm = controller(CAR.MAZDA_3_2019, ControllerMode.STARPILOT)
  assert torque_for(control, vm, 15.0, 0.0, monkeypatch)[0] == pytest.approx(TOWN[3], abs=2e-3)
  assert torque_for(control, vm, 30.0, 0.0, monkeypatch)[0] == pytest.approx(HIGHWAY[3], abs=2e-3)


@pytest.mark.parametrize('mode', (ControllerMode.STANDARD, ControllerMode.STARPILOT))
def test_mazda3_torque_is_capped_at_full_scale(mode, monkeypatch):
  control, vm = controller(CAR.MAZDA_3_2019, mode)
  for lat_accel in (4.0, -4.0):
    torque, _ = torque_for(control, vm, 30.0, lat_accel, monkeypatch)
    assert abs(torque) == pytest.approx(control.steer_max)


def test_pid_limits_stay_on_the_speed_independent_curve():
  control, _ = controller(CAR.MAZDA_3_2019, ControllerMode.STANDARD)
  assert control.pid.pos_limit == control.lateral_accel_from_torque(control.steer_max, control.torque_params)
  assert control.pid.neg_limit == control.lateral_accel_from_torque(-control.steer_max, control.torque_params)


def test_other_mazdas_keep_one_curve():
  for car in (CAR.MAZDA_CX_30, CAR.MAZDA_CX_30_2023, CAR.MAZDA_CX5_2022):
    assert controller(car, ControllerMode.STANDARD)[0].torque_from_lateral_accel_at_speed is None


def test_steering_gain_scales_the_curve_but_not_the_offset():
  assert siglin_torque(0.0, TOWN, 1.3) == pytest.approx(TOWN[3])
  assert siglin_torque(1.0, TOWN, 1.3) - TOWN[3] == pytest.approx(1.3 * (siglin_torque(1.0, TOWN) - TOWN[3]))
