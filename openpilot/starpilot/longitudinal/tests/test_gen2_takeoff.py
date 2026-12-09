from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest

from opendbc.car import gen_empty_fingerprint
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR, MazdaSafetyFlags
from openpilot.starpilot.longitudinal.enhanced_stop import StopPlan
from openpilot.starpilot.longitudinal.gen2_takeoff import NO_LEAD_RAMP_JERK, NO_LEAD_RAMP_SPEED, gen2_takeoff, no_lead_ramp
from openpilot.starpilot.longitudinal.lead_takeoff import LeadTakeoff, project
from openpilot.starpilot.longitudinal.tests.test_lead_takeoff import DRIVE, NOW, frame


def mazda_params(car):
  return CarInterface.get_params(car, gen_empty_fingerprint(), [], False, False, False)


def projected(cp):
  from openpilot.starpilot.longitudinal.tests.test_conditional_handoff import Frame as NativeFrame
  sm = NativeFrame()
  sm.recv_time = dict.fromkeys(sm, (NOW-5_000_000)/1e9)
  sm['carState'].vEgo, sm['carState'].standstill = 0., True
  return project(sm, cp, stop_plan=StopPlan(model_ns=NOW-5_000_000, takeoff_light_observed=True),
                 now_ns=NOW, drive_id=DRIVE, acceleration_max=3.5, mpc_accel=0., follow_seconds=1.45)


def test_gate_is_the_cx30_on_openpilot_long_only():
  cp = mazda_params(CAR.MAZDA_CX_30)
  assert cp.brand == 'mazda' and cp.openpilotLongitudinalControl and gen2_takeoff(cp)
  assert not gen2_takeoff(mazda_params(CAR.MAZDA_CX5))  # GEN1: stock cruise does the launch
  assert not gen2_takeoff(NS(brand='mazda', openpilotLongitudinalControl=False, flags=MazdaSafetyFlags.GEN2.value))
  assert not gen2_takeoff(NS(brand='toyota', openpilotLongitudinalControl=True, flags=MazdaSafetyFlags.GEN2.value))
  assert not gen2_takeoff(NS())


def test_cx30_projects_without_the_maximum_breakaway():
  cp = mazda_params(CAR.MAZDA_CX_30)
  observed = projected(cp)
  assert observed is not None and observed.eligible and observed.maximum_breakaway is False
  gen1 = projected(NS(brand='mazda', flags=MazdaSafetyFlags.GEN1.value, openpilotLongitudinalControl=True,
                      passive=False, dashcamOnly=False, notCar=False))
  assert gen1 is not None and gen1.maximum_breakaway is True


@pytest.mark.parametrize('cap', [1.2, 2., 3.5])
def test_cx30_departure_keeps_the_floor_and_never_sends_the_ceiling_at_standstill(cap):
  # Route 0000003e 7:32: lead 5 m ahead pulling away at 1 m/s, car still stopped, target .2
  selected = projected(mazda_params(CAR.MAZDA_CX_30)).maximum_breakaway
  lead = replace(frame().leads[0], distance=5., speed=1., acceleration=.5)
  policy = LeadTakeoff()
  for tick in range(20):
    result = policy.step(True, frame(tick, leads=(lead,), acceleration_max=cap, maximum_breakaway=selected), .2, False)
    assert result == (.35 if tick >= 7 else .25, False)  # the floor still releases the stop; no pulse to cap
  # The planner's own target still drives the launch
  assert LeadTakeoff().step(True, frame(leads=(lead,), acceleration_max=cap, maximum_breakaway=selected),
                            .8, False) == (.8, False)
  # A stopped plan is still released once the departure is confirmed (0.35 s), at the floor
  policy = LeadTakeoff()
  for tick in range(7):
    assert policy.step(True, frame(tick, leads=(lead,), acceleration_max=cap, maximum_breakaway=selected),
                       0., True) == (0., True)
  assert policy.step(True, frame(7, leads=(lead,), acceleration_max=cap, maximum_breakaway=selected),
                     0., True) == (.35, False)


DT = .05
ROUTE_43 = [.15, .30, .44, 1.96] + [2.] * 30  # 5:58, the planner's target from the stop's release on


def test_no_lead_ramp_eases_route_43_departure_to_cruise_jerk():
  previous, out = -.01, []  # the stop's last published target
  for target in ROUTE_43:
    previous = no_lead_ramp(target, previous, 0., DT)
    out.append(previous)
  steps = np.diff([0.] + out)
  assert max(steps) == pytest.approx(NO_LEAD_RAMP_JERK * DT)  # 0.08 a frame; the planner stepped 1.52
  assert out[:4] == pytest.approx([.08, .16, .24, .32])
  assert out.index(2.) == 24  # 2.0 after 1.25 s, then held there
  assert all(o <= t for o, t in zip(out, ROUTE_43, strict=True))


def test_no_lead_ramp_never_raises_or_delays_braking():
  assert no_lead_ramp(.1, 2., 0., DT) == .1
  assert no_lead_ramp(-1.5, 1.2, 3., DT) == -1.5
  assert no_lead_ramp(-.5, -.5, 0., DT) == -.5
  assert no_lead_ramp(2., 1.9, NO_LEAD_RAMP_SPEED + .01, DT) == 2.  # past 5 m/s: the planner's own target


def test_no_lead_ramp_passes_the_takeoff_ceiling_before_it_lets_go():
  # From rest under the ramp, even with no lag the car can't reach 5 m/s before the ramp reaches 3.5
  v, a = 0., 0.
  while v <= NO_LEAD_RAMP_SPEED:
    a = no_lead_ramp(3.5, a, v, DT)
    v += a * DT
  assert a == 3.5


class FakeMpc:
  """A solver whose plan accelerates from wherever the car is at a fixed rate."""
  def __init__(self, dt, accel):
    from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import N, PARAM_DIM, LongitudinalPlanSource
    self.n, self.accel, self.v0 = N, accel, 0.
    self.params = np.zeros((N + 1, PARAM_DIM))
    self.params[:, 4] = 1.45
    self.source = LongitudinalPlanSource.cruise
    self.solution_status, self.crash_cnt, self.solve_time = 0, 0, 0.
    self.update()

  def set_cost_weights(self, *args, **kwargs):
    pass

  def set_weights(self, *args, **kwargs):
    pass

  def set_cur_state(self, v, a):
    self.v0 = v

  def update(self, *args, **kwargs):
    from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS
    self.a_solution = np.full(self.n + 1, self.accel)
    self.v_solution = self.v0 + self.accel * T_IDXS
    self.j_solution = np.zeros(self.n)


def cx30_planner(monkeypatch, accel=2.):
  import openpilot.selfdrive.controls.lib.longitudinal_planner as planner
  monkeypatch.setattr(planner, 'LongitudinalMpc', lambda dt: FakeMpc(dt, accel))
  return planner.LongitudinalPlanner(mazda_params(CAR.MAZDA_CX_30), init_v=0.)


def update(planner, frame, *, faster=True, lead=False, speed=0.):
  from openpilot.starpilot.controllers.coast import CoastPlan
  from openpilot.starpilot.longitudinal.tests.test_cruise_ceiling import messages
  sm, _ = messages(lead=lead)
  sm['carState'].vEgo, sm['carState'].standstill, sm['carState'].canValid = speed, speed == 0., True
  sm['carControl'].longActive = True
  idle_coast = Mock(sample=Mock(return_value=CoastPlan()))
  planner.update(sm, now_ns=1_000_000_000 + frame * 50_000_000, wheel_coast=(idle_coast, None), faster_lead_takeoff=faster)
  return float(planner.output_a_target)


def test_cx30_planner_ramps_a_no_lead_departure(monkeypatch):
  planner = cx30_planner(monkeypatch)
  planner.a_cruise = 2.  # climbed there while the stop held the output (route 00000043 5:58)
  planner.output_a_target = -.01  # the stop's last published target
  out = [update(planner, frame) for frame in range(30)]
  assert not planner.output_should_stop
  assert out[:3] == pytest.approx([.08, .16, .24])
  assert out[24:] == pytest.approx([2.] * 6)


@pytest.mark.parametrize('changes', [{'faster': False}, {'lead': True}, {'speed': NO_LEAD_RAMP_SPEED + .5}])
def test_cx30_planner_ramp_only_without_a_lead_under_faster_lead_takeoff(monkeypatch, changes):
  planner = cx30_planner(monkeypatch)
  planner.a_cruise = 2.
  planner.output_a_target = .05
  assert update(planner, 0, **changes) >= 1.6  # the planner's own target; the ramp would give .13
