from types import SimpleNamespace
import math

import pytest

from opendbc.car.mazda.values import MazdaSafetyFlags
from openpilot.starpilot.longitudinal import gap_breathing as GB
from openpilot.starpilot.longitudinal.gap_breathing import GapBreathing, owner_for

DT = 0.05
FOLLOW = 0.75
STOP = 6.0


def lead(d=60.0, v=30.0, a=0.0, present=True, **kw):
  return SimpleNamespace(present=present, dRel=d, vLead=v, aLeadK=a, aLeadTau=0.3, modelProb=1.0, radar=False, yRel=0.0, **kw)


def radar(one=None, two=None):
  return SimpleNamespace(leadOne=one or lead(present=False), leadTwo=two or lead(present=False))


def view(gb, rs, v_ego=31.0, blocked=False):
  return gb.radar_state(rs, v_ego, FOLLOW, STOP, blocked=blocked)


def run(gb, v_ego, speeds, d0=60.0, accels=None):
  """Feed a lead whose speed follows speeds (one per frame), the gap moving consistently; returns smoothed speeds."""
  out, d = [], d0
  for i, v in enumerate(speeds):
    a = 0.0 if accels is None else accels[i]
    out.append(view(gb, radar(lead(d, v, a)), v_ego).leadOne.vLead)
    d += (v - v_ego) * DT
  return out


def test_owner_is_mazda_gen2_long_only():
  def cp(brand='mazda', long=True, flags=MazdaSafetyFlags.GEN2.value):
    return SimpleNamespace(brand=brand, openpilotLongitudinalControl=long, flags=flags)
  assert isinstance(owner_for(cp(), DT), GapBreathing)
  assert owner_for(cp(long=False), DT) is None and owner_for(cp(flags=MazdaSafetyFlags.GEN1.value), DT) is None
  assert owner_for(cp(brand='toyota'), DT) is None


def test_a_lead_speeding_up_is_followed_on_the_time_constant():
  gb = GapBreathing(DT)
  n = int(GB.TAU / DT)
  out = run(gb, 31.0, [30.0] * 20 + [32.0] * n, d0=60.0)
  # one time constant after a +2 m/s step: ~63% of the way
  assert out[-1] == pytest.approx(30.0 + 2.0 * (1 - math.exp(-1)), abs=0.06)


def test_a_small_slowdown_far_back_breathes():
  gb = GapBreathing(DT)
  out = run(gb, 30.0, [30.0] * 20 + [29.0] * 20, d0=70.0)  # 1 m/s slower, 1 s, 70 m back
  assert 29.6 < out[-1] < 30.0


@pytest.mark.parametrize('case', ['big drop', 'braking', 'near', 'short ttc'])
def test_a_slowing_lead_that_matters_passes_straight_through(case):
  gb = GapBreathing(DT)
  run(gb, 30.0, [30.0] * 40, d0=70.0)
  d, v, a, v_ego = 70.0, 28.0, 0.0, 30.0
  if case == 'big drop':
    v = 30.0 - GB.DROP_PASS - 0.2
  elif case == 'braking':
    a = -GB.DECEL_PASS - 0.1
  elif case == 'near':
    d = FOLLOW * v + STOP + GB.NEAR_TIME * v_ego - 1.0
  else:
    v_ego, v = 34.0, 29.0
    d = (v_ego - v) * (GB.TTC_PASS - 0.5)
  gb.filters[0].last = (d, 30.0)  # same car: no gap jump
  assert view(gb, radar(lead(d, v, a)), v_ego).leadOne.vLead == pytest.approx(v)


def test_never_faster_than_the_lead_when_it_counts():
  # while passing through, the smoothed speed is never above the raw speed
  gb = GapBreathing(DT)
  out = run(gb, 31.0, [30.0] * 40 + [27.0] * 40, d0=60.0)
  assert all(o <= 30.0 + 1e-9 for o in out) and out[-1] == pytest.approx(27.0)


def test_a_new_car_restarts_from_its_own_speed():
  gb = GapBreathing(DT)
  run(gb, 31.0, [30.0] * 40, d0=60.0)
  assert view(gb, radar(lead(30.0, 25.0)), 31.0).leadOne.vLead == pytest.approx(25.0)


def test_other_fields_pass_through_and_absent_leads_are_untouched():
  gb = GapBreathing(DT)
  one, two = lead(60.0, 30.0, -0.2), lead(present=False)
  rs = view(gb, radar(one, two))
  assert rs.leadOne.dRel == 60.0 and rs.leadOne.aLeadK == -0.2 and rs.leadOne.present and rs.leadOne.modelProb == 1.0
  assert rs.leadTwo is two


@pytest.mark.parametrize('blocked, v_ego', [(True, 31.0), (False, GB.MIN_SPEED - 0.5)])
def test_blocked_or_slow_returns_the_radar_state_itself_and_resets(blocked, v_ego):
  gb = GapBreathing(DT)
  run(gb, 31.0, [30.0] * 40, d0=60.0)
  rs = radar(lead(60.0, 33.0))
  assert view(gb, rs, v_ego, blocked=blocked) is rs
  assert all(f.v is None for f in gb.filters)


def test_broken_lead_returns_the_radar_state_itself():
  gb = GapBreathing(DT)
  rs = radar(lead(float('nan'), 30.0))
  assert view(gb, rs).leadOne is rs.leadOne
  assert view(gb, SimpleNamespace(leadOne=object(), leadTwo=object())).leadOne is not None


class RecordingMpc:
  """The takeoff tests' fake solver, also noting the lead speed the planner handed it each cycle."""
  def __new__(cls, dt, accel=0.):
    from openpilot.starpilot.longitudinal.tests.test_gen2_takeoff import FakeMpc

    class Recording(FakeMpc):
      def __init__(self, dt, accel):
        self.seen = []
        super().__init__(dt, accel)

      def update(self, *args, **kwargs):
        if args:
          self.seen.append(float(args[0].leadOne.vLead))
        super().update()

    return Recording(dt, accel)


def planner_for(monkeypatch, car):
  import openpilot.selfdrive.controls.lib.longitudinal_planner as planner
  from openpilot.starpilot.longitudinal.tests.test_gen2_takeoff import mazda_params
  monkeypatch.setattr(planner, 'LongitudinalMpc', lambda dt: RecordingMpc(dt))
  return planner.LongitudinalPlanner(mazda_params(car), init_v=25.)


def drive(planner, speeds, *, traffic_mode=False, v_ego=25.):
  """A far lead (60 m) whose speed follows speeds, one planner cycle each; returns what the MPC was handed."""
  from unittest.mock import Mock
  from openpilot.starpilot.controllers.coast import CoastPlan
  from openpilot.starpilot.longitudinal.tests.test_cruise_ceiling import messages
  idle_coast = Mock(sample=Mock(return_value=CoastPlan()))
  d = 60.
  for frame, v in enumerate(speeds):
    sm, _ = messages(lead=True)
    sm['carState'].vEgo, sm['carState'].canValid = v_ego, True
    sm['carControl'].longActive = True
    for one in (sm['radarState'].leadOne, sm['radarState'].leadTwo):
      one.dRel, one.vLead, one.vLeadK, one.vRel, one.aLeadK = d, v, v, v - v_ego, 0.
    planner.update(sm, now_ns=1_000_000_000 + frame * 50_000_000, wheel_coast=(idle_coast, None), traffic_mode=traffic_mode)
    d += (v - v_ego) * DT
  return planner.mpc.seen


SWING = [25.] * 40 + [24.] * 20  # a far lead 1 m/s slower: no threat, under the pass-through drop


def test_planner_hands_the_cx30_mpc_the_smoothed_lead_speed(monkeypatch):
  from opendbc.car.mazda.values import CAR
  seen = drive(planner_for(monkeypatch, CAR.MAZDA_CX_30), SWING)
  assert seen[:40] == pytest.approx([25.] * 40)
  assert seen[-1] == pytest.approx(24. + math.exp(-1. / GB.TAU), abs=.02)  # one second into the 1 m/s drop


def test_planner_hands_the_mpc_raw_leads_in_traffic_mode_and_on_other_cars(monkeypatch):
  from opendbc.car.mazda.values import CAR
  assert drive(planner_for(monkeypatch, CAR.MAZDA_CX_30), SWING, traffic_mode=True)[-1] == pytest.approx(24.)
  assert drive(planner_for(monkeypatch, CAR.MAZDA_CX5_2022), SWING)[-1] == pytest.approx(24.)
