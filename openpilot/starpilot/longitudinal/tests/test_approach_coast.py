from types import SimpleNamespace
import math

import pytest

from opendbc.car.mazda.gen2_longitudinal import FRICTION_BRAKE_GRADE_TAU, friction_brake_onset
from opendbc.car.mazda.values import MazdaSafetyFlags
from openpilot.starpilot.longitudinal.approach_coast import (COAST_MARGIN, COAST_SHARE, CLOSING_DONE, ENGAGE_CLOSING, ENGAGE_MARGIN_TIME,
                                                             LIFT_GAIN, ApproachCoast, ApproachLead, GapRate, coast_accel, lead_from, mpc_gap,
                                                             owner_for, speed_ceiling)

DT = 0.05
FOLLOW = 0.9
STOP = 6.0


def step(ac, leads, v, prev, pitch=0.0, blocked=False, accel_max=2.0):
  return ac.step(leads, v, pitch, FOLLOW, STOP, accel_max, prev, blocked=blocked)


def settle(ac, leads, v, prev=0.0, n=200):
  """n frames; the planner's previous output is the candidate's while it has one, else prev. Returns the last."""
  out = prev
  for _ in range(n):
    out = step(ac, leads, v, prev if out is None else out)
  return out


def lift(ac, v, v_lead, d=None, prev=0.0):
  """Close on a lead from far enough back that a lift starts, until it does; returns (output, gap)."""
  d = mpc_gap(v, v_lead, FOLLOW, STOP) + 2 * ENGAGE_MARGIN_TIME * v if d is None else d
  out = prev
  for _ in range(400):
    r = step(ac, [ApproachLead(d, v_lead)], v, out)
    out = out if r is None else r
    d -= (v - v_lead) * DT
    if ac.lifted:
      return out, d
  raise AssertionError('never lifted')


def test_brake_onset_matches_the_28_drive_fit():
  for speed, onset in ((8.0, -0.11), (15.0, -0.19), (25.0, -0.30), (33.0, -0.39)):
    assert friction_brake_onset(speed, 0.0) == pytest.approx(onset, abs=0.01)
  # uphill gives more room before the brakes, downhill less
  assert friction_brake_onset(25.0, 0.03) < friction_brake_onset(25.0, 0.0) < friction_brake_onset(25.0, -0.03)
  # a steady grade is the lagged grade too
  g = 9.81 * math.sin(0.03)
  assert friction_brake_onset(25.0, 0.03, g) == pytest.approx(friction_brake_onset(25.0, 0.03))


def test_brake_onset_follows_the_accs_lagged_grade():
  # over a crest the ACC still judges the climb for a few seconds: the road is flat, but the brakes come later
  climb = 9.81 * math.sin(0.04)
  assert friction_brake_onset(25.0, 0.0, climb) < friction_brake_onset(25.0, 0.0) - 0.3
  # and into a dip it still judges the descent: they come sooner
  assert friction_brake_onset(25.0, 0.0, -climb) > friction_brake_onset(25.0, 0.0) + 0.3


def test_coasting_tracks_the_lagged_grade_across_blocks():
  ac = ApproachCoast(DT)
  for _ in range(400):
    step(ac, [], 25.0, 0.0, pitch=0.04)  # a long climb
  assert ac.grade == pytest.approx(9.81 * math.sin(0.04), rel=1e-3)
  step(ac, [], 25.0, 0.0, pitch=0.0, blocked=True)  # the driver's foot doesn't reset the car's estimate
  tau_frames = int(round(FRICTION_BRAKE_GRADE_TAU / DT))
  for _ in range(tau_frames - 1):
    step(ac, [], 25.0, 0.0, pitch=0.0)
  assert ac.grade == pytest.approx(9.81 * math.sin(0.04) * math.exp(-1.0), rel=0.03)  # one time constant over the crest
  # a lift right after the crest coasts on the grade the car still judges: it asks for more than flat-road coasting
  out = settle(ac, [ApproachLead(150.0, 15.0)], 25.0, n=20)
  assert ac.lifted and out == pytest.approx(coast_accel(25.0, 0.0, ac.grade), abs=0.01)
  assert out < coast_accel(25.0, 0.0) - 0.1


def test_owner_is_mazda_gen2_long_only():
  def cp(brand='mazda', long=True, flags=MazdaSafetyFlags.GEN2.value):
    return SimpleNamespace(brand=brand, openpilotLongitudinalControl=long, flags=flags)
  assert isinstance(owner_for(cp(), DT), ApproachCoast)
  assert owner_for(cp(long=False), DT) is None and owner_for(cp(flags=MazdaSafetyFlags.GEN1.value), DT) is None
  assert owner_for(cp(brand='toyota'), DT) is None


def slow_down(d, v, v_lead, decel, dt=0.01):
  """Smallest margin over the MPC's desired gap while slowing at decel to the lead's speed."""
  worst = d - mpc_gap(v, v_lead, FOLLOW, STOP)
  while v > v_lead:
    v = max(v - decel * dt, v_lead)
    d -= (v - v_lead) * dt
    worst = min(worst, d - mpc_gap(v, v_lead, FOLLOW, STOP))
  return worst


@pytest.mark.parametrize('d, v_lead', ((80.0, 18.0), (120.0, 28.0), (60.0, 12.0)))
def test_ceiling_is_the_fastest_speed_that_coasting_keeps_outside_the_mpcs_gap(d, v_lead):
  decel = 0.33
  v_max = speed_ceiling(ApproachLead(d, v_lead), FOLLOW, STOP, decel)
  assert v_max > v_lead
  # slowing at the planned share from v_max never takes the gap inside the MPC's desired distance ...
  assert slow_down(d, v_max, v_lead, COAST_SHARE * decel) >= -0.05
  # ... and 0.3 m/s more would
  assert slow_down(d, v_max + 0.3, v_lead, COAST_SHARE * decel) < 0.0


def test_ceiling_includes_the_mpcs_room_for_closing():
  # long_mpc keeps t_follow*v + 6 + (v^2 - v_lead^2) / 5: at the lead's speed that is just the following distance
  assert mpc_gap(20.0, 20.0, FOLLOW, STOP) == pytest.approx(FOLLOW * 20.0 + STOP)
  assert mpc_gap(32.8, 29.95, FOLLOW, STOP) == pytest.approx(FOLLOW * 32.8 + STOP + 35.8, abs=0.1)
  # at or inside the following distance the ceiling is the lead's own speed
  assert speed_ceiling(ApproachLead(FOLLOW * 18.0 + STOP, 18.0), FOLLOW, STOP, 0.33) == pytest.approx(18.0)
  assert speed_ceiling(ApproachLead(5.0, 18.0), FOLLOW, STOP, 0.33) == pytest.approx(18.0)


def test_route_00000034_26_40_slow_highway_close_is_left_to_the_mpc():
  # 73 mph, camera lead 67 mph 75 m ahead: the first version still allowed 74 mph here (it aimed at the
  # following distance, 31 m). The MPC-gap ceiling would only lift ~5 m outside the MPC's distance at this
  # closing, which is where steady following lives, so since route 00000038 a lift has to start
  # ENGAGE_MARGIN_TIME further out and this slow close is the MPC's again (as before 11-30).
  v, v_lead, follow = 32.8, 29.95, 0.85
  coast = 0.511 - COAST_MARGIN  # the first version's coasting decel here (the route 00000029 brake onset)
  first_version = v_lead + math.sqrt(2 * COAST_SHARE * coast * (75.0 - (follow * v_lead + STOP)))
  assert first_version > v
  ac = ApproachCoast(DT)
  out, d = 0.0, 110.0
  while d > 75.0:
    r = ac.step([ApproachLead(d, v_lead)], v, 0.0, follow, STOP, 2.0, out, blocked=False)
    out = out if r is None else r
    d -= (v - v_lead) * DT
  assert not ac.lifted and r is None
  # the same gap closing at 6 m/s is an approach: lifted well before the MPC's distance
  ac = ApproachCoast(DT)
  out, d = 0.0, 150.0
  while d > 75.0 and not ac.lifted:
    r = ac.step([ApproachLead(d, v - 6.0)], v, 0.0, follow, STOP, 2.0, out, blocked=False)
    out = out if r is None else r
    d -= 6.0 * DT
  assert ac.lifted and d > mpc_gap(v, v - 6.0, follow, STOP)


def test_gap_rate_measures_closing_from_the_gap_and_restarts_on_another_car():
  gr = GapRate(DT)
  out = None
  for k in range(gr.n):
    out = gr.update(100.0 - 2.0 * k * DT, 1.0)  # camera says 1 m/s, the gap closes at 2
  assert out == pytest.approx(2.0)
  assert gr.update(60.0, 1.0) is None  # 38 m jump: a different car, start over


def test_a_lead_closing_faster_than_the_camera_says_lifts_earlier():
  # the camera reads 1 m/s of closing, the gap is shrinking at 3 m/s: the ceiling uses 3
  def run(rate):
    ac = ApproachCoast(DT)
    out, d = 0.0, 90.0
    for _ in range(100):
      out = ac.step([ApproachLead(d, 24.0)], 25.0, 0.0, FOLLOW, STOP, 2.0, out, blocked=False)
      d -= rate * DT
    return out
  assert run(1.0) > 0.0  # gap trend agrees: room to spare, cruise may still accelerate
  assert run(3.0) < 0.0  # gap trend says closing 3 m/s: lift


def test_once_lifted_no_throttle_until_the_closing_ends():
  ac = ApproachCoast(DT)
  out, _ = lift(ac, 25.0, 20.0)
  out = settle(ac, [ApproachLead(50.0, 20.0)], 25.0, prev=out, n=60)
  assert ac.lifted and out < 0.0
  # the camera now says the lead is barely slower and far enough for throttle: still no throttle
  for _ in range(200):
    out = ac.step([ApproachLead(90.0, 24.5)], 25.0, 0.0, FOLLOW, STOP, 2.0, out, blocked=False)
  assert ac.lifted and out == pytest.approx(0.0)
  # closing over: the lift ends and the throttle goes back to the MPC and cruise at cruise jerk
  outs = []
  for _ in range(200):
    outs.append(ac.step([ApproachLead(90.0, 25.0 - CLOSING_DONE / 2)], 25.0, 0.0, FOLLOW, STOP, 2.0, out, blocked=False))
    if outs[-1] is None:
      break
    out = outs[-1]
  assert not ac.lifted and outs[-1] is None and max(o for o in outs if o is not None) > 1.5


def test_route_00000046_16_01_a_little_over_the_ceiling_asks_for_a_little_coasting():
  # 70 mph behind a lead 6-7 mph slower near the end of the approach: with 1 m/s^2 per m/s over the ceiling, the
  # camera's +-1 m/s lead-speed wander pinned the target at the coast floor or at zero every few seconds
  v, v_lead = 30.0, 27.0
  coast = coast_accel(v, 0.0)

  def gap_for(ceiling):
    lo, hi = mpc_gap(v_lead, v_lead, FOLLOW, STOP), 400.0
    for _ in range(60):
      mid = 0.5 * (lo + hi)
      lo, hi = (mid, hi) if speed_ceiling(ApproachLead(mid, v_lead), FOLLOW, STOP, -coast) < ceiling else (lo, mid)
    return hi

  for over in (0.5, 2.0):
    ac = ApproachCoast(DT)
    out, _ = lift(ac, v, v_lead)
    out = settle(ac, [ApproachLead(gap_for(v - over), v_lead)], v, prev=out)
    assert ac.lifted
    assert out == pytest.approx(max(-LIFT_GAIN * over, coast), abs=0.005)
  assert -LIFT_GAIN * 0.5 > coast + 0.1  # half a m/s over is well short of the coast floor; 2 m/s over is at it


def test_route_0000002a_18_19_lifts_off_instead_of_gassing_toward_the_slowing_lead():
  # 18:16-18:24: 47 mph closing on a lead at 35 mph from ~100 m; base gave it gas, then asked +0.0 at 63 m
  # and braked to -1.0
  ac = ApproachCoast(DT)
  out, d = lift(ac, 21.1, 15.6, d=100.0, prev=0.3)
  assert d > 63.0  # lifted before the gap got that short
  out = settle(ac, [ApproachLead(63.0, 15.6)], 21.1, prev=out)
  assert out == pytest.approx(coast_accel(21.1, 0.0))
  assert out > friction_brake_onset(21.1, 0.0)  # coasting, not braking


def test_a_far_or_faster_lead_leaves_cruise_alone():
  ac = ApproachCoast(DT)
  assert settle(ac, [ApproachLead(150.0, 28.0)], 29.5) > 0.5  # 150 m, 1.5 m/s slower: cruise may still accelerate
  ac = ApproachCoast(DT)
  out, d = 0.0, 30.0
  for _ in range(200):  # pulling away
    out = step(ac, [ApproachLead(d, 25.0)], 22.0, 0.0)
    d += 3.0 * DT
  assert out is None


def test_never_asks_for_less_than_coasting_and_lifts_off_at_cruise_jerk():
  ac = ApproachCoast(DT)
  # 120 m back closing at 10 m/s: well over the ceiling at once
  first = step(ac, [ApproachLead(150.0, 15.0)], 25.0, 0.4)
  assert ac.lifted and first == pytest.approx(0.4 - 0.8 * DT)  # cruise's jerk limit at 25 m/s
  out = settle(ac, [ApproachLead(150.0, 15.0)], 25.0, prev=first)
  assert out == pytest.approx(coast_accel(25.0, 0.0)) and out >= friction_brake_onset(25.0, 0.0) + COAST_MARGIN - 1e-9


def test_only_the_nearest_lead_bounds_the_throttle():
  # radard's second lead is the same car ~98% of the time on the CX-30; its raw speed is not used
  near, far_slow = ApproachLead(80.0, 24.0), ApproachLead(85.0, 15.0)
  a = settle(ApproachCoast(DT), [near, far_slow], 25.0)
  b = settle(ApproachCoast(DT), [near], 25.0)
  assert a == pytest.approx(b)


def test_a_lead_that_blinks_out_hands_the_throttle_back_at_cruise_jerk():
  ac = ApproachCoast(DT)
  coast = settle(ac, [ApproachLead(150.0, 15.0)], 25.0, prev=0.0)
  out = step(ac, [], 25.0, coast)  # one frame without the lead
  assert out == pytest.approx(coast + 0.8 * DT)
  out = step(ac, [ApproachLead(150.0, 15.0)], 25.0, out)  # back: lifts again at cruise jerk, no jump either way
  assert out == pytest.approx(coast)
  # gone for good: rises to accel_max at cruise jerk, then the candidate drops out
  outs = []
  for _ in range(200):
    outs.append(step(ac, [], 25.0, outs[-1] if outs and outs[-1] is not None else coast, accel_max=0.5))
    if outs[-1] is None:
      break
  assert outs[-1] is None and all(b - a <= 0.8 * DT + 1e-9 for a, b in zip(outs[:-2], outs[1:-1], strict=True))
  # slowing below MIN_SPEED releases the same way
  ac = ApproachCoast(DT)
  coast = settle(ac, [ApproachLead(60.0, 5.0)], 9.0, prev=0.0)
  assert ac.lifted and coast <= 0.0  # no throttle; at 9 m/s the ACC brakes from about -0.12, so that's all coasting is
  assert step(ac, [ApproachLead(60.0, 5.0)], 7.9, coast) > coast


@pytest.mark.parametrize('kwargs', (
  {'v': 6.0},  # stop-and-go stays base's
  {'leads': []},
  {'blocked': True},
  {'v': math.nan},
))
def test_hands_back_to_base(kwargs):
  ac = ApproachCoast(DT)
  args = {'leads': [ApproachLead(30.0, 10.0)], 'v': 20.0, 'blocked': False} | kwargs
  assert step(ac, args['leads'], args['v'], 0.0, blocked=args['blocked']) is None
  assert ac.accel is None


def test_lead_from_rejects_absent_unsure_and_broken_leads():
  def lead(**kw):
    return SimpleNamespace(**({'present': True, 'dRel': 40.0, 'vLead': 20.0, 'modelProb': 0.9} | kw))
  assert lead_from(lead()) == ApproachLead(40.0, 20.0)
  assert lead_from(lead(present=False)) is None
  assert lead_from(lead(modelProb=0.3)) is None
  assert lead_from(lead(dRel=math.nan)) is None
  assert lead_from(SimpleNamespace()) is None


def test_route_00000038_following_at_the_mpcs_distance_never_lifts():
  # 7:28-12:53 at 60-76 mph: following 32-56 m back (the MPC's own distance, within a few metres) while the camera's
  # lead speed wandered 1-4 mph either way. The ceiling sat on the lead's speed, so every wobble flipped it between
  # coasting (-0.45) and the MPC's +0.3-0.4: the car rubberbanded. Following is the MPC's; no lift starts.
  ac = ApproachCoast(DT)
  v = 31.3
  base = mpc_gap(v, v, FOLLOW, STOP)
  outs = []
  for k in range(1200):
    wobble = 1.2 * math.sin(2 * math.pi * k * DT / 8.0)  # +/-2.7 mph over 8 s
    outs.append(step(ac, [ApproachLead(base + 4.0 * math.sin(2 * math.pi * k * DT / 13.0), v + wobble)], v, 0.3))
  assert not ac.lifted and all(o is None for o in outs)


def test_a_lift_needs_closing_and_room():
  v = 30.0
  far = mpc_gap(v, v - 2.0, FOLLOW, STOP) + 1.5 * ENGAGE_MARGIN_TIME * v
  # barely closing: the MPC's business
  ac = ApproachCoast(DT)
  settle(ac, [ApproachLead(far, v - 0.5 * ENGAGE_CLOSING)], v, n=100)
  assert not ac.lifted
  # closing, but already near the MPC's distance: the MPC's business too
  ac = ApproachCoast(DT)
  assert settle(ac, [ApproachLead(mpc_gap(v, v - 2.0, FOLLOW, STOP) + 3.0, v - 2.0)], v, n=100) is None
  assert not ac.lifted
  # closing from well back: lifts, and keeps the lift all the way into the MPC's distance
  ac = ApproachCoast(DT)
  out, d = lift(ac, v, v - 5.0, d=mpc_gap(v, v - 5.0, FOLLOW, STOP) + 60.0)
  assert d > mpc_gap(v, v - 5.0, FOLLOW, STOP) + ENGAGE_MARGIN_TIME * v
  while d > mpc_gap(v, v - 5.0, FOLLOW, STOP) - 5.0:
    out = step(ac, [ApproachLead(d, v - 5.0)], v, out)
    d -= 5.0 * DT
  assert ac.lifted and out < 0.0
