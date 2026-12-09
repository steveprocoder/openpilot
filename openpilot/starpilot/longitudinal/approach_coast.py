"""Lift off for a slower lead early enough that coasting brings the car down to its speed (Mazda GEN2).

openpilot's MPC looks 10 s ahead, and its distance cost pulls toward a lead that is still farther than
the following distance. So while the CX-30 closed on slower traffic it kept the throttle on, and braked
once the closing showed up inside that horizon. Route 0000002a, 18:16-18:22 at 47 mph: +0.2 to +0.46
m/s^2 with the lead 85-107 m ahead and 2-3 m/s slower, then -0.4 to -1.0 from 18:24. A driver lifts off
as soon as the car ahead is slower, and lets the car coast up to it.

This is that rule as one more planner candidate. It allows a lead d metres ahead at v_lead at most the
speed v_max from which slowing at COAST_SHARE of the decel the car gets off the throttle (a_coast, just
above friction_brake_onset) never takes the gap inside the MPC's own desired distance,

  t_follow * v + STOP_DISTANCE + (v^2 - v_lead^2) / (2 * COMFORT_BRAKE)          (long_mpc's)

Below v_max the candidate allows what cruise would (the speed headroom over base's 2 s response time).
Above it, the candidate asks to coast and never for less. It can take the throttle away, but it can't
brake: min() picks it only when the MPC, cruise and the model all want more, and braking stays theirs.

Two drives at night (routes 00000033/34, 11-29) showed why the first version still braked close:
- It aimed at the steady following distance, but the MPC also keeps (v^2 - v_lead^2) / 5 m of room for a
  lead it is still closing on: 35 m at 73 mph closing 6 mph. The MPC braked as soon as the gap reached that
  (34 26:41: 71 m, -0.45 to -0.6) while the ceiling still allowed holding 73 mph down to ~45 m.
- The camera reads closing speed short at distance: over the 4 s gap trend, real closing is ~1.3x (45-70 m)
  and ~1.5x (70-140 m) what vLead says. So the closing used here is the larger of the two.
- Lifting and re-throttling with a wandering lead speed (34 22:59-23:12: +0.3..+0.45 at 95-110 m behind a
  car 5-8 mph slower, then -0.7). Once lifted for a lead, the candidate allows no throttle again until the
  closing has ended, and the lead speed it uses is low-passed.
Replayed closed loop on 9 drives (routes 25-2c, 33, 34; 188 min of op long): braking on approaches that
began past 70 m: applications 52 -> 38, brake effort -46%; all brake applications 11.3 -> 10.3 per 10 km;
time under 0.8 s headway 24.9 -> 18.2 s/h; 560 m more road given up in 240 km. COAST_SHARE 0.2 did the same
with more road given up, 0.5 lifted too late; without the lead-speed low-pass the approach braking came back.

That version rubberbanded on the highway (route 00000038, 11-30): inside or near the MPC's own distance the
ceiling is the lead's speed, so in steady following at 60-76 mph it became a speed-matching loop on the
camera's wandering lead speed: -0.45 coasting, then the MPC's +0.3-0.4, every 5-10 s, often with the gap
holding steady or opening. It owned 40% of highway following in replay. Now a lift starts only for a lead
still ENGAGE_MARGIN_TIME beyond the MPC's distance and being closed on; following is the MPC's. Replay (the
9 drives plus 38): it owns ~0% of following, 1-6 s accel churn 0.127 -> 0.094 (no lift rule: 0.094),
approach braking effort 94 -> 106 (no lift rule 187, the version before 158). Given back: slow highway
closes (34 26:40, 2.85 m/s) are the MPC's again, and time under 0.8 s headway 16 -> 38 s/h (no rule: 39).

The coasting decel is friction_brake_onset's, refit 12-06 on 28 drives with the ACC's own lagged grade (see
gen2_longitudinal). The route 00000029 fit put the brake point 0.1-0.18 m/s^2 too low at highway speed, so a
lift often still tapped the brakes, and right over a crest the car judges the climb for a few more seconds.
Replay (16 drives, routes 2b-45, 328 min; gap breathing on), judged by the refit brake point: brake taps on
approaches from past 70 m 133 -> 98, all brake applications 15.9 -> 15.1 per 10 km, throttle followed by brake
239 -> 226; 0.36 m more road given up per km. Judged by a brake point without the lag: 118 -> 111. The slope
ahead (even the logged one), gear, RPM and wind didn't help.

Near the end of an approach it still flipped between full coasting and holding speed every few seconds
(route 00000046, 16:01-16:18 at 70 mph): over the ceiling the speed error went straight to accel, 1 m/s to
1 m/s^2, so the camera's +-1 m/s lead-speed wander pinned the target at the coast floor or at zero. It now
asks LIFT_GAIN per m/s over the ceiling. Replay (18 drives, routes 2b-47, 352 min, 134 approaches): closing to
the follow distance 4% faster, throttle/coast alternations 128 -> 116, 6% less time creeping, brake
applications 167 -> 167 (effort +1%). It leaves less room when a lead stops hard: route 3f 4:16 (31 -> 9 mph
in 4 s) ends 6.4 m behind instead of 9.3 m, in a replay without the camera braking-lead filter. Lifting later,
a time margin instead of COAST_SHARE, throttle while held, a smoothed ceiling and planning on the lead's own
slowdown all only traded closing time for braking: 92% of the braking left on approaches follows the lead
slowing, and the slack this rule keeps while closing is what absorbs it.
"""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from opendbc.car.mazda.gen2_longitudinal import FRICTION_BRAKE_GRADE_TAU, friction_brake_onset
from opendbc.car.mazda.values import MazdaSafetyFlags

COAST_MARGIN = 0.12  # m/s^2 above the brake onset, the feedback's lead on the target in a decel ramp
COAST_SHARE = 0.3
COMFORT_BRAKE = 2.5  # long_mpc.COMFORT_BRAKE (importing long_mpc pulls in acados)
RESPONSE_TIME = 2.0  # s, base's CRUISE_ACCEL_RESPONSE_TIME
LIFT_GAIN = 0.2  # m/s^2 of coasting asked per m/s over the ceiling
MIN_SPEED = 8.0  # m/s, stop-and-go stays base's
MIN_MODEL_PROB = 0.5
MIN_COAST_DECEL = 0.05  # m/s^2, so a steep downhill still leaves a ceiling
LEAD_SPEED_TAU = 1.0  # s, low-pass on the camera lead speed the ceiling uses
GAP_RATE_WINDOW = 3.0  # s of gap history for the measured closing speed
CLOSING_DONE = 0.3  # m/s, closing below this ends a lift
ENGAGE_CLOSING = 0.75  # m/s of closing before a lift can start
ENGAGE_MARGIN_TIME = 0.6  # s at the current speed: the gap beyond mpc_gap a lift has to start from
ENGAGE_MARGIN_MIN = 10.0  # m
JERK_BP = [0., 10.0, 25., 40.]  # base's A_CRUISE_MAX_BP / J_CRUISE_VALS: cruise's own jerk limit
JERK_V = [1.6, 1.2, 0.8, 0.6]


@dataclass(frozen=True)
class ApproachLead:
  d_rel: float
  v_lead: float


def lead_from(radar_lead) -> ApproachLead | None:
  try:
    present = bool(radar_lead.present)
    d_rel, v_lead, prob = float(radar_lead.dRel), float(radar_lead.vLead), float(radar_lead.modelProb)
  except (AttributeError, TypeError, ValueError):
    return None
  if not present or not all(math.isfinite(x) for x in (d_rel, v_lead, prob)) or prob < MIN_MODEL_PROB:
    return None
  return ApproachLead(d_rel, v_lead)


def coast_accel(v_ego: float, pitch: float, lagged_grade: float | None = None) -> float:
  return min(friction_brake_onset(v_ego, pitch, lagged_grade) + COAST_MARGIN, 0.0)


def mpc_gap(v_ego: float, v_lead: float, follow_s: float, stop_distance: float) -> float:
  """long_mpc's desired distance to a lead: following distance plus the comfort-brake room for closing."""
  return follow_s * v_ego + stop_distance + (v_ego ** 2 - v_lead ** 2) / (2.0 * COMFORT_BRAKE)


def speed_ceiling(lead: ApproachLead, follow_s: float, stop_distance: float, coast_decel: float) -> float:
  """Highest speed from which slowing at COAST_SHARE * coast_decel keeps the gap at or above mpc_gap.

  Slowing at b with v = v_lead + dv, the gap shrinks at dv while mpc_gap shrinks at b * (t_follow + v / c),
  so the margin over mpc_gap changes at -(1 - b/c) * (dv - k) with k = b * (t_follow + v_lead / c) / (1 - b/c).
  It falls only while dv > k, by (1 - b/c) * (dv - k)^2 / (2b) in all, so the speed is allowed while
  gap - mpc_gap(v) >= (1 - b/c) * max(dv - k, 0)^2 / (2b).  That slack falls with v; bisection finds the edge.
  """
  v_lead = max(lead.v_lead, 0.0)
  b = COAST_SHARE * max(coast_decel, MIN_COAST_DECEL)
  shrink = 1.0 - b / COMFORT_BRAKE
  k = b * (follow_s + v_lead / COMFORT_BRAKE) / shrink

  def slack(v: float) -> float:
    excess = max(v - v_lead - k, 0.0)
    return lead.d_rel - mpc_gap(v, v_lead, follow_s, stop_distance) - shrink * excess ** 2 / (2.0 * b)

  lo, hi = v_lead, v_lead + 40.0
  if slack(lo) <= 0.0:
    return v_lead  # inside the following distance even at the lead's speed
  for _ in range(30):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if slack(mid) > 0.0 else (lo, mid)
  return lo


class GapRate:
  """Closing speed from the trend of the gap itself (least squares over GAP_RATE_WINDOW).

  Restarts when the gap jumps away from where the last closing speed put it (a different car)."""
  def __init__(self, dt: float):
    self.dt = dt
    self.n = max(int(round(GAP_RATE_WINDOW / dt)), 2)
    self.reset()

  def reset(self) -> None:
    self.gaps: deque[float] = deque(maxlen=self.n)
    self.last: tuple[float, float] | None = None  # (gap, camera closing speed)

  def update(self, d_rel: float, camera_closing: float) -> float | None:
    if self.last is not None and abs(d_rel - (self.last[0] - self.last[1] * self.dt)) > max(3.0, 0.15 * d_rel):
      self.gaps.clear()
    self.last = (d_rel, camera_closing)
    self.gaps.append(d_rel)
    if len(self.gaps) < self.n:
      return None
    t = np.arange(self.n) * self.dt
    return -float(np.polyfit(t, np.asarray(self.gaps), 1)[0])


class ApproachCoast:
  def __init__(self, dt: float):
    self.dt = dt
    self.gap_rate = GapRate(dt)
    self.grade: float | None = None  # the ACC's own lagged view of g*sin(pitch), which decides when it brakes
    self.reset()

  def reset(self) -> None:
    self.accel: float | None = None
    self.v_lead: float | None = None
    self.lifted = False
    self.gap_rate.reset()

  def _lead_speed(self, lead: ApproachLead, v_ego: float) -> float:
    """The nearest lead's speed for the ceiling: low-passed, and no faster than its gap trend says."""
    self.v_lead = lead.v_lead if self.v_lead is None else \
      self.v_lead + self.dt / (LEAD_SPEED_TAU + self.dt) * (lead.v_lead - self.v_lead)
    closing = self.gap_rate.update(lead.d_rel, v_ego - lead.v_lead)
    return self.v_lead if closing is None else min(self.v_lead, v_ego - closing)

  def step(self, leads: list[ApproachLead], v_ego: float, pitch: float, follow_s: float, stop_distance: float,
           accel_max: float, previous_target: float, *, blocked: bool) -> float | None:
    """The approach candidate, or None when no lead bounds the throttle.

    blocked (the driver, a reset, FCW) drops the candidate at once. Losing the lead or falling below
    MIN_SPEED hands the throttle back at cruise's jerk limit instead, so a vision lead that blinks out
    for a frame doesn't step the target up.
    """
    if math.isfinite(pitch):
      # like the car's, this estimate runs through blocks and resets
      grade = 9.81 * math.sin(pitch)
      k = self.dt / (FRICTION_BRAKE_GRADE_TAU + self.dt)
      self.grade = grade if self.grade is None else self.grade + k * (grade - self.grade)
    if blocked or not all(math.isfinite(x) for x in (v_ego, pitch, follow_s, stop_distance, accel_max, previous_target)):
      self.reset()
      return None
    approaching = False
    if leads and v_ego >= MIN_SPEED:
      # the nearest lead only: radard's second lead is the same car ~98% of the time on the CX-30, and its
      # unfiltered speed would bring back the wander the filter takes out
      v_lead = self._lead_speed(leads[0], v_ego)
      closing = v_ego - v_lead
      if self.lifted:
        # once lifted for this lead, no throttle back on until the closing is over
        self.lifted = approaching = closing >= CLOSING_DONE
      else:
        # Following at the MPC's own distance is the MPC's: the ceiling sits on the lead's speed there, so the
        # camera's lead-speed wander would flip it between coasting and throttle every few seconds (route
        # 00000038). Only a lead still well beyond that distance, and being closed on, starts a lift.
        margin = leads[0].d_rel - mpc_gap(v_ego, max(v_lead, 0.0), follow_s, stop_distance)
        approaching = closing >= ENGAGE_CLOSING and margin >= max(ENGAGE_MARGIN_MIN, ENGAGE_MARGIN_TIME * v_ego)
      if approaching:
        coast = coast_accel(v_ego, pitch, self.grade)
        error = speed_ceiling(ApproachLead(leads[0].d_rel, v_lead), follow_s, stop_distance, -coast) - v_ego
        target = float(np.clip(error / RESPONSE_TIME if error > 0.0 else LIFT_GAIN * error, coast, max(accel_max, coast)))
        if error < 0.0:
          self.lifted = True
        if self.lifted:
          target = min(target, 0.0)
    else:
      self.v_lead, self.lifted = None, False
      self.gap_rate.reset()
    if not approaching:
      if self.accel is None or self.accel >= accel_max:
        self.accel = None
        return None
      target = accel_max
    # cruise's jerk limit, from wherever the planner's output is now, so lifting off is as smooth as cruise
    jerk = float(np.interp(v_ego, JERK_BP, JERK_V)) * self.dt
    start = previous_target if self.accel is None else self.accel
    self.accel = float(np.clip(target, min(start, previous_target) - jerk, start + jerk))
    return self.accel


def owner_for(cp, dt: float) -> ApproachCoast | None:
  if cp.brand != 'mazda' or not cp.openpilotLongitudinalControl or not (int(cp.flags) & MazdaSafetyFlags.GEN2.value):
    return None
  return ApproachCoast(dt)
