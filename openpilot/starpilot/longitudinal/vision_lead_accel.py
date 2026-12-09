"""A vision-only lead's braking, measured from its own speed track (Mazda: no radar objects on the bus).

radard publishes a camera lead's acceleration as the driving model's own lead accel output, lead.a[0]. On the
CX-30 that output reads only part of real braking: against the slope of the same model's lead speed, confirmed by
its distance track, a[0] is about 30-50% of a lead braking harder than 2 m/s^2. The planner extrapolates aLeadK
whenever the lead brakes harder than 0.5 m/s^2 or is within 7 s of impact (long_mpc build_model_lead_trajectory),
so that under-read is what it plans with exactly when a lead brakes hard.

This keeps a [speed, accel] Kalman filter per lead on the lead's speed. That speed is the model's closing speed
plus the car's wheel speed from 0.2 s earlier: the model's own ego speed trails the wheels by 0.2-0.3 s, and the
newest wheel speed would add every change in the car's own braking to the lead. A new car (a distance jump), a gap
in the frames or a speed step no real car makes restarts the filter, and for its first 0.5 s on a car only a[0] is
published.

The filter's accel is used only while a[0] itself says the lead brakes harder than 0.5 m/s^2, and then at most
4x a[0]. Otherwise a[0] passes through untouched, so the planner's switch between the model's lead path and
extrapolating (also at 0.5) never changes, and neither does any yes/no use of aLeadK at -0.5 or above. Only how hard
an already-braking lead is extrapolated changes, and for how long.

How long: the planner fades an extrapolated lead's accel as exp(-aLeadTau * t^2 / 2). radard gives every camera lead
a fixed 0.3, which plans for only 1.9 m/s of speed lost per m/s^2 of braking over its 10 s, whatever the lead does
next. While a lead brakes, this publishes instead the aLeadTau whose extrapolation loses as much speed over those 10 s
as the model's own path of that lead does (v[0] down to its lowest point), between 0 (the braking holds) and radard's
1.5 (it fades within a second or two). Against what the camera saw 6 s later on 12 CX-30 drives (13k braking frames),
the model's lead path misses by 1.8 m/s on average, the fixed 0.3 by 2.8 m/s, and radard's radar-track rule (tau
falling toward 0 while the lead keeps braking) by 2.9 m/s; that rule called a hard-braking lead's braking >3 m/s too
much in half those frames, and on the road braked hard far back for leads that slowed and leveled off (route 00000041
13:36: -3.5 at 51 m for a lead that went from 50 to 36 mph and held).

Close behind, though, the model's path is too hopeful: it has a hard-braking lead bottom out and pull away (route
0000002d 24:01, 15 m back at 35 mph: path 28 -> 26 -> 29 mph, the lead went 25 -> 17 in 2 s; same at 0000003e 27:03,
0000003f 8:35, 00000040 27:05). So inside the planner's 6 m standstill gap plus 1 s of the car's speed, a lead brakes
at least as long as the radar-track rule says. Replay of every op-long stretch of 11 drives (2d-41) against the fixed
0.3 / the radar rule everywhere / this: <2.5 s to impact 11 / 5 / 5, closest gap 2.0 / 3.1 / 3.1 m, hard braking
62 / 72 / 61 s, hard braking with the lead still >1.5 s ahead 75 / 100 / 78 s.

The path also lags a sudden hard stop by about a second, and the fit may fade braking faster than radard's own 0.3
(up to 1.5). Route 00000043 8:47 (37 mph, 27 m back): the lead went 37 -> 14 mph in 2 s while the path still had it
at 30-35 mph, so the fit gave 1.5 and the plan read -0.4..-0.6 until the driver braked. So inside the standstill gap
plus 1.5 s, the fit never fades braking faster than radard's 0.3; farther back (route 00000041 13:36, 1.8 s) it is
left alone. Replay of 13 drives (2d-43), the 1 s rule / this: plan at 8:47.5 -0.64 / -1.04 m/s^2, closest gap at
00000033 34:39 6.8 / 9.0 m, hard braking with the lead still >1.5 s ahead 84 / 90 s (of it for leads that only
slowed briefly 13.6 / 14.7 s).
"""
import math
from collections import deque

import numpy as np

from openpilot.selfdrive.modeld.constants import index_function

DT = 0.05                      # s, one model frame
SPEED_NOISE = 0.14             # m/s: the vision lead speed's frame-to-frame noise on the CX-30 (models of 2026-10/11)
JERK_NOISE = 0.8               # m/s^3/sqrt(s): how fast a lead's accel is allowed to change; sets the filter's speed
EGO_DELAY_FRAMES = 4           # the model's closing speed lines up with the wheel speed this many frames earlier
WARMUP_FRAMES = 10             # 0.5 s on a car before its filtered accel is trusted
CONFIRM_ACCEL = -0.5           # m/s^2: a[0] must already say the lead brakes; = long_mpc's model-path cutoff
MAX_MODEL_MULTIPLE = 4.0       # never more than this many times the braking a[0] reports
MAX_FRAME_GAP_S = 0.12         # a dropped model frame restarts the filter
JUMP_ABS, JUMP_REL = 4.0, 0.15 # m, fraction: a distance jump this big is another car
MAX_SPEED_STEP = 2.0           # m/s in one frame against the filter's prediction: another car, not braking
CAMERA_LEAD_TAU = 0.3          # radard's aLeadTau for every camera lead
MAX_LEAD_TAU = 1.5             # radard's _LEAD_ACCEL_TAU: the fastest fade it gives any lead
PERSIST_RC = 0.45              # s: radard's radar-track rule, tau falls toward 0 while a lead keeps braking
NEAR_STOP_DISTANCE = 6.0       # m: long_mpc STOP_DISTANCE, the gap it keeps at a standstill
NEAR_HEADWAY = 1.0             # s: a lead inside NEAR_STOP_DISTANCE + this much time brakes at least as long as that rule says
CAP_HEADWAY = 1.5              # s: inside NEAR_STOP_DISTANCE + this much time, braking never fades faster than radard's 0.3


def _steady_gains(q: float, r: float, dt: float, iters: int = 200) -> tuple[float, float]:
  """Steady-state Kalman gains of a [speed, accel] filter with white jerk q and speed noise r."""
  F = np.array([[1., dt], [0., 1.]])
  Q = q * q * np.array([[dt ** 3 / 3., dt ** 2 / 2.], [dt ** 2 / 2., dt]])
  P = np.eye(2)
  K = np.zeros(2)
  for _ in range(iters):
    P = F @ P @ F.T + Q
    K = P[:, 0] / (P[0, 0] + r * r)
    P = P - np.outer(K, P[0, :])
  return float(K[0]), float(K[1])


GAINS = _steady_gains(JERK_NOISE, SPEED_NOISE, DT)

# the planner's horizon (long_mpc T_IDXS) and, per aLeadTau, the speed its extrapolation loses per m/s^2 of braking
PLAN_T = np.array([index_function(i, max_val=10.0, max_idx=12) for i in range(13)])
_PLAN_DT = np.diff(PLAN_T, prepend=0.)
_TAU_GRID = np.linspace(0.0, MAX_LEAD_TAU, 301)
_LOSS_PER_ACCEL = np.array([np.sum(_PLAN_DT * np.exp(-tau * PLAN_T ** 2 / 2.)) for tau in _TAU_GRID])  # falls with tau


def braking_tau(a_lead: float, model_v) -> float:
  """aLeadTau whose extrapolation of a lead braking at a_lead loses the speed the model's own path of it loses."""
  v = [float(x) for x in model_v]
  if not a_lead < 0.0 or len(v) < 2 or not all(math.isfinite(x) for x in v):
    return CAMERA_LEAD_TAU
  need = max(0.0, v[0] - min(v)) / -a_lead
  return float(np.interp(need, _LOSS_PER_ACCEL[::-1], _TAU_GRID[::-1]))


class _Track:
  __slots__ = ('mono_s', 'd_rel', 'v', 'a', 'age', 'persist')

  def __init__(self, mono_s: float, d_rel: float, v: float):
    self.mono_s, self.d_rel, self.v, self.a, self.age, self.persist = mono_s, d_rel, v, 0.0, 0, CAMERA_LEAD_TAU


class VisionLeadAccel:
  def __init__(self):
    self._v_ego: deque[float] = deque(maxlen=EGO_DELAY_FRAMES + 1)
    self._tracks: dict[int, _Track] = {}
    self._taus: dict[int, float] = {}

  def observe_ego(self, v_ego: float) -> None:
    """The car's wheel speed, once per model frame, before any update() for that frame."""
    if math.isfinite(v_ego):
      self._v_ego.append(v_ego)

  def reset(self, lead: int) -> None:
    """This lead index has no vision lead this frame."""
    self._tracks.pop(lead, None)
    self._taus.pop(lead, None)

  def tau(self, lead: int) -> float:
    """aLeadTau to publish with this frame's aLeadK for this lead."""
    return self._taus.get(lead, CAMERA_LEAD_TAU)

  def update(self, lead: int, mono_s: float, d_rel: float, v_rel: float, a_model: float, model_v=()) -> float:
    """aLeadK to publish for this lead (0: leadOne, 1: leadTwo) this model frame; tau() then has its aLeadTau.

    v_rel is the model's raw closing speed (its lead speed minus its own ego speed, before any calibration);
    a_model is the model's lead accel a[0], which is returned unchanged whenever the filter has no say;
    model_v is the model's path of that lead's speed (lead.v over its horizon)."""
    a_lead = self._accel(lead, mono_s, d_rel, v_rel, a_model)
    track = self._tracks.get(lead)
    if not a_model < CONFIRM_ACCEL:  # the planner follows the model's path (or a steady lead): radard's value
      if track is not None:
        track.persist = CAMERA_LEAD_TAU
      self._taus[lead] = CAMERA_LEAD_TAU
      return a_lead
    # the planner extrapolates this lead: brake as long as the model's own path of it says
    tau = braking_tau(a_lead, model_v)
    persist = CAMERA_LEAD_TAU
    if track is not None:
      if track.age > 0:  # the same car braking on: radard's radar-track rule
        track.persist += DT / (PERSIST_RC + DT) * (0.0 - track.persist)
      persist = track.persist
    # close behind, the model's path is too hopeful: it has a hard-braking lead bottom out and pull away
    v_ego = self._v_ego[-1] if self._v_ego else math.nan
    if not d_rel >= NEAR_STOP_DISTANCE + NEAR_HEADWAY * v_ego:
      tau = min(tau, persist)
    # and the path lags a sudden hard stop: not far back, never fade the braking faster than radard does
    elif not d_rel >= NEAR_STOP_DISTANCE + CAP_HEADWAY * v_ego:
      tau = min(tau, CAMERA_LEAD_TAU)
    self._taus[lead] = tau
    return a_lead

  def _accel(self, lead: int, mono_s: float, d_rel: float, v_rel: float, a_model: float) -> float:
    if not self._v_ego or not all(math.isfinite(x) for x in (mono_s, d_rel, v_rel, a_model)):
      self._tracks.pop(lead, None)
      return a_model
    v_lead = self._v_ego[0] + v_rel
    track = self._tracks.get(lead)
    if track is not None:
      v_pred = track.v + track.a * DT
      if (not 0.0 < mono_s - track.mono_s < MAX_FRAME_GAP_S or
          abs(d_rel - track.d_rel) > max(JUMP_ABS, JUMP_REL * track.d_rel) or abs(v_lead - v_pred) > MAX_SPEED_STEP):
        track = None
    if track is None:
      self._tracks[lead] = _Track(mono_s, d_rel, v_lead)
      return a_model
    innovation = v_lead - v_pred
    track.v = v_pred + GAINS[0] * innovation
    track.a += GAINS[1] * innovation
    track.mono_s, track.d_rel = mono_s, d_rel
    track.age += 1
    if track.age < WARMUP_FRAMES or a_model >= CONFIRM_ACCEL or track.a >= a_model:
      return a_model
    return max(track.a, MAX_MODEL_MULTIPLE * a_model)
