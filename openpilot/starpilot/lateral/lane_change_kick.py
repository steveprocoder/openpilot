"""Optional lane-change kick: a short, capped top-up of the model's lateral request.

Some driving models start an assisted lane change gently (0.1-0.3 m/s^2 sideways for the
first second or two) even though the lane-change desire is already fully set. When enabled,
for the first KICK_WINDOW_S of laneChangeStarting the request toward the target lane is
raised so the model pushes at least `strength` m/s^2 toward the target lane, measured relative
to the curvature just before the maneuver (so a bend in the road is not counted), ramped in and faded out.
The shortfall is measured against the model's strongest push so far, so once the model has
committed and starts easing off to settle into the lane, the kick does not add to it.

It only ever adds toward the target lane and never reduces the model's own request. It stops
for the rest of the maneuver as soon as the driver steers against it, a blind spot on the
target side is reported, the model's own request reaches the floor, or the lane-change state
ends. The result still passes through the normal lane-change rate limit and curvature clip.
"""

import math

from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

ENABLED_KEY = "LaneChangeKick"
STRENGTH_KEY = "LaneChangeKickStrength"
STRENGTH_DEFAULT = 0.8  # m/s^2
STRENGTH_MIN, STRENGTH_MAX = 0.2, 1.0

KICK_WINDOW_S = 1.5   # only the start of the maneuver
RAMP_IN_S = 0.5
FADE_OUT_S = 0.5      # last part of the window


def _strength(raw) -> float:
  try:
    value = float(raw)
  except (TypeError, ValueError):
    return STRENGTH_DEFAULT
  if not math.isfinite(value):
    return STRENGTH_DEFAULT
  return min(STRENGTH_MAX, max(STRENGTH_MIN, value))


class LaneChangeKick:
  def __init__(self, params=None):
    self.params = params
    self.enabled = False
    self.strength = STRENGTH_DEFAULT
    self.frames = 0
    self.reset()

  def reset(self) -> None:
    self.elapsed = 0.0
    self.done = False
    self.active_maneuver = False
    self.applied = 0.0
    self.baseline = 0.0
    self.peak_effort = 0.0

  def refresh(self, force: bool = False) -> None:
    """Re-read the saved settings about once per second (100 Hz caller)."""
    self.frames += 1
    if self.params is None or not (force or self.frames % 100 == 1):
      return
    try:
      self.enabled = bool(self.params.get_bool(ENABLED_KEY))
      self.strength = _strength(self.params.get(STRENGTH_KEY))
    except Exception:
      self.enabled = False

  def update(self, *, active: bool, lane_change_state, lane_change_direction, speed: float, desired: float,
             steering_pressed: bool, steering_torque: float, left_blindspot: bool, right_blindspot: bool) -> float:
    """Return the (possibly raised) desired curvature.

    A hand on the wheel is normal while signalling (logs show a touch within 0.1 s of the
    indicator on most lane changes); only steering AGAINST the lane change cancels the kick.
    steering_torque is positive to the left, as in DesireHelper's nudge check.
    """
    self.applied = 0.0
    starting = lane_change_state == LaneChangeState.laneChangeStarting
    if not starting:
      self.reset()
      # The road's own curvature just before the maneuver: the kick measures the model's
      # lane-change effort relative to it, so a bend is never mistaken for hesitation.
      self.baseline = desired if math.isfinite(desired) else 0.0
      return desired
    if not self.active_maneuver:
      self.active_maneuver = True
      self.elapsed = 0.0
      self.done = False
    else:
      self.elapsed += DT_CTRL

    # Curvature sign convention here: positive is a RIGHT turn (controlsd uses
    # -VM.calc_curvature(steering angle), and steering angle is positive to the left).
    if lane_change_direction == LaneChangeDirection.right:
      sign, blindspot = 1.0, right_blindspot
    elif lane_change_direction == LaneChangeDirection.left:
      sign, blindspot = -1.0, left_blindspot
    else:
      return desired

    # sign is +1 for right; resisting a right change is left (positive) torque, and vice versa.
    driver_opposing = bool(steering_pressed and math.isfinite(steering_torque) and sign * steering_torque > 0)
    if (not self.enabled or not active or driver_opposing or blindspot or
        not math.isfinite(speed) or not math.isfinite(desired) or speed < LANE_CHANGE_SPEED_MIN):
      self.done = True
    if self.done or self.elapsed >= KICK_WINDOW_S:
      return desired

    floor = self.strength / (speed * speed)
    effort = sign * (desired - self.baseline)  # model's push toward the target lane
    # Judge the model by its strongest push so far: once it has committed it eases off on
    # purpose to settle into the new lane, and the kick must not fight that.
    self.peak_effort = max(self.peak_effort, effort)
    if self.peak_effort >= floor:
      self.done = True  # the model has caught up; never re-kick in this maneuver
      return desired

    ramp = min(1.0, self.elapsed / RAMP_IN_S)
    fade = min(1.0, max(0.0, (KICK_WINDOW_S - self.elapsed) / FADE_OUT_S))
    # Top up the shortfall, never more than the floor itself (so a model deliberately
    # leaning away is not overruled by more than `strength`). Blended in and out, so the
    # request stays continuous at both ends of the window.
    shortfall = min(floor, floor - self.peak_effort)
    target = desired + sign * shortfall * min(ramp, fade)
    self.applied = target - desired
    return target
