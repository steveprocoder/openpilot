"""Temper the model's closing speed for distant camera-only leads (Mazda GEN2).

The planner's wanted gap grows with the square of the closing speed, so at
motorway speed a 2-3 m/s overstatement adds 30-60 m of gap. On the user's GEN2
logs the model's vRel at range read more closing than the measured gap change:
about -0.3 m/s under 50 m, -0.8 at 50-70 m and -1.0 at 70-90 m, with single
spikes of several m/s (c6 seg 5: -5.7 against a measured -2.9).

Two corrections, only for camera-only leads and only at range:
  1. Bias: remove the average overstatement for the distance. It can only
     reduce closing towards zero, never turn a closing lead into an opening one.
  2. Rate limit: the closing speed may grow by at most CLOSING_RATE m/s per
     second; it may fall (lead pulling away) immediately. Faded in between
     NEAR_M and FAR_M, so close leads, cut-ins and hard braking nearby are
     passed through untouched.
A lead that jumps (new car) or is gone for longer than HOLD_S resets the limiter.
"""
import numpy as np

BIAS_BP = [40.0, 60.0, 80.0]
BIAS_V = [0.0, 0.8, 1.0]
NEAR_M = 50.0
FAR_M = 70.0
CLOSING_RATE = 1.0  # m/s per second (log replay: 2.0 barely trimmed the c6 lorry spike)
JUMP_M = 10.0
HOLD_S = 1.0  # keep the limiter through short model dropouts


class VisionLeadSpeed:
  def __init__(self, dt: float):
    self.dt = dt
    self.last = [None, None]  # (dRel, vRel) per lead slot
    self.missing = [0.0, 0.0]

  def update(self, index: int, lead: dict, v_ego: float) -> dict:
    if not lead.get('present') or lead.get('radar', False):
      self.missing[index] += self.dt
      if lead.get('radar', False) or self.missing[index] > HOLD_S:
        self.last[index] = None
      return lead
    gap = self.missing[index]
    self.missing[index] = 0.0
    d_rel, v_rel = float(lead['dRel']), float(lead['vRel'])

    # 1. distance-dependent bias, never past zero closing
    if v_rel < 0.0:
      v_rel = min(v_rel + float(np.interp(d_rel, BIAS_BP, BIAS_V)), 0.0)

    # 2. limit how fast the closing speed may grow at range
    prev = self.last[index]
    weight = float(np.interp(d_rel, [NEAR_M, FAR_M], [0.0, 1.0]))
    if prev is not None and abs(d_rel - prev[0]) < JUMP_M and weight > 0.0:
      floor = prev[1] - CLOSING_RATE * (self.dt + gap)
      if v_rel < floor:
        v_rel = weight * floor + (1.0 - weight) * v_rel
    self.last[index] = (d_rel, v_rel)

    if v_rel == float(lead['vRel']):
      return lead
    out = dict(lead)
    out['vRel'] = v_rel
    out['vLead'] = v_ego + v_rel
    out['vLeadK'] = v_ego + v_rel
    return out
