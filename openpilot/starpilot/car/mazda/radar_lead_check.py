"""Drop camera-only leads that the GEN2 stock Mazda radar says are not there.

GEN2 longitudinal is vision-only (radarUnavailable), so radard's leads come from
the driving model alone. At long range on bends the model can place a car in the
next lane into ours (route c6 seg 5: a left-lane lorry at 85-110 m caused a
-1.55 m/s^2 brake). The stock radar's own lead report (CRUZE_STATE) stayed "no
lead" there, while it reported every real in-lane car we braked for.

The radar is only used to veto, never to request braking: a vision lead is
dropped only when ALL of these hold:
  - the radar is actively reporting (stock cruise active) and has reported
    "no lead" continuously for CLEAR_TIME_S,
  - the lead is farther than MIN_DISTANCE_M (close cars, cut-ins and stopped
    cars always count, the radar can miss those),
  - the model is not confident (prob < MAX_PROB).
Any radar "lead" report, stale data or unknown state keeps the vision lead.
"""
from openpilot.common.swaglog import cloudlog

SERVICE = 'starpilotCarState'
MIN_DISTANCE_M = 40.0
MAX_PROB = 0.9
CLEAR_TIME_S = 1.0
MAX_AGE_NS = 300_000_000

RADAR_UNKNOWN, RADAR_NO_LEAD, RADAR_LEAD = 0, 1, 2


class MazdaRadarLeadCheck:
  def __init__(self):
    self.status = RADAR_UNKNOWN
    self.status_ns = 0
    self.clear_since_ns: int | None = None
    self.suppressing = [False, False]

  def observe(self, sm, now_ns: int) -> None:
    if sm.updated[SERVICE] and sm.valid[SERVICE]:
      status = int(sm[SERVICE].mazdaRadarLead)
      if status in (RADAR_NO_LEAD, RADAR_LEAD):
        stamp = int(sm.logMonoTime[SERVICE])
        if status == RADAR_NO_LEAD and self.status != RADAR_NO_LEAD:
          self.clear_since_ns = stamp
        elif status != RADAR_NO_LEAD:
          self.clear_since_ns = None
        self.status, self.status_ns = status, stamp
      elif sm[SERVICE].sourceCarStateMonoTime:
        # A car-state companion that says "not reporting" (cruise off, override).
        self.status, self.status_ns, self.clear_since_ns = RADAR_UNKNOWN, 0, None
    if self.status_ns and not 0 <= now_ns - self.status_ns <= MAX_AGE_NS:
      self.status, self.status_ns, self.clear_since_ns = RADAR_UNKNOWN, 0, None

  def radar_clear(self, now_ns: int) -> bool:
    return (self.status == RADAR_NO_LEAD and self.clear_since_ns is not None and
            now_ns - self.clear_since_ns >= CLEAR_TIME_S * 1e9)

  def filter(self, index: int, lead: dict, now_ns: int) -> dict:
    drop = (bool(lead.get('present')) and not lead.get('radar', False) and self.radar_clear(now_ns) and
            float(lead['dRel']) > MIN_DISTANCE_M and float(lead['modelProb']) < MAX_PROB)
    if drop != self.suppressing[index]:
      self.suppressing[index] = drop
      cloudlog.event("mazda radar lead check", lead=index, suppressed=drop,
                     dRel=round(float(lead.get('dRel', 0.0)), 1), prob=round(float(lead.get('modelProb', 0.0)), 2))
    return {'present': False} if drop else lead
