"""Mazda GEN2 true speed: hold the speed the driver set on the Mazda dash, as the dash and GPS measure it.

The GEN2 wheel speeds (WHEEL_SPEEDS, and the SPEED message, which agrees with them) read about 2.4 % below
GPS on the user's Mazda 3 (drives da and de: GPS / vEgo 1.020-1.026 at 30-77 mph, median 1.024). The
cluster speed and the Mazda's own SET speed are in true speed, close to GPS. openpilot holds vEgo on SET,
so a SET of 75 mph ran at a real 76.8 mph and the dash showed 77.

How: at steady speed with a good GPS fix, GPS speed / vEgo is averaged in 4 m/s bands. A band is used once it
has MIN_SAMPLES. The planner then holds vEgo = SET / ratio(SET), so the real speed equals SET. The
ratio is bounded to RATIO_LIMITS (tyre sizes); with nothing learned nothing changes. Saved per car model,
so later drives start with what earlier ones learned, and it relearns after a tyre change.
Pure Python apart from the file, so it tests on the PC.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

MPH_TO_MS = 0.44704
BAND_MPS = 4.0
BAND_MIN_MPS = 8.0                 # bands start at 8 m/s (18 mph); slower is not learned
BANDS = 9                          # up to 44 m/s (98 mph)
MIN_SAMPLES = 300                  # ~30 s of steady driving with GPS at 10 Hz before a band is used
MAX_SAMPLES = 6_000                # then a running average over about the last 10 minutes in that band
STEADY_ACCEL = 0.15                # m/s^2: GPS lags the wheels slightly, so sample only at steady speed
MAX_GPS_SPEED_ACCURACY = 0.5       # m/s
MAX_GPS_AGE_S = 0.3                # GPS sample must be this fresh relative to carState
RATIO_LIMITS = (0.95, 1.05)        # a sample or saved band outside this is a glitch, not a tyre size
MIN_APPLY_MPS = 10.0 * MPH_TO_MS   # below this the correction is under a quarter mph: leave stop-and-go alone
SAVE_EVERY_S = 120.0
VERSION = 1


def default_path() -> Path:
  if os.environ.get('STARPILOT_MAZDA_TRUE_SPEED_PATH'):  # tests and tools never touch the car's own file
    return Path(os.environ['STARPILOT_MAZDA_TRUE_SPEED_PATH'])
  if os.path.isdir('/data'):
    return Path('/data/starpilot/mazda_true_speed.json')
  return Path(os.path.expanduser('~/.comma/starpilot/mazda_true_speed.json'))


def enabled(CP) -> bool:
  """Mazda GEN2 with openpilot longitudinal: the only Mazda that holds a target from vEgo."""
  try:
    from opendbc.car.mazda.values import MazdaSafetyFlags
    return bool(CP.brand == 'mazda' and int(CP.flags) & int(MazdaSafetyFlags.GEN2) and CP.openpilotLongitudinalControl)
  except (AttributeError, TypeError, ValueError, ImportError):
    return False


def car_key(CP) -> str:
  return str(getattr(CP, 'carFingerprint', '') or '')


def gps_service(params=None) -> str:
  try:
    from openpilot.common.gps import get_gps_location_service
    from openpilot.common.params import Params
    return get_gps_location_service(params or Params())
  except Exception:
    return 'gpsLocationExternal'


def gps_speed(sm, service: str | None) -> float | None:
  """The GPS speed from a new, fresh, accurate fix in this SubMaster update, else None."""
  if not service:
    return None
  try:
    if not sm.updated[service]:
      return None
    gps = sm[service]
    if not gps.hasFix or not 0.0 < gps.speedAccuracy <= MAX_GPS_SPEED_ACCURACY:
      return None
    if abs(int(sm.logMonoTime[service]) - int(sm.logMonoTime['carState'])) > MAX_GPS_AGE_S * 1e9:
      return None
    speed = float(gps.speed)
    return speed if math.isfinite(speed) else None
  except (KeyError, AttributeError, TypeError, ValueError):
    return None


def _band(v_mps: float) -> int | None:
  i = int((v_mps - BAND_MIN_MPS) // BAND_MPS)
  return i if 0 <= i < BANDS else None


def _valid_band(i: int, b: list[float]) -> bool:
  if len(b) != 3 or not all(math.isfinite(x) for x in b) or not 0 <= b[0] <= MAX_SAMPLES:
    return False
  if b[0] == 0:
    return True
  low = BAND_MIN_MPS + i * BAND_MPS
  return low <= b[1] < low + BAND_MPS and RATIO_LIMITS[0] <= b[2] <= RATIO_LIMITS[1]


class TrueSpeed:
  def __init__(self, car: str = '', path: Path | None = None, now_s: float = 0.0):
    self.car = str(car or '')
    self.path = path if path is not None else default_path()
    # per band: [samples, mean vEgo, mean GPS / vEgo]
    self.bands = [[0.0, 0.0, 0.0] for _ in range(BANDS)]
    self.dirty = False
    self.last_save_s = now_s
    self._load()

  # ---- learning
  def observe(self, v_ego: float, v_gps: float | None, a_ego: float, *, standstill: bool = False) -> bool:
    if v_gps is None or standstill or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (v_ego, v_gps, a_ego)):
      return False
    if abs(a_ego) > STEADY_ACCEL:
      return False
    band = _band(v_ego)
    if band is None:
      return False
    ratio = v_gps / v_ego
    if not RATIO_LIMITS[0] <= ratio <= RATIO_LIMITS[1]:
      return False
    b = self.bands[band]
    n = min(b[0] + 1.0, MAX_SAMPLES)
    b[1] += (v_ego - b[1]) / n
    b[2] += (ratio - b[2]) / n
    b[0] = n
    self.dirty = True
    return True

  def learned(self) -> list[tuple[float, float]]:
    """(mean vEgo, mean GPS / vEgo) of the bands with enough samples, slowest first."""
    return [(b[1], b[2]) for b in self.bands if b[0] >= MIN_SAMPLES]

  def ratio(self, v_ego: float) -> float:
    """GPS / vEgo at this vEgo; 1.0 before anything is learned. Held flat beyond the learned bands."""
    points = self.learned()
    if not points or not math.isfinite(v_ego):
      return 1.0
    if v_ego <= points[0][0]:
      r = points[0][1]
    elif v_ego >= points[-1][0]:
      r = points[-1][1]
    else:
      r = points[-1][1]
      for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        if v_ego <= x1 and x1 > x0:
          r = y0 + (y1 - y0) * (v_ego - x0) / (x1 - x0)
          break
    return min(max(r, RATIO_LIMITS[0]), RATIO_LIMITS[1])

  def planner_target(self, true_mps: float) -> float:
    """vEgo to hold so the real speed is true_mps: the fixed point of target * ratio(target) == true_mps."""
    if not math.isfinite(true_mps) or true_mps < MIN_APPLY_MPS:
      return true_mps
    target = true_mps
    for _ in range(3):  # the ratio is nearly flat; two passes are within 1e-4 m/s
      target = true_mps / self.ratio(target)
    return target

  # ---- saving
  def _load(self) -> None:
    if not self.car:
      return
    try:
      data = json.loads(self.path.read_text())
      if data.get('version') != VERSION or data.get('car') != self.car or len(data.get('bands', ())) != BANDS:
        return
      bands = [[float(x) for x in b] for b in data['bands']]
      if all(_valid_band(i, b) for i, b in enumerate(bands)):
        self.bands = bands
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
      pass

  def maybe_save(self, now_s: float, *, force: bool = False) -> bool:
    if not self.car or not self.dirty or (not force and now_s - self.last_save_s < SAVE_EVERY_S):
      return False
    self.last_save_s = now_s
    try:
      self.path.parent.mkdir(parents=True, exist_ok=True)
      tmp = self.path.with_suffix('.tmp')
      tmp.write_text(json.dumps({'version': VERSION, 'car': self.car, 'bands': self.bands}))
      os.replace(tmp, self.path)
      self.dirty = False
      return True
    except OSError:
      return False
