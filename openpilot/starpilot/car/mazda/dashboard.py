"""Optional Mazda camera observation; never a longitudinal control grant."""
import time

from opendbc.car.mazda.values import CAR, MazdaSafetyFlags
from openpilot.cereal import messaging

MAX_AGE_NS = 150_000_000
DASHBOARD_CARS = frozenset(CAR)


def capable(cp):
  # Read-only observation scope is separate from active-control/AOL admission.
  # Dom's intentional dashboard commit explicitly covers all six GEN1 IDs.
  return (cp.brand == 'mazda' and cp.carFingerprint in DASHBOARD_CARS and int(cp.flags) == int(MazdaSafetyFlags.GEN1) and not cp.notCar)


def radar_lead_capable(cp):
  # GEN2 with the stock Mazda radar cruise (CRUZE_STATE carries its lead report).
  return (cp.brand == 'mazda' and bool(int(cp.flags) & int(MazdaSafetyFlags.GEN2)) and
          not int(cp.flags) & int(MazdaSafetyFlags.NO_MRCC) and not cp.notCar)


def compose(cp, parsed, state, message, *, car_state_stamp):
  if radar_lead_capable(cp):
    message = write_radar_lead(parsed, state, message, car_state_stamp=car_state_stamp)
  if not capable(cp):
    return message
  return write_stop_sign(parsed, state, message, car_state_stamp=car_state_stamp)


def write_radar_lead(parsed, state, message, *, car_state_stamp):
  """Stock radar lead report for radard's vision-lead check; observation only."""
  if message is None:
    message = messaging.new_message('starpilotCarState', valid=bool(state.canValid), logMonoTime=car_state_stamp)
    message.starpilotCarState.sourceCarStateMonoTime = car_state_stamp
  lead = getattr(parsed, 'stock_radar_lead', 0)
  known = state.canValid and not state.canTimeout and lead in (1, 2)
  message.starpilotCarState.mazdaRadarLead = int(lead) if known else 0
  message.starpilotCarState.mazdaRadarLeadBars = int(getattr(parsed, 'stock_radar_lead_bars', 0)) if known else 0
  return message


def write_stop_sign(parsed, state, message, *, car_state_stamp):
  if message is None:
    message = messaging.new_message('starpilotCarState', valid=bool(state.canValid), logMonoTime=car_state_stamp)
    message.starpilotCarState.sourceCarStateMonoTime = car_state_stamp
  # Missing or stale optional camera data must not invalidate unrelated evidence.
  message.starpilotCarState.dashboardStopSign = 0
  before = time.monotonic_ns()
  boot = time.clock_gettime_ns(getattr(time, 'CLOCK_BOOTTIME', time.CLOCK_MONOTONIC))
  after = time.monotonic_ns()
  observation = getattr(parsed, 'dashboard_stop_sign', None)
  if (type(observation) is tuple and len(observation) == 2 and type(observation[0]) is bool and
      type(observation[1]) is int and 0 <= after - before <= 1_000_000 and state.canValid and not state.canTimeout):
    age = boot - observation[1]
    stamp = before - age
    if 0 <= age <= MAX_AGE_NS and 0 < stamp <= car_state_stamp:
      message.starpilotCarState.dashboardStopSign = int(observation[0])
  return message
