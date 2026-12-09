"""Faster Lead Takeoff on the CX-30 (Mazda GEN2): leave a stop without an acceleration pulse.

Behind a lead (lead_takeoff.py):
Faster Lead Takeoff's breakaway asks for the whole takeoff ceiling while the car is still at standstill and
the lead is pulling away, and lets go once the car rolls. The CX-30 answers ~0.5 s late, so the car is
still stopped for most of the breakaway and gets it as a pulse just as it starts to move. Route 0000003e
7:37: target 0.67 -> 2.50 for 0.28 s at standstill (command 2.80 with GEN2's gas margin), back to 0.79;
the car felt 2.60 m/s^2 as it rolled and 1.09 0.75 s later. Routes 26-43 with Faster Lead Takeoff on
(11-26 to 12-04): 9 of 27 engaged launches behind a lead sent the ceiling while still stopped, and those
launches peaked at 2.1-2.9 m/s^2; the others peaked at a median 1.8, the driver's own (route 00000011) 1.9.

Upstream made the same call for the gas Highlander TSS2 (c70f8b4374): the confirmed departure floor still
releases the stop, and the planner's own target drives the launch.

With no lead (longitudinal_planner.py): while the stop holds the output, cruise's target keeps climbing to its
ceiling, and when experimental mode hands back to it at the go the target steps straight up. Route 00000043
5:58: 0.15, 0.30, 0.44 from the driving model, then 1.96 in one 0.05 s frame; GEN2 released the brakes 0.2 s
after the go with command 2.30 and the car left at 2.2 m/s^2. Route 00000034 (~30 min) did the same: first
command 1.80, peak 3.1 m/s^2. Seen only with Faster Lead Takeoff on: the one no-lead launch with it off (route
0000002d, ~22 min) stayed in experimental mode and rose 0.06 -> 0.75 over 1 s. Upstream ramps the Tesla Model
Y's no-lead takeoff for the same hand-back (58581e40b8); this ramps the CX-30's at cruise's own standstill
jerk, 1.6 m/s^3 (2.0 after 1.25 s), to 5 m/s, where a ramp from rest has passed even the 3.5 takeoff
ceiling, so lifting it there can't step.
"""
from opendbc.car.mazda.values import MazdaSafetyFlags


def gen2_takeoff(cp) -> bool:
  """Mazda GEN2 with openpilot longitudinal: the CX-30's launch rules apply."""
  return (getattr(cp, 'brand', '') == 'mazda' and bool(getattr(cp, 'openpilotLongitudinalControl', False)) and
          bool(int(getattr(cp, 'flags', 0)) & MazdaSafetyFlags.GEN2.value))


NO_LEAD_RAMP_JERK = 1.6  # m/s^3, J_CRUISE_VALS[0]: cruise's rise from a standstill
NO_LEAD_RAMP_SPEED = 5.  # m/s: v <= 0.8 t^2 under the ramp, so it is past 4.0 here


def no_lead_ramp(target: float, previous: float, v_ego: float, dt: float) -> float:
  """Limit a rising target to NO_LEAD_RAMP_JERK from the last published one, below NO_LEAD_RAMP_SPEED.

  Never raises the target and never holds back a falling one, so braking is untouched.
  """
  if abs(v_ego) > NO_LEAD_RAMP_SPEED:
    return target
  return min(target, max(0., previous) + NO_LEAD_RAMP_JERK * dt)
