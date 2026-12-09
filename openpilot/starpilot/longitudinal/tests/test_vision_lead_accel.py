"""Vision-only lead braking from the lead's own speed track (Mazda): filter, limits, radard wiring."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from openpilot.selfdrive.controls import radard
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA, RadarD
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib import long_mpc
from openpilot.selfdrive.controls.tests.test_adjacent_radar_transport import Captured, MONO, Sources
from openpilot.starpilot.longitudinal import vision_lead_accel as vla
from openpilot.starpilot.longitudinal.vision_lead_accel import (CAMERA_LEAD_TAU, CAP_HEADWAY, CONFIRM_ACCEL, EGO_DELAY_FRAMES, GAINS,
                                                                 MAX_LEAD_TAU, MAX_MODEL_MULTIPLE, NEAR_HEADWAY, NEAR_STOP_DISTANCE,
                                                                 PERSIST_RC, PLAN_T, VisionLeadAccel, braking_tau)

DT = 0.05
HALF_SECOND = 10  # frames: a new car is the model alone this long


def drive(acc, frames, *, lead_accel=0.0, model_share=0.4, model_floor=None, v_lead0=25., ego_accel=None, d0=30.,
          noise=0.14, seed=0, lead=0, t0=0., ego_lag_frames=EGO_DELAY_FRAMES, taus=None, model_v=()):
  """Feed one car for this many frames; returns (published, model a[0]) per frame.

  The lead brakes at lead_accel; the model reports model_share of it as a[0] (or model_floor if given) and its closing
  speed against the car's speed ego_lag_frames earlier, the way the CX-30's models line up with the wheels.
  model_v is the model's path of the lead's speed passed every frame; if taus is a list, each frame's published
  aLeadTau is appended to it."""
  rng = np.random.default_rng(seed)
  ve = v_lead0
  hist = [ve] * (ego_lag_frames + 1)
  out, model = [], []
  d = d0
  for k in range(frames):
    t = t0 + k * DT
    v_lead = max(v_lead0 + lead_accel * k * DT, 0.)
    if ego_accel is not None and k:
      ve += ego_accel(t) * DT
    hist = hist[1:] + [ve]
    d += (v_lead - ve) * DT
    a0 = model_floor if model_floor is not None else model_share * lead_accel
    acc.observe_ego(ve)
    out.append(acc.update(lead, t, d, v_lead - hist[0] + rng.normal(0., noise), a0, model_v))
    model.append(a0)
    if taus is not None:
      taus.append(acc.tau(lead))
  return np.array(out), np.array(model)


class TestFilter(unittest.TestCase):
  def test_gains_come_from_the_noise_numbers_and_are_stable(self):
    self.assertAlmostEqual(GAINS[0], 0.3005, places=3)
    self.assertAlmostEqual(GAINS[1], 1.0686, places=3)
    F = np.array([[1., DT], [0., 1.]])
    closed = (np.eye(2) - np.outer(GAINS, [1., 0.])) @ F
    self.assertLess(max(abs(np.linalg.eigvals(closed))), 1.)

  def test_the_cutoff_is_the_planners_model_path_cutoff(self):
    self.assertEqual(CONFIRM_ACCEL, -long_mpc.MODEL_LEAD_TRAJECTORY_MAX_LEAD_BRAKE)

  def test_a_steady_or_gently_slowing_lead_passes_the_model_through(self):
    for a0 in (0.3, 0., -0.3, -0.5):
      out, model = drive(VisionLeadAccel(), 600, model_floor=a0, seed=3)
      np.testing.assert_array_equal(out, model)

  def test_a_hard_braking_lead_is_seen_near_its_real_braking(self):
    out, model = drive(VisionLeadAccel(), 60, lead_accel=-3.5)
    self.assertAlmostEqual(model[-1], -1.4)
    # from a second on, within 0.7 m/s^2 of the real -3.5; never less braking than the model says
    self.assertLess(abs(np.median(out[20:]) + 3.5), 0.7)
    self.assertTrue(np.all(out <= model))
    # the first half second on a car is the model alone
    np.testing.assert_array_equal(out[:HALF_SECOND], model[:HALF_SECOND])

  def test_nothing_until_the_model_itself_says_the_lead_brakes(self):
    out, model = drive(VisionLeadAccel(), 60, lead_accel=-3.0, model_floor=-0.45)
    np.testing.assert_array_equal(out, model)
    out, _ = drive(VisionLeadAccel(), 60, lead_accel=-3.0, model_floor=-0.6)
    self.assertLess(out[-1], -2.0)

  def test_never_more_than_four_times_the_models_braking(self):
    out, model = drive(VisionLeadAccel(), 60, lead_accel=-8.0, model_floor=-0.6, v_lead0=30.)
    self.assertAlmostEqual(out[-1], MAX_MODEL_MULTIPLE * -0.6)
    self.assertTrue(np.all(out >= MAX_MODEL_MULTIPLE * model - 1e-9))

  def test_another_car_or_a_gap_starts_over(self):
    def braking_then(event):
      acc = VisionLeadAccel()
      out, _ = drive(acc, 40, lead_accel=-3.5)
      self.assertLess(out[-1], -2.5)
      after = event(acc)
      return np.array(after)
    v_end = 25. - 3.5 * 39 * DT
    t_end = 39 * DT
    cases = {
      'distance jump': lambda acc: [acc.update(0, t_end + (k + 1) * DT, 60., v_end - 25., -1.4) for k in range(HALF_SECOND)],
      'frames missing': lambda acc: [acc.update(0, t_end + 0.5 + k * DT, 25., v_end - 25., -1.4) for k in range(HALF_SECOND)],
      'speed step': lambda acc: [acc.update(0, t_end + (k + 1) * DT, 25., v_end - 25. - 3., -1.4) for k in range(HALF_SECOND)],
      'no lead': lambda acc: (acc.reset(0), [acc.update(0, t_end + (k + 1) * DT, 25., v_end - 25., -1.4)
                                             for k in range(HALF_SECOND)])[1],
    }
    for name, event in cases.items():
      with self.subTest(name):
        np.testing.assert_array_equal(braking_then(event), -1.4)

  def test_each_lead_keeps_its_own_filter(self):
    # a braking leadOne and a steady leadTwo, read in the same model frames
    acc = VisionLeadAccel()
    one, two = [], []
    for k in range(40):
      acc.observe_ego(25.)
      one.append(acc.update(0, k * DT, 30. - 3.5 * (k * DT) ** 2 / 2., -3.5 * k * DT, -1.4))
      two.append(acc.update(1, k * DT, 60., 0., -0.6))
    self.assertLess(one[-1], -2.5)
    np.testing.assert_array_equal(two, -0.6)

  def test_the_cars_own_braking_is_not_read_as_the_lead_braking(self):
    # the car brakes hard behind a steady lead; the model's closing speed lines up with the wheels 0.2 s back
    def ego_accel(t):
      return -3.0 * min(max((t - 1.0) / 0.5, 0.), 1.)  # into -3 m/s^2 over half a second from t = 1 s
    out, model = drive(VisionLeadAccel(), 60, model_floor=-0.6, ego_accel=ego_accel, noise=0.)
    np.testing.assert_allclose(out, model)
    # pairing it with the newest wheel speed instead would read the lead braking with the car
    with patch.object(vla, 'EGO_DELAY_FRAMES', 0):
      acc = VisionLeadAccel()
    out, _ = drive(acc, 60, model_floor=-0.6, ego_accel=ego_accel, noise=0.)
    self.assertLess(out.min(), -1.0)

  def test_bad_numbers_pass_the_model_through_and_start_over(self):
    acc = VisionLeadAccel()
    self.assertEqual(acc.update(0, 0., 30., 0., -1.0), -1.0)  # no wheel speed yet
    drive(acc, 40, lead_accel=-3.5)
    for bad in (float('nan'), float('inf')):
      self.assertEqual(acc.update(0, 2.05, bad, -7., -1.4), -1.4)
      self.assertEqual(acc.update(0, 2.10, 25., bad, -1.4), -1.4)
    self.assertTrue(math.isnan(acc.update(0, 2.15, 25., -7., float('nan'))))
    self.assertEqual(acc.update(0, 2.20, 25., -7., -1.4), -1.4)  # restarted: the model alone for now


def path(v0, loss):
  """A model lead path (lead.v at 0, 2, .. 10 s) that slows by loss over the first 4 s and then holds."""
  return [float(max(v0 - loss * min(t, 4.) / 4., 0.)) for t in long_mpc.LEAD_T_IDXS_MODEL]


def planned_loss(v0, a, tau):
  """Speed the planner's extrapolation has this lead lose over its horizon."""
  return v0 - long_mpc.LongitudinalMpc.extrapolate_lead(40., v0, a, tau)[-1, 1]


class TestBrakingDuration(unittest.TestCase):
  def test_the_constants_are_radards_and_the_planners(self):
    lead_msg = SimpleNamespace(x=[30.], y=[0.], v=[20.], a=[0.])
    self.assertEqual(CAMERA_LEAD_TAU, radard.get_RadarState_from_vision(lead_msg, 20., 20., 1.)['aLeadTau'])
    self.assertEqual(MAX_LEAD_TAU, radard._LEAD_ACCEL_TAU)
    self.assertEqual(radard.Track(0, 20., radard.KalmanParams(DT)).aLeadTau.alpha, DT / (PERSIST_RC + DT))
    self.assertEqual(NEAR_STOP_DISTANCE, long_mpc.STOP_DISTANCE)
    np.testing.assert_allclose(PLAN_T, long_mpc.T_IDXS)

  def test_the_extrapolation_loses_what_the_models_path_loses(self):
    for a in (-0.6, -1.5, -3.0, -5.0):
      for loss in (0.25 * -a * 4., 0.5 * -a * 4., -a * 4., -a * 7.):
        with self.subTest(a=a, loss=loss):
          tau = braking_tau(a, path(25., loss))
          self.assertAlmostEqual(planned_loss(25., a, tau), min(loss, 25.), delta=0.03 * -a)  # a path stops at 0

  def test_limits(self):
    self.assertEqual(braking_tau(-1., path(25., 15.)), 0.)              # the model has it losing more than any fade reaches
    self.assertEqual(braking_tau(-1., [25.] * 6), MAX_LEAD_TAU)         # the model has it level off right away
    self.assertEqual(braking_tau(-1., [25., 26., 27., 27., 27., 27.]), MAX_LEAD_TAU)
    for a, v in ((0.2, path(25., 5.)), (-1., []), (-1., [25.]), (-1., [25., math.nan, 20., 20., 20., 20.])):
      with self.subTest(a=a, v=v):
        self.assertEqual(braking_tau(a, v), CAMERA_LEAD_TAU)

  def test_route_00000041_13_36(self):
    # lead 56 m ahead slowing from 50 to 36 mph and holding: filter -2.69, the model's path 43 -> 38 mph, level by 4 s
    mph = 0.44704
    v = [43. * mph, 39. * mph, 38. * mph, 38. * mph, 38. * mph, 38. * mph]
    tau = braking_tau(-2.69, v)
    self.assertGreater(tau, 1.0)
    self.assertAlmostEqual(planned_loss(v[0], -2.69, tau), 5. * mph, delta=0.1)
    self.assertGreater(planned_loss(v[0], -2.69, 0.0), v[0] - 0.5)       # held braking: stopped within the horizon

  def test_a_far_lead_brakes_as_long_as_the_models_path_says(self):
    acc = VisionLeadAccel()
    taus = []
    model_v = path(25., 6.)
    out, model = drive(acc, 40, lead_accel=-3.5, d0=60., taus=taus, model_v=model_v)  # 6 m + 1.8+ s behind throughout
    for k in range(40):
      self.assertEqual(taus[k], braking_tau(out[k], model_v))
    self.assertLess(out[-1], model[-1])        # the filter's measured braking is what the fit divides
    self.assertAlmostEqual(planned_loss(25., out[-1], taus[-1]), 6., delta=0.1)

  def test_a_close_lead_brakes_at_least_as_long_as_the_radar_rule(self):
    # 15 m behind at 25 m/s (0.6 s): a model path that has the lead bottom out 1 m/s down does not shorten the braking
    acc = VisionLeadAccel()
    taus = []
    model_v = path(25., 1.)
    out, _ = drive(acc, 40, lead_accel=-3.5, d0=15., taus=taus, model_v=model_v)
    persist = CAMERA_LEAD_TAU * (1. - DT / (PERSIST_RC + DT)) ** np.arange(40)
    np.testing.assert_allclose(taus, np.minimum([braking_tau(a, model_v) for a in out], persist))
    self.assertLess(taus[20], 0.05)
    # a path that has it stopping is used as is
    taus = []
    drive(VisionLeadAccel(), 40, lead_accel=-3.5, d0=15., taus=taus, model_v=path(25., 25.))
    self.assertLess(taus[2], persist[2])

  def test_the_near_lines_are_the_standstill_gap_plus_one_and_one_and_a_half_seconds(self):
    held = CAMERA_LEAD_TAU * (1. - DT / (PERSIST_RC + DT)) ** 2  # the radar rule after two more braking frames
    self.assertLess(NEAR_HEADWAY, CAP_HEADWAY)
    for v in (25., 10., 3.):
      for headway, expected in ((NEAR_HEADWAY - 0.1, held), (NEAR_HEADWAY + 0.1, CAMERA_LEAD_TAU),
                                (CAP_HEADWAY - 0.1, CAMERA_LEAD_TAU), (CAP_HEADWAY + 0.1, MAX_LEAD_TAU)):
        with self.subTest(v=v, headway=headway):
          taus = []
          drive(VisionLeadAccel(), 3, lead_accel=-3.5, d0=NEAR_STOP_DISTANCE + headway * v, v_lead0=v, noise=0., taus=taus,
                model_v=path(v, 0.))
          self.assertAlmostEqual(taus[-1], expected)

  def test_route_00000043_8_47(self):
    # 37 mph, 27.5 m back (6 m + 1.3 s): the lead braked at -2.2 while the model's path still had it at 34-36 mph
    mph = 0.44704
    v0 = 37. * mph
    model_v = [34. * mph, 35. * mph, 35. * mph, 36. * mph, 36. * mph, 36. * mph]
    self.assertEqual(braking_tau(-2.2, model_v), MAX_LEAD_TAU)  # the fit alone fades it within a second or two
    taus = []
    drive(VisionLeadAccel(), 20, lead_accel=-2.2, d0=27.5, v_lead0=v0, taus=taus, model_v=model_v)
    np.testing.assert_array_equal(taus, CAMERA_LEAD_TAU)       # never faster than radard's own fade
    # 41 m back (6 m + 2.1 s) the fit is left alone
    taus = []
    drive(VisionLeadAccel(), 20, lead_accel=-2.2, d0=41., v_lead0=v0, taus=taus, model_v=model_v)
    self.assertEqual(taus[-1], MAX_LEAD_TAU)

  def test_a_steady_or_gently_slowing_lead_keeps_radards_value(self):
    for a0 in (0.3, 0., -0.3, -0.5):
      for d0 in (15., 60.):
        taus = []
        drive(VisionLeadAccel(), 200, model_floor=a0, seed=3, d0=d0, taus=taus, model_v=path(25., 6.))
        np.testing.assert_array_equal(taus, CAMERA_LEAD_TAU)

  def test_a_let_up_no_path_or_no_lead_goes_back_to_radards_value(self):
    v_end = 25. - 3.5 * 39 * DT
    t_end = 39 * DT
    cases = {
      'model stops calling it braking': lambda acc: acc.update(0, t_end + DT, 55., v_end - 25., -0.4, path(25., 6.)),
      'no model path, far back': lambda acc: acc.update(0, t_end + DT, 55., v_end - 25., -1.4),
      'no lead': lambda acc: acc.reset(0),
    }
    for name, event in cases.items():
      with self.subTest(name):
        acc = VisionLeadAccel()
        drive(acc, 40, lead_accel=-3.5, d0=60., model_v=path(25., 25.))  # the model has it stopping: braking held
        self.assertLess(acc.tau(0), 0.1)
        event(acc)
        self.assertEqual(acc.tau(0), CAMERA_LEAD_TAU)
    self.assertEqual(VisionLeadAccel().tau(1), CAMERA_LEAD_TAU)  # never seen


class TestRadardWiring(unittest.TestCase):
  def source(self, stamp=MONO):
    source = Sources(stamp)
    source.data['radarTracks'].init('errors')
    source.data['carState'].vEgo = 30.
    source.data['modelV2'].velocity.x = [30.] * 33
    for lead in source.data['modelV2'].leadsV3:
      lead.prob = .99
      lead.t = long_mpc.LEAD_T_IDXS_MODEL.tolist()
      lead.x = [35. + RADAR_TO_CAMERA] * 6
      lead.y = [0.] * 6
      lead.v = [30.] * 6
      lead.a = [0.] * 6
      lead.xStd, lead.yStd, lead.vStd = [1.], [1.], [1.]
    return source

  def run_frames(self, radar, source, frames, lead_accel, model_share=0.4, path_loss=0., d0=35.):
    d = d0
    for k in range(frames):
      v_lead = 30. + lead_accel * k * DT
      d += (v_lead - 30.) * DT
      for lead in source.data['modelV2'].leadsV3:
        lead.x = [d + RADAR_TO_CAMERA] * 6
        lead.v = path(v_lead, path_loss)
        lead.a = [model_share * lead_accel] * 6
      source.logMonoTime['modelV2'] = MONO + int(k * DT * 1e9)
      source.recv_frame['carState'] = k + 2
      radar.update(source, source['radarTracks'])

  def test_off_by_default_and_unchanged(self):
    radar = RadarD()
    self.assertIsNone(radar.vision_lead_accel)
    source = self.source()
    self.run_frames(radar, source, 40, -3.5)
    self.assertAlmostEqual(radar.radar_state.leadOne.aLeadK, -1.4, places=5)

  def test_both_leads_publish_the_measured_braking(self):
    radar = RadarD(vision_lead_accel=True)
    source = self.source()
    self.run_frames(radar, source, 40, -3.5, path_loss=8., d0=70.)  # 6 m + 1.9+ s behind at 30 m/s
    model = source['modelV2']
    for lead, model_lead in zip((radar.radar_state.leadOne, radar.radar_state.leadTwo), (model.leadsV3[0], model.leadsV3[1]), strict=True):
      self.assertLess(lead.aLeadK, -3.0)
      self.assertGreaterEqual(lead.aLeadK, MAX_MODEL_MULTIPLE * -1.4)
      # how long it brakes comes from the model's own path of the lead: 8 m/s lost over the horizon
      self.assertAlmostEqual(lead.aLeadTau, braking_tau(lead.aLeadK, list(model_lead.v)), places=5)
      self.assertAlmostEqual(planned_loss(lead.vLead, lead.aLeadK, lead.aLeadTau), 8., delta=0.15)
      self.assertAlmostEqual(lead.vLead, 30. - 3.5 * 39 * DT, places=4)
      self.assertFalse(lead.radar)
    # the planner extrapolates this lead either way: the model already put it past the model-path cutoff
    self.assertIsNone(long_mpc.build_model_lead_trajectory(model.leadsV3[0], radar.radar_state.leadOne, 30., 30.))
    publisher = Captured()
    radar.publish(publisher)
    self.assertLess(publisher.messages['radarState'].radarState.leadOne.aLeadK, -3.0)

  def test_a_close_braking_lead_keeps_braking(self):
    radar = RadarD(vision_lead_accel=True)
    source = self.source()
    self.run_frames(radar, source, 40, -3.5, path_loss=1., d0=30.)  # 6 m + 0.8 s behind; the model has it bottom out
    for lead in (radar.radar_state.leadOne, radar.radar_state.leadTwo):
      self.assertLess(lead.aLeadTau, 0.01)

  def test_a_lead_the_model_calls_steady_keeps_the_model_path(self):
    radar = RadarD(vision_lead_accel=True)
    source = self.source()
    self.run_frames(radar, source, 40, -1.0, model_share=0.3)  # the model says -0.3: not braking enough to act on
    self.assertAlmostEqual(radar.radar_state.leadOne.aLeadK, -0.3, places=5)
    self.assertAlmostEqual(radar.radar_state.leadOne.aLeadTau, CAMERA_LEAD_TAU, places=5)
    model = source['modelV2']
    self.assertIsNotNone(long_mpc.build_model_lead_trajectory(model.leadsV3[0], radar.radar_state.leadOne, 30., 30.))

  def test_main_measures_mazda_only(self):
    for brand, expected in (('mazda', True), ('toyota', False)):
      with self.subTest(brand=brand):
        cp = SimpleNamespace(brand=brand, carFingerprint='test', radarDelay=0., radarUnavailable=brand == 'mazda',
                             openpilotLongitudinalControl=True, notCar=False, dashcamOnly=False, passive=False)
        source = self.source()
        source.update = Mock(side_effect=(None, StopIteration))
        instances = []

        def create(*args, instances=instances, **kwargs):
          instances.append(RadarD(*args, **kwargs))
          return instances[-1]

        params = SimpleNamespace(get=lambda *args, **kwargs: b'cp', get_bool=lambda *args, **kwargs: False)
        with patch.object(radard, 'Params', return_value=params), \
             patch.object(radard, 'config_realtime_process'), patch.object(radard, 'set_core_affinity'), \
             patch.object(radard, 'feature_enabled', return_value=False), \
             patch.object(radard, 'voacc_selected', return_value=False), \
             patch.object(radard.messaging, 'log_from_bytes', return_value=cp), \
             patch.object(radard.messaging, 'SubMaster', return_value=source), \
             patch.object(radard.messaging, 'PubMaster', return_value=Captured()), \
             patch.object(radard, 'RadarD', side_effect=create):
          with self.assertRaises(StopIteration):
            radard.main()
        self.assertEqual(instances[0].vision_lead_accel is not None, expected)


if __name__ == '__main__':
  unittest.main()
