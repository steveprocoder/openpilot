from opendbc.car.structs import car
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.locationd.torqued import TorqueEstimator


def torque_cp(brand, factor=1.45, friction=0.33):
  CP = car.CarParams()
  CP.brand = brand
  CP.lateralTuning.init('torque')
  CP.lateralTuning.torque.latAccelFactor = factor
  CP.lateralTuning.torque.friction = friction
  return CP


class TestTorquedFrictionOnly(OpenpilotTestCase):
  def test_mazda_learns_friction_only(self):
    est = TorqueEstimator(torque_cp('mazda'))
    assert est.use_params and est.allow_friction_learning and not est.allow_lat_accel_learning
    factor, offset = est.filtered_params['latAccelFactor'].x, est.filtered_params['latAccelOffset'].x
    for _ in range(200):
      est.update_params({'latAccelFactor': 3.0, 'latAccelOffset': 0.5, 'frictionCoefficient': 0.2})
    # the slope and offset stay on the offline tune (the Mazda's own curve and offset do that job)
    assert est.filtered_params['latAccelFactor'].x == factor
    assert est.filtered_params['latAccelOffset'].x == offset
    # friction moves toward what was measured
    assert abs(est.filtered_params['frictionCoefficient'].x - 0.2) < abs(0.33 - 0.2)

  def test_linear_brands_still_learn_everything(self):
    est = TorqueEstimator(torque_cp('toyota'))
    assert est.use_params and est.allow_friction_learning and est.allow_lat_accel_learning
    factor = est.filtered_params['latAccelFactor'].x
    for _ in range(200):
      est.update_params({'latAccelFactor': 3.0, 'latAccelOffset': 0.5, 'frictionCoefficient': 0.2})
    assert est.filtered_params['latAccelFactor'].x != factor

  def test_learning_opt_out_still_disables_both(self):
    est = TorqueEstimator(torque_cp('mazda'), allow_learning=False)
    assert not est.use_params and not est.allow_friction_learning and not est.allow_lat_accel_learning

  def test_other_brands_stay_off(self):
    est = TorqueEstimator(torque_cp('subaru'))
    assert not est.use_params
