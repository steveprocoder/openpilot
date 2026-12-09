"""FLM's car identity must not depend on the order the ECUs answered the firmware query in.

fw_versions appends replies as they arrive and CarParams is rebuilt at every device start, so the same car with
the same firmware logs carFw in a different order from one start to the next. Every FLM scope, recording and
manual tune is bound to car_params_digest, so an order-sensitive digest made each restart look like a new car.
"""

import itertools

from opendbc.car import structs
from openpilot.starpilot.flm.runtime_adapter_registry import car_params_digest

Ecu = structs.CarParams.Ecu

# Mazda CX-30 firmware from opendbc's fingerprints, one version per ECU.
FIRMWARE = (
  (Ecu.engine, 0x7e0, b'PX06-188K2-S\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'),
  (Ecu.transmission, 0x7e1, b'PX01-21PS1-E\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'),
  (Ecu.eps, 0x730, b'DFR5-3216X-B\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'),
  (Ecu.abs, 0x760, b'DEJW-4300F-B\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'),
  (Ecu.fwdRadar, 0x764, b'BDTS-67XK2-E\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'),
  (Ecu.fwdCamera, 0x706, b'BDGF-67WK2-K\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'),
)


def car_params(firmware):
  cp = structs.CarParams.new_message()
  cp.carFingerprint = 'MAZDA_CX_30'
  cp.brand = 'mazda'
  cp.mass = 1500.0
  records = []
  for ecu, address, version in firmware:
    record = structs.CarParams.CarFw.new_message()
    record.ecu = ecu
    record.address = address
    record.fwVersion = version
    record.brand = 'mazda'
    record.request = [b'\x22\xf1\x88']
    records.append(record)
  cp.carFw = records
  return cp


def test_firmware_reply_order_does_not_change_the_car_identity():
  expected = car_params_digest(car_params(FIRMWARE))
  for order in itertools.islice(itertools.permutations(FIRMWARE), 1, 60):
    cp = car_params(order)
    assert car_params_digest(cp) == expected
    assert car_params_digest(cp.as_reader()) == expected


def test_firmware_contents_still_change_the_car_identity():
  expected = car_params_digest(car_params(FIRMWARE))
  updated = list(FIRMWARE)
  updated[2] = (Ecu.eps, 0x730, b'BDGF-3216X-B\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00')
  assert car_params_digest(car_params(updated)) != expected
  assert car_params_digest(car_params(FIRMWARE[:-1])) != expected
  assert car_params_digest(car_params(FIRMWARE + FIRMWARE[-1:])) != expected
  moved = list(FIRMWARE)
  moved[0] = (Ecu.engine, 0x7e2, FIRMWARE[0][2])
  assert car_params_digest(car_params(moved)) != expected


def test_other_car_params_still_change_the_car_identity():
  cp = car_params(FIRMWARE)
  expected = car_params_digest(cp)
  cp.mass += 1.0
  assert car_params_digest(cp) != expected
