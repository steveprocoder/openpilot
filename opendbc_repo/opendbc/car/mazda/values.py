from dataclasses import dataclass, field
from enum import Enum, IntFlag

from opendbc.car import Bus, CarSpecs, DbcDict, PlatformConfig, Platforms
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.structs import CarParams
from opendbc.car.docs_definitions import CarFootnote, CarHarness, CarDocs, CarParts, Column
from opendbc.car.fw_query_definitions import FwQueryConfig, Request, StdQueries

Ecu = CarParams.Ecu

class CarControllerParams:
  def __init__(self, CP):
    self.STEER_STEP = 1 # 100 Hz
    if CP.flags & MazdaSafetyFlags.GEN1:
      self.STEER_MAX = 800                # theoretical max_steer 2047
      self.STEER_DELTA_UP = 10             # torque increase per refresh
      self.STEER_DELTA_DOWN = 25           # torque decrease per refresh
      self.STEER_DRIVER_ALLOWANCE = 15     # allowed driver torque before start limiting
      self.STEER_DRIVER_MULTIPLIER = 40     # weight driver torque
      self.STEER_DRIVER_FACTOR = 1         # from dbc
      self.STEER_ERROR_MAX = 350           # max delta between torque cmd and torque motor

      self.TI_STEER_MAX = 600                # theoretical max_steer 2047
      self.TI_STEER_DELTA_UP = 6             # torque increase per refresh
      self.TI_STEER_DELTA_DOWN = 15           # torque decrease per refresh
      self.TI_STEER_DRIVER_ALLOWANCE = 15    # allowed driver torque before start limiting
      self.TI_STEER_DRIVER_MULTIPLIER = 40     # weight driver torque
      self.TI_STEER_DRIVER_FACTOR = 1         # from dbc
      self.TI_STEER_ERROR_MAX = 350           # max delta between torque cmd and torque motor
    if CP.flags & (MazdaSafetyFlags.GEN2 | MazdaSafetyFlags.GEN3):
      self.STEER_MAX = 8000
      self.STEER_DELTA_UP = 45              # torque increase per refresh
      self.STEER_DELTA_DOWN = 80            # torque decrease per refresh
      self.STEER_DRIVER_ALLOWANCE = 1400     # allowed driver torque before start limiting
      self.STEER_DRIVER_MULTIPLIER = 5      # weight driver torque
      self.STEER_DRIVER_FACTOR = 1           # from dbc
      self.STEER_ERROR_MAX = 3500            # max delta between torque cmd and torque motor
      # steeringPressed only. Driver-torque limiting keeps STEER_DRIVER_ALLOWANCE (mirrored by panda's
      # driver_torque_allowance), so these never change what torque may be sent.
      self.STEER_PRESSED_THRESHOLD = self.STEER_DRIVER_ALLOWANCE
      self.STEER_PRESSED_SAMPLES = 1
    if CP.flags & MazdaSafetyFlags.GEN2:
      # TI2 TI_FEEDBACK.STEER_TORQUE_SENSOR reads resting hands at 1000-2900 (p50-p95, 2.8 h of AOL on a
      # 2023 Mazda3, Nov 9-10), so the 1400 allowance flagged 38% of active steering as an override: the
      # integrator froze and lagd never collected a valid block (0 of 30 highway minutes). A 100 ms mean
      # above 3000 leaves 30 of 30. With a blinker on the raw 1400 test stays, so lane-change nudges are
      # unchanged (their 1.5 s peaks ran 1450-4450).
      self.STEER_PRESSED_THRESHOLD = 3000
      self.STEER_PRESSED_SAMPLES = 10        # 100 ms at 100 Hz
      # 0x220 ACCEL_CMD = 2000 + 200 * accel, confirmed against measured
      # acceleration on the target car. The bounds encode ACCEL_MIN/ACCEL_MAX
      # and mirror MAZDA_ACC_ACCEL_MIN/MAX in safety/modes/mazda.h.
      self.ACC_ACCEL_NEUTRAL = 2000
      self.ACC_ACCEL_SCALE = 200
      self.ACC_ACCEL_MIN = 1300
      self.ACC_ACCEL_MAX = 2400

class TI_STATE:
  DISCOVER = 0
  OFF = 1
  DRIVER_OVER = 2
  RUN = 3


# GEN2 AOL releases steering torque at or below this raw SPEED (0x217, 0.01 display units,
# so 1.00 km/h or mph). Under AOL, panda stops accepting nonzero 0x249 at raw <= 10, but
# SPEED does not count down to it: on a 2023 Mazda3 the last nonzero value before each of
# 82 logged stops was 65-70, then 0. Releasing on CarState.standstill sent one more nonzero
# frame after panda had seen the 0, which panda blocked; with cruise engaged that raised
# controlsMismatch. At <= 100 the release lands 80-330 ms before the 0.
GEN2_STEER_RELEASE_SPEED_RAW = 100

# TI2 first contact. After every TI2 power-up (each engine start), openpilot sends the TI2
# nothing until the car first reaches this speed. After that first contact it talks to the TI2
# normally at any speed, including below this one. Set to 0 to talk from the moment openpilot starts.
# While waiting, a temporary "steering unavailable" alert shows and lateral control is off.
TI2_FIRST_CONTACT_SPEED_MPH = 0

# TI2 first contact also waits until the TI2 has been powered for at least this long. Logs showed
# that a first command arriving just before the TI2's ~50 s start-up phase ends leaves it light
# (and prone to standstill vibration) until power-off; the tell is the TI2 reporting healthy within
# a few seconds of first contact instead of the usual 6-7 s. Uptime counts from the TI2's power-up
# codes, or from when openpilot first saw it if it was already running. Set to 0 to disable.
TI2_FIRST_CONTACT_MIN_UPTIME_S = 0

# Value sent in the STEER_FEEL field (bytes 2-3) of every 0x249 command to the TI2. 10000 is what
# MoreTorque's port and every earlier build sent. MoreTorque's published TI2 message layout has no
# such field (those bytes are unused, i.e. 0); 0 sends exactly the documented format.
TI2_STEER_FEEL = 12000

# TI2 first contact only while the driver is wiggling the wheel. Owner testing: if the wheel is held
# still when the comma first talks to the TI2, the steering goes light and vibrates at standstill until
# power-off; if the wheel is being moved left and right at that moment, it stays normal. With this on,
# first contact waits (after the speed and uptime gates) until the TI2's driver-torque reading has
# swung at least TI2_WIGGLE_TORQUE_P2P (peak to peak) within the last second. A small notice asks for it.
TI2_FIRST_CONTACT_REQUIRE_WIGGLE = False
# Logs: a deliberate wiggle reads ~10000-11500 peak to peak within one second; normal driving
# peaks ~7100 (99th percentile ~5600-6600); a still wheel stays under 100.
TI2_WIGGLE_TORQUE_P2P = 8000


class TI2_HEALTH:
  """GEN2 TI2 health model shared with panda (safety/modes/mazda.h).

  Each value mirrors a panda constant, except RELEASE_GRACE_NS, which only the
  host needs. test_mazda_gen2_ti2_parity.py keeps the two models in step.
  """
  VIOL_TRANSIENT = 0x02                  # MAZDA_TI_VIOL_TRANSIENT
  RECOVERY_FRAMES = 10                   # MAZDA_TI_RECOVERY_FRAMES
  FEEDBACK_TIMEOUT_NS = 200_000_000      # MAZDA_TI_FEEDBACK_TIMEOUT_US
  PAUSE_MAX_NS = 30_000_000_000          # MAZDA_TI_PAUSE_MAX_US
  # Panda restores lateral on the last recovery frame, but the AOL host may still
  # judge a denial sampled before then for up to SAFETY_MAX_AGE_NS (200 ms,
  # starpilot/aol/runtime.py). Keep the restriction until such samples are stale.
  RELEASE_GRACE_NS = 250_000_000


@dataclass
class MazdaCarDocs(CarDocs):
  package: str = "All"
  car_parts: CarParts = field(default_factory=CarParts.common([CarHarness.mazda]))
  footnotes: list[Enum] = field(default_factory=lambda: [Footnote.COMMA_POWER_REQUIRED])
  requires_comma_power: bool = True


class Footnote(Enum):
  COMMA_POWER_REQUIRED = CarFootnote(
    "Mazda vehicles <b>require</b> comma power installation.",
    Column.MAKE, setup_note=True)


@dataclass(frozen=True, kw_only=True)
class MazdaCarSpecs(CarSpecs):
  tireStiffnessFactor: float = 0.7  # not optimized yet
  centerToFrontRatio: float = 0.41


class MazdaSafetyFlags(IntFlag):
  # Safety flags
  GEN1 = 1
  GEN2 = 2
  GEN3 = 4
  TORQUE_INTERCEPTOR = 8
  RADAR_INTERCEPTOR = 16
  NO_FSC = 32
  NO_MRCC = 64
  MANUAL_TRANSMISSION = 128


@dataclass
class MazdaPlatformConfig(PlatformConfig):
  dbc_dict: DbcDict = field(default_factory=lambda: {Bus.pt: 'mazda_2017'})
  def init(self):
    if self.flags & MazdaSafetyFlags.GEN2:
      self.dbc_dict = {Bus.pt: 'mazda_2019'}
    elif self.flags & MazdaSafetyFlags.GEN1 and self.flags & MazdaSafetyFlags.RADAR_INTERCEPTOR:
      self.dbc_dict = {Bus.pt: 'mazda_2017', Bus.radar: 'mazda_radar'}
    elif self.flags & MazdaSafetyFlags.GEN3:
      self.dbc_dict = {Bus.pt: 'mazda_2023'}


class CAR(Platforms):
  MAZDA_CX5 = MazdaPlatformConfig(
    [MazdaCarDocs("Mazda CX-5 2017-21")],
    MazdaCarSpecs(mass=3655 * CV.LB_TO_KG, wheelbase=2.7, steerRatio=15.5, centerToFrontRatio=0.41),
    flags=MazdaSafetyFlags.GEN1,
  )
  MAZDA_CX8 = MazdaPlatformConfig(
    [MazdaCarDocs("Mazda CX-8 2018-23")],
    MazdaCarSpecs(mass=4314 * CV.LB_TO_KG, wheelbase=2.930, steerRatio=15.5, centerToFrontRatio=0.41),
    flags=MazdaSafetyFlags.GEN1,
  )
  MAZDA_CX9 = MazdaPlatformConfig(
    [MazdaCarDocs("Mazda CX-9 2016-20")],
    MazdaCarSpecs(mass=4217 * CV.LB_TO_KG, wheelbase=3.1, steerRatio=17.6, centerToFrontRatio=0.41),
    flags=MazdaSafetyFlags.GEN1,
  )
  MAZDA_3 = MazdaPlatformConfig(
    [MazdaCarDocs("Mazda 3 2017-18")],
    MazdaCarSpecs(mass=2875 * CV.LB_TO_KG, wheelbase=2.7, steerRatio=14.0, centerToFrontRatio=0.41),
    flags=MazdaSafetyFlags.GEN1,
  )
  MAZDA_6 = MazdaPlatformConfig(
    [MazdaCarDocs("Mazda 6 2017-20")],
    MazdaCarSpecs(mass=3443 * CV.LB_TO_KG, wheelbase=2.83, steerRatio=15.5, centerToFrontRatio=0.41),
    flags=MazdaSafetyFlags.GEN1,
  )
  MAZDA_CX9_2021 = MazdaPlatformConfig(
    [MazdaCarDocs("Mazda CX-9 2021-23", video="https://youtu.be/dA3duO4a0O4")],
    MAZDA_CX9.specs,
    flags=MazdaSafetyFlags.GEN1,
  )
  MAZDA_CX5_2022 = MazdaPlatformConfig(
    [MazdaCarDocs("Mazda CX-5 2022-25")],
    MAZDA_CX5.specs,
    flags=MazdaSafetyFlags.GEN1,
  )
  MAZDA_3_2019 = MazdaPlatformConfig(
    [MazdaCarDocs("Mazda 3 2019-24")],
    MazdaCarSpecs(mass=3300 * CV.LB_TO_KG, wheelbase=2.725, steerRatio=15.59, centerToFrontRatio=0.38),
    flags=MazdaSafetyFlags.GEN2,
  )
  MAZDA_CX_30 = MazdaPlatformConfig(
    [MazdaCarDocs("Mazda CX-30 2019-24")],
    MazdaCarSpecs(mass=3375 * CV.LB_TO_KG, wheelbase=2.814, steerRatio=15.5, centerToFrontRatio=0.38),
    flags=MazdaSafetyFlags.GEN2,
  )
  MAZDA_CX_50 = MazdaPlatformConfig(
    [MazdaCarDocs("Mazda CX-50 2022-24")],
    MazdaCarSpecs(mass=3375 * CV.LB_TO_KG, wheelbase=2.814, steerRatio=15.5, centerToFrontRatio=0.41),
    flags=MazdaSafetyFlags.GEN2,
  )
  MAZDA_3_2023 = MazdaPlatformConfig(
    [MazdaCarDocs("Mazda 3 2024-26")],
    MazdaCarSpecs(mass=3300 * CV.LB_TO_KG, wheelbase=2.725, steerRatio=15.59, centerToFrontRatio=0.38),
    flags=MazdaSafetyFlags.GEN3,
  )
  MAZDA_CX_30_2023 = MazdaPlatformConfig(
    [MazdaCarDocs("Mazda CX-30 23-26")],
    MazdaCarSpecs(mass=3375 * CV.LB_TO_KG, wheelbase=2.814, steerRatio=15.5, centerToFrontRatio=0.38),
    flags=MazdaSafetyFlags.GEN3,
  )


class LKAS_LIMITS:
  STEER_THRESHOLD = 15
  DISABLE_SPEED = 45    # kph
  ENABLE_SPEED = 52     # kph
  TI_STEER_THRESHOLD = 6
  TI_DISABLE_SPEED = 0    # kph
  TI_ENABLE_SPEED = 0     # kph


class Buttons:
  NONE = 0
  SET_PLUS = 1
  SET_MINUS = 2
  RESUME = 3
  CANCEL = 4
  TURN_ON = 5


FW_QUERY_CONFIG = FwQueryConfig(
  fw_version_regex=br"[A-Z0-9-]{11,16}\x00{8,13}",
  requests=[
    # TODO: check data to ensure ABS does not skip ISO-TP frames on bus 0
    Request(
      [StdQueries.MANUFACTURER_SOFTWARE_VERSION_REQUEST],
      [StdQueries.MANUFACTURER_SOFTWARE_VERSION_RESPONSE],
      bus=0,
    ),
    Request(
      [StdQueries.TESTER_PRESENT_REQUEST, StdQueries.MANUFACTURER_SOFTWARE_VERSION_REQUEST],
      [StdQueries.TESTER_PRESENT_RESPONSE, StdQueries.MANUFACTURER_SOFTWARE_VERSION_RESPONSE],
      whitelist_ecus=[Ecu.engine],
    ),
    Request(
      [StdQueries.TESTER_PRESENT_REQUEST, StdQueries.MANUFACTURER_SOFTWARE_VERSION_REQUEST],
      [StdQueries.TESTER_PRESENT_RESPONSE, StdQueries.MANUFACTURER_SOFTWARE_VERSION_RESPONSE],
      bus=0,
      whitelist_ecus=[Ecu.eps, Ecu.abs, Ecu.fwdRadar, Ecu.fwdCamera],
    )
  ],
)

DBC = CAR.create_dbc_map()
GEN1 = {car for car in CAR if car.config.flags & MazdaSafetyFlags.GEN1}
GEN2 = {car for car in CAR if car.config.flags & MazdaSafetyFlags.GEN2}
GEN3 = {car for car in CAR if car.config.flags & MazdaSafetyFlags.GEN3}
