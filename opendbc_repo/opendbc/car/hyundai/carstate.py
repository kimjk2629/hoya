from collections import deque
import copy
import math
import numpy as np
import ast

from opendbc.can import CANDefine, CANParser
from opendbc.car import Bus, create_button_events, structs, DT_CTRL
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.carlog import carlog
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai.navi_speedcam import SpeedcamPolicy
from opendbc.car.hyundai.navi_turn import NaviTurn
from opendbc.car.hyundai.section_average import SectionAverage
from opendbc.car.hyundai.steering_touch import HyundaiSteeringTouch
from opendbc.car.hyundai.rear_gap import tbt_bsd_inputs
from opendbc.car.hyundai.canfd_signals import SteeringRateSign, fresh_values, front_bsd, ev4_lane_position
from opendbc.car.hyundai.lane_line_time import lane_line_time
from opendbc.car.hyundai.vehicle_gps import VehicleGPS, register_vehicle_gps
from opendbc.car.hyundai.values import HyundaiFlags, CAR, DBC, Buttons, CarControllerParams, CAMERA_SCC_CAR, HyundaiExtFlags, \
                                       HyundaiSafetyFlags, EV_MODE_ACTIVE_VALUES, EV_MODE_STATUS_ADDR, EV_MODE_STATUS_DLC, EV_MODE_STATUS_MSG, \
                                       EV_MODE_STATUS_SIGNAL
from opendbc.car.interfaces import CarStateBase
from opendbc.car.hyundai.values import get_pedal_interceptor_params
from opendbc.car.pedal_interceptor import (PEDAL_INTERCEPTOR_BUS,
                                         PEDAL_INTERCEPTOR_RX_FREQUENCY, PedalInterceptorState)

from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog

from datetime import datetime
from zoneinfo import ZoneInfo


ButtonType = structs.CarState.ButtonEvent.Type

PREV_BUTTON_SAMPLES = 8
CLUSTER_SAMPLE_RATE = 20  # frames
VEHICLE_SPEED_CAMERA_PARAM_UPDATE_FRAMES = round(1.0 / DT_CTRL)
VEHICLE_NAVI_MAX_EVENT_DISTANCE = 2500.0
VEHICLE_NAVI_PASSED_EVENT_DISTANCE = 30.0
VEHICLE_NAVI_CAMERA_MATCH_MARGIN = 40.0
# EV4 0x364 MapSource=2 starts a fixed lead before the physical camera: speed_kph * 7.6 m
# (60->459, 70->528, 80->611-618, 90->684-689, 100->755-757 m on 16 EV4 warnings, 11/17-11/30).
# A shorter speed * VehicleSpeedCameraDistanceTime window (6.0 s -> 540 m at 90) never reached the
# exact 0x093 camera profile, so the cap clamped to the camera 100-160 m before the real camera.
VEHICLE_NAVI_EV4_CAMERA_WARNING_LEAD_S = 7.6
VEHICLE_NAVI_MAX_EVENTS = 32
EV4_DEFERRED_BUMP_APPROACH_M = 100.0
EV4_DEFERRED_BUMP_TURN_MARGIN_M = 20.0
EV4_DEFERRED_BUMP_TIMEOUT_NS = 240_000_000_000
EV4_DEFERRED_BUMP_ROUTE_TIMEOUT_NS = 90_000_000_000
VEHICLE_NAVI_CAMERA_KINDS = (0, 1, 2)
VEHICLE_NAVI_CONTROLLED_ACCESS_LINK_CLASSES = (1, 2, 3)  # Freeway, IC, JC
VEHICLE_NAVI_CONTROLLED_ACCESS_ROAD_CLASSES = (1, 2)  # Freeway, arterial/city freeway
VEHICLE_NAVI_SCHOOL_ZONE_MAX_DISTANCE = 1000.0
# EV4 A-CAN 0x380 drops its 30 display for up to ~4 s inside a school zone
# while no warning is shown (2026-11-21 logs). Release only after a longer gap.
VEHICLE_NAVI_SCHOOL_ZONE_EV4_RELEASE_NS = 8_000_000_000
# EV4 A-CAN 0x380 byte 10 shows exactly 0x10 for ~5 s at a section-enforcement
# entry; the kind-7 profile follows ~0.2-0.5 s later (3/3 confirmed sections,
# 2026-11-18). Other bit-4 codes (0x1A-0x1D) and kind 7 alone also occur elsewhere.
EV4_NAVI_SECTION_ALERT = 0x10
EV4_SECTION_START_SYNC_MARGIN = 150.0
EV4_SECTION_START_CAM_APPROACH_MARGIN = 500.0
EV4_SECTION_START_CAM_CONFIRM_DIST = 150.0
EV4_SECTION_START_CAM_CONFIRM_NS = 15_000_000_000
EV4_SECTION_END_SNAP_MARGIN = 300.0
EV4_SECTION_END_SYNC_MARGIN = 250.0
EV4_SECTION_MIN_LENGTH_FOR_END_SNAP = 500.0
# A section announced on one road must not cap another: past the start point a
# different nonzero 0x380/0x364 limit suspends it, and held this long drops it.
EV4_SECTION_LIMIT_MISMATCH_NS = 3_000_000_000
# Mid-section merge guard: after merging from an IC/JC ramp (or non-freeway onto
# a freeway), require a genuine start-camera approach (>=100 m or >=4 s) or recent
# start-camera pass before allowing section-average speed control to activate.
VEHICLE_NAVI_MERGE_SECTION_WINDOW_M = 1000.0
VEHICLE_NAVI_MERGE_SECTION_WINDOW_NS = 60_000_000_000
VEHICLE_NAVI_START_CAM_MIN_APPROACH_M = 100.0
VEHICLE_NAVI_START_CAM_MIN_APPROACH_NS = 4_000_000_000
VEHICLE_NAVI_POSITION_TIMEOUT_NS = 1_000_000_000
VEHICLE_NAVI_RANGE_AVG_MAX_SPEED = 255  # Rejects 510 (0x1FE, EV4 0x363 boot invalid) and 511 (0x1FF)
SPEEDCAM_SKIP_MIN_SPEED = 5.0  # m/s; below this + keeps its resume/set-speed role
SPEEDCAM_GAS_TOK_FRAMES = 40   # matches cruise.py _gas_tok_timer (0.4 s at 100 Hz)
VEHICLE_NAVI_ROUTE_TIMEOUT_NS = 2_000_000_000
CANFD_HDA_INFO_MSG = "CANFD_HDA_INFO_364"
CANFD_NAVI_POSITION_MSG = "CANFD_NAVI_POSITION_363"
CANFD_NAVI_PROFILE_MSG = "CANFD_NAVI_PROFILE_093"
CANFD_NAVI_SEGMENT_MSG = "CANFD_NAVI_SEGMENT_099"
CANFD_NAVI_STATUS_MSG = "CANFD_NAVI_STATUS_380"
CANFD_NAVI_PROSHORT_MSG = "CANFD_NAVI_PROSHORT_094"
CANFD_NAVI_RAMP_MSG = "CANFD_NAVI_RAMP_098"
CANFD_NAVI_STUB_MSG = "CANFD_NAVI_STUB_09A"
CANFD_NAVI_TBT_MSG = "CANFD_NAVI_TBT_2A3"
CANFD_NAVI_TBT_DBC = "hyundai_canfd_navi_tbt_24"
VEHICLE_NAVI_TBT_TIMEOUT_NS = 2_000_000_000  # 0x2A3 runs at ~5.1 Hz on EV4/ccNC Bus 0
# Stock-navi 0x2A3 distances are rounded to the nearest display step (100 m above 300 m, 10 m below), so right
# after the value steps down to X the true remaining distance is ~X + step/2. Measured on EV4 stock-navi routes
# (00000356/357/35d, 834 step-downs vs. the accurate final 10 m countdown): >=1 km +24 m, 300-999 m +42 m at
# <70 km/h / +34 m above, 10-299 m +4.5 m, <10 m ~0 m. CarPlay TMap (1 m steps, -3 m) needs no correction.
VEHICLE_NAVI_TBT_STOCK_KM_BIAS_M = 25.0
VEHICLE_NAVI_TBT_STOCK_100M_BIAS_M = 50.0
VEHICLE_NAVI_TBT_STOCK_100M_LAG_S = 0.6
VEHICLE_NAVI_TBT_STOCK_100M_MIN_BIAS_M = 30.0
VEHICLE_NAVI_TBT_STOCK_10M_BIAS_M = 4.5
# CarPlay TMap normally refreshes 0x2A3 every ~1 s (1 m steps below 1 km). It occasionally freezes on one value
# while the car keeps moving (000003a2: 416 m held for 787 m; 0000038a: 667 m held for 534 m, resuming at 135 m vs.
# 126 m dead-reckoned). Once the car has travelled this far past the anchor, keep dead-reckoning past raw - step.
VEHICLE_NAVI_TBT_CARPLAY_STALE_MIN_M = 60.0
VEHICLE_NAVI_TBT_CARPLAY_TRANSITION_DISTANCE_M = 100.0
# The new maneuver icon can arrive 15–76 ms before its distance in recorded CarPlay TMap frames.
VEHICLE_NAVI_TBT_CARPLAY_TRANSITION_CONFIRM_NS = 150_000_000
VEHICLE_NAVI_TBT_INACTIVE_TYPES = (0x00, 0x02, 0x03, 0x08, 0x09)
VEHICLE_NAVI_STOCK_ROUNDABOUT_TYPES = (0x60, 0x69)
VEHICLE_NAVI_ROUNDABOUT_LINK_CLASS = 6
VEHICLE_NAVI_ROUNDABOUT_ENTRY_MAX_M = 35.0
VEHICLE_NAVI_ROUNDABOUT_EXIT_MAX_M = 60.0
VEHICLE_NAVI_ROUNDABOUT_NEW_TURN_JUMP_M = 20.0
LEGACY_NAVI_PROSHORT_MSG = "NEW_MSG_4BA"
LEGACY_NAVI_PROSHORT_4B7_MSG = "NEW_MSG_4B7"  # Alternate 8-byte PROSHORT address (e.g., GV80), selected by receipt.
LEGACY_NAVI_RAMP_4B0_MSG = "NEW_MSG_4B0"      # Alternate 8-byte ramp PROSHORT address (path=9, e.g., GV80), selected by receipt.
LEGACY_NAVI_STUB_MSG = "NEW_MSG_4BF"
LEGACY_NAVI_PROFILE_4B8_MSG = "NEW_MSG_4B8"  # Alternate 8-byte PROLONG address, selected by receipt rather than vehicle model.
# 일부 현대·기아·제네시스 CAN FD 순정내비는 경로 상태(세그먼트)를 0x4B9가 아니라 0x4B5로 보낸다.
# BYTE_5의 bit 3이 안내 활성 표시다 (안내 중 1, 안내를 끄면 0, 안내 종료 시 프레임 자체가 끊기기도 함).
LEGACY_NAVI_SEGMENT_4B5_MSG = "NEW_MSG_4B5"
VEHICLE_NAVI_SEGMENT_4B5_ACTIVE_MASK = 0x08  # BYTE_5 bit 3
# 0x4B5는 안내 중에도 수 분씩 끊기는 일이 있어(2026-11-21 고속도로 주행 실측: 최장 415초
# 무송신) 스트림 중단 판정은 600초로 길게 잡는다. 안내 종료의 주 신호는 활성 bit 전이다.
VEHICLE_NAVI_SEGMENT_4B5_TIMEOUT_NS = 600_000_000_000
# 0x4B5/0x4B8/0x4DE 프로토콜 패밀리의 POSITION 메시지: 0x4B4와 같은 비트 배치로
# 구간단속 실시간 누적 평균속도(bits 21|9)를 보낸다(차종이 아니라 신호 수신 기준 적용).
LEGACY_NAVI_POSITION_4DE_MSG = "NEW_MSG_4DE"  # Alternate 8-byte POSITION address, selected by receipt rather than vehicle model.
VEHICLE_NAVI_POSITION_INVALID_OFFSET = 8191
VEHICLE_NAVI_POSITION_INVALID_AVG_SPEED = 511
# 0x4B5/0x4B8/0x4DE 계열 방지턱 게이팅(P12_OFF700) 및 0x4DE 미수신 시 구간단속 예비 판정 상수.
VEHICLE_NAVI_GV80_BUMP_MAX_OFFSET = 700.0          # 이보다 먼 방지턱 예고는 등록하지 않음
VEHICLE_NAVI_GV80_BUMP_RESET_KEEP_DISTANCE = 120.0  # 경로 리셋 때 이 거리 이내 방지턱은 보존
VEHICLE_NAVI_GV80_FRC5_BUMP_MAX_MIN_OFFSET = 250.0  # FRC 5는 250m 이내 근거리 재확인된 지점만 허용
VEHICLE_NAVI_GV80_FRC5_BUMP_MAX_SPEED = 55.0 * CV.KPH_TO_MS  # FRC 5 비고속(55 km/h 이하) 주행에서만 허용
VEHICLE_NAVI_GV80_FRC5_BUMP_MAX_SPEED_LIMIT = 60.0  # 제한속도 60 km/h 이상 간선도로에서는 FRC 5 방지턱 차단
VEHICLE_NAVI_GV80_BUMP_RECONFIRM_DELTA = 20.0       # 단일 버스트(3프레임)와 구분하기 위한 최소 접근 재확인 거리차(m)
VEHICLE_NAVI_GV80_RESET_TURN_STEER_DEG = 60.0       # 0x4B4 리셋 시 직전 3초 최대 |조향각| >= 60°일 때만 회전 리셋 판정
VEHICLE_NAVI_GV80_RESET_STEER_WINDOW_FRAMES = round(3.0 / DT_CTRL)  # 3초 (100Hz 기준 300프레임)
VEHICLE_NAVI_GV80_BUMP_PAIR_CHAIN_GAP = 60.0        # 회전 리셋 시 생존 방지턱 뒤 60m 이내 연속 쌍은 함께 보존
VEHICLE_NAVI_GV80_BUMP_PAIR_MAX_KEEP = 180.0        # 연속 쌍 보존 절대 상한 거리
VEHICLE_NAVI_SCHOOL_ZONE_PRE_DISTANCE = 150.0       # 0x4B8 kind=9 스쿨존 시작점 사전 감속 진입 거리(m)
VEHICLE_NAVI_MAX_CURVES = 128
VEHICLE_NAVI_CURVE_MAX_STORED_SPEED = 150.0  # R >= 800 m straight/ultra-gentle samples never trigger decel
VEHICLE_NAVI_CURVE_MAX_DISTANCE = 8190.0  # 13-bit offset; 8191 is the invalid sentinel
VEHICLE_NAVI_CURVE_RADIUS_SCALE = 3.8  # Empirical Hyundai/Kia CAN-FD scale: R ~= 3.8 * |v0 - 511| m (calibrated against EV4 IMU)
VEHICLE_NAVI_CURVE_DISTANCE_FACTOR = 2.0
VEHICLE_NAVI_CURVE_SHORT_SPOT_MAX_DISTANCE = 10.0
VEHICLE_NAVI_CURVE_SHORT_SPOT_MAX_SPEED = 60.0
VEHICLE_NAVI_CURVE_TARGET_LAT_ACCEL = 1.9
# Matches external-navi carrot_man.py V_CURVE_LOOKUP_BP / V_CRUVE_LOOKUP_VALS
VEHICLE_NAVI_CURVE_LOOKUP_BP = (
  0.0, 1.0 / 800.0, 1.0 / 670.0, 1.0 / 560.0, 1.0 / 440.0, 1.0 / 360.0,
  1.0 / 265.0, 1.0 / 190.0, 1.0 / 135.0, 1.0 / 85.0, 1.0 / 55.0, 1.0 / 30.0, 1.0 / 25.0,
)
VEHICLE_NAVI_CURVE_LOOKUP_VALS = (
  300.0, 150.0, 120.0, 110.0, 100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 15.0, 5.0,
)
VEHICLE_NAVI_CURVE_ALLOWED_LINK_CLASSES = VEHICLE_NAVI_CONTROLLED_ACCESS_LINK_CLASSES  # Freeway (1), IC (2), JC (3)
VEHICLE_NAVI_CURVE_SEGMENT_TIMEOUT_NS = 600_000_000_000  # 0x099/0x4B9 ADASIS SEGMENT is event-driven (~300s refresh); 0x364/0x4A3 2s gates liveness
VEHICLE_NAVI_RAMP_FRWINFO_VALUES = (1, 2, 3, 4)  # Fork warning within ~500 m
VEHICLE_NAVI_RAMP_HOLD_NS = 6_000_000_000  # Keep armed ramp preview across blinker-off -> ramp-entry handoff
VEHICLE_NAVI_RAMP_TBT_JUNCTION_TOLERANCE = 200.0  # Allow TBT rounding and taper/turn-point offsets
VEHICLE_NAVI_RAMP_TBT_HOLD_POSITION_TOLERANCE = 60.0
VEHICLE_NAVI_RAMP_TBT_MAX_DISTANCE = 500.0  # Arm ramp curves automatically when 0x2A3 TBT exit matches within 500 m
# Taking an exit makes the stock navi reset its horizon (0x099 CalculatedRoute=2) and resend the new path's 0x094
# curves from just ahead of the car (0000039c 11/30 21:52: the JC loop's 44 km/h target first appeared 20-40 m before
# it). The armed 0x098 ramp profile already described that loop 155-225 m ahead, so when the reset follows a confirmed
# exit, keep those ramp curves as the new path's curves instead of discarding them.
VEHICLE_NAVI_RAMP_PROMOTE_TBT_NEAR_M = 60.0  # TBT exit counted down to within this distance ...
VEHICLE_NAVI_RAMP_PROMOTE_WINDOW_M = 200.0  # ... no more than this far back when the horizon reset arrives
VEHICLE_NAVI_RAMP_ENTRY_NEAR_M = 25.0
# Some exits (0000039c 11/30 21:55 JC loop, 000003a2 CarPlay exits) carry no 0x094 lane zone or 0x09A stub, so the
# TBT exit could never be matched and the 0x098 ramp profile (which already held the loop, 60 km/h 155-225 m ahead)
# was never armed or carried over the exit's horizon reset; the new path then showed the loop only ~20 m before it.
# On the MPP horizon path 9 is the other branch at the next diverge: when the route's TBT says exit there, Frwinfo
# warns of that diverge and the ramp profile starts at the TBT point, that branch is the exit.
VEHICLE_NAVI_RAMP_TBT_ONLY_MAX_DISTANCE = 300.0
# Section-average enforcement needs the end camera. When the route's next maneuver leaves the road (turn, fork/exit,
# U-turn or arrival) at least this far before a known EV4 section end, the section cap is not applied at all; the
# start/end cameras keep their spot-speed control through the existing section-ignored path.
VEHICLE_NAVI_ROUTE_EXIT_TURN_INFOS = (1, 2, 3, 4, 7, 8)
VEHICLE_NAVI_SECTION_ROUTE_EXIT_MARGIN_M = 200.0
VEHICLE_NAVI_RAMP_TBT_ONLY_START_BEFORE_M = 100.0  # first ramp curve may start this far before the TBT point ...
VEHICLE_NAVI_RAMP_TBT_ONLY_START_AFTER_M = 250.0   # ... or this far after it
VEHICLE_NAVI_RAMP_TBT_ONLY_PASSED_EXIT_M = 300.0
VEHICLE_NAVI_RAMP_ENTRY_YAW_RAD_S = 0.018  # About 1 deg/s, toward the matched exit
VEHICLE_NAVI_RAMP_PROMOTED_TIMEOUT_NS = 12_000_000_000
VEHICLE_NAVI_HDA_TIMEOUT_NS = 2_000_000_000
VEHICLE_NAVI_STUB_EXIT_BRANCH_TYPE = 0x49
VEHICLE_NAVI_STUB_MERGE_BRANCH_TYPE = 0x01
VEHICLE_NAVI_JUNCTION_MAX_DISTANCE = 2500.0
VEHICLE_NAVI_MAX_JUNCTIONS = 16
EV4_SECTION_DISTANCE_SCALE = 20.0
EV4_SECTION_END_CAMERA_APPROACH_M = 1000.0
CANFD_NAVI_CAMERA_ACTIVE_BIT = 0x40
CANFD_NAVI_STATUS_TIMEOUT_NS = 1_000_000_000
STANDSTILL_THRESHOLD = 12 * 0.03125 * CV.KPH_TO_MS
CANFD_AVH_RELEASE_GRACE_FRAMES = round(0.5 / DT_CTRL)
CANFD_AVH_LAMP_ACTIVE = 2

BUTTONS_DICT = {Buttons.RES_ACCEL: ButtonType.accelCruise, Buttons.SET_DECEL: ButtonType.decelCruise,
                Buttons.GAP_DIST: ButtonType.gapAdjustCruise, Buttons.CANCEL: ButtonType.cancel, Buttons.LFA_BUTTON: ButtonType.lfaButton}

GearShifter = structs.CarState.GearShifter

READY_COUNT_OK = 200
STOCK_ADOPT_FRAMES = int(30. / DT_CTRL)  # restart hand-over window after the device starts
CANFD_CAMERA_TX_MESSAGES = (
  ("LFA", "lfa", 121), ("LFA_ALT", "lfa_alt", 121),
  ("LFAHDA_CLUSTER", "lfahda_cluster", 121),
  ("ADRV_0x161", "adrv_0x161", 122), ("ADRV_0x200", "adrv_0x200", 122),
  ("ADRV_0x1ea", "adrv_0x1ea", 122), ("ADRV_0x160", "adrv_0x160", 122),
  ("CCNC_0x162", "ccnc_0x162", 122),
)
CANFD_CAMERA_FIRST_FRAME_MAX_AGE_NS = 150_000_000
TRAILER_DISCONNECT_GRACE_FRAMES = int(5.0 / DT_CTRL)
EV_MODE_STATUS_TIMEOUT_NS = 500_000_000
LEGACY_LFA_BUTTON_ADDR = 0x391
LEGACY_CRUISE_BUTTON_ALT_ADDR = 0x3EF
LEGACY_LFA_BUTTON_ALT_ADDR = 0x416


def is_canfd_avh_active(avh_state: int) -> bool:
  return avh_state in (1, 2)


def is_canfd_parking_brake_active(parking_brake_state: int) -> bool:
  return parking_brake_state == 1


def update_canfd_auto_hold_interlock_state(avh_state: int, avh_lamp: int, oem_hold_latched: bool,
                                           release_grace_frames: int) -> tuple[bool, int]:
  """Track an OEM AutoHold without confusing SCC-induced hydraulic holds.

  AVH_Sta reports the hydraulic service-brake state and is also asserted by
  openpilot longitudinal control. AVH_LAMP identifies the OEM AutoHold state:
  2 is actively holding and 3 is ready/releasing. Start the interlock only from
  the active lamp state, then retain it through AVH release and short dropouts.
  """
  if avh_lamp == CANFD_AVH_LAMP_ACTIVE:
    oem_hold_latched = True
    release_grace_frames = CANFD_AVH_RELEASE_GRACE_FRAMES
  elif oem_hold_latched and avh_state == 2:
    release_grace_frames = CANFD_AVH_RELEASE_GRACE_FRAMES
  elif oem_hold_latched:
    release_grace_frames = max(0, release_grace_frames - 1)
    if release_grace_frames == 0:
      oem_hold_latched = False
  else:
    release_grace_frames = 0

  return oem_hold_latched, release_grace_frames


def _get_legacy_button_capabilities(fingerprint: dict[int, int]) -> tuple[bool, bool, bool]:
  return (
    LEGACY_LFA_BUTTON_ADDR in fingerprint,
    LEGACY_CRUISE_BUTTON_ALT_ADDR in fingerprint,
    LEGACY_LFA_BUTTON_ALT_ADDR in fingerprint,
  )


def _get_ev_mode_state(cp: CANParser) -> tuple[bool, bool]:
  timestamps = cp.ts_nanos.get(EV_MODE_STATUS_MSG)
  if timestamps is None:
    return False, False

  timestamp = timestamps.get(EV_MODE_STATUS_SIGNAL, 0)
  dat = cp.dat.get(EV_MODE_STATUS_ADDR, b"")
  # The update timestamp advances even when the whole ECAN bus is silent.
  # last_nonempty_nanos would leave the final decoded state valid forever.
  age = cp._last_update_nanos - timestamp
  valid = timestamp > 0 and len(dat) == EV_MODE_STATUS_DLC and not cp.bus_timeout and 0 <= age <= EV_MODE_STATUS_TIMEOUT_NS
  active = valid and int(cp.vl[EV_MODE_STATUS_MSG][EV_MODE_STATUS_SIGNAL]) in EV_MODE_ACTIVE_VALUES
  return active, valid


def is_canfd_navi_camera_active(values) -> bool:
  return bool(int(values.get("CAMERA_STATUS", 0)) & CANFD_NAVI_CAMERA_ACTIVE_BIT)


NUMERIC_TO_TZ = {
    840: "America/New_York",   # 미국 (US) → 동부 시간대
    124: "America/Toronto",    # 캐나다 (CA) → 동부 시간대
    250: "Europe/Paris",       # 프랑스 (FR)
    276: "Europe/Berlin",      # 독일 (DE)
    826: "Europe/London",      # 영국 (GB)
    392: "Asia/Tokyo",         # 일본 (JP)
    156: "Asia/Shanghai",      # 중국 (CN)
    410: "Asia/Seoul",         # 한국 (KR)
     36: "Australia/Sydney",   # 호주 (AU)
    356: "Asia/Kolkata",       # 인도 (IN)
}

class CarState(CarStateBase):
  def __init__(self, CP):
    super().__init__(CP)
    can_define = CANDefine(DBC[CP.carFingerprint][Bus.pt])

    self.cruise_buttons: deque = deque([Buttons.NONE] * PREV_BUTTON_SAMPLES, maxlen=PREV_BUTTON_SAMPLES)
    self.main_buttons: deque = deque([Buttons.NONE] * PREV_BUTTON_SAMPLES, maxlen=PREV_BUTTON_SAMPLES)

    self.gear_msg_canfd = "GEAR" if CP.extFlags & HyundaiExtFlags.CANFD_GEARS_69 else \
                          "ACCELERATOR" if CP.flags & HyundaiFlags.EV else \
                          "GEAR_ALT" if CP.flags & HyundaiFlags.CANFD_ALT_GEARS else \
                          "GEAR_ALT_2" if CP.flags & HyundaiFlags.CANFD_ALT_GEARS_2 else \
                          "GEAR_SHIFTER"

    self.use_accelerator = self.gear_msg_canfd == "ACCELERATOR"
    if CP.flags & HyundaiFlags.CANFD:
      self.shifter_values = can_define.dv[self.gear_msg_canfd]["GEAR"]
    elif CP.flags & (HyundaiFlags.HYBRID | HyundaiFlags.EV):
      self.shifter_values = can_define.dv["ELECT_GEAR"]["Elect_Gear_Shifter"]
    elif self.CP.flags & HyundaiFlags.CLUSTER_GEARS:
      self.shifter_values = can_define.dv["CLU15"]["CF_Clu_Gear"]
    elif self.CP.flags & HyundaiFlags.TCU_GEARS:
      self.shifter_values = can_define.dv["TCU12"]["CUR_GR"]
    elif CP.flags & HyundaiFlags.FCEV:
      self.shifter_values = can_define.dv["EMS20"]["HYDROGEN_GEAR_SHIFTER"]
    else:
      self.shifter_values = can_define.dv["LVR12"]["CF_Lvr_Gear"]

    self.accelerator_msg_canfd = "ACCELERATOR" if CP.flags & HyundaiFlags.EV else \
                                 "ACCELERATOR_ALT" if CP.flags & HyundaiFlags.HYBRID else \
                                 "ACCELERATOR_BRAKE_ALT"
    self.cruise_btns_msg_canfd = "CRUISE_BUTTONS_ALT" if CP.flags & HyundaiFlags.CANFD_ALT_BUTTONS else \
                                 "CRUISE_BUTTONS"
    self.is_metric = False
    self.buttons_counter = 0

    # for generic CAN parsing
    self.fca11 = None
    self.scc11 = None
    self.scc12 = None
    self.scc13 = None
    self.scc14 = None
    self.lkas11 = None
    self.clu11 = None

    # for CANFD parsing
    self.scc_control = None
    self.canfdSccHoldActive = False
    self.lfa = None
    self.lfa_alt = None
    self.lfahda_cluster = None
    self.adrv_0x161 = None
    self.adrv_0x200 = None
    self.adrv_0x1ea = None
    self.adrv_0x160 = None
    self.ccnc_0x162 = None
    self.canfd_wrapped_navi = CP.carFingerprint == CAR.KIA_PV5
    self.canfd_ev4_navi = CP.carFingerprint == CAR.KIA_EV4
    self.navi_turn = NaviTurn(self.canfd_wrapped_navi or self.canfd_ev4_navi)
    self.canfd_wrapped_navi_full = self.canfd_ev4_navi
    self.hda_info_msg = CANFD_HDA_INFO_MSG if (self.canfd_wrapped_navi or self.canfd_ev4_navi) else "HDA_INFO_4A3"
    self.navi_position_msg = CANFD_NAVI_POSITION_MSG if (self.canfd_wrapped_navi or self.canfd_ev4_navi) else "NEW_MSG_4B4"
    self.navi_segment_msg = CANFD_NAVI_SEGMENT_MSG if self.canfd_ev4_navi else "NEW_MSG_4B9"
    self.navi_profile_msg = CANFD_NAVI_PROFILE_MSG if (self.canfd_wrapped_navi or self.canfd_ev4_navi) else "NEW_MSG_4BE"
    self.navi_proshort_msg = CANFD_NAVI_PROSHORT_MSG if (self.canfd_wrapped_navi or self.canfd_ev4_navi) else LEGACY_NAVI_PROSHORT_MSG
    self.navi_ramp_msg = CANFD_NAVI_RAMP_MSG if (self.canfd_wrapped_navi or self.canfd_ev4_navi) else None
    self.navi_stub_msg = CANFD_NAVI_STUB_MSG if (self.canfd_wrapped_navi or self.canfd_ev4_navi) else LEGACY_NAVI_STUB_MSG
    self.vehicleNaviZoneControlSupported = not self.canfd_wrapped_navi  # Legacy kind-7 profile zones only
    self.hda_info_4a3 = None
    self.navi_position_4b4 = None
    self.navi_position_4de = None
    self.navi_segment_4b9 = None
    self.navi_segment_4b5 = None
    self.navi_curve_segment_099 = None
    self.navi_profile_4be = None
    self.navi_profile_4b8 = None
    self.navi_status_380 = None
    self.navi_proshort_094 = None
    self.navi_proshort_4b7 = None
    self.navi_ramp_098 = None
    self.navi_ramp_4b0 = None
    self.navi_stub_09a = None
    self.navi_tbt_2a3 = None
    self.vehicleNaviTbtAnchorKey = None
    self.vehicleNaviTbtAnchorDist = 0.0
    self.vehicleNaviTbtAnchorOdom = 0.0
    self.vehicleNaviCarPlayTbtKey = None
    self.vehicleNaviCarPlayTbtTimestamp = 0
    self.vehicleNaviCarPlayTbtConfirmAfter = 0
    self.vehicleNaviProshortTimestamp = 0
    self.vehicleNaviProshort4b7Timestamp = 0
    self.vehicleNaviCurveSegmentTimestamp = 0
    self.vehicleNaviRampTimestamp = 0
    self.vehicleNaviRamp4b0Timestamp = 0
    self.vehicleNaviStubTimestamp = 0
    self.vehicleNaviCurves = []
    self.vehicleNaviRampCurves = []
    self.vehicleNaviJunctions = []
    self.vehicleNaviExitPoints = []
    self.vehicleNaviPassedExit = None
    self.vehicleNaviRampHoldSide = 0
    self.vehicleNaviRampHoldUntilNanos = 0
    self.vehicleNaviRampHoldTbtPosition = None
    self.vehicleNaviRampHoldTbtAnchor = None
    self.vehicleNaviPromotedCurves = []
    self.vehicleNaviRampHandoff = None
    self.vehicleNaviPromotedAt = None
    self.vehicleNaviTbtExitNearOdom = None
    self.vehicleNaviCurveRouteActive = False
    self.vehicleNaviCurveRouteState = 3
    self.vehicleNaviCurvePathIndex = None
    self.ev4Section = None  # {"start", "end", "speed", "entered", "end_snapped", "start_cam_seen", "hda_seen_before_start"}
    self.ev4NextSection = None
    self.ev4SectionMismatchNanos = None
    self.ev4SectionNotice = None
    self.ev4SectionControlSpeed = 0.0
    self.ev4NaviStatus = None
    self.ev4_map_cam_active = False
    self.ev4_map_cam_speed = 0.0
    self.vehicleNaviSpeedZoneUsesPosition = False
    self.vehicleNaviPrevLinkClass = None
    self.vehicleNaviMergePending = False
    self.vehicleNaviMergeDistance = 0.0
    self.vehicleNaviMergeNanos = 0
    self.vehicleNaviCamWarnActive = False
    self.vehicleNaviCamWarnSpeed = 0.0
    self.vehicleNaviCamWarnStartDist = 0.0
    self.vehicleNaviCamWarnStartNanos = 0
    self.vehicleNaviLastCamPassDist = None
    self.vehicleNaviLastCamPassSpeed = 0.0
    self.vehicleNaviLastCamPassNanos = 0
    self.vehicleNaviSectionRouteExit = False
    self.vehicleNaviSectionMergeIgnored = False
    self.vehicleNaviPrevRangeSectionActive = False
    self.pv5_section_start_prev = False
    self.pv5_completed_camera_speed = 0
    self.tcs = None
    self.mdps = None
    # CanfdBlinkerKick handoff (carcontroller.aprk_blinkers, CANFD_BLINKER_KICK only): last stock SPAS1/SPAS2 frame on
    # ECAN and last positive UDS reply (50 03) from the parking ECU on ECAN or ACAN, in CAN nanos
    self.can_nanos = self.aprk_stock_nanos = self.aprk_ack_nanos = 0
    self.aprk_watch = False
    self.steer_touch_2af = None
    self.steering_touch = HyundaiSteeringTouch()
    self.vehicle_gps = VehicleGPS()
    self.cruise_buttons_msg = None
    self.cam_0x362 = None
    self.cam_0x2a4 = None
    self.manual_speed_limit_assist = None
    self.accelerator = None
    self.blinkers = None
    self.blinkers_alt = None
    self.blinker_stalks = None
    self.left_stalk_prev = self.right_stalk_prev = False
    self.left_blinker_stalk_count = self.right_blinker_stalk_count = 0
    self.doors_seatbelts = None
    self.cruise_buttons_alt2 = None
    self.blindspots_front_corner_1 = None
    self.brake_light_412 = None
    self.imu_01_10ms = None
    self.cp_bsm_front = None
    self.steering_rate_sign = SteeringRateSign()

    # On some cars, CLU15->CF_Clu_VehicleSpeed can oscillate faster than the dash updates. Sample at 5 Hz
    self.cluster_speed = 0
    self.cluster_speed_counter = CLUSTER_SAMPLE_RATE

    self.params = CarControllerParams(CP)
    self.op_params = Params()
    # Diagnostic only: retain this onroad session's observed camera-bus SCC.
    self.camera_scc_hint_enabled = self.op_params.get_int("HyundaiCameraSCC") == 0 and not (CP.flags & HyundaiFlags.CAMERA_SCC)
    self.camera_scc_hint = False
    self.op_params.put_bool("HyundaiCameraSccHint", False)

    self.main_enabled = True if self.op_params.get_int("AutoEngage") == 2 else False
    # The APRK ack watch (_update_aprk) adds optional SPAS1/SPAS2/APRK_DIAG_RESP parser entries, so it runs only when
    # CANFD_BLINKER_KICK is set (CanfdBlinkerKick on at fingerprint time, KICK_CARS, camera-SCC harness: interface.py);
    # without it the parsers stay exactly as in carrot-wip. Like panda's Kick allowlist, it follows the next start.
    self.aprk_enabled = any(cfg.safetyParam & HyundaiSafetyFlags.CANFD_BLINKER_KICK for cfg in CP.safetyConfigs)
    # Stock cruise hand-over: the device (re)started while the camera's stock SCC was cruising (e.g. it rebooted
    # mid-drive). Keep stock driving and engage openpilot at the stock set speed instead of cutting it off with ACCMode 0.
    # Always on for camera-SCC CAN-FD with openpilot longitudinal (no key since 11-15); see _update_stock_adopt.
    self.stock_adopt_pending = (bool(CP.flags & HyundaiFlags.CANFD) and bool(CP.flags & HyundaiFlags.CAMERA_SCC)
                                and CP.openpilotLongitudinalControl)
    self.stock_adopt_kph = 0.
    self.stock_adopt_frames = 0
    self.pedal_interceptor_params = get_pedal_interceptor_params(CP)
    self.pedal_interceptor_state = PedalInterceptorState() if self.pedal_interceptor_params is not None else None
    self.pedal_interceptor_cruise_blocked = True
    self.manual_main_off_latched = False
    self.gear_shifter = GearShifter.drive # Gear_init for Nexo ?? unknown 21.02.23.LSW

    self.totalDistance = 0.0
    self.speedLimitDistance = 0
    distance_time_tenths = self.op_params.get_int("VehicleSpeedCameraDistanceTime")
    self.vehicleSpeedCameraDistanceTime = self._vehicle_speed_camera_distance_time(distance_time_tenths)
    self.vehicleNaviCanControl = self._vehicle_navi_can_control_mode(self.op_params.get_int("VehicleNaviCanControl"))
    self.vehicleNaviSchoolZoneControl = self.op_params.get_bool("VehicleNaviSchoolZoneControl")
    self.vehicleSpeedCameraParamsCounter = 0
    self.vehicleNaviEvents = []
    self.ev4DeferredBumps = []
    self._read_vehicle_navi_curve_params()
    # joongyu01/speedcam: stock-navigation camera-kind policy (mobile zones, +-button skip, section average)
    self.speedcam_policy = SpeedcamPolicy()
    self.speedcam_accel_swallow = False
    self.speedcam_engaged = False            # set by card from carControl.enabled
    self.speedcam_gas_count = 0
    self.speedcam_gas_tok_consumed = False   # read by card, tells cruise.py to ignore this gas tap
    self.speedcam_input_consumed = False
    self.speedcam_v_cruise = 0.0             # set by card from the cruise set speed
    self.speedcam_decel_count = 0
    self.speedcam_decel_hold = False         # cruise - held back from cruise.py while a section is unlocked
    self.speedcam_decel_long_fired = False   # that held press reached the long press (section relocked)
    self.speedcam_time = 0.0
    self.section_clu_ratio = 0.0
    self.section_average = SectionAverage()
    self._read_speedcam_params()
    self.vehicleNaviSegmentTimestamp = 0
    self.vehicleNaviSegment4b5Timestamp = 0
    self.vehicleNaviSegment4b5Active = False
    self.vehicleNaviPosition4deSeen = False
    self.vehicleNaviSegment4b5Seen = False
    self.vehicleNaviSegment4b9Seen = False
    self.vehicleNaviGv80HorizonTimestamp = 0
    self.vehicleNaviRoadHorizon = []  # (시작 거리, 도로등급) 목록: 0x4B4/0x4B5 호라이즌 현재 도로등급 추적용
    self.vehicleNaviGv80SteerHistory = deque(maxlen=VEHICLE_NAVI_GV80_RESET_STEER_WINDOW_FRAMES)
    self.vehicleNaviGv80FarBumpTargets = deque(maxlen=32)
    self.vehicleNaviProfileTimestamp = 0
    self.vehicleNaviProfile4b8Timestamp = 0
    self.vehicleNaviAvailable = False
    self.vehicleNaviRouteResetTimestamp = 0
    self.vehicleNaviRouteState = 0
    self.vehicleNaviRoutePathIndex = None
    self.vehicleNaviRoadClass = 7
    self.vehicleNaviSegmentRoadHorizon = []  # (start_distance, functional_road_class) for 0x099/0x4B9 lookahead segments
    self.vehicleNaviCameraTarget = None
    self.vehicleNaviCameraStatusEvent = None
    self.vehicleNaviCameraStatusSpeed = 0.0
    self.vehicleNaviCameraStatusTarget = None
    self.vehicleNaviSpeedZoneActive = False
    self.vehicleNaviSpeedZoneSpeed = 0.0
    self.vehicleNaviSpeedZoneUsesNaviStatus = False
    self.vehicleNaviSpeedZoneLostNanos = None
    self.vehicleNaviSchoolZoneActive = False
    self.vehicleNaviSchoolZoneStartDistance = 0.0
    self.vehicleNaviSchoolZoneUsesCameraStatus = False
    self.vehicleNaviSchoolZoneUsesNaviStatus = False
    self.vehicleNaviSchoolZoneLostNanos = None
    self.pcmCruiseGap = 0

    self.MainMode_ACC = False
    self.ACCMode = 0
    self.LFA_ICON = 0
    self.paddle_button_prev = 0
    self.paddle_hold_frames = 0
    self.canfdOemBrakeHoldLatched = False
    self.canfdAvhReleaseGraceFrames = 0

    self.lf_distance = 0
    self.rf_distance = 0
    self.lr_distance = 0
    self.rr_distance = 0
    #self.lf_lateral = 0
    #self.rf_lateral = 0

    fingerprints_str = Params().get("FingerPrints")
    fingerprints = ast.literal_eval(fingerprints_str)
    #print("fingerprints =", fingerprints)
    ecu_disabled = False
    if self.CP.openpilotLongitudinalControl and not (self.CP.flags & HyundaiFlags.CANFD_CAMERA_SCC):
      ecu_disabled = True


    self.HAS_LFA_BUTTON, self.CRUISE_BUTTON_ALT, self.CRUISE_BUTTON_LFA = (
      _get_legacy_button_capabilities(fingerprints[0])
    )

    cam_bus = CanBus(CP).CAM
    pt_bus = CanBus(CP).ECAN
    alt_bus = CanBus(CP).ACAN
    self.GEAR = True if 69 in fingerprints[pt_bus] else False
    self.GEAR_ALT = True if 64 in fingerprints[pt_bus] else False
    self.TPMS = True if 0x3a0 in fingerprints[pt_bus] else False
    self.LOCAL_TIME = True if 1264 in fingerprints[pt_bus] else False

    self.cp_bsm = None
    self.time_zone = "UTC"

    self.cp = None
    self.cp_cam = None
    self.cp_alt = None
    self.controls_ready_count = 0

    # trailer detection
    self.trailer_connected = False
    self.trailer_timeout_cnt = 0
    self.trailer_connected_prev = False
    self.trailer_status = None

  def _get_legacy_cruise_buttons(self, cp):
    if self.CRUISE_BUTTON_LFA and cp.vl["CRUISE_BUTTON_LFA"]["CruiseSwLfa"] > 0:
      return [Buttons.LFA_BUTTON]
    if self.HAS_LFA_BUTTON and cp.vl["BCM_PO_11"]["LFA_Pressed"] == 1:
      return [Buttons.LFA_BUTTON]
    if self.CRUISE_BUTTON_ALT:
      return [cp.vl["CRUISE_BUTTON_ALT"]["CruiseSwState"]]
    return cp.vl_all["CLU11"]["CF_Clu_CruiseSwState"]

  def _get_legacy_main_buttons(self, cp):
    if self.CRUISE_BUTTON_ALT:
      return cp.vl_all["CRUISE_BUTTON_ALT"]["CruiseSwMain"]
    return cp.vl_all["CLU11"]["CF_Clu_CruiseSwMain"]

  def _update_canfd_main_enabled(self, cruise_button, main_button_released):
    if cruise_button in (Buttons.RES_ACCEL, Buttons.SET_DECEL) and self.CP.openpilotLongitudinalControl:
      self.main_enabled = True
      self.manual_main_off_latched = False

    if main_button_released:
      self.main_enabled = not self.main_enabled
      self.manual_main_off_latched = not self.main_enabled
      print(f"main_enabled = {self.main_enabled}")

    # CameraSCC MAIN can be requested automatically for cluster objects. Driver
    # intent comes from AutoEngage initialization and the physical buttons above.
    # Importing that OEM state would raise cruiseState.available and arm steering.
    if (self.CP.openpilotLongitudinalControl and not self.CP.flags & HyundaiFlags.CAMERA_SCC
        and self.MainMode_ACC and not self.manual_main_off_latched):
      self.main_enabled = True

  def _update_stock_adopt(self, camera_scc_seen, stock_set_speed_ms, off_requested=False):
    """Restart hand-over of the camera's cruising stock SCC.

    While pending, carcontroller sends no SCC_CONTROL (panda keeps forwarding the camera's own frame, so the car keeps
    cruising as before the restart) and cruise.py requests an engage every 0.5 s at stock_adopt_kph, subject to the
    normal interlocks and the cancel latch. The wait ends, and normal SCC_CONTROL (ACCMode 0 until openpilot engages)
    resumes, when:
      - off_requested: the driver's CANCEL / pause or any MAIN button activity on the car's buttons, or a cancel / off
        request inside openpilot (cancel latch or activateCruise < 0 from the previous frame: Bluetooth remote cancel,
        Carrot CRUISE OFF). The driver wants cruise off, so openpilot must not take it over, and our ACCMode 0 also
        stops the stock cruise for the requests the camera never receives (remote, Carrot, NORMAL_CRUISE_MAIN_BTN,
        which create_ccnc_messages does not forward).
      - stock not cruising (MAIN off, or ACCMode not 1 enabled / 2 gas override) when the camera frame is first seen:
        a normal start, never a hand-over.
      - STOCK_ADOPT_FRAMES (30 s) after start: a normal start from then on (carrot-wip does this from the first frame).
    Once openpilot engages, carcontroller clears stock_adopt_pending and normal control continues."""
    self.stock_adopt_kph = 0.
    if not self.stock_adopt_pending:
      return
    if off_requested:
      self.stock_adopt_pending = False
      return
    self.stock_adopt_frames += 1
    if self.stock_adopt_frames > STOCK_ADOPT_FRAMES:
      self.stock_adopt_pending = False  # too late to be a restart hand-over: normal startup
      return
    if not camera_scc_seen:
      return
    if not (self.MainMode_ACC and self.ACCMode in (1, 2)):  # 1 enabled, 2 driver override (gas)
      self.stock_adopt_pending = False  # stock is not cruising: normal startup
      return
    self.main_enabled = True
    self.manual_main_off_latched = False
    self.stock_adopt_kph = stock_set_speed_ms * CV.MS_TO_KPH

  def _update_camera_scc_hint(self, cp_cam, canfd):
    if self.camera_scc_hint_enabled and not self.camera_scc_hint:
      name = "SCC_CONTROL" if canfd else "SCC12"
      msg = cp_cam.dbc.name_to_msg.get(name)
      if msg is not None and msg.address in cp_cam.seen_addresses:
        self.camera_scc_hint = True
        self.op_params.put_bool_nonblocking("HyundaiCameraSccHint", True)

  def _discover_canfd_camera_tx_messages(self, parser):
    # Startup CAN interruptions must not permanently disable host copies.
    # Keep the original earliest registration time, but retry missing messages
    # throughout the session. Absent variants must not add CAN validity checks.
    for name, attr, ready_count in CANFD_CAMERA_TX_MESSAGES:
      if self.controls_ready_count < ready_count or getattr(self, attr) is not None:
        continue
      msg = parser.dbc.name_to_msg.get(name)
      if msg is None or msg.address not in parser.seen_addresses:
        continue
      if msg.address not in parser.addresses:
        parser._add_message(name)

      # _add_message creates a zero-filled dictionary. Do not expose it to TX;
      # wait for a real frame accepted by the existing CRC/counter checks.
      timestamp = self._vehicle_navi_message_timestamp(parser, name)
      age = parser._last_update_nanos - timestamp
      if (timestamp > 0 and 0 <= age <= CANFD_CAMERA_FIRST_FRAME_MAX_AGE_NS and
          len(parser.dat.get(msg.address, b"")) == msg.size):
        setattr(self, attr, parser.vl[name])
        carlog.info(f"CAN-FD camera TX template ready: {name} bus={parser.bus} ready_count={self.controls_ready_count}")

  def monitor_fingerprint(self, can_parsers, canfd):
    # Keep observing after startup fingerprint registration has finished.
    # Reading seen_addresses does not register extra CAN validity checks.
    self._update_camera_scc_hint(can_parsers[Bus.cam], canfd)
    if self.controls_ready_count <= READY_COUNT_OK:
      if Params().get_bool("ControlsReady"):
        self.controls_ready_count += 1

      self.cp = can_parsers[Bus.pt]
      self.cp_cam = can_parsers[Bus.cam]
      self.cp_alt = can_parsers[Bus.alt] if Bus.alt in can_parsers else None

      def add_if_seen(parser, name, ignore_counter = False, freq = None):
        msg = parser.dbc.name_to_msg.get(name)
        if not msg:
          print(f"{name} not in DBC")
          return
        if msg.address not in parser.seen_addresses:
          return
        if msg.address in parser.addresses:
          return
        parser._add_message(name, freq, ignore_counter = ignore_counter)   # ← 이름으로 등록

      def add_and_cache(parser, name: str, attr: str, ignore_counter: bool = False, freq = None):
        add_if_seen(parser, name, ignore_counter, freq)
        if name in parser.vl:   # 등록 성공했을 때만
          setattr(self, attr, parser.vl[name])
          return True
        return False

      if self.controls_ready_count == 50:
        self.cp.controls_ready = self.cp_cam.controls_ready = True
        if self.cp_alt is not None:
          self.cp_alt.controls_ready = True
      elif self.controls_ready_count == 100:
        self.cp.enable_capture = self.cp_cam.enable_capture = False
        if self.cp_alt is not None:
          self.cp_alt.enable_capture = False
      elif self.controls_ready_count == 101:
        print("cp_cam.seen_addresses =", self.cp_cam.seen_addresses)
      elif self.controls_ready_count == 102:
        print("cp.seen_addresses =", self.cp.seen_addresses)
      elif self.controls_ready_count == 103:
        if self.cp_alt is not None:
          print("cp_alt.seen_addresses =", self.cp_alt.seen_addresses)
        else:
          print("cp_alt.seen_addresses = None")
      if not canfd:
        if self.controls_ready_count == 104:
          if not add_and_cache(self.cp_cam, "FCA11", "fca11"):
            add_and_cache(self.cp, "FCA11", "fca11")
          add_and_cache(self.cp_cam, "LKAS11", "lkas11")
          add_and_cache(self.cp, "CLU11", "clu11")
        elif self.controls_ready_count == 105:
          cp_cruise = self.cp_cam if self.CP.flags & HyundaiFlags.CAMERA_SCC else self.cp
          scc_messages_expected = not self.CP.openpilotLongitudinalControl or self.CP.flags & HyundaiFlags.CAMERA_SCC
          if scc_messages_expected:
            add_and_cache(cp_cruise, "SCC11", "scc11")
            add_and_cache(cp_cruise, "SCC12", "scc12")
            # SCC13/SCC14는 TX 템플릿 복사용이라 끊겨도 canValid에 영향을 주면 안 됨
            # (nan = ignore_alive, EMS21과 동일 방식). 5Hz인 SCC13은 약 2초 끊김만으로 canError 발생했음
            add_and_cache(cp_cruise, "SCC13", "scc13", freq=math.nan)
            add_and_cache(cp_cruise, "SCC14", "scc14", freq=math.nan)
      else: # canfd
        if self.controls_ready_count == 120:
          cp_cruise = self.cp_cam if self.CP.flags & HyundaiFlags.CANFD_CAMERA_SCC else self.cp
          add_and_cache(cp_cruise, "SCC_CONTROL", "scc_control")
        elif self.controls_ready_count == 121:
          add_and_cache(self.cp, "TCS", "tcs")
          add_and_cache(self.cp, "MDPS", "mdps")
        elif self.controls_ready_count == 123:
          if self.canfd_wrapped_navi:
            add_and_cache(self.cp, CANFD_HDA_INFO_MSG, "hda_info_4a3")
            add_and_cache(self.cp, CANFD_NAVI_POSITION_MSG, "navi_position_4b4")
            add_and_cache(self.cp, CANFD_NAVI_PROFILE_MSG, "navi_profile_4be")
            add_and_cache(self.cp, CANFD_NAVI_SEGMENT_MSG, "navi_curve_segment_099")
            add_and_cache(self.cp, CANFD_NAVI_PROSHORT_MSG, "navi_proshort_094")
            add_and_cache(self.cp, CANFD_NAVI_RAMP_MSG, "navi_ramp_098")
            add_and_cache(self.cp, CANFD_NAVI_STUB_MSG, "navi_stub_09a")
            add_and_cache(self.cp, CANFD_NAVI_TBT_MSG, "navi_tbt_2a3")
            if self.cp_alt is not None:
              add_and_cache(self.cp_alt, CANFD_NAVI_STATUS_MSG, "navi_status_380")
          else:
            add_and_cache(self.cp, self.hda_info_msg, "hda_info_4a3")
            add_and_cache(self.cp, self.navi_position_msg, "navi_position_4b4")
            add_and_cache(self.cp, self.navi_segment_msg, "navi_segment_4b9")
            add_and_cache(self.cp, self.navi_profile_msg, "navi_profile_4be")
            if self.canfd_ev4_navi:
              if self.cp_alt is not None:
                add_and_cache(self.cp_alt, CANFD_NAVI_STATUS_MSG, "navi_status_380")
              add_and_cache(self.cp, CANFD_NAVI_PROSHORT_MSG, "navi_proshort_094")
              add_and_cache(self.cp, CANFD_NAVI_RAMP_MSG, "navi_ramp_098")
              add_and_cache(self.cp, CANFD_NAVI_STUB_MSG, "navi_stub_09a")
              add_and_cache(self.cp, CANFD_NAVI_TBT_MSG, "navi_tbt_2a3")
            else:
              add_and_cache(self.cp, LEGACY_NAVI_SEGMENT_4B5_MSG, "navi_segment_4b5")
              add_and_cache(self.cp, LEGACY_NAVI_POSITION_4DE_MSG, "navi_position_4de")
              add_and_cache(self.cp, LEGACY_NAVI_PROSHORT_MSG, "navi_proshort_094")
              add_and_cache(self.cp, LEGACY_NAVI_PROSHORT_4B7_MSG, "navi_proshort_4b7")
              add_and_cache(self.cp, LEGACY_NAVI_RAMP_4B0_MSG, "navi_ramp_4b0")
              add_and_cache(self.cp, LEGACY_NAVI_STUB_MSG, "navi_stub_09a")
          add_and_cache(self.cp, LEGACY_NAVI_PROFILE_4B8_MSG, "navi_profile_4b8")
          add_and_cache(self.cp, "STEER_TOUCH_2AF", "steer_touch_2af")
        elif self.controls_ready_count == 124:
          add_and_cache(self.cp, self.cruise_btns_msg_canfd, "cruise_buttons_msg")
          if not add_and_cache(self.cp_cam, "CAM_0x362", "cam_0x362") and self.cp_alt is not None:
            add_and_cache(self.cp_alt, "CAM_0x362", "cam_0x362")
          if not add_and_cache(self.cp_alt, "CAM_0x2a4", "cam_0x2a4") and self.cp_cam is not None:
            add_and_cache(self.cp_cam, "CAM_0x2a4", "cam_0x2a4")
        elif self.controls_ready_count == 125:
          add_and_cache(self.cp, "MANUAL_SPEED_LIMIT_ASSIST", "manual_speed_limit_assist", ignore_counter = True)
          if self.gear_msg_canfd == "ACCELERATOR":
            add_and_cache(self.cp, "ACCELERATOR", "accelerator", ignore_counter = True)
          add_and_cache(self.cp, "BLINKERS", "blinkers")
          add_and_cache(self.cp, "BLINKERS_ALT", "blinkers_alt")
          # Turn-signal lever pulses (0.04-0.2 s per press, ~5 Hz) on the PT bus only: the alt bus carries an
          # unrelated 24-byte frame with the same 0x3C1 id (Ioniq 5 PE, 2026-09-19 drive).
          add_and_cache(self.cp, "BLINKER_STALKS", "blinker_stalks", ignore_counter=True)
          add_and_cache(self.cp, "DOORS_SEATBELTS", "doors_seatbelts")
          for parser in (self.cp, self.cp_cam):
            if add_and_cache(parser, "BLINDSPOTS_FRONT_CORNER_1", "blindspots_front_corner_1", ignore_counter=True):
              self.cp_bsm_front = parser
              break
          add_and_cache(self.cp, "BRAKE_LIGHT_412", "brake_light_412", ignore_counter=True)
          add_and_cache(self.cp, "IMU_01_10MS", "imu_01_10ms", ignore_counter=True)
        elif self.controls_ready_count == 126:
          add_and_cache(self.cp, "CRUISE_BUTTONS_ALT2", "cruise_buttons_alt2", ignore_counter = True)
          add_and_cache(self.cp, "TRAILER_STATUS", "trailer_status", ignore_counter = True)

    if canfd and self.CP.flags & HyundaiFlags.CANFD:
      self._discover_canfd_camera_tx_messages(can_parsers[Bus.cam])





  def update(self, can_parsers) -> structs.CarState:
    self.monitor_fingerprint(can_parsers, self.CP.flags & HyundaiFlags.CANFD)
    cp = can_parsers[Bus.pt]
    cp_cam = can_parsers[Bus.cam]
    cp_alt = can_parsers[Bus.alt] if Bus.alt in can_parsers else None

    if self.CP.flags & HyundaiFlags.CANFD:
      return self.update_canfd(can_parsers)

    ret = structs.CarState()
    cp_cruise = cp_cam if self.CP.flags & HyundaiFlags.CAMERA_SCC else cp
    self.is_metric = cp.vl["CLU11"]["CF_Clu_SPEED_UNIT"] == 0
    speed_conv = CV.KPH_TO_MS if self.is_metric else CV.MPH_TO_MS

    ret.doorOpen = any([cp.vl["CGW1"]["CF_Gway_DrvDrSw"], cp.vl["CGW1"]["CF_Gway_AstDrSw"],
                        cp.vl["CGW2"]["CF_Gway_RLDrSw"], cp.vl["CGW2"]["CF_Gway_RRDrSw"]])

    ret.seatbeltUnlatched = cp.vl["CGW1"]["CF_Gway_DrvSeatBeltSw"] == 0

    if cp.ts_nanos["EMS21"]["SCR_UREA_LEVEL"] > 0:
      ret.ureaGauge = float(np.clip(cp.vl["EMS21"]["SCR_UREA_LEVEL"] / 100.0, 0.0, 1.0))

    ret.wheelSpeeds = self.get_wheel_speeds(
      cp.vl["WHL_SPD11"]["WHL_SPD_FL"],
      cp.vl["WHL_SPD11"]["WHL_SPD_FR"],
      cp.vl["WHL_SPD11"]["WHL_SPD_RL"],
      cp.vl["WHL_SPD11"]["WHL_SPD_RR"],
    )
    ret.vEgoRaw = (ret.wheelSpeeds.fl + ret.wheelSpeeds.fr + ret.wheelSpeeds.rl + ret.wheelSpeeds.rr) / 4.
    ret.vEgo, ret.aEgo = self.update_speed_kf(ret.vEgoRaw)
    ret.standstill = ret.wheelSpeeds.fl <= STANDSTILL_THRESHOLD and ret.wheelSpeeds.rr <= STANDSTILL_THRESHOLD

    self.cluster_speed_counter += 1
    if self.cluster_speed_counter > CLUSTER_SAMPLE_RATE:
      self.cluster_speed = cp.vl["CLU15"]["CF_Clu_VehicleSpeed"]
      self.cluster_speed_counter = 0

      # Mimic how dash converts to imperial.
      # Sorento is the only platform where CF_Clu_VehicleSpeed is already imperial when not is_metric
      # TODO: CGW_USM1->CF_Gway_DrLockSoundRValue may describe this
      if not self.is_metric and self.CP.carFingerprint not in (CAR.KIA_SORENTO,):
        self.cluster_speed = math.floor(self.cluster_speed * CV.KPH_TO_MPH + CV.KPH_TO_MPH)

    #ret.vEgoCluster = self.cluster_speed * speed_conv

    ret.steeringAngleDeg = cp.vl["SAS11"]["SAS_Angle"]
    ret.steeringRateDeg = cp.vl["SAS11"]["SAS_Speed"]
    ret.yawRate = cp.vl["ESP12"]["YAW_RATE"]
    ret.leftBlinker, ret.rightBlinker = self.update_blinker_from_lamp(
      50, cp.vl["CGW1"]["CF_Gway_TurnSigLh"], cp.vl["CGW1"]["CF_Gway_TurnSigRh"])
    ret.steeringTorque = cp.vl["MDPS12"]["CR_Mdps_StrColTq"]
    ret.steeringTorqueEps = cp.vl["MDPS12"]["CR_Mdps_OutTq"]
    ret.steeringPressed = self.update_steering_pressed(abs(ret.steeringTorque) > self.params.STEER_THRESHOLD, 5)
    ret.steerFaultTemporary = cp.vl["MDPS12"]["CF_Mdps_ToiUnavail"] != 0 or cp.vl["MDPS12"]["CF_Mdps_ToiFlt"] != 0

    # cruise state
    if self.CP.openpilotLongitudinalControl:
      # These are not used for engage/disengage since openpilot keeps track of state using the buttons
      ret.cruiseState.available = self.main_enabled and self.controls_ready_count >= READY_COUNT_OK #cp.vl["TCS13"]["ACCEnable"] == 0
      ret.cruiseState.enabled = cp.vl["TCS13"]["ACC_REQ"] == 1
      ret.cruiseState.standstill = False
      ret.cruiseState.nonAdaptive = False
    elif not self.CP.flags & HyundaiFlags.CC_ONLY_CAR:
      self.main_enabled = ret.cruiseState.available = cp_cruise.vl["SCC11"]["MainMode_ACC"] == 1
      ret.cruiseState.enabled = cp_cruise.vl["SCC12"]["ACCMode"] != 0
      ret.cruiseState.standstill = cp_cruise.vl["SCC11"]["SCCInfoDisplay"] == 4.
      ret.cruiseState.nonAdaptive = cp_cruise.vl["SCC11"]["SCCInfoDisplay"] == 2.  # Shows 'Cruise Control' on dash
      ret.cruiseState.speed = cp_cruise.vl["SCC11"]["VSetDis"] * speed_conv

      ret.pcmCruiseGap = cp_cruise.vl["SCC11"]["TauGapSet"]

    if self.pedal_interceptor_params is not None:
      pedal_interceptor_params = self.pedal_interceptor_params
      self.pedal_interceptor_state.update(can_parsers[Bus.party], pedal_interceptor_params)
      message, signal = pedal_interceptor_params.cruise_ready
      address, bit = pedal_interceptor_params.cruise_enabled_bit
      payload = cp.dat.get(address, b"")
      ret.cruiseState.enabled = len(payload) == 8 and bool(int.from_bytes(payload, "little") & (1 << bit))
      cruise_valid = (cp.ts_nanos[message][signal] > 0 and len(payload) == 8 and
                      cp.message_states[address].valid(cp._last_update_nanos, False))
      self.pedal_interceptor_cruise_blocked = (not cruise_valid or bool(cp.vl[message][signal]) or ret.cruiseState.enabled)
      # OEM Cruise ready/engaged takes priority. Keep Carrot's independent
      # main-switch/controls-initialization gate as well.
      ret.cruiseState.available = ret.cruiseState.available and not self.pedal_interceptor_cruise_blocked
      message, signal = pedal_interceptor_params.cruise_speed
      ret.cruiseState.speed = cp.vl[message][signal] * speed_conv

    # TODO: Find brake pressure
    ret.brake = 0
    if not self.CP.flags & HyundaiFlags.CC_ONLY_CAR or self.pedal_interceptor_params is not None:
      ret.brakePressed = cp.vl["TCS13"]["DriverOverride"] == 2  # 2 includes regen braking by user on HEV/EV
      ret.brakeHoldActive = cp.vl["TCS15"]["AVH_LAMP"] == 2  # 0 OFF, 1 ERROR, 2 ACTIVE, 3 READY
      ret.parkingBrake = cp.vl["TCS13"]["PBRAKE_ACT"] == 1
      ret.espDisabled = cp.vl["TCS11"]["TCS_PAS"] == 1
      ret.espActive = cp.vl["TCS11"]["ABS_ACT"] == 1
      ret.accFaulted = cp.vl["TCS13"]["ACCEnable"] != 0  # 0 ACC CONTROL ENABLED, 1-3 ACC CONTROL DISABLED
      ret.brakeLights = bool(cp.vl["TCS13"]["BrakeLight"] or ret.brakePressed)

    if self.pedal_interceptor_state is not None:
      # ACCEnable describes a nonexistent SCC in this adapter. Brake/hold,
      # parking, ESP, main/READY and CAN health continue through Carrot's paths.
      ret.accFaulted = self.pedal_interceptor_state.faulted

    if self.CP.flags & (HyundaiFlags.HYBRID | HyundaiFlags.EV | HyundaiFlags.FCEV):
      if self.CP.flags & HyundaiFlags.FCEV:
        ret.gas = cp.vl["FCEV_ACCELERATOR"]["ACCELERATOR_PEDAL"] / 254.
      elif self.CP.flags & HyundaiFlags.HYBRID:
        ret.gas = cp.vl["E_EMS11"]["CR_Vcu_AccPedDep_Pos"] / 254.
      else:
        ret.gas = cp.vl["E_EMS11"]["Accel_Pedal_Pos"] / 254.
      ret.gasPressed = ret.gas > 0
    else:
      ret.gas = cp.vl["EMS12"]["PV_AV_CAN"] / 100.
      ret.gasPressed = bool(cp.vl["EMS16"]["CF_Ems_AclAct"])

    if self.pedal_interceptor_state is not None and self.pedal_interceptor_state.valid:
      ret.gasPressed = self.pedal_interceptor_state.gas_pressed

    # Gear Selection via Cluster - For those Kia/Hyundai which are not fully discovered, we can use the Cluster Indicator for Gear Selection,
    # as this seems to be standard over all cars, but is not the preferred method.
    if self.CP.flags & (HyundaiFlags.HYBRID | HyundaiFlags.EV):
      gear = cp.vl["ELECT_GEAR"]["Elect_Gear_Shifter"]
      ret.gearStep = cp.vl["ELECT_GEAR"]["Elect_Gear_Step"]
      if self.CP.carFingerprint == CAR.HYUNDAI_CASPER_EV:
        ret.gearStep = 0
    elif self.CP.flags & HyundaiFlags.FCEV:
      gear = cp.vl["EMS20"]["HYDROGEN_GEAR_SHIFTER"]
    elif self.CP.flags & HyundaiFlags.CLUSTER_GEARS:
      gear = cp.vl["CLU15"]["CF_Clu_Gear"]
      if self.CP.carFingerprint == CAR.KIA_K7:
        ret.gearStep = cp.vl["LVR11"]["CF_Lvr_GearInf"]
    elif self.CP.flags & HyundaiFlags.TCU_GEARS:
      gear = cp.vl["TCU12"]["CUR_GR"]
    else:
      gear = cp.vl["LVR12"]["CF_Lvr_Gear"]
      ret.gearStep = cp.vl["LVR11"]["CF_Lvr_GearInf"]

    if not self.CP.carFingerprint in (CAR.HYUNDAI_NEXO):
      ret.gearShifter = self.parse_gear_shifter(self.shifter_values.get(gear))
    else:
      gear = cp.vl["ELECT_GEAR"]["Elect_Gear_Shifter"]
      gear_disp = cp.vl["ELECT_GEAR"]

      gear_shifter = GearShifter.unknown

      if gear == 1546:  # Thank you for Neokii  # fix PolorBear 22.06.05
        gear_shifter = GearShifter.drive
      elif gear == 2314:
        gear_shifter = GearShifter.neutral
      elif gear == 2569:
        gear_shifter = GearShifter.park
      elif gear == 2566:
        gear_shifter = GearShifter.reverse

      if gear_shifter != GearShifter.unknown and self.gear_shifter != gear_shifter:
        self.gear_shifter = gear_shifter

      ret.gearShifter = self.gear_shifter

    if not self.CP.flags & HyundaiFlags.CC_ONLY_CAR and (not self.CP.openpilotLongitudinalControl or self.CP.flags & HyundaiFlags.CAMERA_SCC):
      aeb_src = "FCA11" if self.CP.flags & HyundaiFlags.USE_FCA.value else "SCC12"
      aeb_sig = "FCA_CmdAct" if self.CP.flags & HyundaiFlags.USE_FCA.value else "AEB_CmdAct"
      aeb_warning = cp_cruise.vl[aeb_src]["CF_VSM_Warn"] != 0
      scc_warning = cp_cruise.vl["SCC12"]["TakeOverReq"] == 1  # sometimes only SCC system shows an FCW
      aeb_braking = cp_cruise.vl[aeb_src]["CF_VSM_DecCmdAct"] != 0 or cp_cruise.vl[aeb_src][aeb_sig] != 0
      if self.CP.carFingerprint == CAR.HYUNDAI_CASPER_EV and aeb_src == "FCA11":
        fca_fault = cp_cruise.vl["FCA11"]["FCA_Failinfo"] != 0 or cp_cruise.vl["FCA11"]["FCA_Status"] == 3
        ret.stockSccFault = fca_fault
        if fca_fault:
          aeb_warning = False
          aeb_braking = False
      ret.stockFcw = (aeb_warning or scc_warning) and not aeb_braking
      ret.stockAeb = aeb_warning and aeb_braking

    if self.CP.enableBsm:
      ret.leftBlindspot = cp.vl["LCA11"]["CF_Lca_IndLeft"] != 0
      ret.rightBlindspot = cp.vl["LCA11"]["CF_Lca_IndRight"] != 0

    self.steer_state = cp.vl["MDPS12"]["CF_Mdps_ToiActive"]  # 0 NOT ACTIVE, 1 ACTIVE
    prev_cruise_buttons = self.cruise_buttons[-1]
    self.cruise_buttons.extend(self._get_legacy_cruise_buttons(cp))
    prev_main_buttons = self.main_buttons[-1]
    self.main_buttons.extend(self._get_legacy_main_buttons(cp))
    self.mdps12 = copy.copy(cp.vl["MDPS12"])

    ret.buttonEvents = [*create_button_events(self.cruise_buttons[-1], prev_cruise_buttons, BUTTONS_DICT),
                        *create_button_events(self.main_buttons[-1], prev_main_buttons, {1: ButtonType.mainCruise})]


    if not self.CP.flags & HyundaiFlags.CC_ONLY_CAR:
      tpms_unit = cp.vl["TPMS11"]["UNIT"] * 0.725 if int(cp.vl["TPMS11"]["UNIT"]) > 0 else 1.
      ret.tpms.fl = tpms_unit * cp.vl["TPMS11"]["PRESSURE_FL"]
      ret.tpms.fr = tpms_unit * cp.vl["TPMS11"]["PRESSURE_FR"]
      ret.tpms.rl = tpms_unit * cp.vl["TPMS11"]["PRESSURE_RL"]
      ret.tpms.rr = tpms_unit * cp.vl["TPMS11"]["PRESSURE_RR"]

    cluSpeed = cp.vl["CLU11"]["CF_Clu_Vanz"]
    decimal = cp.vl["CLU11"]["CF_Clu_VanzDecimal"]
    if 0. < decimal < 0.5:
      cluSpeed += decimal

    ret.vEgoCluster = cluSpeed * speed_conv
    vEgoClu, aEgoClu = self.update_clu_speed_kf(ret.vEgoCluster)
    ret.vCluRatio = (ret.vEgo / vEgoClu) if (vEgoClu > 3. and ret.vEgo > 3.) else 1.0

    if self.CP.extFlags & HyundaiExtFlags.NAVI_CLUSTER.value:
      speedLimit = cp.vl["Navi_HU"]["SpeedLim_Nav_Clu"]
      speedLimitCam = cp.vl["Navi_HU"]["SpeedLim_Nav_Cam"]
      ret.speedLimit = speedLimit if speedLimit < 255 and speedLimitCam == 1 else 0
      speed_limit_cam = speedLimitCam == 1
    else:
      ret.speedLimit = 0
      ret.speedLimitDistance = 0
      speed_limit_cam = False

    self.update_speed_limit(ret, speed_limit_cam)

    if prev_main_buttons == 0 and self.main_buttons[-1] != 0:
      self.main_enabled = not self.main_enabled

    ret.vehicleGps = self.vehicle_gps.update(cp, ret.vEgoRaw, ret.gearShifter == GearShifter.reverse)
    return ret

  @staticmethod
  def _vehicle_speed_camera_distance_time(raw_value):
    return min(200, max(10, raw_value)) / 10.0

  @staticmethod
  def _vehicle_navi_can_control_mode(raw_value):
    return min(3, max(0, raw_value))

  def _vehicle_navi_camera_status_lead_time(self):
    # Virtual camera endpoint behind a fresh warning, in seconds of the warning speed (km/h -> m).
    if getattr(self, "canfd_ev4_navi", False):
      return max(self.vehicleSpeedCameraDistanceTime, VEHICLE_NAVI_EV4_CAMERA_WARNING_LEAD_S)
    return self.vehicleSpeedCameraDistanceTime

  def _update_vehicle_speed_camera_params(self):
    self.vehicleSpeedCameraParamsCounter += 1
    if self.vehicleSpeedCameraParamsCounter < VEHICLE_SPEED_CAMERA_PARAM_UPDATE_FRAMES:
      return False

    self.vehicleSpeedCameraParamsCounter = 0
    distance_time_tenths = self.op_params.get_int("VehicleSpeedCameraDistanceTime")
    distance_time = self._vehicle_speed_camera_distance_time(distance_time_tenths)
    changed = distance_time != self.vehicleSpeedCameraDistanceTime
    self.vehicleSpeedCameraDistanceTime = distance_time
    if changed and self.vehicleNaviCameraStatusTarget is not None:
      self.vehicleNaviCameraStatusTarget = self.totalDistance + self.vehicleNaviCameraStatusSpeed * self._vehicle_navi_camera_status_lead_time()
    vehicle_navi_can_control = self._vehicle_navi_can_control_mode(self.op_params.get_int("VehicleNaviCanControl"))
    if vehicle_navi_can_control != self.vehicleNaviCanControl:
      self.vehicleNaviCanControl = vehicle_navi_can_control
      self.ev4DeferredBumps = []
      if not vehicle_navi_can_control:
        self._clear_vehicle_navi_events()
        self._clear_vehicle_navi_speed_zone()
      elif vehicle_navi_can_control >= 2:
        self._clear_vehicle_navi_route_filtered_events()
    vehicle_navi_school_zone_control = self.op_params.get_bool("VehicleNaviSchoolZoneControl")
    if vehicle_navi_school_zone_control != self.vehicleNaviSchoolZoneControl:
      self.vehicleNaviSchoolZoneControl = vehicle_navi_school_zone_control
      if not vehicle_navi_school_zone_control:
        self._clear_vehicle_navi_school_zone()
    self._read_vehicle_navi_curve_params()
    self._read_speedcam_params()
    return changed

  def _read_op_int(self, key, default):
    try:
      return self.op_params.get_int(key)
    except (KeyError, AssertionError, TypeError, ValueError):
      return default

  def _read_op_bool(self, key, default):
    try:
      return bool(self.op_params.get_bool(key))
    except (KeyError, AssertionError, TypeError, ValueError):
      return default

  def _read_vehicle_navi_curve_params(self):
    raw_factor = self._read_op_int("VehicleNaviCurveSpeedFactor", 100)
    if raw_factor <= 0:
      raw_factor = 100
    raw_lower = self._read_op_int("AutoCurveSpeedLowerLimit", 30)
    if raw_lower <= 0:
      raw_lower = 30
    raw_decel = self._read_op_int("AutoNaviSpeedDecelRate", 120)
    if raw_decel <= 0:
      raw_decel = 120
    raw_ctrl_end = self._read_op_int("VehicleNaviCurveCtrlEnd", 3)
    self.vehicleNaviCurveSpeedFactor = min(3.0, max(0.5, raw_factor * 0.01))
    self.vehicleNaviCurveLowerLimit = max(5.0, float(raw_lower))
    self.vehicleNaviCurveDecelRate = max(0.01, raw_decel * 0.01)
    self.vehicleNaviCurveControlEnd = max(0.0, float(raw_ctrl_end))
    self.vehicleNaviRampCurveControl = self._read_op_bool("VehicleNaviRampCurveControl", True)

  def _read_speedcam_params(self):
    # AutoNaviSpeedCtrlMode 3 (+mobile cameras) also decelerates for stock mobile zones (0x4BE kind 3).
    self.speedcamMobileZoneDecel = self.op_params.get_int("AutoNaviSpeedCtrlMode") >= 3
    # Deceleration cancel request (+ / gas tap): one master toggle with a toggle per kind in its details.
    cancel = self.op_params.get_bool("VehicleNaviDecelCancel")
    self.speedcamSkipBox = cancel and self.op_params.get_bool("VehicleNaviDecelCancelBox")
    self.speedcamSkipMobileZone = cancel and self.op_params.get_bool("VehicleNaviDecelCancelMobileZone")
    self.speedcamCancelBump = cancel and self.op_params.get_bool("VehicleNaviDecelCancelBump")
    self.speedcamSkipUnknown = cancel and self.op_params.get_bool("VehicleNaviDecelCancelUnknown")
    self.speedcam_policy.early_lead = cancel and self.op_params.get_bool("VehicleNaviDecelCancelEarlyWarning")
    # carrot_serv's stock-navigation bump source, mirrored to tell when a bump is actually decelerating.
    self.speedcamBumpDecel = self.op_params.get_int("AutoNaviSpeedCtrlMode") >= 2
    self.speedcamBumpSpeed = float(self.op_params.get_int("AutoNaviSpeedBumpSpeed"))
    self.speedcamBumpTime = float(self.op_params.get_int("AutoNaviSpeedBumpTime"))
    self.speedcamBumpEndDistance = min(5000, max(0, self.op_params.get_int("AutoNaviSpeedBumpEndDistance"))) * 0.01
    self.speedcamDecelRate = self.op_params.get_int("AutoNaviSpeedDecelRate") * 0.01
    self.speedcamSectionAvgControl = self.op_params.get_bool("VehicleNaviSectionAvgControl")
    # The existing section cap is limit x AutoNaviSpeedSafetyFactor (carrot_serv); unlock only above it.
    self.speedcamSafetyFactor = self.op_params.get_int("AutoNaviSpeedSafetyFactor") * 0.01
    self.speedcamLongPressFrames = self.op_params.get_int("CruiseButtonLongDelay")  # cruise.py long press

  def _update_speedcam_decel_long_press(self):
    """True once when cruise - has been held past cruise.py's long-press threshold (the -10 step)."""
    if self.cruise_buttons[-1] != Buttons.SET_DECEL:
      self.speedcam_decel_count = 0
      return False
    self.speedcam_decel_count += 1
    return self.speedcam_decel_count == self.speedcamLongPressFrames + 1

  def _update_speedcam_gas_tok(self, gas_pressed):
    """Mirror cruise.py's gas tap: pressed for fewer than SPEEDCAM_GAS_TOK_FRAMES, reported on release."""
    if gas_pressed:
      self.speedcam_gas_count += 1
      return False
    gas_tok = 0 < self.speedcam_gas_count < SPEEDCAM_GAS_TOK_FRAMES
    self.speedcam_gas_count = 0
    return gas_tok

  def _apply_speedcam_policy(self, ret, speed_limit_cam, warning_active, warning_speed, accel_rising, gas_tok=False):
    """Suppress a stock camera warning for ignored mobile zones or a +-button / gas-tap skip."""
    self.speedcam_gas_tok_consumed = False
    self.speedcam_input_consumed = False
    if self.canfd_wrapped_navi or not self.vehicleNaviCanControl:
      self.speedcam_policy.reset_warning()
      return speed_limit_cam
    # Only while engaged: otherwise + and a gas tap keep their resume/engage roles.
    can_skip = self.speedcam_engaged and ret.vEgo > SPEEDCAM_SKIP_MIN_SPEED
    suppress, consume = self.speedcam_policy.update(
      warning_active, int(round(warning_speed)), self.totalDistance, can_skip and (accel_rising or gas_tok),
      self.speedcamMobileZoneDecel, self.speedcamSkipBox, self.speedcamSkipMobileZone,
      # inside a section its cameras are the section's: + stays the section unlock
      self.speedcamSkipUnknown and not getattr(ret, "vehicleNaviSectionActive", False))
    if consume:
      self._consume_speedcam_input(accel_rising, gas_tok)
    return False if suppress else speed_limit_cam

  def _speedcam_bump_target_kph(self, distance):
    """carrot_serv.calculate_current_speed for the bump source (cluster km/h)."""
    safe = self.speedcamBumpSpeed / 3.6
    decel_dist = distance - safe * self.speedcamBumpTime
    if decel_dist <= 0:
      return self.speedcamBumpSpeed
    return max(self.speedcamBumpSpeed, min(250.0, math.sqrt(safe ** 2 + 2 * self.speedcamDecelRate * decel_dist) * 3.6))

  def _apply_speedcam_bump_cancel(self, ret, accel_rising, gas_tok):
    """Deceleration cancel request for stock-navigation speed bumps: while the nearest bump is
    actually slowing the car (its target below the set speed), + or a gas tap cancels that bump."""
    if self.canfd_wrapped_navi or not self.vehicleNaviCanControl:
      return
    live = [event for event in self.vehicleNaviEvents
            if event["type"] == "bump" and event["target"] > self.totalDistance and not event.get("cancelled")]
    if self._is_alt_legacy_navi_arch():
      v_ego = float(getattr(ret, "vEgo", 0.0))
      speed_limit = float(getattr(ret, "speedLimit", 0.0))
      on_controlled_access_road = self._vehicle_navi_is_controlled_access_road()
      live = [event for event in live
              if self._gv80_bump_event_allowed(event, v_ego, on_controlled_access_road, speed_limit)]
    ret.speedBumpDistance = live[0]["target"] - self.totalDistance if live else 0.0
    if (not live or not self.speedcamCancelBump or not self.speedcamBumpDecel or self.speedcam_input_consumed or
        not (accel_rising or gas_tok) or not self.speedcam_engaged or ret.vEgo <= SPEEDCAM_SKIP_MIN_SPEED):
      return
    distance = ret.speedBumpDistance
    if distance <= self.speedcamBumpEndDistance or self._speedcam_bump_target_kph(distance) >= self.speedcam_v_cruise:
      return  # carrot_serv is not slowing for this bump: + and the gas tap keep their roles
    live[0]["cancelled"] = True
    ret.speedBumpDistance = live[1]["target"] - self.totalDistance if len(live) > 1 else 0.0
    self._consume_speedcam_input(accel_rising, gas_tok)

  def _consume_speedcam_input(self, accel_rising, gas_tok):
    # The input spent on a camera skip or section unlock must not also raise the set speed (+1 / gas tap +10).
    self.speedcam_input_consumed = True
    self.speedcam_accel_swallow = accel_rising
    self.speedcam_gas_tok_consumed = gas_tok and not accel_rising

  def _apply_section_average(self, ret, accel_rising, gas_tok, decel_long_press):
    """Always-on flexible section-average speed control.

    Target running average is the safety-factored limit (section_speed * speedcamSafetyFactor,
    cluster speed). Time banked below that target is spent automatically up to the cruise set
    speed while preserving spot deceleration for start, intermediate, and end cameras.
    """
    self.speedcam_time += DT_CTRL
    if ret.vEgo > 3.0 and 0.5 < ret.vCluRatio < 1.2:
      self.section_clu_ratio = ret.vCluRatio
    cached_clu_ratio = getattr(self, "section_clu_ratio", 0.0)
    clu_ratio = (cached_clu_ratio if cached_clu_ratio > 0.5
                 else (ret.vCluRatio if ret.vCluRatio > 0.5 else 1.0))

    active = (self.speedcamSectionAvgControl and self.vehicleNaviCanControl and
              ret.vehicleNaviSectionActive and ret.vehicleNaviSpeed > 0)
    section_speed = int(round(ret.vehicleNaviSpeed)) if active else 0
    safety_factor = max(self.speedcamSafetyFactor, 0.5)
    target_ego_kph = section_speed * safety_factor * clu_ratio if active else 0.0

    section = self.section_average
    section.update(active, target_ego_kph, self.speedcam_time, self.totalDistance,
                   section_key=section_speed, auto_unlock=True)
    if not active:
      return

    ev4_sec = getattr(self, "ev4Section", None)
    ev4_rem = None
    if ev4_sec is not None and ev4_sec.get("entered") and ev4_sec.get("end", 0.0) > self.totalDistance:
      ev4_rem = ev4_sec["end"] - self.totalDistance

    allowance_ego = section.allowance_kph(self.speedcam_time, self.totalDistance, remaining_distance=ev4_rem)
    if allowance_ego > 0.0:
      desired_cluster_kph = allowance_ego / clu_ratio
      if 0.0 < self.speedcam_v_cruise < 250.0:
        desired_cluster_kph = min(desired_cluster_kph, self.speedcam_v_cruise)
      navi_speed = desired_cluster_kph / safety_factor
      if navi_speed > section_speed:
        ret.vehicleNaviSpeed = navi_speed

    # Preserve spot deceleration for start, intermediate, and end cameras so cameras are passed
    # at limit * safety_factor while allowing flexible speed inside the section.
    ret_speed_limit = float(getattr(ret, "speedLimit", 0.0))
    other_camera_active = (ret_speed_limit > 0 and abs(ret_speed_limit - section_speed) >= 1.0 and
                           ret.speedLimitDistance > 0.0)
    if not other_camera_active:
      ahead = [event["target"] - self.totalDistance for event in self.vehicleNaviEvents
               if event["type"] == "camera" and event["speed"] == section_speed and event["target"] > self.totalDistance]
      if ev4_rem is not None and ev4_rem <= EV4_SECTION_END_CAMERA_APPROACH_M:
        ahead.append(ev4_rem)
      if self.canfd_ev4_navi:
        if ahead:
          best = min(ahead)
          if ret.speedLimitDistance <= 0.0 or best < ret.speedLimitDistance:
            ret.speedLimitDistance = best
          if ret_speed_limit <= 0.0 and hasattr(ret, "speedLimit"):
            ret.speedLimit = section_speed
      else:
        ret.speedLimitDistance = min(ahead) if ahead else 0.0

  def _swallow_speedcam_accel(self, button_events):
    if not self.speedcam_accel_swallow:
      return button_events
    kept = []
    for event in button_events:
      if event.type == ButtonType.accelCruise:
        if not event.pressed:
          self.speedcam_accel_swallow = False
        continue
      kept.append(event)
    return kept

  def _update_blinker_stalks(self, ret):
    """Turn-signal lever (BLINKER_STALKS): presses (rising edges) into carState.*BlinkerStalkCount, position into blinkerLever."""
    if self.blinker_stalks is not None:
      left_stalk, right_stalk = bool(self.blinker_stalks["LEFT_BLINKER"]), bool(self.blinker_stalks["RIGHT_BLINKER"])
      if left_stalk and not self.left_stalk_prev:
        self.left_blinker_stalk_count = (self.left_blinker_stalk_count + 1) % 256
      if right_stalk and not self.right_stalk_prev:
        self.right_blinker_stalk_count = (self.right_blinker_stalk_count + 1) % 256
      self.left_stalk_prev, self.right_stalk_prev = left_stalk, right_stalk
      # *_TAP is set only in the one-touch detent; a latch passes through it for ~0.1 s (2026-10-04 lever test)
      tap = self.blinker_stalks["LEFT_BLINKER_TAP"] or self.blinker_stalks["RIGHT_BLINKER_TAP"]
      ret.blinkerLever = 1 if tap else 2 if (left_stalk or right_stalk) else 0
    ret.leftBlinkerStalkCount = self.left_blinker_stalk_count
    ret.rightBlinkerStalkCount = self.right_blinker_stalk_count

  def _hold_speedcam_decel(self, button_events, decel_long_press):
    """Always-on flexible section mode does not intercept cruise -; pass all events straight to cruise.py."""
    self.speedcam_decel_hold = False
    self.speedcam_decel_long_fired = False
    return button_events

  def _clear_vehicle_navi_events(self, *, keep_entered_section=False):
    self.vehicleNaviEvents = []
    self.ev4DeferredBumps = []
    ev4_section = getattr(self, "ev4Section", None)
    if not (keep_entered_section and ev4_section is not None and ev4_section.get("entered")):
      self.ev4Section = None
      self.ev4SectionMismatchNanos = None
    self.ev4NextSection = None
    self.vehicleNaviCameraTarget = None
    self.vehicleNaviCameraStatusEvent = None
    self.speedcam_policy.clear()
    if hasattr(self, "vehicleNaviGv80FarBumpTargets"):
      self.vehicleNaviGv80FarBumpTargets.clear()

  def _clear_vehicle_navi_curves(self):
    self.vehicleNaviCurves = []
    self.vehicleNaviRampCurves = []
    self.vehicleNaviJunctions = []
    self.vehicleNaviExitPoints = []
    self.vehicleNaviPassedExit = None
    self.vehicleNaviRampHoldSide = 0
    self.vehicleNaviRampHoldUntilNanos = 0
    self.vehicleNaviRampHoldTbtPosition = None
    self.vehicleNaviRampHoldTbtAnchor = None
    self.vehicleNaviRampHandoff = None
    self.vehicleNaviTbtExitNearOdom = None

  @staticmethod
  def _decode_hyundai_navi_curvature(value):
    """Decode Hyundai CAN-FD PROSHORT ptype=1 10-bit radius code: R ~= 3.8 * |v0 - 511| m (+left / -right)."""
    value = int(value)
    if not 0 <= value < 1023 or value == 511:
      return None
    coded = value - 511
    radius = abs(coded) * VEHICLE_NAVI_CURVE_RADIUS_SCALE
    return (1.0 / radius) if coded > 0 else (-1.0 / radius)

  @staticmethod
  def _decode_vehicle_navi_curve(values):
    if int(values.get("PROSHORT_PROFILE_TYPE", 0)) != 1:
      return None
    offset = int(values.get("PROSHORT_OFFSET", 8191))
    path_index = int(values.get("PROSHORT_PATH_INDEX", 63))
    distance = int(values.get("PROSHORT_DISTANCE", 1023))
    raw_curvature = int(values.get("PROSHORT_VALUE_0", 1023))
    if not 0 <= offset <= VEHICLE_NAVI_CURVE_MAX_DISTANCE or path_index in (0, 63):
      return None
    curvature = CarState._decode_hyundai_navi_curvature(raw_curvature)
    if curvature is None:
      return None
    return {
      "offset": offset,
      "path_index": path_index,
      "span": distance * VEHICLE_NAVI_CURVE_DISTANCE_FACTOR if 0 <= distance < 1023 else 0.0,
      "curvature": curvature,
      "raw_curvature": raw_curvature,
    }

  @staticmethod
  def _vehicle_navi_curve_reference_speed(curvature):
    abs_curv = abs(curvature)
    if abs_curv < 1e-7:
      return 250.0
    bp = VEHICLE_NAVI_CURVE_LOOKUP_BP
    vals = VEHICLE_NAVI_CURVE_LOOKUP_VALS
    if abs_curv >= bp[-1]:
      return vals[-1]
    for i in range(1, len(bp)):
      if abs_curv <= bp[i]:
        t = (abs_curv - bp[i - 1]) / (bp[i] - bp[i - 1])
        speed = vals[i - 1] + t * (vals[i] - vals[i - 1])
        return min(250.0, max(5.0, speed))
    return min(250.0, max(5.0, vals[-1]))

  def _add_vehicle_navi_curve(self, target_list, curve, *, is_ramp=False):
    target = self.totalDistance + curve["offset"]
    reference_speed = self._vehicle_navi_curve_reference_speed(curve["curvature"])
    # Straight / ultra-gentle highway samples (R >= 800 m, ref >= 150 km/h) never constrain speed;
    # storing them clogged the 64-slot buffer and evicted distant IC/JC loop ramps on arrival (000003a8 Dunnae IC).
    if reference_speed >= VEHICLE_NAVI_CURVE_MAX_STORED_SPEED:
      return
    # Ignore isolated sub-10 m turn-node discontinuities on main road, while keeping dense 10 m (dist=5) ramp samples on 0x098.
    short_spot = not is_ramp and 0.0 < curve["span"] < VEHICLE_NAVI_CURVE_SHORT_SPOT_MAX_DISTANCE
    if short_spot and reference_speed <= VEHICLE_NAVI_CURVE_SHORT_SPOT_MAX_SPEED:
      return
    nearest = min(target_list, key=lambda item: abs(item["target"] - target), default=None)
    if nearest is not None and abs(nearest["target"] - target) <= 2.0:
      nearest.update(target=target, span=curve["span"], curvature=curve["curvature"], speed=reference_speed)
    else:
      target_list.append({
        "target": target,
        "span": curve["span"],
        "curvature": curve["curvature"],
        "speed": reference_speed,
      })
    target_list.sort(key=lambda item: item["target"])
    while len(target_list) > VEHICLE_NAVI_MAX_CURVES:
      # Evict the gentlest (highest reference speed, farthest on ties) entry so sharp upcoming ramps are never dropped.
      drop_idx = max(range(len(target_list)), key=lambda i: (target_list[i]["speed"], target_list[i]["target"]))
      target_list.pop(drop_idx)

  @staticmethod
  def _decode_vehicle_navi_junction_zone(values):
    if int(values.get("PROSHORT_PROFILE_TYPE", 31)) != 16:
      return None
    v0 = int(values.get("PROSHORT_VALUE_0", 1023))
    if v0 not in (1, 2):
      return None
    offset = int(values.get("PROSHORT_OFFSET", 8191))
    if not 0 <= offset <= VEHICLE_NAVI_JUNCTION_MAX_DISTANCE:
      return None
    distance = int(values.get("PROSHORT_DISTANCE", 0))
    v1 = int(values.get("PROSHORT_VALUE_1", 0))
    return {
      "offset": offset,
      "path_index": int(values.get("PROSHORT_PATH_INDEX", 63)),
      "type": v0,
      "length": float(max(0, distance)) if 0 <= distance < 1023 else 0.0,
      "lane": (v1 >> 1) if 0 <= v1 < 1023 and (v1 >> 1) <= 255 else 0,
      "side": 0,
      "source": "taper",
    }

  @staticmethod
  def _decode_vehicle_navi_stub(values):
    offset = int(values.get("STUB_OFFSET", 8191))
    if not 0 <= offset <= VEHICLE_NAVI_JUNCTION_MAX_DISTANCE:
      return None
    btype = int(values.get("STUB_BRANCH_TYPE", 0xff))
    if btype not in (VEHICLE_NAVI_STUB_EXIT_BRANCH_TYPE, VEHICLE_NAVI_STUB_MERGE_BRANCH_TYPE):
      return None
    path_index = int(values.get("STUB_PATH_INDEX", 63))
    if path_index in (0, 63):
      return None
    turn_angle = float(values.get("STUB_TURN_ANGLE", 0.0))
    jtype = 1 if btype == VEHICLE_NAVI_STUB_EXIT_BRANCH_TYPE else 2
    if turn_angle > 0.0:
      side = 2
    elif turn_angle < 0.0:
      side = 1
    else:
      side = 0
    return {
      "offset": offset,
      "path_index": path_index,
      "type": jtype,
      "length": 0.0,
      "lane": 0,
      "side": side,
      "source": "stub",
    }

  def _record_vehicle_navi_exit_point(self, junction):
    # Keep raw exit branch points (stubs) and exit tapers with their own positions. The merged junction list
    # below folds a stub into a nearby taper and drops the branch position, so the earlier-exit lane-change
    # guard could not tell where an earlier exit actually leaves (Manjong JCT).
    if junction["type"] != 1:
      return
    source = 1 if junction["source"] == "stub" else 2
    position = self.totalDistance + junction["offset"]
    if not hasattr(self, "vehicleNaviExitPoints"):
      self.vehicleNaviExitPoints = []
    for point in self.vehicleNaviExitPoints:
      if point["source"] == source and abs(point["position"] - position) < 60.0:
        point["position"] = position
        point["length"] = junction["length"]
        if junction["side"] in (1, 2):
          point["side"] = junction["side"]
        return
    self.vehicleNaviExitPoints.append({"source": source, "side": junction["side"], "position": position,
                                       "length": junction["length"]})
    self.vehicleNaviExitPoints.sort(key=lambda item: item["position"])
    del self.vehicleNaviExitPoints[VEHICLE_NAVI_MAX_JUNCTIONS:]

  def _add_vehicle_navi_junction(self, junction):
    self._record_vehicle_navi_exit_point(junction)
    target = self.totalDistance + junction["offset"]
    length = junction["length"]
    end = target + max(30.0 if junction["source"] == "stub" else 0.0, length)
    jtype = junction["type"]
    if junction["source"] == "stub":
      nearby_tapers = [j for j in self.vehicleNaviJunctions
                       if j["type"] == jtype and j["source"] == "taper" and abs(j["start"] - target) <= 350.0]
      if nearby_tapers:
        nearest_taper = min(nearby_tapers, key=lambda j: abs(j["start"] - target))
        if junction["side"] in (1, 2):
          nearest_taper["side"] = junction["side"]
        return
      nearby_stubs = [j for j in self.vehicleNaviJunctions
                      if j["type"] == jtype and j["source"] == "stub" and abs(j["start"] - target) <= 50.0]
      if nearby_stubs:
        nearby_stubs[0].update(start=target, end=end, side=junction["side"] or nearby_stubs[0]["side"])
        return
    else:
      nearby_stubs = [j for j in self.vehicleNaviJunctions
                      if j["type"] == jtype and j["source"] == "stub" and abs(j["start"] - target) <= 350.0]
      inherited_side = next((j["side"] for j in sorted(nearby_stubs, key=lambda item: abs(item["start"] - target))
                             if j["side"] in (1, 2)), 0)
      if nearby_stubs:
        stub_set = set(map(id, nearby_stubs))
        self.vehicleNaviJunctions = [j for j in self.vehicleNaviJunctions if id(j) not in stub_set]
      nearby_tapers = [j for j in self.vehicleNaviJunctions
                       if j["type"] == jtype and j["source"] == "taper" and abs(j["start"] - target) <= 50.0]
      if nearby_tapers:
        nearby_tapers[0].update(
          start=target,
          end=max(nearby_tapers[0]["end"], end),
          lane=junction["lane"] or nearby_tapers[0]["lane"],
          side=inherited_side or nearby_tapers[0]["side"],
        )
        return
      junction = {**junction, "side": inherited_side or junction["side"]}

    self.vehicleNaviJunctions.append({
      "start": target,
      "end": end,
      "type": jtype,
      "side": junction["side"],
      "lane": junction["lane"],
      "source": junction["source"],
    })
    self.vehicleNaviJunctions.sort(key=lambda item: item["start"])
    del self.vehicleNaviJunctions[VEHICLE_NAVI_MAX_JUNCTIONS:]

  def _apply_vehicle_navi_curve_segment(self, segment, timestamp):
    self.vehicleNaviCurveSegmentTimestamp = timestamp
    route = segment["calculated_route"]
    path_index = segment["path_index"]
    if path_index in (0, 63) and route in (0, 1):
      route = 3
    if route == 1:
      if self.vehicleNaviCurveRouteState != 1 or self.vehicleNaviCurvePathIndex != path_index:
        self._clear_vehicle_navi_curves()
      self.vehicleNaviCurveRouteState = 1
      self.vehicleNaviCurveRouteActive = True
      self.vehicleNaviCurvePathIndex = path_index
    elif route == 0:
      if self.vehicleNaviCurveRouteState != 0 or self.vehicleNaviCurvePathIndex != path_index:
        self._clear_vehicle_navi_curves()
      self.vehicleNaviCurveRouteState = 0
      self.vehicleNaviCurveRouteActive = False
      self.vehicleNaviCurvePathIndex = path_index
    elif route == 2:
      promoted = self._vehicle_navi_ramp_curves_for_taken_exit(timestamp)
      self.vehicleNaviRouteResetTimestamp = timestamp
      self.vehicleNaviCurveRouteState = 2
      self.vehicleNaviCurveRouteActive = False
      self.vehicleNaviCurvePathIndex = None
      self._clear_vehicle_navi_curves()
      if promoted:
        self.vehicleNaviPromotedCurves = promoted
        self.vehicleNaviPromotedAt = (timestamp, self.totalDistance)
    else:
      self.vehicleNaviRouteResetTimestamp = timestamp
      self.vehicleNaviCurveRouteState = 3
      self.vehicleNaviCurveRouteActive = False
      self.vehicleNaviCurvePathIndex = None
      self._clear_vehicle_navi_curves()
      self.vehicleNaviPromotedCurves = []

  def _vehicle_navi_ramp_handoff_active(self, timestamp):
    handoff = getattr(self, "vehicleNaviRampHandoff", None)
    return (handoff is not None and 0 <= timestamp - handoff[0] <= VEHICLE_NAVI_RAMP_HOLD_NS and
            0 <= self.totalDistance - handoff[1] <= VEHICLE_NAVI_RAMP_PROMOTE_WINDOW_M)

  def _vehicle_navi_ramp_curves_for_taken_exit(self, timestamp):
    # Promote the armed ramp profile only when the car is demonstrably taking that exit: the ramp preview is armed
    # for a side (TBT exit or matching blinker) and the TBT exit itself was counted down to the diverge point.
    armed = self.vehicleNaviRampHoldSide in (1, 2) and (timestamp <= 0 or timestamp <= self.vehicleNaviRampHoldUntilNanos)
    near = getattr(self, "vehicleNaviTbtExitNearOdom", None)
    near_armed_exit = armed and near is not None and 0.0 <= self.totalDistance - near <= VEHICLE_NAVI_RAMP_PROMOTE_WINDOW_M
    if not (near_armed_exit or self._vehicle_navi_ramp_handoff_active(timestamp)):
      return []
    return [dict(curve) for curve in self.vehicleNaviRampCurves
            if curve["target"] + curve.get("span", 0.0) >= self.totalDistance]

  @staticmethod
  def _decode_ev4_navi_section(values):
    """EV4 0x094 section announcement -> (offset m, length m, limit kph, path index), else None."""
    if int(values.get("PROSHORT_PROFILE_TYPE", 31)) != 16 or int(values.get("PROSHORT_VALUE_0", 1023)) != 0:
      return None
    value_1 = int(values.get("PROSHORT_VALUE_1", 0))
    speed_code = value_1 >> 5
    offset = int(values.get("PROSHORT_OFFSET", 8191))
    length = int(values.get("PROSHORT_DISTANCE", 0)) * EV4_SECTION_DISTANCE_SCALE
    if value_1 & 0x1f or not 7 < speed_code <= 31:  # 35..150 km/h
      return None
    if not 0 < offset <= VEHICLE_NAVI_MAX_EVENT_DISTANCE or length <= 0:
      return None
    return offset, length, (speed_code - 1) * 5, int(values.get("PROSHORT_PATH_INDEX", 0))

  def _consume_vehicle_navi_proshort_values(self, values, timestamp, *, allow_ev4_section=False):
    if timestamp <= self.vehicleNaviRouteResetTimestamp:
      return
    ptype = int(values.get("PROSHORT_PROFILE_TYPE", 0))
    if ptype == 1:
      curve = self._decode_vehicle_navi_curve(values)
      if curve is not None:
        path_matches = self.vehicleNaviCurvePathIndex is None or curve["path_index"] == self.vehicleNaviCurvePathIndex
        if path_matches:
          self._add_vehicle_navi_curve(self.vehicleNaviCurves, curve, is_ramp=False)
    elif ptype == 16:
      junction = self._decode_vehicle_navi_junction_zone(values)
      if junction is not None:
        path_matches = self.vehicleNaviCurvePathIndex is None or junction["path_index"] == self.vehicleNaviCurvePathIndex
        if path_matches:
          self._add_vehicle_navi_junction(junction)
      elif allow_ev4_section and self.canfd_wrapped_navi_full:
        section = self._decode_ev4_navi_section(values)
        if section is not None:
          accepted = self._vehicle_navi_profile_allowed("camera", {"path_index": section[3]})
          self._log_ev4_section_notice(section, timestamp, accepted)
          if accepted:
            self._latch_ev4_navi_section(section)

  def _consume_vehicle_navi_proshort(self, cp):
    if self.navi_proshort_094 is not None and self.navi_proshort_msg in cp.ts_nanos:
      timestamp = self._vehicle_navi_curve_timestamp(cp, self.navi_proshort_msg)
      if timestamp > self.vehicleNaviProshortTimestamp:
        self.vehicleNaviProshortTimestamp = timestamp
        self._consume_vehicle_navi_proshort_values(self.navi_proshort_094, timestamp, allow_ev4_section=True)

    # Alternate 8-byte PROSHORT address (0x4B7, e.g., GV80): same bit layout as 0x4BA/0x094.
    if (self._is_alt_legacy_navi_arch() and
        len(cp.dat.get(0x4B7, b"")) == 8 and self.navi_proshort_4b7 is not None and
        LEGACY_NAVI_PROSHORT_4B7_MSG in cp.ts_nanos):
      timestamp_4b7 = self._vehicle_navi_curve_timestamp(cp, LEGACY_NAVI_PROSHORT_4B7_MSG)
      if timestamp_4b7 > self.vehicleNaviProshort4b7Timestamp:
        self.vehicleNaviProshort4b7Timestamp = timestamp_4b7
        self._consume_vehicle_navi_proshort_values(self.navi_proshort_4b7, timestamp_4b7, allow_ev4_section=False)

  def _consume_vehicle_navi_ramp_and_stub(self, cp):
    if self.navi_ramp_msg is not None and self.navi_ramp_098 is not None and self.navi_ramp_msg in cp.ts_nanos:
      timestamp = self._vehicle_navi_curve_timestamp(cp, self.navi_ramp_msg)
      if timestamp > self.vehicleNaviRampTimestamp:
        self.vehicleNaviRampTimestamp = timestamp
        if timestamp > self.vehicleNaviRouteResetTimestamp:
          curve = self._decode_vehicle_navi_curve(self.navi_ramp_098)
          if curve is not None and curve["path_index"] == 9 and self.vehicleNaviCurvePathIndex == 8:
            self._add_vehicle_navi_curve(self.vehicleNaviRampCurves, curve, is_ramp=True)

    # Alternate 8-byte ramp PROSHORT address (0x4B0, path=9, e.g., GV80): same layout as 0x098.
    if (self._is_alt_legacy_navi_arch() and
        len(cp.dat.get(0x4B0, b"")) == 8 and self.navi_ramp_4b0 is not None and
        LEGACY_NAVI_RAMP_4B0_MSG in cp.ts_nanos):
      timestamp_4b0 = self._vehicle_navi_curve_timestamp(cp, LEGACY_NAVI_RAMP_4B0_MSG)
      if timestamp_4b0 > self.vehicleNaviRamp4b0Timestamp:
        self.vehicleNaviRamp4b0Timestamp = timestamp_4b0
        if timestamp_4b0 > self.vehicleNaviRouteResetTimestamp:
          curve = self._decode_vehicle_navi_curve(self.navi_ramp_4b0)
          if curve is not None and curve["path_index"] == 9 and self.vehicleNaviCurvePathIndex == 8:
            self._add_vehicle_navi_curve(self.vehicleNaviRampCurves, curve, is_ramp=True)

    if self.navi_stub_09a is not None:
      # A navigation burst can end in MPP/empty padding. vl contains only that
      # last frame; consume every accepted receipt without promoting MPP to TBT.
      latest = self.vehicleNaviStubTimestamp
      for timestamp, values in self._vehicle_navi_stub_batch(cp, self.navi_stub_msg):
        if timestamp <= max(self.vehicleNaviStubTimestamp, self.vehicleNaviRouteResetTimestamp):
          continue
        latest = max(latest, timestamp)
        stub = self._decode_vehicle_navi_stub(values)
        if stub is not None and (self.vehicleNaviCurvePathIndex is None or stub["path_index"] == self.vehicleNaviCurvePathIndex):
          self._add_vehicle_navi_junction(stub)
      self.vehicleNaviStubTimestamp = latest

  @staticmethod
  def _vehicle_navi_stub_batch(cp, name):
    address, size = (0x09A, 24) if name == CANFD_NAVI_STUB_MSG else (0x4BF, 8)
    state = cp.message_states.get(address)
    values = cp.vl_all.get(name, {})
    count = len(values.get("STUB_OFFSET", ()))
    # Parser timestamps and vl_all contain only accepted frames, in the same
    # order. Do not align a truncated timestamp ring with a larger value batch.
    if state is None or state.size != size or count == 0 or count > len(state.timestamps):
      return
    if any(len(v) != count for v in values.values()):
      return
    now = cp._last_update_nanos
    for i, timestamp in enumerate(list(state.timestamps)[-count:]):
      if timestamp > 0 and 0 <= now - timestamp <= VEHICLE_NAVI_HDA_TIMEOUT_NS:
        yield timestamp, {key: samples[i] for key, samples in values.items()}

  def _vehicle_navi_hda_state(self, cp):
    if self.hda_info_4a3 is None or self.hda_info_msg not in cp.ts_nanos:
      return 0, 0, False
    ts = self._vehicle_navi_curve_timestamp(cp, self.hda_info_msg)
    now = getattr(cp, "_last_update_nanos", ts)
    if ts <= 0 or not (0 <= now - ts <= VEHICLE_NAVI_HDA_TIMEOUT_NS):
      return 0, 0, False
    return int(self.hda_info_4a3.get("LinkClass", 0)), int(self.hda_info_4a3.get("Frwinfo", 0)), True

  def _update_vehicle_navi_junction_output(self, ret, link_class, frw_info, hda_fresh):
    self.vehicleNaviExitPoints = [p for p in getattr(self, "vehicleNaviExitPoints", [])
                                  if p["position"] + p["length"] >= self.totalDistance - 60.0]
    ret.vehicleNaviExitPoints = [{"source": p["source"], "side": p["side"], "distance": float(p["position"] - self.totalDistance),
                                  "length": float(p["length"])} for p in self.vehicleNaviExitPoints]
    passed_exits = [j for j in self.vehicleNaviJunctions
                    if j["end"] < self.totalDistance and j["type"] == 1 and j["side"] in (1, 2)]
    if passed_exits:
      last = max(passed_exits, key=lambda j: j["end"])
      self.vehicleNaviPassedExit = (last["side"], last["end"])
    self.vehicleNaviJunctions = [j for j in self.vehicleNaviJunctions if j["end"] >= self.totalDistance]
    road_ok = hda_fresh and link_class in VEHICLE_NAVI_CURVE_ALLOWED_LINK_CLASSES
    if road_ok and self.vehicleNaviCurveRouteState in (0, 1):
      candidates = [j for j in self.vehicleNaviJunctions if j["start"] - self.totalDistance <= 600.0]
      if candidates:
        best = min(candidates, key=lambda j: (max(0.0, j["start"] - self.totalDistance), 0 if j["source"] == "taper" else 1))
        ret.vehicleNaviJunctionType = best["type"]
        ret.vehicleNaviJunctionSide = best["side"]
        ret.vehicleNaviJunctionDistance = float(max(0.0, best["start"] - self.totalDistance))
        ret.vehicleNaviJunctionLane = best["lane"]
        return
    if hda_fresh and link_class in VEHICLE_NAVI_CONTROLLED_ACCESS_LINK_CLASSES and frw_info in VEHICLE_NAVI_RAMP_FRWINFO_VALUES:
      ret.vehicleNaviJunctionType = 1
      ret.vehicleNaviJunctionSide = 0
      ret.vehicleNaviJunctionDistance = 500.0
      ret.vehicleNaviJunctionLane = 0

  def _update_vehicle_navi_curve_output(self, ret, link_class, frw_info, hda_fresh, now_ns=0, *, tbt_pending=False):
    self.vehicleNaviCurves = [
      curve for curve in self.vehicleNaviCurves if curve["target"] + curve.get("span", 0.0) >= self.totalDistance
    ]
    self.vehicleNaviRampCurves = [
      curve for curve in self.vehicleNaviRampCurves if curve["target"] + curve.get("span", 0.0) >= self.totalDistance
    ]
    self.vehicleNaviPromotedCurves = [
      curve for curve in getattr(self, "vehicleNaviPromotedCurves", [])
      if curve["target"] + curve.get("span", 0.0) >= self.totalDistance
    ]
    curve_road_allowed = hda_fresh and link_class in VEHICLE_NAVI_CURVE_ALLOWED_LINK_CLASSES
    ret.vehicleNaviCurveRoadAllowed = curve_road_allowed
    ret.vehicleNaviCurveRouteActive = self.vehicleNaviCurveRouteActive
    ret.vehicleNaviCurveRouteState = self.vehicleNaviCurveRouteState
    ret.vehicleNaviFrwInfo = frw_info if curve_road_allowed else 0
    promoted_at = getattr(self, "vehicleNaviPromotedAt", None)
    if (not curve_road_allowed or not self.vehicleNaviRampCurveControl or
        (promoted_at is not None and (now_ns - promoted_at[0] > VEHICLE_NAVI_RAMP_PROMOTED_TIMEOUT_NS or
                                     self.totalDistance - promoted_at[1] > VEHICLE_NAVI_RAMP_PROMOTE_WINDOW_M))):
      self.vehicleNaviPromotedCurves = []
    if not curve_road_allowed or self.vehicleNaviCurveRouteState not in (0, 1):
      self.vehicleNaviRampHoldSide = 0
      self.vehicleNaviRampHoldUntilNanos = 0
      self.vehicleNaviRampHandoff = None
      if curve_road_allowed and self.vehicleNaviCurveRouteState == 2 and self.vehicleNaviPromotedCurves:
        # Between the exit's horizon reset and the new path's 0x099/0x094, the promoted ramp profile is all we know.
        self._emit_vehicle_navi_curve(ret, [(curve, True) for curve in self.vehicleNaviPromotedCurves])
      return

    candidates_raw = [(curve, False) for curve in self.vehicleNaviCurves]
    candidates_raw.extend((curve, True) for curve in self.vehicleNaviPromotedCurves)
    left_blinker = bool(getattr(ret, "leftBlinker", False))
    right_blinker = bool(getattr(ret, "rightBlinker", False))
    both_blinkers = left_blinker and right_blinker
    single_blinker = left_blinker != right_blinker
    blinker_side = 1 if left_blinker else (2 if right_blinker else 0)
    upcoming_exits = [j for j in self.vehicleNaviJunctions
                      if j["type"] == 1 and j["end"] >= self.totalDistance and j["start"] - self.totalDistance <= 600.0]
    expected_exit = next((j for j in upcoming_exits if j["side"] in (1, 2)), None)
    expected_exit_side = expected_exit["side"] if expected_exit is not None else 0

    tbt_turn_info = int(getattr(ret, "vehicleNaviTurnInfo", 0))
    tbt_turn_dist = float(getattr(ret, "vehicleNaviTurnDistance", 0.0))
    tbt_exit_side = 1 if tbt_turn_info == 3 else (2 if tbt_turn_info == 4 else 0)
    tbt_has_guidance = tbt_turn_info > 0
    # FrwInfo alone cannot identify the exit associated with a short TBT prompt.
    tbt_matches_exit = (
      expected_exit is not None and tbt_exit_side == expected_exit_side and
      0 <= tbt_turn_dist <= VEHICLE_NAVI_RAMP_TBT_MAX_DISTANCE and
      abs(tbt_turn_dist - max(0.0, expected_exit["start"] - self.totalDistance)) <= VEHICLE_NAVI_RAMP_TBT_JUNCTION_TOLERANCE
    )
    if not tbt_matches_exit and expected_exit is None and tbt_exit_side in (1, 2):
      # No lane zone/stub for this exit: accept the TBT exit when the MPP ramp profile starts at its diverge.
      tbt_point = self.totalDistance + tbt_turn_dist
      ramp_starts_at_tbt = any(tbt_point - VEHICLE_NAVI_RAMP_TBT_ONLY_START_BEFORE_M <= curve["target"] <=
                               tbt_point + VEHICLE_NAVI_RAMP_TBT_ONLY_START_AFTER_M for curve in self.vehicleNaviRampCurves)
      # The junction list is pruned after this runs, so an exit ending in this very frame is still in it.
      passed = [(j["side"], j["end"]) for j in self.vehicleNaviJunctions
                if j["type"] == 1 and j["side"] in (1, 2) and j["end"] < self.totalDistance]
      if getattr(self, "vehicleNaviPassedExit", None) is not None:
        passed.append(self.vehicleNaviPassedExit)
      other_side_exit_just_passed = any(side != tbt_exit_side and
                                        self.totalDistance - end <= VEHICLE_NAVI_RAMP_TBT_ONLY_PASSED_EXIT_M
                                        for side, end in passed)
      tbt_matches_exit = (self.vehicleNaviCurveRouteState == 0 and frw_info in VEHICLE_NAVI_RAMP_FRWINFO_VALUES and
                          0 <= tbt_turn_dist <= VEHICLE_NAVI_RAMP_TBT_ONLY_MAX_DISTANCE and ramp_starts_at_tbt and
                          not other_side_exit_just_passed)
    # Suppress highway lane-change blinker false triggers when active 0x2A3 TBT is guiding straight (9) or elsewhere.
    tbt_suppresses_blinker = tbt_pending or (tbt_has_guidance and not tbt_matches_exit)

    in_ramp_zone = frw_info in VEHICLE_NAVI_RAMP_FRWINFO_VALUES
    # On the EV4 mainline a matching blinker can also be a lane change. Wait
    # for a ramp link before using the blinker alone to admit a ramp profile.
    on_ramp = link_class in (2, 3)
    blinker_matches_exit = ((on_ramp or not self.canfd_ev4_navi) and not tbt_suppresses_blinker and single_blinker and
                            expected_exit_side in (1, 2) and blinker_side == expected_exit_side)

    # Compare odometer-relative turn points so the countdown alone cannot invalidate the hold.
    tbt_position = self.totalDistance + tbt_turn_dist
    tbt_anchor = (self.vehicleNaviTbtAnchorKey, self.vehicleNaviTbtAnchorOdom) if self.vehicleNaviTbtAnchorKey is not None else None
    same_held_tbt_exit = (
      self.vehicleNaviRampHoldTbtPosition is not None and
      tbt_exit_side == self.vehicleNaviRampHoldSide and
      (abs(tbt_position - self.vehicleNaviRampHoldTbtPosition) <= VEHICLE_NAVI_RAMP_TBT_HOLD_POSITION_TOLERANCE or
       (tbt_anchor is not None and tbt_anchor == self.vehicleNaviRampHoldTbtAnchor))
    )

    manual_hold_left_ramp = self.canfd_ev4_navi and not on_ramp and self.vehicleNaviRampHoldTbtPosition is None
    if not self.vehicleNaviRampCurveControl or both_blinkers or manual_hold_left_ramp:
      self.vehicleNaviRampHoldSide = 0
      self.vehicleNaviRampHoldUntilNanos = 0
      self.vehicleNaviRampHandoff = None
    elif self.vehicleNaviRampHoldSide in (1, 2):
      if (single_blinker and blinker_side != self.vehicleNaviRampHoldSide and not same_held_tbt_exit) or (
          expected_exit_side in (1, 2) and expected_exit_side != self.vehicleNaviRampHoldSide):
        self.vehicleNaviRampHoldSide = 0
        self.vehicleNaviRampHoldUntilNanos = 0
        self.vehicleNaviRampHandoff = None

    direct_arm = bool(self.vehicleNaviRampCurveControl and not both_blinkers and in_ramp_zone and
                      (tbt_matches_exit or blinker_matches_exit))
    if direct_arm:
      if not same_held_tbt_exit:
        self.vehicleNaviRampHandoff = None
        self.vehicleNaviTbtExitNearOdom = None
      self.vehicleNaviRampHoldTbtPosition = tbt_position if tbt_matches_exit else None
      self.vehicleNaviRampHoldTbtAnchor = tbt_anchor if tbt_matches_exit else None
      self.vehicleNaviRampHoldSide = tbt_exit_side if tbt_matches_exit else blinker_side
      self.vehicleNaviRampHoldUntilNanos = (now_ns + VEHICLE_NAVI_RAMP_HOLD_NS) if now_ns > 0 else 0
      ramp_armed = True
    else:
      hold_active = bool(self.vehicleNaviRampCurveControl and self.vehicleNaviRampHoldSide in (1, 2) and
                         now_ns > 0 and now_ns <= self.vehicleNaviRampHoldUntilNanos)
      if not hold_active and not self._vehicle_navi_ramp_handoff_active(now_ns):
        self.vehicleNaviRampHoldSide = 0
        self.vehicleNaviRampHoldUntilNanos = 0
        self.vehicleNaviRampHandoff = None
      ramp_armed = hold_active

    # Some loop connectors still report LinkClass 1. A near countdown to the
    # same armed exit, followed by yaw toward it as the fork warning clears,
    # bridges the time until the next horizon arrives.
    yaw = float(getattr(ret, "yawRate", 0.0))
    turning_toward_exit = yaw * (1.0 if tbt_exit_side == 1 else -1.0) >= VEHICLE_NAVI_RAMP_ENTRY_YAW_RAD_S
    if ramp_armed and same_held_tbt_exit and 0 <= tbt_turn_dist <= VEHICLE_NAVI_RAMP_PROMOTE_TBT_NEAR_M:
      self.vehicleNaviTbtExitNearOdom = self.totalDistance
    if (self.canfd_ev4_navi and ramp_armed and same_held_tbt_exit and
        0 <= tbt_turn_dist <= VEHICLE_NAVI_RAMP_ENTRY_NEAR_M and
        (on_ramp or (not in_ramp_zone and turning_toward_exit)) and self.vehicleNaviRampHandoff is None):
      self.vehicleNaviRampHandoff = (now_ns, self.totalDistance)
    if ramp_armed or self._vehicle_navi_ramp_handoff_active(now_ns):
      candidates_raw.extend((curve, True) for curve in self.vehicleNaviRampCurves)
    self._emit_vehicle_navi_curve(ret, candidates_raw)

  def _emit_vehicle_navi_curve(self, ret, candidates_raw):
    candidates = []
    for curve, is_ramp in candidates_raw:
      if curve["speed"] >= 250.0:
        continue
      distance = max(0.0, curve["target"] - self.totalDistance)
      target_speed = max(self.vehicleNaviCurveLowerLimit, curve["speed"] * self.v
