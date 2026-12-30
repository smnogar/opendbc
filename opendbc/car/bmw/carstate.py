from opendbc.can import CANParser
from opendbc.car import Bus, structs
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.interfaces import CarStateBase
from opendbc.car.carlog import carlog
from opendbc.car.bmw.values import STEER_THRESHOLD

WHEEL_RATE_FILTER_TC = 0.04  # s

class CarState(CarStateBase):
  def __init__(self, CP: structs.CarParams):
    super().__init__(CP)
    self.enabled_frame_count = 0
    # EPS-side signals used by the carcontroller trim loop and handback recovery
    self.eps_angle = 0.
    self.eps_state = 0
    # steering wheel rate, differentiated from the KCAN angle on each new frame (~50 Hz)
    self.wheel_angle_ts = 0
    self.wheel_angle_last = 0.
    self.wheel_rate = 0.

  @staticmethod
  def get_can_parsers(CP):

    # ---------- MAIN FLEXRAY GATEWAY (bus 5) ----------
    main_msgs = [
        ("vehicle_speed",           200),   # flexray → CAN gateway, ~200 Hz
        ("EPS_Angle",               200),
        ("NEW_MSG_38",              200),
        ("steering",                200),
        ("target_steering_torque",  200),
    ]

    cp_main = CANParser("bmw_sp2018_flexray", main_msgs, bus=5)

    # disable checksum/counter for all main messages
    for msg_name, _ in main_msgs:
        m = cp_main.dbc.name_to_msg[msg_name]
        m.ignore_checksum = True
        m.ignore_counter = True


    # ---------- SAS / ACC FRAME (bus 4) ----------
    sas_msgs = [
        ("ACC", 200),
    ]

    cp_sas = CANParser("bmw_sp2018_flexray", sas_msgs, bus=4)

    for msg_name, _ in sas_msgs:
        m = cp_sas.dbc.name_to_msg[msg_name]
        m.ignore_checksum = True
        m.ignore_counter = True


    # ---------- KCAN CHASSIS (bus 0) ----------
    kcan_msgs = [
        ("TurnSignals",    1),
        ("Acceleration",   50),
        ("Brake",          50),
        ("gear",           2),
        ("maybe_radar",    6),
        ("NEW_MSG_3F9",    3),
        ("blind_spot",     3),
    ]

    cp_kcan = CANParser("bmw_sp2018_kcan", kcan_msgs, bus=0)

    return {
      Bus.main: cp_main,
      Bus.adas: cp_sas,
      Bus.chassis: cp_kcan,
    }

  def update(self, can_parsers) -> tuple[structs.CarState]:
    cp = can_parsers[Bus.main]
    cp_sas = can_parsers[Bus.adas]
    cp_kcan = can_parsers[Bus.chassis]

    ret = structs.CarState()

    # Previous state snapshot (avoids extra allocations and getattr fallback)
    prev = self.out

    # "gas" pedal
    ret.gasPressed = cp_kcan.vl["Acceleration"]["accelerator"] > 0

    # Brake pedal
    ret.brake = 0
    ret.brakePressed = cp_kcan.vl["Brake"]["brake_pedal"] > 0

    ret.vEgoRaw = cp.vl["vehicle_speed"]["veh_speed"] * CV.KPH_TO_MS
    ret.vEgo, ret.aEgo = self.update_speed_kf(ret.vEgoRaw)
    ret.vEgoCluster = ret.vEgoRaw

    # smoothed steering wheel angle/fused vehicle dynamics angle
    # steering_wheel_angle = cp.vl["NEW_MSG_38"]["maybe_steering_wheel_angle_smooth"]
    steering_wheel_angle = cp_kcan.vl["dsc_steering"]["maybe_steer_raw"]

    # EPS motor-side angle, in steering_angle_req units (not wheel degrees)
    eps_angle = cp.vl["EPS_Angle"]["eps_angle_smooth"]
    self.eps_angle = eps_angle
    self.eps_state = int(cp.vl["target_steering_torque"]["eps_state"])

    ret.steeringAngleDeg = steering_wheel_angle
    ret.steeringAngleOffsetDeg = eps_angle - steering_wheel_angle

    # EPS_Angle.maybe_eps_rate is not the wheel rate: on the 2026-11 drives it correlated
    # only 0.3-0.4 with d(angle)/dt, at ~1/30 the magnitude and lagging up to 250 ms
    ts = cp_kcan.ts_nanos["dsc_steering"]["maybe_steer_raw"]
    if ts != self.wheel_angle_ts:
      dt = (ts - self.wheel_angle_ts) * 1e-9
      if self.wheel_angle_ts and 0. < dt < 0.1:
        alpha = dt / (WHEEL_RATE_FILTER_TC + dt)
        self.wheel_rate += alpha * ((steering_wheel_angle - self.wheel_angle_last) / dt - self.wheel_rate)
      else:
        self.wheel_rate = 0.
      self.wheel_angle_ts = ts
      self.wheel_angle_last = steering_wheel_angle
    ret.steeringRateDeg = self.wheel_rate

    ret.standstill = ret.vEgoRaw < 0.01

    gear_val = cp_kcan.vl["NEW_MSG_3F9"]["maybe_gear"]
    gear_int = int(gear_val)
    if gear_int == 5:
      ret.gearShifter = structs.CarState.GearShifter.drive
    elif gear_int == 2:
      ret.gearShifter = structs.CarState.GearShifter.reverse
    elif gear_int == 3:
      ret.gearShifter = structs.CarState.GearShifter.park
    else:
      # Unknown mapping, keep previous
      ret.gearShifter = prev.gearShifter

    ret.cruiseState.available = True
    ret.cruiseState.enabled = bool(cp_sas.vl["ACC"]["ACC_ENGAGED"])
    if ret.cruiseState.enabled:
      self.enabled_frame_count += 1
    else:
      self.enabled_frame_count = 0      

    # conditions
    # 1. EPS reports its in a nominal state.
    # 2. driver_has_steering_authority means that the system has handed control to the driver. 
    #    In practice this happens before eps_nominal goes to false.
    # 3. adaptive cruise control has been engaged for more than 1 second
    # 4. Vehicle is moving more than 2 m/s
    enable_fault_check = ret.vEgoRaw > 2.
    lkas_enabled = self.enabled_frame_count > 100
    driver_has_steering_authority = int(cp.vl["target_steering_torque"]["driver_steering_active"]) > 200
    # steering_inhibited = not eps_nominal and driver_has_steering_authority
    ret.steerFaultTemporary = enable_fault_check and lkas_enabled and driver_has_steering_authority

    # not validated yet
    # Yaw rate (deg/s -> rad/s), demux cycle base 0
    ret.yawRate = cp.vl["NEW_MSG_38"]["yaw"] * CV.DEG_TO_RAD

    # Driver steering torque (native units from CAN)
    ret.steeringTorque = cp.vl["steering"]["driver_steer_torque"]
    ret.steeringPressed = abs(ret.steeringTorque) > STEER_THRESHOLD

    # Blinkers
    ret.leftBlinker = cp_kcan.vl["TurnSignals"]["LeftTurn"] != 0
    ret.rightBlinker = cp_kcan.vl["TurnSignals"]["RightTurn"] != 0

    # blindspot
    ret.leftBlindspot  = cp_kcan.vl["blind_spot"]["left_blind_spot"] != 0
    ret.rightBlindspot = cp_kcan.vl["blind_spot"]["right_blind_spot"] != 0

    return ret


