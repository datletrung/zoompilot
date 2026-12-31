"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

GpsFuser is the vehicle's shared local-position estimator. Keep the estimator independent
of its consumers: callers provide timestamped GPS fixes and vehicle motion, and consumers
read one position/quality contract from gpsLocationSP. New map/navigation features should
consume this output rather than implementing their own GPS smoothing or dead reckoning.
"""
import json
import math
import time
from collections import deque

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.transformations.orientation import rot_from_euler

EARTH_RADIUS = 6378137.0
GPS_LATENCY = {'gpsLocation': 0.630, 'gpsLocationExternal': 0.095}  # s, measured receiver fix latency
RESET_DISTANCE = 100.0  # m; large jumps require a stable recovery candidate
MAX_POS_STD = 50.0  # m
MIN_BEARING_SPEED = 5.0  # m/s
MAX_BEARING_ACCURACY = 10.0  # deg
GPS_TIMEOUT = 2.0  # s; raw GPS pass-through freshness
MAX_FUSED_GPS_AGE = 60.0  # s; hard cap on dead reckoning, MAX_POS_STD usually trips first
MAX_MOTION_AGE = 0.25  # s; 20 Hz motion input freshness
MAX_MOTION_GAP = 1.0  # s; longer gaps cannot be safely integrated
HISTORY_SIZE = 80  # 4 s at deviceMotion's 20 Hz
MAX_GPS_ACCURACY = 250.0  # m
QCOM_HORIZONTAL_ACCURACY_FALLBACK = 10.0  # m; qcom does not report horizontal accuracy
RECOVERY_FIXES = 3
RECOVERY_RESIDUAL_TOLERANCE = 15.0  # m
HEADING_PROCESS_NOISE = 1e-4  # rad^2/s; conservative gyro/calibration allowance
POSITION_DRIFT_FRACTION = 0.03
UNKNOWN_MOTION_SPEED = 45.0  # m/s upper-bound uncertainty growth during a motion gap
SEED_INTERVAL = 60.0  # s


def wrap(a: float) -> float:
  return (a + math.pi) % (2 * math.pi) - math.pi


def gps_horizontal_accuracy(gps) -> float:
  """Return a finite horizontal estimate, without treating vertical accuracy as horizontal."""
  accuracy = float(gps.horizontalAccuracy)
  if not math.isfinite(accuracy):
    return MAX_GPS_ACCURACY
  return accuracy if accuracy > 0.0 else QCOM_HORIZONTAL_ACCURACY_FALLBACK


class GpsFuser:
  """
  Timestamp-aware local ENU position estimator.

  Public inputs:
    predict(t, speed, yaw_rate, valid): vehicle motion at monotonic time t.
    update_gps(t, gps, latency): GPS fix timestamp and receiver-specific fix latency.

  Public outputs:
    lat/lon/heading and their scalar uncertainties, plus valid freshness/health gating.

  Bounded histories let delayed GPS corrections be applied at fix time and propagated
  forward. Consumers should depend on this contract, not its internal filter mechanics.
  """

  def __init__(self):
    self.t: float | None = None
    self.last_motion_t: float | None = None
    self.last_gps_t: float | None = None
    self.lat = self.lon = self.heading = math.nan
    self.pos_var = self.heading_var = math.inf
    self.history: deque = deque(maxlen=HISTORY_SIZE)
    self.motion_history: deque = deque(maxlen=HISTORY_SIZE)
    self.recovery_residual: tuple[float, float] | None = None
    self.recovery_count = 0
    self.motion_gap = False
    self.motion_gap_end_t: float | None = None

  @property
  def initialized(self) -> bool:
    return math.isfinite(self.lat) and math.isfinite(self.lon)

  @property
  def valid(self) -> bool:
    return (
      self.initialized
      and math.isfinite(self.heading)
      and math.isfinite(self.pos_var)
      and self.pos_var < MAX_POS_STD ** 2
      and self.t is not None
      and self.last_gps_t is not None
      # a fix can be stamped slightly after the latest motion sample
      and -MAX_MOTION_AGE <= self.t - self.last_gps_t <= MAX_FUSED_GPS_AGE
      and self.last_motion_t is not None
      and 0.0 <= self.t - self.last_motion_t <= MAX_MOTION_AGE
      and not self.motion_gap
    )

  def _move(self, north: float, east: float) -> None:
    ref_lat = self.lat
    self.lat += math.degrees(north / EARTH_RADIUS)
    cos_lat = max(0.01, abs(math.cos(math.radians(ref_lat))))
    self.lon += math.degrees(east / (EARTH_RADIUS * cos_lat))

  @staticmethod
  def _offset(lat: float, lon: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    north = math.radians(lat - ref_lat) * EARTH_RADIUS
    dlon = (math.radians(lon - ref_lon) + math.pi) % (2 * math.pi) - math.pi
    east = dlon * EARTH_RADIUS * math.cos(math.radians(ref_lat))
    return north, east

  @staticmethod
  def _interpolate_heading(a: float, b: float, fraction: float) -> float:
    if not math.isfinite(a):
      return b
    if not math.isfinite(b):
      return a
    return (a + fraction * wrap(b - a)) % (2 * math.pi)

  def _state_at(self, t: float) -> tuple[float, float, float]:
    if not self.history:
      return self.lat, self.lon, self.heading
    previous = self.history[0]
    if t <= previous[0]:
      return previous[1], previous[2], previous[3]
    for current in list(self.history)[1:]:
      if current[0] >= t:
        span = current[0] - previous[0]
        fraction = 0.0 if span <= 0.0 else (t - previous[0]) / span
        north, east = self._offset(current[1], current[2], previous[1], previous[2])
        lat = previous[1] + math.degrees(fraction * north / EARTH_RADIUS)
        cos_lat = max(0.01, abs(math.cos(math.radians(previous[1]))))
        lon = previous[2] + math.degrees(fraction * east / (EARTH_RADIUS * cos_lat))
        heading = self._interpolate_heading(previous[3], current[3], fraction)
        return lat, lon, heading
      previous = current
    return previous[1], previous[2], previous[3]

  def _append_state(self, t: float) -> None:
    if self.initialized:
      self.history.append((t, self.lat, self.lon, self.heading))

  def _integrate(self, dt: float, speed: float, yaw_rate: float) -> None:
    if math.isfinite(self.heading):
      mid_heading = self.heading + 0.5 * yaw_rate * dt
      self._move(speed * dt * math.cos(mid_heading), speed * dt * math.sin(mid_heading))
      self.heading = (self.heading + yaw_rate * dt) % (2 * math.pi)
    drift = (POSITION_DRIFT_FRACTION + math.sqrt(min(self.heading_var, 1.0))) * abs(speed) * dt
    self.pos_var = (math.sqrt(max(self.pos_var, 0.0)) + drift) ** 2 + 0.01 * dt
    self.heading_var += HEADING_PROCESS_NOISE * dt

  def predict(self, t: float, speed: float, yaw_rate: float, valid: bool = True) -> None:
    if not math.isfinite(t) or t <= 0.0:
      return
    self.t = t
    if not valid or not math.isfinite(speed) or not math.isfinite(yaw_rate):
      # skip the sample: valid expires by age, and a long outage is caught by dt below
      return

    if self.last_motion_t is None:
      self.last_motion_t = t
      self.motion_history.append((t, speed, yaw_rate))
      self._append_state(t)
      return

    dt = t - self.last_motion_t
    if dt <= 0.0:
      return
    if dt > MAX_MOTION_GAP:
      if self.initialized:
        self.pos_var += (UNKNOWN_MOTION_SPEED * dt) ** 2
      self.motion_gap = True
      self.motion_gap_end_t = t
    elif self.initialized:
      self._integrate(dt, speed, yaw_rate)

    self.last_motion_t = t
    self.motion_history.append((t, speed, yaw_rate))
    self._append_state(t)

  def _replay_motion(self, fix_t: float) -> None:
    """Propagate a newly anchored GPS fix through retained motion samples."""
    samples = [sample for sample in self.motion_history if sample[0] > fix_t]
    if self.motion_history and fix_t < self.motion_history[0][0] - MAX_MOTION_GAP:
      self.motion_gap = True
      self.motion_gap_end_t = self.motion_history[0][0]
    self.history.clear()
    previous_t = fix_t
    for motion_t, speed, yaw_rate in samples:
      dt = motion_t - previous_t
      if 0.0 < dt <= MAX_MOTION_GAP:
        self._integrate(dt, speed, yaw_rate)
      elif dt > MAX_MOTION_GAP:
        self.motion_gap = True
        self.pos_var += (UNKNOWN_MOTION_SPEED * dt) ** 2
      self.history.append((motion_t, self.lat, self.lon, self.heading))
      previous_t = motion_t

  def _reset_from_fix(self, fix_t: float, gps, accuracy: float, bearing: float, bearing_ok: bool) -> None:
    self.lat, self.lon = float(gps.latitude), float(gps.longitude)
    self.pos_var = accuracy ** 2
    if bearing_ok:
      self.heading = bearing
      self.heading_var = math.radians(float(gps.bearingAccuracyDeg)) ** 2
    else:
      # rewind to fix time, otherwise the replay applies the yaw since fix_t twice
      then_heading = self._state_at(fix_t)[2]
      if math.isfinite(then_heading):
        self.heading = then_heading
    gap_end_t = self.motion_gap_end_t
    self.motion_gap = False
    self.motion_gap_end_t = None
    self._replay_motion(fix_t)
    if gap_end_t is not None and fix_t < gap_end_t:
      self.motion_gap = True
      self.motion_gap_end_t = gap_end_t
    if self.last_motion_t is None or self.last_motion_t - fix_t > MAX_MOTION_GAP:
      self.motion_gap = True
      self.motion_gap_end_t = self.last_motion_t
    self.recovery_residual = None
    self.recovery_count = 0

  def _confirm_recovery(self, residual: tuple[float, float], accuracy: float) -> bool:
    if self.recovery_residual is not None:
      delta = math.hypot(residual[0] - self.recovery_residual[0], residual[1] - self.recovery_residual[1])
      self.recovery_count = self.recovery_count + 1 if delta <= max(RECOVERY_RESIDUAL_TOLERANCE, 2.0 * accuracy) else 1
    else:
      self.recovery_count = 1
    self.recovery_residual = residual
    return self.recovery_count >= RECOVERY_FIXES

  def _apply_position_correction(self, fix_t: float, north: float, east: float) -> None:
    self._move(north, east)
    corrected = deque(maxlen=self.history.maxlen)
    for ht, lat, lon, heading in self.history:
      if ht >= fix_t:
        dlat = math.degrees(north / EARTH_RADIUS)
        cos_lat = max(0.01, abs(math.cos(math.radians(lat))))
        dlon = math.degrees(east / (EARTH_RADIUS * cos_lat))
        corrected.append((ht, lat + dlat, lon + dlon, heading))
      else:
        corrected.append((ht, lat, lon, heading))
    self.history = corrected

  def _apply_heading_correction(self, fix_t: float, correction: float) -> None:
    if math.isfinite(self.heading):
      self.heading = (self.heading + correction) % (2 * math.pi)
    self.history = deque(
      ((ht, lat, lon, (heading + correction) % (2 * math.pi) if ht >= fix_t and math.isfinite(heading) else heading)
       for ht, lat, lon, heading in self.history),
      maxlen=self.history.maxlen,
    )

  def update_gps(self, t: float, gps, latency: float) -> bool:
    """Apply one delayed GPS fix. Returns True only when the fix was accepted."""
    if not math.isfinite(t) or t <= 0.0 or not math.isfinite(latency) or latency < 0.0:
      return False
    if self.t is not None and t > self.t + 0.5:
      return False
    if not gps.hasFix or not math.isfinite(gps.latitude) or not math.isfinite(gps.longitude):
      return False
    if abs(gps.latitude) > 90.0 or abs(gps.longitude) > 180.0:
      return False

    accuracy = gps_horizontal_accuracy(gps)
    if not math.isfinite(accuracy) or not 0.0 < accuracy < MAX_GPS_ACCURACY:
      return False

    fix_t = t - latency
    bearing = math.radians(float(gps.bearingDeg)) if math.isfinite(gps.bearingDeg) else math.nan
    bearing_accuracy = float(gps.bearingAccuracyDeg)
    bearing_ok = (
      math.isfinite(bearing)
      and math.isfinite(bearing_accuracy)
      and math.isfinite(gps.speed)
      and gps.speed > MIN_BEARING_SPEED
      and 0.0 < bearing_accuracy < MAX_BEARING_ACCURACY
    )

    if not self.initialized or (not self.motion_gap and not math.isfinite(self.heading) and bearing_ok):
      self._reset_from_fix(fix_t, gps, accuracy, bearing, bearing_ok)
      self.last_gps_t = t
      return True

    then_lat, then_lon, then_heading = self._state_at(fix_t)
    residual = self._offset(float(gps.latitude), float(gps.longitude), then_lat, then_lon)
    distance = math.hypot(*residual)
    gps_var = accuracy ** 2
    innovation_var = self.pos_var + gps_var

    if distance > RESET_DISTANCE or (distance > 10.0 and distance ** 2 > 9.0 * innovation_var):
      if self._confirm_recovery(residual, accuracy):
        self._reset_from_fix(fix_t, gps, accuracy, bearing, bearing_ok)
        self.last_gps_t = t
        return True
      return False

    if self.motion_gap and (self.motion_gap_end_t is None or fix_t >= self.motion_gap_end_t):
      self._reset_from_fix(fix_t, gps, accuracy, bearing, bearing_ok)
      self.last_gps_t = t
      return True

    self.recovery_residual = None
    self.recovery_count = 0
    gain = self.pos_var / innovation_var if innovation_var > 0.0 else 0.0
    self._apply_position_correction(fix_t, gain * residual[0], gain * residual[1])
    self.pos_var = max(1e-6, self.pos_var * (1.0 - gain))

    if bearing_ok:
      heading_var = math.radians(bearing_accuracy) ** 2
      if not math.isfinite(then_heading):
        self.heading = bearing
        self.heading_var = heading_var
      else:
        heading_gain = self.heading_var / (self.heading_var + heading_var)
        heading_correction = heading_gain * wrap(bearing - then_heading)
        self._apply_heading_correction(fix_t, heading_correction)
        self.heading_var *= 1.0 - heading_gain

    self.last_gps_t = t
    return True


def main():
  params = Params()
  gps_service = get_gps_location_service(params)
  latency = GPS_LATENCY[gps_service]
  sm = messaging.SubMaster(['deviceMotion', 'carState', 'extrinsicsCalibration', gps_service], poll='deviceMotion')
  pm = messaging.PubMaster(['gpsLocationSP'])
  fuser = GpsFuser()
  calib_from_device = np.eye(3)
  last_seed = 0.0

  while True:
    sm.update()
    motion_t = sm.logMonoTime['deviceMotion'] * 1e-9
    if sm.updated['extrinsicsCalibration'] and sm.valid['extrinsicsCalibration']:
      rpy = list(sm['extrinsicsCalibration'].rpyCalib)
      if len(rpy) == 3 and all(math.isfinite(v) for v in rpy):
        calib_from_device = rot_from_euler(rpy).T

    gps = sm[gps_service]
    gps_t = sm.logMonoTime[gps_service] * 1e-9
    if sm.updated[gps_service] and sm.valid[gps_service] and sm.alive[gps_service]:
      fuser.update_gps(gps_t, gps, latency)

    motion_valid = (
      motion_t > 0.0
      and sm.valid['deviceMotion']
      and sm.alive['deviceMotion']
      and sm.valid['carState']
      and sm.alive['carState']
      and math.isfinite(sm['carState'].vEgo)
    )
    if motion_t > 0.0:
      yaw_rate = 0.0
      speed = 0.0
      if motion_valid:
        w = sm['deviceMotion'].angularVelocityDevice
        angular_velocity = np.array([w.x, w.y, w.z], dtype=float)
        motion_valid = bool(np.all(np.isfinite(angular_velocity)))
        if motion_valid:
          yaw_rate = float((calib_from_device @ angular_velocity)[2])
          speed = float(sm['carState'].vEgo)
      fuser.predict(motion_t, speed, yaw_rate, valid=motion_valid)

    gps_ok = (
      sm.valid[gps_service]
      and sm.alive[gps_service]
      and gps.hasFix
      and gps_t > 0.0
      # age against the clock: motion_t freezes if deviceMotion stops
      and 0.0 <= time.monotonic() - gps_t <= GPS_TIMEOUT
      and gps_horizontal_accuracy(gps) < MAX_GPS_ACCURACY
    )
    # fuser time only advances with motion samples, so also check them against the clock
    fused = fuser.valid and time.monotonic() - motion_t <= MAX_MOTION_AGE
    msg = messaging.new_message('gpsLocationSP', valid=fused or gps_ok)
    out = msg.gpsLocationSP
    out.gpsOK = gps_ok
    out.fused = fused
    if fused:
      out.hasFix = True
      out.latitude, out.longitude = fuser.lat, fuser.lon
      out.bearingDeg = math.degrees(fuser.heading) % 360.0
      out.bearingAccuracyDeg = math.degrees(math.sqrt(fuser.heading_var))
      out.horizontalAccuracy = math.sqrt(fuser.pos_var)
      out.speed = float(sm['carState'].vEgo)
    elif gps_ok:
      out.hasFix = True
      out.latitude, out.longitude = gps.latitude, gps.longitude
      out.bearingDeg, out.bearingAccuracyDeg = gps.bearingDeg, gps.bearingAccuracyDeg
      out.horizontalAccuracy = gps_horizontal_accuracy(gps)
      out.speed = gps.speed
    pm.send('gpsLocationSP', msg)

    if fused and time.monotonic() - last_seed > SEED_INTERVAL:
      params.put("LastGPSPositionFused", json.dumps({"latitude": fuser.lat, "longitude": fuser.lon}))
      last_seed = time.monotonic()


if __name__ == "__main__":
  main()
