"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math
from types import SimpleNamespace
from unittest import mock

from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.selfdrive.locationd import gps_fuser
from openpilot.sunnypilot.selfdrive.locationd.gps_fuser import (
  EARTH_RADIUS, GPS_LATENCY, GpsFuser, gps_horizontal_accuracy,
)

LAT0, LON0 = 39.0, -77.0
LATENCY = GPS_LATENCY['gpsLocation']


def fix(north, east, speed=30.0, bearing=90.0, h_acc=0.0, v_acc=1.5, speed_acc=0.3):
  return SimpleNamespace(latitude=LAT0 + math.degrees(north / EARTH_RADIUS),
                         longitude=LON0 + math.degrees(east / (EARTH_RADIUS * math.cos(math.radians(LAT0)))),
                         speed=speed, bearingDeg=bearing, horizontalAccuracy=h_acc, verticalAccuracy=v_acc,
                         speedAccuracy=speed_acc, bearingAccuracyDeg=0.5, hasFix=True)


def position(f: GpsFuser) -> tuple[float, float]:
  north = math.radians(f.lat - LAT0) * EARTH_RADIUS
  east = math.radians(f.lon - LON0) * EARTH_RADIUS * math.cos(math.radians(LAT0))
  return north, east


class TestGpsFuser(OpenpilotTestCase):
  def drive(self, f, seconds, speed=30.0, start=0.0, gps=lambda t, true_east: fix(0.0, true_east)):
    t = start
    while t < start + seconds:
      t = round(t + 0.05, 2)
      f.predict(t, speed, 0.0)
      if abs(t - round(t)) < 1e-6:
        f.update_gps(t, gps(t, speed * (t - LATENCY)), LATENCY)
    return t

  def test_compensates_latency(self):
    f = GpsFuser()
    t = self.drive(f, 30)
    self.assertTrue(f.valid)
    north, east = position(f)
    self.assertAlmostEqual(east, 30.0 * t, delta=3.0)
    self.assertAlmostEqual(north, 0.0, delta=1.0)

  def test_rejects_single_jump(self):
    f = GpsFuser()
    t = self.drive(f, 20)
    f.predict(t + 0.05, 30.0, 0.0)
    f.update_gps(t + 0.05, fix(40.0, 30.0 * (t + 0.05 - LATENCY), h_acc=2.0), LATENCY)
    self.assertAlmostEqual(position(f)[0], 0.0, delta=2.0)

  def test_large_jump_requires_consistent_recovery(self):
    f = GpsFuser()
    t = self.drive(f, 20)
    before = position(f)
    f.predict(t + 0.05, 30.0, 0.0)
    f.update_gps(t + 0.05, fix(150.0, 30.0 * (t + 0.05 - LATENCY)), LATENCY)
    self.assertAlmostEqual(position(f)[0], before[0], delta=2.0)
    self.assertTrue(f.valid)

  def test_follows_persistent_offset(self):
    f = GpsFuser()
    t = self.drive(f, 20)
    self.drive(f, 10, start=t, gps=lambda _, e: fix(150.0, e))
    self.assertAlmostEqual(position(f)[0], 150.0, delta=3.0)

  def test_ignores_bearing_when_slow(self):
    f = GpsFuser()
    t = self.drive(f, 20)
    self.drive(f, 5, speed=1.0, start=t, gps=lambda _, e: fix(0.0, e, speed=1.0, bearing=270.0))
    self.assertAlmostEqual(math.degrees(f.heading), 90.0, delta=1.0)

  def test_position_fix_does_not_require_speed_accuracy(self):
    f = GpsFuser()
    for i in range(1, 25):
      f.predict(i * 0.05, 0.0, 0.0)
    self.assertTrue(f.update_gps(1.0, fix(0.0, 0.0, speed_acc=0.0), 0.0))
    self.assertTrue(f.initialized)

  def test_horizontal_accuracy_fallback_is_not_vertical_accuracy(self):
    self.assertEqual(gps_horizontal_accuracy(fix(0.0, 0.0, h_acc=0.0, v_acc=1.5)), 10.0)

  def test_unreasonably_poor_horizontal_accuracy_is_rejected(self):
    f = GpsFuser()
    for i in range(1, 25):
      f.predict(i * 0.05, 0.0, 0.0)
    self.assertFalse(f.update_gps(1.0, fix(0.0, 0.0, h_acc=500.0), 0.0))

  def test_stale_gps_invalidates_fused_output(self):
    f = GpsFuser()
    t = self.drive(f, 20)
    for _ in range(1220):  # 61 s
      t = round(t + 0.05, 2)
      f.predict(t, 0.0, 0.0)
    self.assertFalse(f.valid)

  def test_motion_gap_invalidates_until_gps_reanchors(self):
    f = GpsFuser()
    t = self.drive(f, 20)
    f.predict(t + 1.5, 30.0, 0.0)
    self.assertFalse(f.valid)
    f.predict(t + 1.55, 30.0, 0.0)
    # Use the external receiver's shorter latency so the fix timestamp is after the gap.
    f.predict(t + 1.70, 30.0, 0.0)
    fix_t = t + 1.70 - GPS_LATENCY['gpsLocationExternal']
    gps = fix(0.0, 30.0 * fix_t)
    self.assertTrue(f.update_gps(t + 1.70, gps, GPS_LATENCY['gpsLocationExternal']))
    self.assertTrue(f.valid)

  def test_fix_timestamp_inside_motion_gap_does_not_restore_validity(self):
    f = GpsFuser()
    t = self.drive(f, 20)
    f.predict(t + 1.5, 30.0, 0.0)
    # This fix was measured during the missing-motion interval, despite arriving later.
    f.predict(t + 1.55, 30.0, 0.0)
    fix_t = t + 1.55 - LATENCY
    gps = fix(0.0, 30.0 * fix_t)
    self.assertTrue(f.update_gps(t + 1.55, gps, LATENCY))
    self.assertFalse(f.valid)

  def test_motion_gap_does_not_bypass_large_jump_recovery(self):
    f = GpsFuser()
    t = self.drive(f, 20)
    f.predict(t + 1.5, 30.0, 0.0)
    f.predict(t + 1.7, 30.0, 0.0)
    fix_t = t + 1.7 - GPS_LATENCY['gpsLocationExternal']
    before = position(f)
    gps = fix(150.0, 30.0 * fix_t)
    self.assertFalse(f.update_gps(t + 1.7, gps, GPS_LATENCY['gpsLocationExternal']))
    self.assertEqual(f.recovery_count, 1)
    self.assertAlmostEqual(position(f)[0], before[0], delta=2.0)

  def test_invalid_after_long_outage(self):
    f = GpsFuser()
    t = self.drive(f, 20)
    for _ in range(2400):
      t = round(t + 0.05, 2)
      f.predict(t, 30.0, 0.0)
    self.assertFalse(f.valid)

  def test_dead_reckons_through_short_outage(self):
    f = GpsFuser()
    t = self.drive(f, 20)
    for _ in range(200):  # 10 s
      t = round(t + 0.05, 2)
      f.predict(t, 30.0, 0.0)
    self.assertTrue(f.valid)

  def test_fix_newer_than_motion_stays_valid(self):
    f = GpsFuser()
    t = self.drive(f, 20)
    self.assertTrue(f.update_gps(t + 0.01, fix(0.0, 30.0 * (t + 0.01 - LATENCY)), LATENCY))
    self.assertTrue(f.valid)

  def test_one_bad_motion_sample_recovers_immediately(self):
    f = GpsFuser()
    t = self.drive(f, 20)
    f.predict(t + 0.05, 30.0, 0.0, valid=False)
    f.predict(t + 0.10, 30.0, 0.0)
    self.assertTrue(f.valid)

  def test_reset_without_bearing_does_not_double_count_yaw(self):
    f = GpsFuser()
    for i in range(1, 61):
      f.predict(i * 0.05, 4.0, 0.4)
      if i == 1:
        f.update_gps(0.05, fix(0.0, 0.0, speed=30.0), 0.0)
    before = f.heading
    f._reset_from_fix(3.0 - LATENCY, fix(0.0, 0.0, speed=4.0), 5.0, 0.0, False)
    self.assertAlmostEqual(f.heading, before, delta=math.radians(1.5))

  def test_main_seeds_position_and_keeps_raw_fallback(self):
    now = [100.0]
    sent = []

    class Stop(Exception):
      pass

    class FakeSubMaster:
      def __init__(self, services, poll):
        self.data = {s: SimpleNamespace() for s in services}
        self.data['carState'] = SimpleNamespace(vEgo=30.0)
        self.data['deviceMotion'] = SimpleNamespace(angularVelocityDevice=SimpleNamespace(x=0.0, y=0.0, z=0.0))
        self.data['gpsLocation'] = fix(0.0, 0.0)
        self.valid = dict.fromkeys(services, True)
        self.alive = dict.fromkeys(services, True)
        self.updated = dict.fromkeys(services, False)
        self.logMonoTime = dict.fromkeys(services, 0)
        self.frame = 0

      def __getitem__(self, s):
        return self.data[s]

      def update(self):
        self.frame += 1
        now[0] += 0.05
        motion_alive = self.frame <= 100
        self.alive['deviceMotion'] = motion_alive
        if motion_alive:
          self.logMonoTime['deviceMotion'] = int(now[0] * 1e9)
        self.updated['gpsLocation'] = self.frame % 20 == 0
        if self.updated['gpsLocation']:
          self.logMonoTime['gpsLocation'] = int(now[0] * 1e9)
          self.data['gpsLocation'] = fix(0.0, 30.0 * (now[0] - 100.0 - LATENCY))

    def send(_, msg):
      sent.append((msg.valid, msg.gpsLocationSP.gpsOK, msg.gpsLocationSP.fused))
      if len(sent) == 200:
        raise Stop

    def new_message(_, valid):
      return SimpleNamespace(valid=valid, gpsLocationSP=SimpleNamespace())

    params = mock.MagicMock()
    with mock.patch.object(gps_fuser, 'messaging', SimpleNamespace(
           SubMaster=FakeSubMaster, PubMaster=lambda _: SimpleNamespace(send=lambda s, m: send(s, m)), new_message=new_message)), \
         mock.patch.object(gps_fuser, 'Params', lambda: params), \
         mock.patch.object(gps_fuser, 'get_gps_location_service', lambda _: 'gpsLocation'), \
         mock.patch.object(gps_fuser.time, 'monotonic', lambda: now[0]):
      with self.assertRaises(Stop):
        gps_fuser.main()

    params.put.assert_called()
    self.assertEqual(sent[99], (True, True, True))
    self.assertEqual(sent[-1], (True, True, False))
