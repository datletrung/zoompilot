import json
import time
from types import SimpleNamespace
from unittest.mock import patch

from openpilot.selfdrive.navigation.mapsd import MapsD, _advance_stop_feature_distances


class FakeMemoryParams:
  def __init__(self):
    self.values = {}

  def put(self, key, value, block=False):
    self.values[key] = json.loads(value)

  def get(self, key):
    if key not in self.values:
      return None
    return json.dumps(self.values[key]).encode()

  def remove(self, key):
    self.values.pop(key, None)


class FakeSubMaster:
  updated = {"navRoute": False}
  logMonoTime = {"gpsLocation": 1}

  def __init__(self):
    self.messages = {
      "gpsLocation": SimpleNamespace(
        longitude=-63.13,
        latitude=46.24,
        bearingDeg=90.0,
        speed=16.0,
        unixTimestampMillis=int(time.time() * 1000),
      ),
    }

  def __getitem__(self, key):
    return self.messages[key]


class FakeStopWorker:
  def __init__(self, _params):
    self.snapshot = None

  def submit(self, snapshot):
    self.snapshot = snapshot

  def clear(self):
    pass

  def close(self):
    pass


class FakeMapRenderWorker:
  def __init__(self, blank_image):
    self.blank_image = blank_image
    self.snapshot = None

  def submit(self, snapshot):
    self.snapshot = snapshot

  def clear(self):
    pass

  def get_frame(self):
    return self.blank_image, 0

  def close(self):
    pass


def test_mapsd_queues_stop_matching_without_blocking_the_main_loop():
  mapsd = MapsD()
  # Close idle background workers and replace them with deterministic spies.
  mapsd.stop_worker.close()
  mapsd.renderer_worker.close()
  mapsd.mem_params = FakeMemoryParams()
  mapsd.stop_worker = FakeStopWorker(mapsd.mem_params)
  mapsd.renderer_worker = FakeMapRenderWorker(mapsd.blank_image)
  sm = FakeSubMaster()

  with patch("openpilot.selfdrive.navigation.mapsd.latest_gps_source", return_value="gpsLocation"):
    image, timestamp = mapsd.update(sm)

  assert timestamp == 0
  assert image.shape == mapsd.blank_image.shape
  assert mapsd.stop_worker.snapshot is not None
  assert mapsd.stop_worker.snapshot["longitude"] == -63.13
  assert mapsd.stop_worker.snapshot["latitude"] == 46.24
  assert len(mapsd.stop_worker.snapshot["route"]) == 0
  assert mapsd.renderer_worker.snapshot is not None
  assert mapsd.renderer_worker.snapshot["gps_timestamp_ms"] == sm["gpsLocation"].unixTimestampMillis
  assert mapsd.renderer_worker.snapshot["stop_overlay_features"] == []
  # Stop Params are not written synchronously by MapsD.update().
  assert mapsd.mem_params.values == {}
  mapsd.close()


def test_stop_feature_distances_are_compensated_for_query_processing_time():
  features = [
    {"kind": "traffic_signals", "distance_m": 120.0},
    {"kind": "stop_line", "distance_m": 45.0},
  ]
  advanced = _advance_stop_feature_distances(features, 20.0, 0.15)
  assert advanced[0]["distance_m"] == 117.0
  assert advanced[1]["distance_m"] == 42.0
  assert features[0]["distance_m"] == 120.0


def test_stop_feature_distance_compensation_keeps_negative_passed_distance():
  features = [{"kind": "stop_line", "distance_m": 1.0}]
  advanced = _advance_stop_feature_distances(features, 15.0, 0.2)
  assert advanced[0]["distance_m"] == -2.0


def test_mapsd_rejects_gps_fixes_older_than_the_renderer_prediction_horizon():
  mapsd = MapsD.__new__(MapsD)
  sm = FakeSubMaster()
  sm.messages["gpsLocation"].unixTimestampMillis = int((time.time() - 2.1) * 1000)

  with patch("openpilot.selfdrive.navigation.mapsd.latest_gps_source", return_value="gpsLocation"):
    assert mapsd._get_gps(sm) is None


def test_mapsd_reads_and_advances_published_overlay_markers():
  mapsd = MapsD.__new__(MapsD)
  mapsd.mem_params = FakeMemoryParams()
  mapsd.mem_params.put("OsmStopFeatures", {
    "timestamp": time.monotonic() - 0.2,
    "features": [],
    "overlay_features": [{"kind": "traffic_signals", "distance_m": 80.0}],
  })

  markers = mapsd._get_stop_overlay_features(10.0)
  assert len(markers) == 1
  assert 77.9 < markers[0]["distance_m"] < 78.0

