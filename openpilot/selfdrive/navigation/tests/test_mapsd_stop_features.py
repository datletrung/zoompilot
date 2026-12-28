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

  def remove(self, key):
    self.values.pop(key, None)


class FakeRenderer:
  map_root = "/offline/osm"

  def __init__(self):
    self.stop_features = [{"kind": "traffic_signals", "id": 7, "distance_m": 120.0, "lateral_m": 0.0}]
    self.received_route = None
    self.selected = {
      "valid": True,
      "state": "approaching",
      "target_kind": "traffic_signals",
      "target_id": 7,
      "distance_m": 120.0,
      "lateral_m": 0.0,
      "timestamp": 123.0,
    }

  def update_vehicle_position(self, longitude, latitude, bearing, speed_mps, gps_timestamp_ms):
    return {
      "longitude": longitude,
      "latitude": latitude,
      "bearing": bearing,
      "speed_mps": speed_mps,
      "pitch_degrees": 60.0,
      "zoom": 1.0,
    }

  def get_upcoming_stop_features(self, longitude, latitude, bearing, max_distance_m=250.0,
                                 route=None):
    self.received_route = route
    return self.stop_features

  def get_stop_line_distance(self, longitude, latitude, bearing, max_distance_m=250.0, stop_features=None):
    assert stop_features == self.stop_features
    return self.selected

  def close(self):
    pass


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
