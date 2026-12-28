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


def test_stop_features_are_published_with_gps_even_without_a_navigation_route():
  mapsd = MapsD()
  mapsd.stop_renderer = FakeRenderer()
  mapsd.mem_params = FakeMemoryParams()
  sm = FakeSubMaster()

  # No navRoute update is delivered, so the route passed to stop matching is empty.
  with patch("openpilot.selfdrive.navigation.mapsd.latest_gps_source", return_value="gpsLocation"):
    image, valid = mapsd.update(sm)

  assert valid == 0
  assert image.shape == mapsd.blank_image.shape
  assert not valid
  assert mapsd.stop_renderer is not None
  assert mapsd.mem_params.values["OsmStopFeatures"]["features"] == mapsd.stop_renderer.stop_features
  assert mapsd.mem_params.values["OsmStopLineDistance"] == mapsd.stop_renderer.selected
  assert mapsd.stop_renderer.received_route is not None
  assert len(mapsd.stop_renderer.received_route) == 0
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
