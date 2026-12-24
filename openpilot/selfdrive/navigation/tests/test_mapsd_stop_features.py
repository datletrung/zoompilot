import json
from types import SimpleNamespace
from unittest.mock import patch

from openpilot.selfdrive.navigation.mapsd import MapsD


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

  def get_upcoming_stop_features(self, longitude, latitude, bearing, max_distance_m=250.0):
    return self.stop_features

  def get_stop_line_distance(self, longitude, latitude, bearing, max_distance_m=250.0, stop_features=None):
    assert stop_features == self.stop_features
    return self.selected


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
        unixTimestampMillis=1_800_000_000_000,
      ),
    }

  def __getitem__(self, key):
    return self.messages[key]


def test_stop_features_are_published_with_gps_even_without_a_navigation_route():
  mapsd = MapsD()
  mapsd.renderer = FakeRenderer()
  mapsd.mem_params = FakeMemoryParams()
  sm = FakeSubMaster()

  # No navRoute update is delivered, so MapsD.tracker remains None.
  with patch("openpilot.selfdrive.navigation.mapsd.latest_gps_source", return_value="gpsLocation"):
    image, valid = mapsd.update(sm)

  assert valid == 0
  assert image is mapsd.blank_image
  assert mapsd.tracker is None
  assert mapsd.mem_params.values["OsmStopFeatures"]["features"] == mapsd.renderer.stop_features
  assert mapsd.mem_params.values["OsmStopLineDistance"] == mapsd.renderer.selected
