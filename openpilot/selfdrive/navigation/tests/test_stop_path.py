import pytest

from openpilot.selfdrive.navigation.stop_path import (
  FEATURE_MATCH_MAX_LATERAL_M,
  annotate_road_topology,
  project_stop_features_on_roads,
  select_stop_target,
)


def curved_road():
  return {
    "id": 10,
    "node_ids": [1, 2, 3, 4],
    "coordinates": [
      (0.0, 0.0),
      (0.001, 0.0),
      (0.001, 0.0008),
      (0.001, 0.001),
    ],
  }


def test_signal_is_measured_along_a_curved_road_not_vehicle_heading():
  road = curved_road()
  signal = {
    "kind": "traffic_signals",
    "id": 3,
    "longitude": 0.001,
    "latitude": 0.0008,
    "coordinates": [(0.001, 0.0008)],
  }
  matches = project_stop_features_on_roads(
    [road], [signal], longitude=0.0, latitude=0.0, bearing=90.0,
  )
  assert matches is not None
  assert len(matches) == 1
  # 0.001 degrees east plus 0.0008 degrees north, roughly 200 m along the L-shaped way.
  assert matches[0]["distance_m"] == pytest.approx(200.0, abs=3.0)
  assert matches[0]["lateral_m"] == pytest.approx(0.0)


def test_signal_on_second_heading_aligned_road_is_not_lost_to_best_road():
  # Both ways are within the 15 m approach corridor and point east. The
  # nearer way does not contain the signal; the second way does.
  roads = [
    {
      "id": 101,
      "node_ids": [10, 11],
      "coordinates": [(-0.001, 0.0), (0.002, 0.0)],
      "tags": {"highway": "primary"},
    },
    {
      "id": 102,
      "node_ids": [20, [21, 99], 22],
      "coordinates": [(-0.001, 0.00005), (0.0005, 0.00005), (0.002, 0.00005)],
      "tags": {"highway": "secondary"},
    },
  ]
  signal = {
    "kind": "traffic_signals", "id": 99,
    "longitude": 0.0005, "latitude": 0.00005,
    "coordinates": [(0.0005, 0.00005)],
  }

  matches = project_stop_features_on_roads(
    roads, [signal], longitude=-0.0005, latitude=0.0, bearing=90.0,
  )

  assert len(matches) == 1
  assert matches[0]["id"] == 99
  assert matches[0]["approach_way_id"] == 102
  assert matches[0]["distance_m"] == pytest.approx(111.2, abs=2.0)


def test_signal_on_a_parallel_frontage_road_is_not_matched_to_main_road():
  road = curved_road()
  frontage_signal = {
    "kind": "traffic_signals",
    "id": 99,
    "longitude": 0.0005,
    "latitude": 0.00025,
    "coordinates": [(0.0005, 0.00025)],
  }
  matches = project_stop_features_on_roads(
    [road], [frontage_signal], longitude=0.0, latitude=0.0, bearing=90.0,
  )
  assert matches == []


def test_stop_line_geometry_intersects_the_road_and_is_measured_at_the_line():
  road = curved_road()
  line = {
    "kind": "stop_line",
    "id": 55,
    "coordinates": [
      (0.0009, 0.0009),
      (0.0011, 0.0009),
    ],
  }
  matches = project_stop_features_on_roads(
    [road], [line], longitude=0.0, latitude=0.0, bearing=90.0,
  )
  assert len(matches) == 1
  assert matches[0]["distance_m"] == pytest.approx(211.3, abs=3.0)
  assert matches[0]["lateral_m"] == pytest.approx(0.0)


def test_reversed_osm_way_is_oriented_to_vehicle_heading():
  road = {
    "id": 11,
    "node_ids": [2, 1],
    "coordinates": [(0.001, 0.0), (0.0, 0.0)],
  }
  signal = {
    "kind": "traffic_signals",
    "id": 2,
    "coordinates": [(0.001, 0.0)],
  }
  matches = project_stop_features_on_roads(
    [road], [signal], longitude=0.0, latitude=0.0, bearing=90.0,
  )
  assert len(matches) == 1
  assert matches[0]["distance_m"] == pytest.approx(111.2, abs=2.0)


def test_stop_line_can_replace_a_sticky_signal_node():
  candidates = [
    {"kind": "traffic_signals", "id": 7, "distance_m": 120.0},
    {"kind": "stop_line", "id": 99, "distance_m": 110.0},
  ]
  selected = select_stop_target(candidates, current_key=("traffic_signals", 7))
  assert selected["kind"] == "stop_line"
  assert selected["id"] == 99


def test_selected_stop_line_remains_stable_until_it_is_passed():
  candidates = [
    {"kind": "stop_line", "id": 99, "distance_m": 90.0},
    {"kind": "stop_line", "id": 100, "distance_m": 140.0},
  ]
  selected = select_stop_target(candidates, current_key=("stop_line", 99))
  assert selected["id"] == 99


def test_stop_line_does_not_replace_a_signal_for_a_later_intersection():
  candidates = [
    {"kind": "traffic_signals", "id": 7, "distance_m": 120.0},
    {"kind": "stop_line", "id": 99, "distance_m": 80.0},
  ]
  selected = select_stop_target(candidates, current_key=("traffic_signals", 7))
  assert selected["id"] == 7


def test_no_candidates_clears_selected_target():
  assert select_stop_target([], current_key=("traffic_signals", 7)) is None


def test_feature_lateral_tolerance_is_positive():
  assert FEATURE_MATCH_MAX_LATERAL_M == 12.0



def test_road_geometry_far_from_current_position_is_not_selected():
  far_road = {
    "id": 12,
    "node_ids": [10, 11],
    "coordinates": [(0.01, 0.0), (0.02, 0.0)],
  }
  signal = {
    "kind": "traffic_signals",
    "id": 11,
    "longitude": 0.02,
    "latitude": 0.0,
    "coordinates": [(0.02, 0.0)],
  }
  assert project_stop_features_on_roads(
    [far_road], [signal], longitude=0.0, latitude=0.0, bearing=90.0,
  ) is None



def intersection_roads():
  return [
    {
      "id": 100,
      "node_ids": [1, 2, 3],
      "coordinates": [(-0.001, 0.0), (0.0, 0.0), (0.001, 0.0)],
      "tags": {"highway": "primary"},
    },
    {
      "id": 200,
      "node_ids": [4, 5, 6],
      "coordinates": [(0.0, -0.001), (0.0, 0.00002), (0.0, 0.001)],
      "tags": {"highway": "secondary"},
    },
  ]


def test_cross_street_signal_near_the_approach_is_not_selected():
  roads = intersection_roads()
  approach_signal = {
    "kind": "traffic_signals", "id": 2,
    "longitude": 0.0, "latitude": 0.0,
    "coordinates": [(0.0, 0.0)],
  }
  cross_street_signal = {
    "kind": "traffic_signals", "id": 5,
    "longitude": 0.00002, "latitude": 0.00002,
    "coordinates": [(0.00002, 0.00002)],
  }

  matches = project_stop_features_on_roads(
    roads, [approach_signal, cross_street_signal],
    longitude=-0.0005, latitude=0.0, bearing=90.0,
  )

  assert [item["id"] for item in matches] == [2]
  assert matches[0]["approach_way_id"] == 100


def test_direction_tag_excludes_signal_for_opposite_flow_on_same_way():
  road = {
    "id": 20,
    "node_ids": [1, 2, 3],
    "coordinates": [(-0.001, 0.0), (0.0, 0.0), (0.001, 0.0)],
    "tags": {"highway": "primary"},
  }
  eastbound = {
    "kind": "traffic_signals", "id": 2,
    "longitude": 0.0, "latitude": 0.0,
    "coordinates": [(0.0, 0.0)],
    "tags": {"traffic_signals:direction": "forward"},
  }
  westbound = {
    "kind": "traffic_signals", "id": 2,
    "longitude": 0.0, "latitude": 0.0,
    "coordinates": [(0.0, 0.0)],
    "tags": {"traffic_signals:direction": "backward"},
  }

  eastbound_matches = project_stop_features_on_roads(
    [road], [eastbound], -0.0005, 0.0, 90.0,
  )
  westbound_matches = project_stop_features_on_roads(
    [road], [westbound], -0.0005, 0.0, 90.0,
  )
  assert len(eastbound_matches) == 1
  assert westbound_matches == []


def test_reversed_way_flips_forward_backward_signal_direction():
  road = {
    "id": 30,
    "node_ids": [3, 2, 1],
    "coordinates": [(0.001, 0.0), (0.0, 0.0), (-0.001, 0.0)],
    "tags": {"highway": "primary"},
  }
  forward_signal = {
    "kind": "traffic_signals", "id": 2,
    "longitude": 0.0, "latitude": 0.0,
    "coordinates": [(0.0, 0.0)],
    "tags": {"traffic_signals:direction": "forward"},
  }

  matches = project_stop_features_on_roads(
    [road], [forward_signal], -0.0005, 0.0, 90.0,
  )
  assert matches == []


def test_separate_signal_requires_matching_compass_direction():
  road = {
    "id": 40,
    "node_ids": [1, 2],
    "coordinates": [(-0.001, 0.0), (0.001, 0.0)],
    "tags": {"highway": "primary"},
  }
  eastbound_signal = {
    "kind": "traffic_signals", "id": 99,
    "longitude": 0.0002, "latitude": 0.00003,
    "coordinates": [(0.0002, 0.00003)],
    "tags": {"direction": "W"},
  }
  northbound_signal = {
    "kind": "traffic_signals", "id": 98,
    "longitude": 0.0002, "latitude": 0.00003,
    "coordinates": [(0.0002, 0.00003)],
    "tags": {"direction": "S"},
  }

  matches = project_stop_features_on_roads(
    [road], [eastbound_signal, northbound_signal],
    -0.0005, 0.0, 90.0,
  )
  assert [item["id"] for item in matches] == [99]


def test_route_geometry_supplies_movement_at_the_selected_approach():
  road = {
    "id": 50,
    "node_ids": [1, 2, 3],
    "coordinates": [(-0.001, 0.0), (0.0, 0.0), (0.001, 0.0)],
    "tags": {"highway": "primary"},
  }
  signal = {
    "kind": "traffic_signals", "id": 2,
    "longitude": 0.0, "latitude": 0.0,
    "coordinates": [(0.0, 0.0)],
  }
  route = [(-0.0005, 0.0), (0.0, 0.0), (0.0, 0.0005)]

  matches = project_stop_features_on_roads(
    [road], [signal], -0.0005, 0.0, 90.0, route=route,
  )
  assert len(matches) == 1
  assert matches[0]["route_movement"] == "left"
  assert matches[0]["route_turn_degrees"] < -25.0



def test_route_geometry_classifies_a_right_turn():
  road = {
    "id": 51,
    "node_ids": [1, 2, 3],
    "coordinates": [(-0.001, 0.0), (0.0, 0.0), (0.001, 0.0)],
    "tags": {"highway": "primary"},
  }
  signal = {
    "kind": "traffic_signals", "id": 2,
    "longitude": 0.0, "latitude": 0.0,
    "coordinates": [(0.0, 0.0)],
  }
  route = [(-0.0005, 0.0), (0.0, 0.0), (0.0, -0.0005)]

  matches = project_stop_features_on_roads(
    [road], [signal], -0.0005, 0.0, 90.0, route=route,
  )
  assert len(matches) == 1
  assert matches[0]["route_movement"] == "right"
  assert matches[0]["route_turn_degrees"] > 25.0



def test_oneway_road_is_not_matched_against_its_allowed_direction():
  road = {
    "id": 60,
    "node_ids": [1, 2],
    "coordinates": [(-0.001, 0.0), (0.001, 0.0)],
    "tags": {"highway": "primary", "oneway": "yes"},
  }
  signal = {
    "kind": "traffic_signals", "id": 2,
    "longitude": 0.001, "latitude": 0.0,
    "coordinates": [(0.001, 0.0)],
  }

  assert project_stop_features_on_roads(
    [road], [signal], 0.0005, 0.0, 270.0,
  ) is None



class TestStopTargetTracker:
  @staticmethod
  def target(distance=100.0, target_id=7, kind="traffic_signals", approach=10):
    return {
      "kind": kind, "id": target_id, "distance_m": distance,
      "lateral_m": 0.0, "approach_way_id": approach,
    }

  def test_target_survives_temporary_candidate_dropout(self):
    from openpilot.selfdrive.navigation.stop_path import StopTargetTracker

    tracker = StopTargetTracker()
    assert tracker.update([self.target()], 10.0, now=0.0)["distance_m"] == 100.0
    tracked = tracker.update([], 10.0, now=1.0)
    assert tracked["id"] == 7
    assert tracked["distance_m"] == pytest.approx(90.0)

  def test_new_intersection_cannot_replace_latched_target(self):
    from openpilot.selfdrive.navigation.stop_path import StopTargetTracker

    tracker = StopTargetTracker()
    tracker.update([self.target()], 10.0, now=0.0)
    tracked = tracker.update([self.target(20.0, 8, approach=20)], 10.0, now=1.0)
    assert tracked["id"] == 7
    assert tracked["distance_m"] == pytest.approx(90.0)

  def test_same_target_reacquisition_is_smoothed_not_allowed_to_jump(self):
    from openpilot.selfdrive.navigation.stop_path import StopTargetTracker

    tracker = StopTargetTracker()
    tracker.update([self.target()], 10.0, now=0.0)
    tracked = tracker.update([self.target(80.0)], 10.0, now=1.0)
    # One second of travel predicts 90 m; a noisy 80 m measurement can only
    # correct by the configured 3 m/s rather than creating a 10 m jump.
    assert tracked["distance_m"] == pytest.approx(87.0)

  def test_signal_is_promoted_to_stop_line_on_same_approach(self):
    from openpilot.selfdrive.navigation.stop_path import StopTargetTracker

    tracker = StopTargetTracker()
    tracker.update([self.target(120.0)], 10.0, now=0.0)
    tracked = tracker.update(
      [self.target(100.0, 99, kind="stop_line")], 10.0, now=1.0,
    )
    assert tracked["kind"] == "stop_line"
    assert tracked["id"] == 99

  def test_cross_approach_stop_line_does_not_replace_signal(self):
    from openpilot.selfdrive.navigation.stop_path import StopTargetTracker

    tracker = StopTargetTracker()
    tracker.update([self.target(120.0)], 10.0, now=0.0)
    tracked = tracker.update(
      [self.target(90.0, 99, kind="stop_line", approach=20)], 10.0, now=1.0,
    )
    assert tracked["kind"] == "traffic_signals"
    assert tracked["id"] == 7

  def test_target_completes_after_stopped_debounce_and_does_not_relatch(self):
    from openpilot.selfdrive.navigation.stop_path import StopTargetTracker

    tracker = StopTargetTracker()
    target = self.target(5.0)
    tracker.update([target], 2.0, now=0.0)
    assert tracker.update([target], 0.0, now=1.0) is not None
    assert tracker.update([target], 0.0, now=1.6) is None
    assert tracker.target is None
    assert ("traffic_signals", 7) in tracker.completed_keys
    assert tracker.update([target], 5.0, now=1.7) is None

  def test_target_completes_after_being_passed(self):
    from openpilot.selfdrive.navigation.stop_path import StopTargetTracker

    tracker = StopTargetTracker()
    tracker.update([self.target(10.0)], 10.0, now=0.0)
    assert tracker.update([], 10.0, now=1.0) is not None
    assert tracker.update([], 10.0, now=1.3) is None
    assert tracker.target is None
    assert tracker.last_state == "passed"



def test_road_topology_records_shared_osm_nodes_and_signal_membership():
  roads = [
    {
      "id": 100,
      "node_ids": [1, 2, 3],
      "coordinates": [(-0.001, 0.0), (0.0, 0.0), (0.001, 0.0)],
    },
    {
      "id": 200,
      "node_ids": [4, 2, 5],
      "coordinates": [(0.0, -0.001), (0.0, 0.0), (0.0, 0.001)],
    },
  ]
  features = [
    {"kind": "traffic_signals", "id": 2},
    {"kind": "traffic_signals", "id": 99},
  ]

  annotate_road_topology(roads, features)

  assert roads[0]["junctions"] == [{
    "node_id": 2,
    "longitude": 0.0,
    "latitude": 0.0,
    "way_ids": [200],
    "vertex_index": 1,
  }]
  assert roads[1]["junctions"][0]["way_ids"] == [100]
  assert features[0]["way_ids"] == [100, 200]
  assert features[0]["intersection_ids"] == [2]
  assert features[1]["way_ids"] == []
  assert features[1]["intersection_ids"] == []



def test_unplaced_signal_near_connected_intersection_matches_current_approach():
  roads = [
    {
      "id": 100,
      "node_ids": [1, 2],
      "coordinates": [(-0.001, 0.0), (0.0, 0.0)],
      "tags": {"highway": "primary"},
    },
    {
      "id": 200,
      "node_ids": [3, 2, 4],
      "coordinates": [(0.0, -0.001), (0.0, 0.0), (0.0, 0.001)],
      "tags": {"highway": "secondary"},
    },
  ]
  signal = {
    "kind": "traffic_signals",
    "id": 99,
    "longitude": 0.0,
    "latitude": 0.0002,
    "coordinates": [(0.0, 0.0002)],
    "tags": {"highway": "traffic_signals"},
  }

  matches = project_stop_features_on_roads(
    roads, [signal], longitude=-0.0005, latitude=0.0, bearing=90.0,
  )

  assert len(matches) == 1
  assert matches[0]["id"] == 99
  assert matches[0]["approach_way_id"] == 100
  assert matches[0]["association"] == "intersection_inferred"
  assert matches[0]["confidence"] == pytest.approx(0.7)
  assert matches[0]["intersection_id"] == 2
  assert matches[0]["lateral_m"] == pytest.approx(22.2, abs=1.0)


def test_unplaced_signal_without_topological_intersection_is_not_associated():
  road = {
    "id": 300,
    "node_ids": [1, 2],
    "coordinates": [(-0.001, 0.0), (0.001, 0.0)],
    "tags": {"highway": "primary"},
  }
  signal = {
    "kind": "traffic_signals",
    "id": 99,
    "longitude": 0.0002,
    "latitude": 0.0002,
    "coordinates": [(0.0002, 0.0002)],
    "tags": {"highway": "traffic_signals"},
  }

  matches = project_stop_features_on_roads(
    [road], [signal], longitude=-0.0005, latitude=0.0, bearing=90.0,
  )

  assert matches == []



def test_direction_tag_does_not_reassign_signal_attached_to_cross_street():
  roads = [
    {
      "id": 100,
      "node_ids": [1, 2],
      "coordinates": [(-0.001, 0.0), (0.001, 0.0)],
      "tags": {"highway": "primary"},
    },
    {
      "id": 200,
      "node_ids": [3, 5, 4],
      "coordinates": [(0.0, -0.001), (0.0, 0.0), (0.0, 0.001)],
      "tags": {"highway": "secondary"},
    },
  ]
  cross_street_signal = {
    "kind": "traffic_signals",
    "id": 5,
    "longitude": 0.00002,
    "latitude": 0.00002,
    "coordinates": [(0.00002, 0.00002)],
    "tags": {"highway": "traffic_signals", "direction": "W"},
  }

  matches = project_stop_features_on_roads(
    roads, [cross_street_signal],
    longitude=-0.0005, latitude=0.0, bearing=90.0,
  )

  assert matches == []



def test_stop_index_tracks_existing_tiles_with_stale_or_missing_indexes(tmp_path):
  from openpilot.selfdrive.navigation.stop_index import StopIndex

  map_root = tmp_path / "offline"
  tile = map_root / "46" / "-64" / "46.250000_-63.250000_46.500000_-63.000000"
  tile.parent.mkdir(parents=True)
  tile.write_bytes(b"source tile")
  index = StopIndex(map_root)

  roads, features = index._load([tile], -63.114928, 46.267951, 250.0)

  assert roads == []
  assert features == []
  assert index._missing_sources == (tile,)

