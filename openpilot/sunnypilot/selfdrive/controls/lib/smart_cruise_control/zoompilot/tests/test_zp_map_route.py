"""Tests for route-aware filtering of map-based curve slowdown."""

from types import SimpleNamespace

from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.zoompilot.map_route import (
  MapSlowdownMode, distance_to_route, is_turn_maneuver, map_slowdown_enabled, map_target_allowed,
  read_map_slowdown_mode, target_on_route,
)


class FakeParams:
  def __init__(self, value):
    self.value = value

  def get(self, key, return_default=False):
    assert key == "MapSlowdownMode"
    return self.value


def instruction(distance=100., maneuver_type="turn", modifier="right"):
  return SimpleNamespace(maneuverDistance=distance, maneuverType=maneuver_type, maneuverModifier=modifier)


def route_straight():
  return [SimpleNamespace(latitude=0., longitude=0.),
          SimpleNamespace(latitude=0., longitude=0.002)]


def test_off_never_allows_map_slowdown():
  assert not map_slowdown_enabled(MapSlowdownMode.off, route_available=True)
  assert not map_slowdown_enabled(MapSlowdownMode.off, route_available=False)


def test_always_on_does_not_depend_on_navigation():
  assert map_slowdown_enabled(MapSlowdownMode.always_on, route_available=True)
  assert map_slowdown_enabled(MapSlowdownMode.always_on, route_available=False)


def test_route_available_mode_requires_a_valid_navigation_route():
  assert map_slowdown_enabled(MapSlowdownMode.route_available_only, route_available=True)
  assert not map_slowdown_enabled(MapSlowdownMode.route_available_only, route_available=False)


def test_invalid_mode_falls_back_to_legacy_always_on():
  assert map_slowdown_enabled(99, route_available=False)
  assert read_map_slowdown_mode(FakeParams("99")) == MapSlowdownMode.always_on


def test_missing_mode_defaults_to_legacy_always_on():
  assert read_map_slowdown_mode(FakeParams(None)) == MapSlowdownMode.always_on


def test_zero_mode_is_preserved_as_off():
  assert read_map_slowdown_mode(FakeParams("0")) == MapSlowdownMode.off


def test_target_on_active_route_matches_route_polyline():
  coords = route_straight()
  assert target_on_route(0., 0.001, coords)
  assert distance_to_route(0., 0.001, coords) < 0.1


def test_target_on_side_street_is_rejected_from_straight_route():
  coords = route_straight()
  assert not target_on_route(0.001, 0.001, coords)
  assert distance_to_route(0.001, 0.001, coords) > 100.


def test_route_mode_rejects_targets_at_straight_through_intersection():
  coords = route_straight()
  assert not map_target_allowed(110., MapSlowdownMode.route_available_only, True,
                                instruction(100., "continue", "straight"), True,
                                0., 0.001, coords)


def test_end_of_road_turns_are_recognized():
  assert is_turn_maneuver(instruction(100., "end of road", "left"))


def test_route_mode_accepts_turn_target_only_when_enabled():
  turn = instruction(100., "turn", "right")
  coords = [
    SimpleNamespace(latitude=0., longitude=0.),
    SimpleNamespace(latitude=0., longitude=0.001),
    SimpleNamespace(latitude=0.001, longitude=0.001),
  ]
  assert is_turn_maneuver(turn)
  assert not map_target_allowed(110., MapSlowdownMode.route_available_only, True, turn, False,
                                0., 0.001, coords)
  assert map_target_allowed(110., MapSlowdownMode.route_available_only, True, turn, True,
                            0., 0.001, coords)


def test_route_mode_keeps_curve_targets_away_from_the_next_maneuver():
  straight = instruction(400., "continue", "straight")
  coords = route_straight()
  assert map_target_allowed(150., MapSlowdownMode.route_available_only, True, straight, False,
                            0., 0.001, coords)


def test_route_mode_rejects_targets_without_route_geometry():
  assert not map_target_allowed(100., MapSlowdownMode.route_available_only, True,
                                instruction(), True, 0., 0.001, None)


def test_route_mode_rejects_targets_without_a_valid_route():
  assert not map_target_allowed(100., MapSlowdownMode.route_available_only, False,
                                instruction(), True, 0., 0.001, route_straight())


def test_always_on_preserves_existing_target_behavior():
  assert map_target_allowed(100., MapSlowdownMode.always_on, False, instruction(), False)
