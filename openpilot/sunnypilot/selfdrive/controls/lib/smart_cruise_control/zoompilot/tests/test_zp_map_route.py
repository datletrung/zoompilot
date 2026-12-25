"""Tests for route availability gating of map-based slowdown."""

from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.zoompilot.map_route import (
  MapSlowdownMode, map_slowdown_enabled, read_map_slowdown_mode,
)


class FakeParams:
  def __init__(self, value):
    self.value = value

  def get(self, key, return_default=False):
    assert key == "MapSlowdownMode"
    return self.value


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
