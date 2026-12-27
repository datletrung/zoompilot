import json

import pytest

from openpilot.selfdrive.ui.sunnypilot.onroad.map_stop_distance import (
  STOP_SPEED_THRESHOLD,
  STOP_TARGET_MAX_AGE,
  format_stop_distance,
  is_turn_maneuver,
  is_vehicle_moving,
  parse_stop_target,
  should_display_stop_target,
)


def target_payload(**overrides):
  payload = {
    "valid": True,
    "state": "approaching",
    "target_kind": "traffic_signals",
    "distance_m": 180.0,
    "lateral_m": 0.0,
    "timestamp": 99.5,
  }
  payload.update(overrides)
  return json.dumps(payload)


class TestParseStopTarget:
  def test_parses_a_fresh_traffic_light_target(self):
    result = parse_stop_target(target_payload(), now=100.0)
    assert result == {
      "kind": "traffic_signals",
      "label": "TRAFFIC LIGHT",
      "state": "approaching",
      "distance_m": 180.0,
    }

  @pytest.mark.parametrize("kind,label", [
    ("stop_line", "STOP LINE"),
    ("stop", "STOP SIGN"),
    ("give_way", "YIELD SIGN"),
  ])
  def test_labels_other_mapped_controls(self, kind, label):
    result = parse_stop_target(target_payload(target_kind=kind), now=100.0)
    assert result["label"] == label

  def test_at_line_is_kept_as_a_distinct_state(self):
    result = parse_stop_target(target_payload(state="at_line", distance_m=0.5), now=100.0)
    assert result["state"] == "at_line"

  def test_passed_target_is_hidden(self):
    assert parse_stop_target(target_payload(state="passed", distance_m=-3.0), now=100.0) is None

  def test_stale_target_is_hidden(self):
    raw = target_payload(timestamp=100.0 - STOP_TARGET_MAX_AGE - 0.01)
    assert parse_stop_target(raw, now=100.0) is None

  def test_future_timestamp_is_rejected(self):
    assert parse_stop_target(target_payload(timestamp=100.1), now=100.0) is None

  @pytest.mark.parametrize("overrides", [
    {"valid": False},
    {"target_kind": "unknown"},
    {"distance_m": 0.0},
    {"distance_m": 250.1},
    {"lateral_m": 12.1},
    {"distance_m": float("nan")},
    {"lateral_m": float("inf")},
  ])
  def test_invalid_target_is_hidden(self, overrides):
    raw = target_payload(**overrides)
    assert parse_stop_target(raw, now=100.0) is None

  def test_malformed_json_is_rejected(self):
    assert parse_stop_target("{", now=100.0) is None


class TestVehicleMoving:
  @pytest.mark.parametrize("speed", [0.0, 0.1, -0.2, STOP_SPEED_THRESHOLD])
  def test_stopped_or_nearly_stopped_vehicle_hides_badge(self, speed):
    assert not is_vehicle_moving(speed)

  @pytest.mark.parametrize("speed", [0.31, 1.0, -3.0])
  def test_moving_vehicle_shows_badge(self, speed):
    assert is_vehicle_moving(speed)

  @pytest.mark.parametrize("speed", [None, float("nan"), float("inf"), "invalid"])
  def test_invalid_speed_hides_badge(self, speed):
    assert not is_vehicle_moving(speed)


class TestDisplayGate:
  def test_target_is_hidden_when_assist_is_not_actively_braking(self):
    target = parse_stop_target(target_payload(), now=100.0)
    assert not should_display_stop_target(target, 15.0, False)

  def test_target_is_shown_when_assist_is_braking_and_vehicle_is_moving(self):
    target = parse_stop_target(target_payload(), now=100.0)
    assert should_display_stop_target(target, 15.0, True)

  def test_target_stays_hidden_at_a_standstill_even_with_assist_flag(self):
    target = parse_stop_target(target_payload(), now=100.0)
    assert not should_display_stop_target(target, 0.0, True)

  def test_missing_target_is_never_shown(self):
    assert not should_display_stop_target(None, 15.0, True)


class TestNavigationPriority:
  @pytest.mark.parametrize("modifier", [
    "left",
    "right",
    "slight left",
    "slight right",
    "sharp left",
    "sharp right",
    "u-turn",
    "uturn",
  ])
  def test_turn_maneuvers_are_detected(self, modifier):
    assert is_turn_maneuver(modifier)

  @pytest.mark.parametrize("modifier", [
    "",
    "straight",
    "none",
    None,
  ])
  def test_non_turn_maneuvers_are_not_detected(self, modifier):
    assert not is_turn_maneuver(modifier)

  def test_navigation_turn_hides_map_stop(self):
    target = parse_stop_target(target_payload(), now=100.0)
    assert not should_display_stop_target(target, 15.0, True, navigation_turn_active=True)

  def test_straight_navigation_does_not_hide_map_stop(self):
    target = parse_stop_target(target_payload(), now=100.0)
    assert should_display_stop_target(target, 15.0, True, navigation_turn_active=False)


class TestFormatStopDistance:
  def test_metric_distance(self):
    assert format_stop_distance(247.0, True) == "250 m"
    assert format_stop_distance(1240.0, True) == "1.2 km"

  def test_imperial_distance(self):
    assert format_stop_distance(100.0, False) == "350 ft"
    assert format_stop_distance(2000.0, False) == "1.2 mi"
