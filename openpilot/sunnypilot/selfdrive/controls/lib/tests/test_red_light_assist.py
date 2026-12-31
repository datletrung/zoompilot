from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.red_light_assist import (
  MAP_STOP_LATERAL_TOLERANCE,
  MAP_STOP_LINE_BUFFER,
  MAP_TRAFFIC_SIGNAL_BUFFER,
  MODEL_SLOWING_MIN_DECEL,
  RED_LIGHT_MIN_ENGAGE_SPEED,
  RED_LIGHT_MIN_HOLD_SPEED,
  RED_LIGHT_NEAR_TARGET_DISTANCE,
  RED_LIGHT_A_MAX,
  RedLightAssist,
  V_MIN,
)

TIMES = np.asarray(ModelConstants.T_IDXS, dtype=float)


def make_model(v_ego=20.0, decel=0.0, stop_distance=None, path_curvature=0.0,
               should_stop=False):
  velocity = np.maximum(0.0, v_ego - decel * TIMES)
  position = np.concatenate(([0.0], np.cumsum(
    0.5 * (velocity[:-1] + velocity[1:]) * np.diff(TIMES)
  )))
  if stop_distance is not None:
    stop_idx = int(np.argmin(np.abs(TIMES - 2.5)))
    velocity[stop_idx:] = 0.0
    position[stop_idx:] = stop_distance
  lateral = 0.5 * path_curvature * position ** 2
  return SimpleNamespace(
    position=SimpleNamespace(x=position, y=lateral),
    velocity=SimpleNamespace(x=velocity),
    action=SimpleNamespace(shouldStop=should_stop),
  )


def signal(distance=150.0, lateral=0.0, kind="traffic_signals"):
  return {"distance_m": distance, "lateral_m": lateral, "target_kind": kind}


def expected_assist_accel(speed, distance, buffer=MAP_TRAFFIC_SIGNAL_BUFFER):
  required = speed ** 2 / (2.0 * max(distance - buffer, 1.0))
  return -min(RED_LIGHT_A_MAX, required)




def run_frames(rla, model, count, v_ego=20.0, lead=False, target=None, features=None,
               a_model=0.0):
  result = a_model
  for _ in range(count):
    result = rla.update(
      model, v_ego, a_model, lead, False,
      map_features=features, map_stop_target=target,
    )
  return result


class TestModelPrediction:
  def test_predicted_deceleration_uses_the_shortened_one_to_two_second_window(self):
    model = make_model(decel=0.6)
    assert RedLightAssist.model_predicted_deceleration(model.velocity.x, 20.0) == pytest.approx(0.6, abs=0.08)

  def test_constant_speed_has_no_predicted_deceleration(self):
    assert RedLightAssist.model_predicted_deceleration(make_model().velocity.x, 20.0) == 0.0

  def test_speed_increase_has_no_predicted_deceleration(self):
    model = make_model(decel=-0.6)
    assert RedLightAssist.model_predicted_deceleration(model.velocity.x, 20.0) == 0.0
    assert RedLightAssist.model_predicts_acceleration(model.velocity.x, 20.0)

  def test_invalid_trajectory_is_rejected(self):
    assert RedLightAssist.model_predicted_deceleration([20.0, 19.0, 18.0], 20.0) == 0.0
    bad = make_model(decel=0.6).velocity.x.copy()
    bad[16] = np.nan
    assert RedLightAssist.model_predicted_deceleration(bad, 20.0) == 0.0
    bad[16] = -0.1
    assert RedLightAssist.model_predicted_deceleration(bad, 20.0) == 0.0


class TestMapStopActivation:
  def test_map_target_alone_never_triggers_braking(self):
    rla = RedLightAssist()
    result = run_frames(rla, make_model(), 20, target=signal())
    assert result == 0.0
    assert not rla.active
    assert rla.last_map_confirmed

  def test_model_slowdown_without_map_never_triggers_braking(self):
    rla = RedLightAssist()
    result = run_frames(rla, make_model(decel=1.2), 20)
    assert result == 0.0
    assert not rla.active
    assert not rla.last_map_confirmed

  def test_velocity_trajectory_stop_intent_triggers_without_should_stop(self):
    rla = RedLightAssist()
    result = rla.update(
      make_model(decel=1.2), 20.0, 0.0, False, False,
      map_stop_target=signal(),
    )
    assert rla.active
    assert result == pytest.approx(expected_assist_accel(20.0, 150.0, buffer=20.0))

  def test_should_stop_hold_flag_alone_never_triggers_map_braking(self):
    rla = RedLightAssist()
    result = run_frames(rla, make_model(should_stop=True), 20, target=signal())
    assert result == 0.0
    assert not rla.active

  def test_predicted_stopping_distance_must_align_with_mapped_line(self):
    rla = RedLightAssist()
    result = run_frames(rla, make_model(decel=1.2), 1, target=signal(150.0))
    assert rla.active
    assert result == pytest.approx(expected_assist_accel(20.0, 150.0))

    wrong_target = RedLightAssist()
    result = run_frames(wrong_target, make_model(decel=1.2), 1, target=signal(60.0))
    assert result == 0.0
    assert not wrong_target.active

  def test_explicit_predicted_stop_at_the_mapped_line_triggers_immediately(self):
    rla = RedLightAssist()
    result = rla.update(
      make_model(stop_distance=135.0), 20.0, 0.0, False, False,
      map_stop_target=signal(150.0),
    )
    assert rla.active
    assert result == pytest.approx(expected_assist_accel(20.0, 150.0))

  def test_curve_slowdown_does_not_trigger_a_mapped_stop(self):
    rla = RedLightAssist()
    model = make_model(decel=1.2, path_curvature=0.005)
    result = run_frames(rla, model, 10, target=signal(150.0))
    assert result == 0.0
    assert not rla.active



  def test_feature_list_is_a_fallback_when_selected_target_is_missing(self):
    rla = RedLightAssist()
    features = [{"kind": "traffic_signals", "distance_m": 150.0, "lateral_m": 0.0}]
    result = run_frames(rla, make_model(decel=1.2), 1, features=features)
    assert rla.active and result == pytest.approx(expected_assist_accel(20.0, 150.0))

  def test_a_model_stop_prediction_without_map_data_is_ignored(self):
    rla = RedLightAssist()
    result = run_frames(rla, make_model(stop_distance=80.0), 20)
    assert result == 0.0
    assert not rla.active

  def test_lead_presence_immediately_disables_map_assist(self):
    rla = RedLightAssist()
    result = run_frames(rla, make_model(decel=1.2), 1, lead=True, target=signal())
    assert result == 0.0
    assert not rla.active

  def test_lead_stop_before_the_mapped_line_does_not_trigger_map_braking(self):
    rla = RedLightAssist()
    result = run_frames(rla, make_model(decel=1.2), 1, lead=True, target=signal(60.0))
    assert result == 0.0
    assert not rla.active

  def test_new_engagement_is_blocked_below_three_meters_per_second(self):
    speed = RED_LIGHT_MIN_ENGAGE_SPEED - 0.1
    rla = RedLightAssist()
    result = rla.update(make_model(v_ego=speed, decel=1.2), speed, 0.0, False, False,
                        map_stop_target=signal(25.0))
    assert result == 0.0
    assert not rla.active

  def test_very_low_speed_does_not_start_a_new_map_stop(self):
    speed = V_MIN - 0.1
    rla = RedLightAssist()
    result = run_frames(rla, make_model(v_ego=speed, decel=1.2), 20,
                        v_ego=speed, target=signal())
    assert result == 0.0
    assert not rla.active

  def test_reset_state_clears_active_assist_immediately(self):
    rla = RedLightAssist()
    run_frames(rla, make_model(decel=1.2), 1, target=signal())
    assert rla.active
    result = rla.update(
      make_model(decel=1.2), 20.0, -0.2, False, True,
      map_stop_target=signal(),
    )
    assert result == -0.2
    assert not rla.active
    assert rla.a_out == 0.0

  def test_hud_assist_state_is_true_only_when_map_assist_adds_braking(self):
    rla = RedLightAssist()
    model = make_model(decel=1.2)
    output = run_frames(rla, model, 1, target=signal())

    assert rla.active
    assert output == pytest.approx(expected_assist_accel(20.0, 150.0))
    assert rla.is_assisting(0.0, output)
    assert not rla.is_assisting(output, output)

    rla.reset()
    assert not rla.is_assisting(0.0, output)

class TestMapTargetValidation:
  @pytest.mark.parametrize("bad_target", [
    signal(distance=0.0),
    signal(distance=-1.0),
    signal(distance=250.1),
    signal(lateral=MAP_STOP_LATERAL_TOLERANCE + 0.1),
    signal(kind="stop"),
    {"distance_m": float("nan"), "lateral_m": 0.0, "target_kind": "traffic_signals"},
    {"distance_m": 100.0, "lateral_m": float("inf"), "target_kind": "traffic_signals"},
  ])
  def test_invalid_or_off_path_target_does_not_trigger(self, bad_target):
    rla = RedLightAssist()
    result = run_frames(rla, make_model(decel=1.2), 20, target=bad_target)
    assert result == 0.0
    assert not rla.active
    assert not rla.last_map_confirmed

  def test_exact_distance_and_lateral_boundaries_are_accepted(self):
    distance, confirmed, buffer = RedLightAssist._map_stop_distance([], signal(250.0, 12.0))
    assert (distance, confirmed, buffer) == (250.0, True, MAP_TRAFFIC_SIGNAL_BUFFER)

  def test_stop_line_has_priority_over_a_signal_node_within_the_intersection_margin(self):
    features = [
      {"kind": "traffic_signals", "id": 7, "distance_m": 120.0, "lateral_m": 0.0},
      {"kind": "stop_line", "id": 99, "distance_m": 110.0, "lateral_m": 0.0},
    ]
    distance, confirmed, buffer = RedLightAssist._map_stop_distance(features)
    assert distance == 110.0
    assert confirmed
    assert buffer == MAP_STOP_LINE_BUFFER

  def test_newly_available_stop_line_replaces_the_selected_signal_node(self):
    features = [
      {"kind": "traffic_signals", "id": 7, "distance_m": 120.0, "lateral_m": 0.0},
      {"kind": "stop_line", "id": 99, "distance_m": 100.0, "lateral_m": 0.0},
    ]
    distance, confirmed, buffer = RedLightAssist._map_stop_distance(features, signal(120.0))
    assert distance == 100.0
    assert confirmed
    assert buffer == MAP_STOP_LINE_BUFFER

  def test_signal_and_stop_line_use_requested_default_buffers(self):
    assert MAP_STOP_LINE_BUFFER == 10.0
    assert MAP_TRAFFIC_SIGNAL_BUFFER == 20.0
    assert RedLightAssist._map_stop_distance([], signal(kind="stop_line"))[2] == 10.0
    assert RedLightAssist._map_stop_distance([], signal(kind="traffic_signals"))[2] == 20.0


  def test_positive_acceleration_candidate_releases_map_braking_immediately(self):
    rla = RedLightAssist()
    slowing = make_model(decel=1.2)
    run_frames(rla, slowing, 1, target=signal())
    assert rla.active and rla.a_out < 0.0

    result = rla.update(slowing, 20.0, 0.2, False, False, map_stop_target=signal())
    assert result == 0.2
    assert not rla.active
    assert rla.a_out == 0.0

  def test_acceleration_handoff_has_no_confirmation_delay(self):
    rla = RedLightAssist()
    slowing = make_model(decel=1.2)
    run_frames(rla, slowing, 1, target=signal())
    result = rla.update(slowing, 20.0, 0.2, False, False, map_stop_target=signal())
    assert result == 0.2
    assert not rla.active
    assert rla.a_out == 0.0

  def test_predicted_acceleration_releases_even_before_action_acceleration_turns_positive(self):
    rla = RedLightAssist()
    slowing = make_model(decel=1.2)
    run_frames(rla, slowing, 1, target=signal())
    assert rla.active

    result = rla.update(make_model(decel=-0.6), 20.0, 0.0, False, False, map_stop_target=signal())
    assert result == 0.0
    assert not rla.active
    assert rla.a_out == 0.0

  def test_map_assist_does_not_override_stronger_model_braking(self):
    rla = RedLightAssist()
    model = make_model(decel=1.2)
    run_frames(rla, model, 1, target=signal(), a_model=-0.8)
    assert rla.active
    result = rla.update(model, 20.0, -0.8, False, False, map_stop_target=signal())
    assert result == min(-0.8, rla.a_out)

  def test_map_braking_is_held_for_half_a_second_after_stop_intent_dropout(self):
    rla = RedLightAssist()
    model = make_model(decel=1.2)
    run_frames(rla, model, 1, target=signal())
    assert rla.a_out < 0.0

    no_intent = make_model()
    for _ in range(9):
      result = rla.update(no_intent, 20.0, 0.0, False, False, map_stop_target=signal())
      assert rla.active
      assert result < 0.0

    result = rla.update(no_intent, 20.0, 0.0, False, False, map_stop_target=signal())
    assert result == 0.0
    assert not rla.active
    assert rla.a_out == 0.0

  def test_stop_intent_returning_during_debounce_keeps_assist_latched(self):
    rla = RedLightAssist()
    slowing = make_model(decel=1.2)
    run_frames(rla, slowing, 1, target=signal())

    rla.update(make_model(), 20.0, 0.0, False, False, map_stop_target=signal())
    assert rla.active
    rla.update(slowing, 20.0, 0.0, False, False, map_stop_target=signal())
    assert rla.active
    assert rla.disengage_timer == 0.0

  def test_completed_stop_target_does_not_keep_map_braking_active(self):
    rla = RedLightAssist()
    run_frames(rla, make_model(decel=1.2), 1, target=signal())
    assert rla.a_out < 0.0
    rla.map_target_tracker.target["distance_m"] = -3.0

    result = rla.update(make_model(), 20.0, 0.0, False, False)
    assert result == 0.0
    assert not rla.active
    assert rla.a_out == 0.0

  def test_stop_request_uses_the_full_braking_limit_once_started(self):
    rla = RedLightAssist()
    rla.started_target = ("traffic_signals", signal(6.0).get("target_id"))
    result = rla.update(
      make_model(v_ego=30.0, stop_distance=1.0), 30.0, 0.0, False, False,
      map_stop_target=signal(6.0),
    )
    assert rla.a_out == pytest.approx(-RED_LIGHT_A_MAX)
    assert result == pytest.approx(-RED_LIGHT_A_MAX)



class TestLatchedMapTarget:
  def test_selected_target_survives_mapsd_dropout(self):
    rla = RedLightAssist()
    model = make_model(decel=1.2)
    target = {
      "target_kind": "traffic_signals", "target_id": 7,
      "distance_m": 100.0, "lateral_m": 0.0, "approach_way_id": 10,
    }
    rla.update(model, 20.0, 0.0, False, False, map_stop_target=target)
    before = rla.map_target_tracker.target["distance_m"]
    rla.update(model, 20.0, 0.0, False, False, map_stop_target=None, map_features=[])
    assert rla.map_target_tracker.target["id"] == 7
    assert rla.map_target_tracker.target["distance_m"] < before
    assert rla.last_map_confirmed

  def test_different_intersection_cannot_replace_latched_target(self):
    rla = RedLightAssist()
    model = make_model(decel=1.2)
    first = {
      "target_kind": "traffic_signals", "target_id": 7,
      "distance_m": 100.0, "lateral_m": 0.0, "approach_way_id": 10,
    }
    second = {
      "target_kind": "traffic_signals", "target_id": 8,
      "distance_m": 20.0, "lateral_m": 0.0, "approach_way_id": 20,
    }
    rla.update(model, 20.0, 0.0, False, False, map_stop_target=first)
    rla.update(model, 20.0, 0.0, False, False, map_stop_target=second)
    assert rla.map_target_tracker.target["id"] == 7

  def test_green_acceleration_releases_braking_without_forgetting_target(self):
    rla = RedLightAssist()
    slowing = make_model(decel=1.2)
    target = {
      "target_kind": "traffic_signals", "target_id": 7,
      "distance_m": 150.0, "lateral_m": 0.0, "approach_way_id": 10,
    }
    rla.update(slowing, 20.0, 0.0, False, False, map_stop_target=target)
    rla.update(make_model(decel=-0.6), 20.0, 0.0, False, False, map_stop_target=None)
    assert rla.map_target_tracker.target["id"] == 7
    assert not rla.active

  def test_target_tracker_releases_after_vehicle_stops(self):
    rla = RedLightAssist()
    target = {
      "target_kind": "traffic_signals", "target_id": 7,
      "distance_m": 5.0, "lateral_m": 0.0, "approach_way_id": 10,
    }
    model = make_model(decel=1.2)
    rla.update(model, 2.0, 0.0, False, False, map_stop_target=target)
    for _ in range(14):
      rla.update(make_model(v_ego=0.0), 0.0, 0.0, False, False, map_stop_target=target)
    assert rla.map_target_tracker.target is None
    assert ("traffic_signals", 7) in rla.map_target_tracker.completed_keys


@pytest.mark.parametrize("distance", [80.0, 50.0])
def test_new_target_can_start_when_required_decel_exceeds_three_mps2(distance):
  v = 18.0
  times = np.asarray(ModelConstants.T_IDXS)
  decel = v ** 2 / (2 * (distance - 20.0))
  t = np.minimum(times, v / decel)
  model = SimpleNamespace(velocity=SimpleNamespace(x=v - decel * t),
                          position=SimpleNamespace(x=v * t - 0.5 * decel * t ** 2, y=0 * times))
  features = [{"kind": "traffic_signals", "id": 1, "distance_m": distance, "lateral_m": 0.0}]
  assist = RedLightAssist()
  assist.update(model, v, -1.0, False, False, map_features=features)
  assert assist.active
  if distance == 50.0:
    assert assist.a_out == pytest.approx(-RED_LIGHT_A_MAX)



class TestReconciledActivation:
  def test_braking_remains_active_below_three_mps_until_half_mps(self):
    assist = RedLightAssist()
    target = signal(150.0)
    assist.update(make_model(decel=1.2), 20.0, 0.0, False, False, map_stop_target=target)
    assert assist.active
    held = assist.update(make_model(v_ego=2.0, decel=0.2), 2.0, 0.0, False, False, map_stop_target=target)
    assert assist.active and held < 0.0
    crawl = assist.update(make_model(v_ego=0.6, decel=0.1), 0.6, 0.0, False, False, map_stop_target=target)
    assert assist.active and crawl < 0.0
    stopped = assist.update(make_model(v_ego=0.4), 0.4, 0.0, False, False, map_stop_target=target)
    assert not assist.active and stopped == 0.0

  def test_near_zero_buffered_distance_never_increases_braking(self):
    assist = RedLightAssist()
    assist.update(make_model(decel=1.2), 20.0, 0.0, False, False, map_stop_target=signal(60.0))
    previous = assist.a_out
    assert previous < 0.0
    assist.map_target_tracker.target["distance_m"] = MAP_TRAFFIC_SIGNAL_BUFFER + RED_LIGHT_NEAR_TARGET_DISTANCE + 0.1
    result = assist.update(make_model(v_ego=6.0, decel=1.2), 6.0, 0.0, False, False)
    assert assist.active
    assert assist.a_out >= previous
    assert result >= previous

  def test_stable_stop_mismatch_falls_through_to_projected_stop(self):
    assist = RedLightAssist()
    model = make_model(v_ego=15.0, decel=0.8)
    velocity, position = model.velocity.x.copy(), model.position.x.copy()
    stop_idx = int(np.argmin(np.abs(TIMES - 2.5)))
    velocity[stop_idx:] = 0.0
    position[stop_idx:] = 200.0
    model.velocity.x, model.position.x = velocity, position
    result = assist.update(model, 15.0, 0.0, False, False, map_stop_target=signal(45.0))
    assert assist.active and result < 0.0

  def test_green_light_prediction_releases_immediately(self):
    assist = RedLightAssist()
    target = signal(150.0)
    assist.update(make_model(decel=1.2), 20.0, 0.0, False, False, map_stop_target=target)
    assert assist.active
    result = assist.update(make_model(decel=-0.6), 10.0, 0.0, False, False, map_stop_target=target)
    assert not assist.active
    assert result == 0.0
    assert assist.rejection_reason == "model_accel"
