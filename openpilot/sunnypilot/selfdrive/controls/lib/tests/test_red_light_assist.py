from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.red_light_assist import (
  J_OUT,
  MAP_STOP_LATERAL_TOLERANCE,
  MAP_STOP_LINE_BUFFER,
  MAP_TRAFFIC_SIGNAL_BUFFER,
  MODEL_SLOWING_MIN_DECEL,
  OFF_FRAMES,
  ON_FRAMES,
  RED_LIGHT_A_MAX,
  RedLightAssist,
  RedLightAssistMode,
  V_MIN,
)

TIMES = np.asarray(ModelConstants.T_IDXS, dtype=float)


def make_model(v_ego=20.0, decel=0.0, stop_distance=None):
  velocity = np.full(len(TIMES), v_ego, dtype=float)
  if decel:
    velocity = np.maximum(0.0, velocity - decel * TIMES)
  position = v_ego * TIMES
  if stop_distance is not None:
    stop_idx = int(np.argmin(np.abs(TIMES - 2.5)))
    position = stop_distance * TIMES / TIMES[stop_idx]
    velocity[stop_idx:] = 0.0
  return SimpleNamespace(
    position=SimpleNamespace(x=position),
    velocity=SimpleNamespace(x=velocity),
  )


def signal(distance=150.0, lateral=0.0, kind="traffic_signals"):
  return {"distance_m": distance, "lateral_m": lateral, "target_kind": kind}


def run_frames(rla, model, count, v_ego=20.0, lead=False, target=None, features=None,
               a_model=0.0, mode=RedLightAssistMode.map_stop, min_decel=MODEL_SLOWING_MIN_DECEL):
  result = a_model
  for _ in range(count):
    result = rla.update(
      model, v_ego, a_model, lead, False,
      map_features=features, map_stop_target=target, mode=mode,
      min_model_decel=min_decel,
    )
  return result


class TestModelPrediction:
  def test_predicted_deceleration_is_measured_in_m_per_s_squared(self):
    model = make_model(decel=0.6)
    assert RedLightAssist.model_predicted_deceleration(model.velocity.x, 20.0) == pytest.approx(0.6, abs=0.08)

  def test_constant_speed_has_no_predicted_deceleration(self):
    assert RedLightAssist.model_predicted_deceleration(make_model().velocity.x, 20.0) == 0.0

  def test_speed_increase_has_no_predicted_deceleration(self):
    model = make_model(decel=-0.6)
    assert RedLightAssist.model_predicted_deceleration(model.velocity.x, 20.0) == 0.0

  def test_invalid_trajectory_is_rejected(self):
    assert RedLightAssist.model_predicted_deceleration([20.0, 19.0, 18.0], 20.0) == 0.0
    bad = make_model(decel=0.6).velocity.x.copy()
    bad[16] = np.nan
    assert RedLightAssist.model_predicted_deceleration(bad, 20.0) == 0.0
    bad[16] = -0.1
    assert RedLightAssist.model_predicted_deceleration(bad, 20.0) == 0.0

  def test_model_stop_point_rejects_mismatched_or_non_finite_trajectory(self):
    assert RedLightAssist.model_stop_point([0.0, 1.0], [20.0], 20.0) is None
    model = make_model(stop_distance=80.0)
    model.position.x[10] = np.nan
    assert RedLightAssist.model_stop_point(model.position.x, model.velocity.x, 20.0) is None

  def test_full_stop_point_still_works(self):
    model = make_model(stop_distance=80.0)
    assert RedLightAssist.model_stop_point(model.position.x, model.velocity.x, 20.0) == pytest.approx(80.0)


class TestAssistModes:
  def test_off_never_brakes_and_clears_state(self):
    rla = RedLightAssist()
    model = make_model(stop_distance=80.0)
    rla.update(model, 20.0, -0.2, False, False, mode=RedLightAssistMode.model_stop)
    assert rla.active
    assert rla.update(model, 20.0, 0.0, False, False, mode=RedLightAssistMode.off) == 0.0
    assert not rla.active
    assert rla.a_out == 0.0
    assert rla.on_cnt == rla.off_cnt == 0

  def test_model_stop_only_uses_full_stop_prediction(self):
    rla = RedLightAssist()
    model = make_model(decel=0.6)
    result = run_frames(rla, model, ON_FRAMES + 2, target=signal(),
                        mode=RedLightAssistMode.model_stop)
    assert result == 0.0
    assert not rla.active

  def test_model_stop_works_without_any_map_data(self):
    rla = RedLightAssist()
    model = make_model(stop_distance=80.0)
    result = run_frames(rla, model, ON_FRAMES, mode=RedLightAssistMode.model_stop)
    assert rla.active
    assert result < 0.0

  def test_map_stop_uses_fallback_feature_list_when_selected_target_is_missing(self):
    rla = RedLightAssist()
    model = make_model(decel=1.2)
    features = [{"kind": "traffic_signals", "distance_m": 140.0, "lateral_m": 0.0}]
    result = run_frames(rla, model, ON_FRAMES, features=features,
                        mode=RedLightAssistMode.map_stop)
    assert rla.active and result < 0.0

  def test_unknown_mode_is_fail_safe(self):
    rla = RedLightAssist()
    model = make_model(stop_distance=80.0)
    result = run_frames(rla, model, ON_FRAMES, mode=RedLightAssistMode.model_stop)
    assert rla.active
    result = rla.update(model, 20.0, 0.0, False, False, mode=99)
    assert result == 0.0
    assert not rla.active

  def test_string_off_mode_resets_immediately(self):
    rla = RedLightAssist()
    model = make_model(stop_distance=80.0)
    run_frames(rla, model, ON_FRAMES, mode=RedLightAssistMode.model_stop)
    assert rla.active
    assert rla.update(model, 20.0, 0.0, False, False, mode="0") == 0.0
    assert not rla.active

  def test_non_finite_threshold_uses_safe_default(self):
    rla = RedLightAssist()
    model = make_model(decel=0.6)
    result = run_frames(rla, model, ON_FRAMES + 2, target=signal(), min_decel=float("nan"))
    assert result == 0.0
    assert not rla.active

  def test_map_stop_uses_map_and_model_slowdown_before_full_stop(self):
    rla = RedLightAssist()
    model = make_model(decel=1.2)
    assert RedLightAssist.model_stop_point(model.position.x, model.velocity.x, 20.0) is None
    for _ in range(ON_FRAMES - 1):
      assert rla.update(model, 20.0, 0.0, False, False,
                        map_stop_target=signal(), mode=RedLightAssistMode.map_stop) == 0.0
      assert not rla.active
    result = rla.update(model, 20.0, 0.0, False, False,
                        map_stop_target=signal(), mode=RedLightAssistMode.map_stop)
    assert rla.active
    assert result < 0.0

  def test_model_and_map_mode_triggers_on_map_slowdown_before_full_stop(self):
    rla = RedLightAssist()
    model = make_model(decel=1.2)
    result = run_frames(rla, model, ON_FRAMES, target=signal(),
                        mode=RedLightAssistMode.model_and_map_stop)
    assert rla.active and result < 0.0

  def test_model_and_map_mode_keeps_model_stop_when_map_is_missing(self):
    rla = RedLightAssist()
    model = make_model(stop_distance=80.0)
    result = run_frames(rla, model, ON_FRAMES, mode=RedLightAssistMode.model_and_map_stop)
    assert rla.active and result < 0.0

  def test_map_stop_does_not_use_full_model_stop_without_map(self):
    rla = RedLightAssist()
    model = make_model(stop_distance=80.0)
    result = run_frames(rla, model, ON_FRAMES + 2,
                        mode=RedLightAssistMode.map_stop)
    assert result == 0.0
    assert not rla.active


class TestMapActivationGuards:
  def test_map_target_alone_never_triggers_braking(self):
    rla = RedLightAssist()
    result = run_frames(rla, make_model(), ON_FRAMES + 5, target=signal())
    assert result == 0.0
    assert not rla.active
    assert rla.last_map_confirmed

  def test_model_slowdown_without_map_never_triggers_map_stop(self):
    rla = RedLightAssist()
    result = run_frames(rla, make_model(decel=0.6), ON_FRAMES + 5)
    assert result == 0.0
    assert not rla.active
    assert not rla.last_map_confirmed

  def test_adjustable_threshold_blocks_weak_slowdown(self):
    rla = RedLightAssist()
    result = run_frames(rla, make_model(decel=0.6), ON_FRAMES + 2,
                        target=signal(), min_decel=1.0)
    assert result == 0.0
    assert not rla.active

  def test_adjustable_threshold_allows_weaker_slowdown_when_lowered(self):
    rla = RedLightAssist()
    result = run_frames(rla, make_model(decel=0.6), ON_FRAMES,
                        target=signal(), min_decel=0.5)
    assert rla.active and result < 0.0

  def test_lead_presence_blocks_both_map_and_model_stop_modes(self):
    model = make_model(decel=0.6)
    for mode in (RedLightAssistMode.model_stop, RedLightAssistMode.map_stop, RedLightAssistMode.model_and_map_stop):
      rla = RedLightAssist()
      result = run_frames(rla, model, ON_FRAMES + 2, lead=True, target=signal(), mode=mode)
      assert result == 0.0
      assert not rla.active

  def test_low_speed_handoff_blocks_map_and_model_stop_modes(self):
    speed = V_MIN - 0.1
    model = make_model(v_ego=speed, decel=0.6)
    for mode in (RedLightAssistMode.model_stop, RedLightAssistMode.map_stop, RedLightAssistMode.model_and_map_stop):
      rla = RedLightAssist()
      result = run_frames(rla, model, ON_FRAMES + 2, v_ego=speed, target=signal(), mode=mode)
      assert result == 0.0
      assert not rla.active

  def test_reset_state_clears_active_assist_immediately(self):
    rla = RedLightAssist()
    model = make_model(decel=1.2)
    run_frames(rla, model, ON_FRAMES, target=signal())
    assert rla.active
    result = rla.update(model, 20.0, -0.2, False, True,
                        map_stop_target=signal(), mode=RedLightAssistMode.map_stop)
    assert result == -0.2
    assert not rla.active
    assert rla.a_out == 0.0
    assert rla.on_cnt == rla.off_cnt == 0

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
    result = run_frames(rla, make_model(decel=0.6), ON_FRAMES + 2, target=bad_target)
    assert result == 0.0
    assert not rla.active
    assert not rla.last_map_confirmed

  def test_exact_250m_and_lateral_boundary_are_accepted(self):
    distance, confirmed, buffer = RedLightAssist._map_stop_distance([], signal(250.0, 12.0))
    assert (distance, confirmed, buffer) == (250.0, True, MAP_TRAFFIC_SIGNAL_BUFFER)


class TestMapTargetAndAcceleration:
  def test_stop_line_has_priority_over_signal_node_within_intersection_margin(self):
    features = [
      {"kind": "traffic_signals", "id": 7, "distance_m": 120.0, "lateral_m": 0.0},
      {"kind": "stop_line", "id": 99, "distance_m": 110.0, "lateral_m": 0.0},
    ]
    distance, confirmed, buffer = RedLightAssist._map_stop_distance(features)
    assert distance == 110.0
    assert confirmed
    assert buffer == MAP_STOP_LINE_BUFFER

  def test_invalid_selected_target_falls_back_to_nearest_valid_feature(self):
    features = [
      {"kind": "traffic_signals", "distance_m": 180.0, "lateral_m": 1.0},
      {"kind": "stop_line", "distance_m": 90.0, "lateral_m": 2.0},
      {"kind": "traffic_signals", "distance_m": 40.0, "lateral_m": 20.0},
    ]
    distance, confirmed, buffer = RedLightAssist._map_stop_distance(features, signal(251.0))
    assert distance == 90.0
    assert confirmed
    assert buffer == MAP_STOP_LINE_BUFFER

  def test_newly_available_stop_line_replaces_sticky_signal_target(self):
    features = [
      {"kind": "traffic_signals", "id": 7, "distance_m": 120.0, "lateral_m": 0.0},
      {"kind": "stop_line", "id": 99, "distance_m": 100.0, "lateral_m": 0.0},
    ]
    distance, confirmed, buffer = RedLightAssist._map_stop_distance(features, signal(120.0))
    assert distance == 100.0
    assert confirmed
    assert buffer == MAP_STOP_LINE_BUFFER

  def test_nearer_map_target_pulls_model_stop_forward(self):
    model = make_model(v_ego=12.0, stop_distance=150.0)
    rla = RedLightAssist()
    run_frames(rla, model, 100, v_ego=12.0, target=signal(80.0),
               mode=RedLightAssistMode.model_and_map_stop)
    expected = min(RED_LIGHT_A_MAX, 12.0 ** 2 / (2.0 * (80.0 - 5.0)))
    assert rla.a_out == pytest.approx(-expected)

  def test_farther_map_target_never_moves_model_stop_later(self):
    model = make_model(v_ego=12.0, stop_distance=40.0)
    rla = RedLightAssist()
    run_frames(rla, model, 100, v_ego=12.0, target=signal(150.0),
               mode=RedLightAssistMode.model_and_map_stop)
    expected = min(RED_LIGHT_A_MAX, 12.0 ** 2 / (2.0 * (40.0 - 15.0)))
    assert rla.a_out == pytest.approx(-expected)

  def test_traffic_signal_and_stop_line_use_their_existing_buffers(self):
    assert RedLightAssist._map_stop_distance([], signal(kind="stop_line"))[2] == MAP_STOP_LINE_BUFFER
    assert RedLightAssist._map_stop_distance([], signal(kind="traffic_signals"))[2] == MAP_TRAFFIC_SIGNAL_BUFFER

  def test_final_acceleration_is_minimum_of_model_and_assist(self):
    rla = RedLightAssist()
    model = make_model(decel=1.2)
    run_frames(rla, model, ON_FRAMES, target=signal(), a_model=-0.8)
    result = rla.update(model, 20.0, -0.8, False, False, map_stop_target=signal())
    assert result == min(-0.8, rla.a_out)

  def test_braking_ramps_in_and_fades_out(self):
    rla = RedLightAssist()
    model = make_model(decel=1.2)
    run_frames(rla, model, 50, target=signal())
    previous = rla.a_out
    assert previous < 0.0

    rla.update(model, 20.0, 0.0, False, False, mode=RedLightAssistMode.map_stop)
    assert rla.a_out == pytest.approx(min(0.0, previous + J_OUT * rla.dt))

    for _ in range(OFF_FRAMES + 60):
      rla.update(model, 20.0, 0.0, False, False, mode=RedLightAssistMode.map_stop)
    assert not rla.active
    assert rla.a_out == 0.0

  def test_required_deceleration_is_capped(self):
    rla = RedLightAssist()
    run_frames(rla, make_model(v_ego=30.0, decel=1.2), 100,
               v_ego=30.0, target=signal(1.0))
    assert rla.a_out == pytest.approx(-RED_LIGHT_A_MAX)
