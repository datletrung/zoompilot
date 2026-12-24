from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.red_light_assist import (
  J_OUT,
  MAP_STOP_LATERAL_TOLERANCE,
  MAP_STOP_LINE_BUFFER,
  MAP_TRAFFIC_SIGNAL_BUFFER,
  MODEL_SLOWING_LATE_WINDOW_START,
  MODEL_SLOWING_MIN_SPEED_DROP,
  OFF_FRAMES,
  ON_FRAMES,
  RED_LIGHT_A_MAX,
  RedLightAssist,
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


def run_frames(rla, model, count, v_ego=20.0, lead=False, target=None, features=None, a_model=0.0):
  result = a_model
  for _ in range(count):
    result = rla.update(model, v_ego, a_model, lead, False,
                        map_features=features, map_stop_target=target)
  return result


class TestModelSlowdown:
  def test_sustained_speed_drop_is_detected(self):
    model = make_model(decel=0.6)
    assert RedLightAssist.model_is_slowing(model.velocity.x, 20.0)

  def test_small_speed_drop_is_not_enough(self):
    model = make_model(decel=MODEL_SLOWING_MIN_SPEED_DROP / 3.0)
    assert not RedLightAssist.model_is_slowing(model.velocity.x, 20.0)

  def test_constant_speed_is_not_slowing(self):
    model = make_model()
    assert not RedLightAssist.model_is_slowing(model.velocity.x, 20.0)

  def test_non_finite_position_cannot_create_a_model_stop(self):
    model = make_model(stop_distance=80.0)
    model.position.x[10] = np.nan
    assert RedLightAssist.model_stop_point(model.position.x, model.velocity.x, 20.0) is None

  def test_short_or_non_finite_trajectory_is_rejected(self):
    assert not RedLightAssist.model_is_slowing([20.0, 19.0, 18.0], 20.0)
    bad = make_model(decel=0.6).velocity.x.copy()
    bad[16] = np.nan
    assert not RedLightAssist.model_is_slowing(bad, 20.0)

  def test_slowdown_that_recovers_before_the_late_window_is_not_detected(self):
    velocity = make_model(decel=0.8).velocity.x.copy()
    velocity[TIMES >= MODEL_SLOWING_LATE_WINDOW_START] = 20.0
    assert not RedLightAssist.model_is_slowing(velocity, 20.0)

  def test_negative_speed_trajectory_is_rejected(self):
    bad = make_model().velocity.x.copy()
    bad[16] = -0.1
    assert not RedLightAssist.model_is_slowing(bad, 20.0)

  def test_speed_drop_is_measured_against_lower_of_model_and_ego_speed(self):
    model = make_model(decel=0.6)
    model.velocity.x += 2.0  # a static offset alone must not make this a slowdown
    assert not RedLightAssist.model_is_slowing(model.velocity.x, 20.0)


class TestMappedActivation:
  def test_map_plus_model_slowdown_activates_before_model_predicts_a_stop(self):
    model = make_model(decel=0.6)
    assert RedLightAssist.model_stop_point(model.position.x, model.velocity.x, 20.0) is None
    rla = RedLightAssist()
    for _ in range(ON_FRAMES - 1):
      assert rla.update(model, 20.0, 0.0, False, False, map_stop_target=signal()) == 0.0
      assert not rla.active
    output = rla.update(model, 20.0, 0.0, False, False, map_stop_target=signal())
    assert rla.active
    assert output < 0.0
    assert output == pytest.approx(-1.5 * rla.dt)

  def test_map_target_alone_never_triggers_braking(self):
    rla = RedLightAssist()
    output = run_frames(rla, make_model(), ON_FRAMES + 5, target=signal())
    assert output == 0.0
    assert not rla.active
    assert rla.last_map_confirmed

  def test_model_slowdown_without_mapped_target_never_triggers_map_assist(self):
    rla = RedLightAssist()
    output = run_frames(rla, make_model(decel=0.6), ON_FRAMES + 5)
    assert output == 0.0
    assert not rla.active
    assert not rla.last_map_confirmed

  def test_model_predicted_stop_still_activates_without_map_data(self):
    model = make_model(stop_distance=80.0)
    rla = RedLightAssist()
    output = run_frames(rla, model, ON_FRAMES, v_ego=20.0)
    assert rla.active
    assert output < 0.0

  def test_signal_at_250m_can_activate_when_model_is_slowing(self):
    rla = RedLightAssist()
    output = run_frames(rla, make_model(decel=0.6), ON_FRAMES, target=signal(250.0))
    assert rla.active and output < 0.0

  def test_map_stop_line_can_activate_using_same_slowdown_evidence(self):
    rla = RedLightAssist()
    model = make_model(decel=0.6)
    output = run_frames(rla, model, ON_FRAMES, target=signal(kind="stop_line"))
    assert rla.active and output < 0.0

  @pytest.mark.parametrize("bad_target", [
    signal(distance=0.0),
    signal(distance=-1.0),
    signal(distance=250.1),
    signal(lateral=MAP_STOP_LATERAL_TOLERANCE + 0.1),
    signal(kind="stop"),
    {"distance_m": float("nan"), "lateral_m": 0.0, "target_kind": "traffic_signals"},
    {"distance_m": 100.0, "lateral_m": float("inf"), "target_kind": "traffic_signals"},
  ])
  def test_invalid_or_off_path_map_target_does_not_trigger(self, bad_target):
    rla = RedLightAssist()
    output = run_frames(rla, make_model(decel=0.6), ON_FRAMES + 2, target=bad_target)
    assert output == 0.0
    assert not rla.active
    assert not rla.last_map_confirmed

  def test_lead_presence_blocks_map_trigger(self):
    rla = RedLightAssist()
    output = run_frames(rla, make_model(decel=0.6), ON_FRAMES + 3, lead=True, target=signal())
    assert output == 0.0
    assert not rla.active

  def test_low_speed_handoff_blocks_map_trigger(self):
    v_ego = V_MIN - 0.1
    rla = RedLightAssist()
    output = run_frames(rla, make_model(v_ego=v_ego, decel=0.6), ON_FRAMES + 3,
                        v_ego=v_ego, target=signal())
    assert output == 0.0
    assert not rla.active

  def test_reset_state_clears_active_assist_immediately(self):
    rla = RedLightAssist()
    model = make_model(decel=0.6)
    run_frames(rla, model, ON_FRAMES, target=signal())
    assert rla.active
    output = rla.update(model, 20.0, -0.2, False, True, map_stop_target=signal())
    assert output == -0.2
    assert not rla.active
    assert rla.a_out == 0.0
    assert rla.on_cnt == rla.off_cnt == 0


class TestMapMatchingAndArbitration:
  def test_250m_and_12m_lateral_boundaries_are_inclusive(self):
    distance, confirmed, buffer = RedLightAssist._map_stop_distance(None, signal(250.0, 12.0))
    assert (distance, confirmed, buffer) == (250.0, True, MAP_TRAFFIC_SIGNAL_BUFFER)

  def test_nearest_valid_selected_target_returns_kind_specific_buffer(self):
    distance, confirmed, buffer = RedLightAssist._map_stop_distance(
      [{"kind": "traffic_signals", "distance_m": 80.0}], signal(120.0, kind="stop_line"))
    assert (distance, confirmed, buffer) == (120.0, True, MAP_STOP_LINE_BUFFER)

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

  def test_map_stop_sign_only_confirms_feature_but_does_not_trigger_red_light_assist(self):
    features = [{"kind": "stop", "distance_m": 80.0, "lateral_m": 0.0}]
    distance, confirmed, _ = RedLightAssist._map_stop_distance(features)
    assert distance is None and confirmed
    rla = RedLightAssist()
    output = run_frames(rla, make_model(decel=0.6), ON_FRAMES + 1, features=features)
    assert output == 0.0 and not rla.active

  def test_map_nearer_than_model_stop_pulls_target_forward(self):
    model = make_model(v_ego=12.0, stop_distance=150.0)
    rla = RedLightAssist()
    run_frames(rla, model, 100, v_ego=12.0, target=signal(80.0))
    expected = min(RED_LIGHT_A_MAX, 12.0 ** 2 / (2.0 * (80.0 - 5.0)))
    assert rla.a_out == pytest.approx(-expected)

  def test_map_farther_than_model_stop_never_moves_target_later(self):
    model = make_model(v_ego=12.0, stop_distance=40.0)
    rla = RedLightAssist()
    run_frames(rla, model, 100, v_ego=12.0, target=signal(150.0))
    expected = RED_LIGHT_A_MAX
    assert rla.a_out == pytest.approx(-expected)

  def test_fallback_feature_list_can_activate_assist(self):
    rla = RedLightAssist()
    features = [{"kind": "traffic_signals", "distance_m": 140.0, "lateral_m": 0.0}]
    output = run_frames(rla, make_model(decel=0.6), ON_FRAMES, features=features)
    assert rla.active and output < 0.0

  def test_final_acceleration_is_minimum_of_model_and_assist(self):
    rla = RedLightAssist()
    model = make_model(decel=0.6)
    run_frames(rla, model, ON_FRAMES, target=signal(), a_model=-0.8)
    output = rla.update(model, 20.0, -0.8, False, False, map_stop_target=signal())
    assert output == min(-0.8, rla.a_out)

  def test_release_fades_deceleration_and_resets_after_target_is_lost(self):
    rla = RedLightAssist()
    model = make_model(decel=0.6)
    run_frames(rla, model, 50, target=signal())
    previous = rla.a_out
    output = rla.update(model, 20.0, 0.0, False, False)
    assert rla.active
    assert rla.a_out == pytest.approx(min(0.0, previous + J_OUT * rla.dt))
    assert output <= 0.0
    run_frames(rla, model, OFF_FRAMES + 50)
    assert not rla.active
    assert rla.a_out == 0.0

  def test_required_deceleration_is_bounded(self):
    model = make_model(v_ego=30.0, decel=0.6)
    rla = RedLightAssist()
    run_frames(rla, model, 100, v_ego=30.0, target=signal(1.0))
    assert rla.a_out == pytest.approx(-RED_LIGHT_A_MAX)
