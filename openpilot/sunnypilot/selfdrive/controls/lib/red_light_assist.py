"""
Map-assisted red light stopping.

A mapped signal or stop line supplies the stopping reference, but map data never
brakes by itself. The model must predict sustained deceleration toward that map
target. A positive model acceleration prediction releases the assist immediately.
"""
import numpy as np

from openpilot.selfdrive.navigation.stop_path import StopTargetTracker

from openpilot.selfdrive.modeld.constants import ModelConstants

RED_LIGHT_BUFFER = 15.0
RED_LIGHT_A_MAX = 2.5
RED_LIGHT_A_MIN = 0.3
V_MIN = 6.0
J_IN = 1.5
J_OUT = 2.5
OFF_FRAMES = 10
MAP_STOP_LATERAL_TOLERANCE = 12.0
MAP_STOP_MAX_DISTANCE = 250.0

# Use a nearer prediction window than the old 2–3 second window. This makes
# map-stop activation and release follow the model's current intent sooner.
MODEL_SLOWING_EARLY_WINDOW = 0.5
MODEL_SLOWING_LATE_WINDOW_START = 1.0
MODEL_SLOWING_LOOKAHEAD = 2.0
MODEL_SLOWING_MIN_DECEL = 1.0  # m/s^2; persisted as RedLightAssistMinDecel
MODEL_SLOWING_MIN_DECEL_MIN = 0.2
MODEL_SLOWING_MIN_DECEL_MAX = 2.5
MODEL_SLOWING_MIN_LATCH_TIME = 0.5  # seconds the trigger must persist before braking
MODEL_SLOWING_MIN_LATCH_TIME_MIN = 0.1
MODEL_SLOWING_MIN_LATCH_TIME_MAX = 2.0
MODEL_ACCEL_RELEASE_MIN = 0.05  # m/s^2; a positive model action releases map braking
MODEL_ACCEL_RELEASE_SPEED_DELTA = 0.3  # m/s over the prediction window
ASSIST_OUTPUT_EPSILON = 0.01  # m/s^2 below the model request to count as active braking
MAP_STOP_LINE_BUFFER = 2.0
MAP_TRAFFIC_SIGNAL_BUFFER = 5.0
MAP_SIGNAL_STOP_LINE_SWITCH_MARGIN = 30.0


class RedLightAssist:
  def __init__(self, dt=0.05):
    self.dt = dt
    self.trigger_time = 0.0
    self.off_cnt = 0
    self.active = False
    self.a_out = 0.0
    self.last_map_confirmed = False
    self.map_target_tracker = StopTargetTracker()
    self.map_target_tracker_time = 0.0

  def reset(self):
    self.trigger_time = 0.0
    self.off_cnt = 0
    self.active = False
    self.a_out = 0.0
    self.last_map_confirmed = False
    self.map_target_tracker.reset()
    self.map_target_tracker_time = 0.0

  def is_assisting(self, model_accel, output_accel):
    """True only while Map Stop Assist actually adds braking beyond the model request."""
    try:
      model_accel = float(model_accel)
      output_accel = float(output_accel)
    except (TypeError, ValueError, OverflowError):
      return False

    return (self.active and np.isfinite(model_accel) and np.isfinite(output_accel)
            and output_accel < model_accel - ASSIST_OUTPUT_EPSILON)

  @staticmethod
  def _model_speed_windows(vel, v_ego):
    """Return robust early/future model speeds and their mean prediction interval."""
    vel = np.asarray(vel, dtype=float)
    times = np.asarray(ModelConstants.T_IDXS, dtype=float)
    n = min(len(vel), len(times))
    if n < 4 or not np.isfinite(v_ego) or v_ego < V_MIN:
      return None

    vel, times = vel[:n], times[:n]
    if not np.all(np.isfinite(vel)) or np.any(vel < 0.0):
      return None

    early = times <= MODEL_SLOWING_EARLY_WINDOW
    late = (times >= MODEL_SLOWING_LATE_WINDOW_START) & (times <= MODEL_SLOWING_LOOKAHEAD)
    if not np.any(early) or not np.any(late):
      return None

    initial_speed = min(float(v_ego), float(np.median(vel[early])))
    future_speed = float(np.median(vel[late]))
    initial_time = float(np.median(times[early]))
    future_time = float(np.median(times[late]))
    if future_time <= initial_time:
      return None
    return initial_speed, future_speed, future_time - initial_time

  @classmethod
  def model_predicted_deceleration(cls, vel, v_ego):
    """Average predicted deceleration (m/s^2) across the next 1–2 seconds."""
    windows = cls._model_speed_windows(vel, v_ego)
    if windows is None:
      return 0.0
    initial_speed, future_speed, elapsed = windows
    return max(0.0, (initial_speed - future_speed) / elapsed)

  @classmethod
  def model_predicts_acceleration(cls, vel, v_ego):
    """Detect a meaningful predicted speed increase, including before action accel turns positive."""
    windows = cls._model_speed_windows(vel, v_ego)
    if windows is None:
      return False
    initial_speed, future_speed, _ = windows
    return future_speed - initial_speed >= MODEL_ACCEL_RELEASE_SPEED_DELTA

  @staticmethod
  def _map_stop_distance(map_features, map_stop_target=None):
    """Return the nearest valid mapped stop line/signal within 250 m and its buffer."""
    if isinstance(map_stop_target, dict):
      try:
        distance = float(map_stop_target.get("distance_m"))
        lateral = abs(float(map_stop_target.get("lateral_m", 0.0)))
        kind = map_stop_target.get("target_kind")
      except (TypeError, ValueError, AttributeError):
        distance, lateral, kind = None, None, None

      if (kind in ("stop_line", "traffic_signals")
          and distance is not None and lateral is not None
          and np.isfinite(distance) and np.isfinite(lateral)
          and -2.0 < distance <= MAP_STOP_MAX_DISTANCE
          and lateral <= MAP_STOP_LATERAL_TOLERANCE):
        if kind == "traffic_signals":
          # Prefer a nearby physical stop-line way over its signal node.
          stop_lines = []
          for feature in map_features or []:
            try:
              line_distance = float(feature.get("distance_m"))
              line_lateral = abs(float(feature.get("lateral_m", 0.0)))
            except (TypeError, ValueError, AttributeError):
              continue
            if (feature.get("kind") == "stop_line"
                and np.isfinite(line_distance) and np.isfinite(line_lateral)
                and 0.0 < line_distance < distance
                and distance - line_distance <= MAP_SIGNAL_STOP_LINE_SWITCH_MARGIN
                and line_lateral <= MAP_STOP_LATERAL_TOLERANCE):
              stop_lines.append(line_distance)
          if stop_lines:
            return min(stop_lines), True, MAP_STOP_LINE_BUFFER
        map_buffer = MAP_STOP_LINE_BUFFER if kind == "stop_line" else MAP_TRAFFIC_SIGNAL_BUFFER
        return distance, True, map_buffer

    candidates = []
    confirmed = False
    for feature in map_features or []:
      try:
        distance = float(feature.get("distance_m"))
        lateral = abs(float(feature.get("lateral_m", 0.0)))
        kind = feature.get("kind")
      except (TypeError, ValueError, AttributeError):
        continue

      if (not np.isfinite(distance) or not np.isfinite(lateral)
          or not (0.0 < distance <= MAP_STOP_MAX_DISTANCE)
          or lateral > MAP_STOP_LATERAL_TOLERANCE):
        continue

      if kind in ("stop_line", "traffic_signals"):
        buffer = MAP_STOP_LINE_BUFFER if kind == "stop_line" else MAP_TRAFFIC_SIGNAL_BUFFER
        candidates.append((distance, buffer))
        confirmed = True
      elif kind in ("stop", "give_way", "crossing", "level_crossing"):
        confirmed = True

    if candidates:
      distance, buffer = min(candidates, key=lambda item: item[0])
      return distance, confirmed, buffer
    return None, confirmed, RED_LIGHT_BUFFER

  def _track_map_stop_target(self, map_features, map_stop_target, v_ego):
    """Keep one mapped target alive when mapsd temporarily loses its candidate."""
    candidates_by_key = {}

    def add_candidate(candidate):
      if not isinstance(candidate, dict):
        return
      kind = candidate.get("target_kind", candidate.get("kind"))
      if kind not in ("stop_line", "traffic_signals"):
        return
      try:
        distance = float(candidate.get("distance_m"))
        lateral = abs(float(candidate.get("lateral_m", 0.0)))
      except (TypeError, ValueError, OverflowError, AttributeError):
        return
      if (not np.isfinite(distance) or not np.isfinite(lateral)
          or distance > MAP_STOP_MAX_DISTANCE or lateral > MAP_STOP_LATERAL_TOLERANCE):
        return
      item = {
        "kind": kind,
        "id": candidate.get("target_id", candidate.get("id")),
        "distance_m": distance,
        "lateral_m": lateral,
        "approach_way_id": candidate.get("approach_way_id"),
        "route_movement": candidate.get("route_movement"),
        "route_turn_degrees": candidate.get("route_turn_degrees"),
      }
      candidates_by_key[(kind, item["id"])] = item

    add_candidate(map_stop_target)
    for feature in map_features or []:
      add_candidate(feature)

    self.map_target_tracker_time += self.dt
    tracked = self.map_target_tracker.update(
      list(candidates_by_key.values()), v_ego, now=self.map_target_tracker_time,
    )
    if tracked is None:
      return None
    return {
      "target_kind": tracked["kind"],
      "target_id": tracked.get("id"),
      "distance_m": tracked["distance_m"],
      "lateral_m": tracked.get("lateral_m", 0.0),
      "approach_way_id": tracked.get("approach_way_id"),
      "route_movement": tracked.get("route_movement"),
      "route_turn_degrees": tracked.get("route_turn_degrees"),
    }

  def _release_assist(self):
    """Release map braking without forgetting the target before it is passed."""
    self.trigger_time = 0.0
    self.off_cnt = 0
    self.active = False
    self.a_out = 0.0

  def update(self, model, v_ego, a_model, lead_present, reset_state, map_features=None,
             map_stop_target=None, min_model_decel=MODEL_SLOWING_MIN_DECEL,
             min_latch_time=MODEL_SLOWING_MIN_LATCH_TIME):
    """Apply map-based braking only while the model continues to predict slowing."""
    if reset_state or not np.isfinite(v_ego) or not np.isfinite(a_model):
      self.reset()
      return a_model

    tracked_map_target = self._track_map_stop_target(
      map_features, map_stop_target, v_ego,
    )

    # Release braking immediately on a green-light acceleration prediction, but
    # retain the physical stop target until the car stops or passes it.
    if (a_model > MODEL_ACCEL_RELEASE_MIN
        or self.model_predicts_acceleration(model.velocity.x, v_ego)):
      self._release_assist()
      self.last_map_confirmed = tracked_map_target is not None
      return a_model

    try:
      min_model_decel = float(min_model_decel)
    except (TypeError, ValueError):
      min_model_decel = MODEL_SLOWING_MIN_DECEL
    if not np.isfinite(min_model_decel):
      min_model_decel = MODEL_SLOWING_MIN_DECEL
    min_model_decel = float(np.clip(
      min_model_decel, MODEL_SLOWING_MIN_DECEL_MIN, MODEL_SLOWING_MIN_DECEL_MAX,
    ))

    try:
      min_latch_time = float(min_latch_time)
    except (TypeError, ValueError):
      min_latch_time = MODEL_SLOWING_MIN_LATCH_TIME
    if not np.isfinite(min_latch_time):
      min_latch_time = MODEL_SLOWING_MIN_LATCH_TIME
    min_latch_time = float(np.clip(
      min_latch_time, MODEL_SLOWING_MIN_LATCH_TIME_MIN, MODEL_SLOWING_MIN_LATCH_TIME_MAX,
    ))

    allowed = (not lead_present) and v_ego >= V_MIN
    mapped_stop = None
    mapped_buffer = RED_LIGHT_BUFFER
    if allowed:
      mapped_stop, self.last_map_confirmed, mapped_buffer = self._map_stop_distance(
        [], tracked_map_target,
      )
    else:
      self.last_map_confirmed = tracked_map_target is not None

    model_decel = self.model_predicted_deceleration(model.velocity.x, v_ego) if allowed else 0.0
    map_stop_requested = mapped_stop is not None and model_decel >= min_model_decel

    if map_stop_requested:
      self.trigger_time = min(min_latch_time, self.trigger_time + self.dt)
      self.off_cnt = 0
    else:
      self.trigger_time = 0.0
      if self.active:
        self.off_cnt += 1
      else:
        self.off_cnt = 0

    if not self.active and self.trigger_time + 1e-6 >= min_latch_time:
      self.active = True
      self.a_out = min(a_model, 0.0)

    if not self.active:
      return a_model

    target = 0.0
    if map_stop_requested and mapped_stop is not None:
      distance_to_target = max(0.0, mapped_stop - mapped_buffer, 0.5 * mapped_stop)
      required_decel = float(np.clip(
        v_ego ** 2 / (2.0 * max(distance_to_target, 1.0)),
        0.0, RED_LIGHT_A_MAX,
      ))
      if required_decel >= RED_LIGHT_A_MIN:
        target = -required_decel

    self.a_out = float(np.clip(
      target,
      self.a_out - J_IN * self.dt,
      self.a_out + J_OUT * self.dt,
    ))

    if not map_stop_requested and self.off_cnt >= OFF_FRAMES and self.a_out > -0.01:
      self.reset()
      return a_model
    return min(a_model, self.a_out)
