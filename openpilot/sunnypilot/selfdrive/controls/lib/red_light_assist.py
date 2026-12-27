"""
Map-assisted red light stopping.

A mapped signal or stop line supplies the stopping reference, but map data never
brakes by itself. The model must predict sustained deceleration toward that map
target. A positive model acceleration prediction releases the assist immediately.
"""
import numpy as np

from opendbc.car.interfaces import ACCEL_MIN
from openpilot.selfdrive.navigation.stop_path import StopTargetTracker

from openpilot.selfdrive.modeld.constants import ModelConstants

RED_LIGHT_BUFFER = 15.0
# Match the planner's lower acceleration clamp. LongControl applies the vehicle
# interface's current PID acceleration limits again before commanding actuators.
RED_LIGHT_A_MAX = abs(ACCEL_MIN)
RED_LIGHT_A_MIN = 0.3
V_MIN = 6.0
J_OUT = 2.5
OFF_FRAMES = 10
MAP_STOP_LATERAL_TOLERANCE = 12.0
MAP_STOP_MAX_DISTANCE = 250.0

MODEL_SLOWING_EARLY_WINDOW = 0.5
MODEL_SLOWING_LATE_WINDOW_START = 1.0
MODEL_SLOWING_LOOKAHEAD = 2.0
MODEL_SLOWING_MIN_DECEL = 1.0
MODEL_SLOWING_MIN_DECEL_MIN = 0.2
MODEL_SLOWING_MIN_DECEL_MAX = 2.5
MODEL_ACCEL_RELEASE_MIN = 0.05
MODEL_ACCEL_RELEASE_SPEED_DELTA = 0.3
ASSIST_OUTPUT_EPSILON = 0.01
MAP_STOP_LINE_BUFFER = 2.0
MAP_TRAFFIC_SIGNAL_BUFFER = 5.0
MAP_SIGNAL_STOP_LINE_SWITCH_MARGIN = 30.0

MODEL_STOP_SPEED_THRESHOLD = 0.75
MODEL_STOP_STABLE_SPEED = 1.5
MODEL_STOP_STABLE_DURATION = 0.5
MODEL_STOP_BEFORE_LINE_TOLERANCE = 15.0
MODEL_STOP_AFTER_LINE_TOLERANCE = 5.0
MODEL_STOP_PROJECTION_BEFORE_TOLERANCE = 20.0
MODEL_STOP_PROJECTION_AFTER_TOLERANCE = 40.0
MODEL_CURVE_LATERAL_ACCEL_THRESHOLD = 1.0
MODEL_CURVE_CHECK_LOOKAHEAD = 3.5


class RedLightAssist:
  def __init__(self, dt=0.05):
    self.dt = dt
    self.off_cnt = 0
    self.active = False
    self.a_out = 0.0
    self.last_map_confirmed = False
    self.map_target_tracker = StopTargetTracker()
    self.map_target_tracker_time = 0.0
    self.debug_log_elapsed = 0.0

  def reset(self):
    self.off_cnt = 0
    self.active = False
    self.a_out = 0.0
    self.last_map_confirmed = False
    self.map_target_tracker.reset()
    self.map_target_tracker_time = 0.0
    self.debug_log_elapsed = 0.0

  def _write_debug_log(self, reason, **values):
    """Write rate-limited Map Stop diagnostics for on-device testing."""
    self.debug_log_elapsed += self.dt
    if self.debug_log_elapsed < 0.2:
      return
    self.debug_log_elapsed = 0.0
    fields = ["reason=" + str(reason)]
    fields.extend(str(key) + "=" + str(value) for key, value in values.items())
    try:
      with open("/tmp/map_stop_distance.log", "a") as log_file:
        log_file.write(" ".join(fields) + "\n")
    except OSError:
      pass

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
  def _model_stop_position(model, velocity, times):
    """Return the first stable near-zero-speed position in the model trajectory."""
    try:
      position = np.asarray(model.position.x, dtype=float)
    except (TypeError, ValueError, AttributeError):
      return None

    n = min(len(position), len(velocity), len(times))
    if n < 5:
      return None
    position, velocity, times = position[:n], velocity[:n], times[:n]
    if not (np.all(np.isfinite(position)) and np.all(np.isfinite(velocity))
            and np.all(np.isfinite(times))):
      return None

    stop_indices = np.flatnonzero(
      (times >= MODEL_STOP_STABLE_DURATION) & (velocity <= MODEL_STOP_SPEED_THRESHOLD)
    )
    for idx in stop_indices:
      stable_end = np.searchsorted(times, times[idx] + MODEL_STOP_STABLE_DURATION, side="left")
      if stable_end < n and np.max(velocity[idx:stable_end + 1]) <= MODEL_STOP_STABLE_SPEED:
        if np.max(velocity[idx:]) <= MODEL_STOP_STABLE_SPEED:
          return float(position[idx])
    return None

  @staticmethod
  def _max_predicted_lateral_acceleration(model, velocity, times):
    """Estimate path lateral acceleration from the model's predicted x/y trajectory."""
    try:
      x = np.asarray(model.position.x, dtype=float)
      y = np.asarray(model.position.y, dtype=float)
    except (TypeError, ValueError, AttributeError):
      return 0.0

    n = min(len(x), len(y), len(velocity), len(times))
    if n < 5:
      return 0.0
    x, y, velocity, times = x[:n], y[:n], velocity[:n], times[:n]
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))
            and np.all(np.isfinite(velocity)) and np.all(np.isfinite(times))):
      return 0.0
    if np.any(np.diff(times) <= 0.0):
      return 0.0

    dx = np.gradient(x, times)
    dy = np.gradient(y, times)
    ddx = np.gradient(dx, times)
    ddy = np.gradient(dy, times)
    path_speed = np.sqrt(dx * dx + dy * dy)
    curvature = np.abs(dx * ddy - dy * ddx) / np.maximum(path_speed ** 3, 1e-3)
    lateral_acceleration = curvature * velocity ** 2
    mask = ((times >= 0.25) & (times <= MODEL_CURVE_CHECK_LOOKAHEAD)
            & (velocity >= V_MIN * 0.5))
    return float(np.max(lateral_acceleration[mask])) if np.any(mask) else 0.0

  @classmethod
  def model_predicts_stop_at_target(cls, model, v_ego, target_distance,
                                    min_model_decel=MODEL_SLOWING_MIN_DECEL):
    """Recognize a stop at the mapped line, not a generic curve-related slowdown."""
    try:
      target_distance = float(target_distance)
      min_model_decel = float(min_model_decel)
      v_ego = float(v_ego)
      velocity = np.asarray(model.velocity.x, dtype=float)
      times = np.asarray(ModelConstants.T_IDXS, dtype=float)
      position = np.asarray(model.position.x, dtype=float)
    except (TypeError, ValueError, OverflowError, AttributeError):
      return False

    n = min(len(velocity), len(times), len(position))
    if (n < 5 or not np.isfinite(target_distance) or not np.isfinite(v_ego)
        or v_ego < V_MIN):
      return False
    velocity, times, position = velocity[:n], times[:n], position[:n]
    if (not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(times))
        or not np.all(np.isfinite(position)) or np.any(velocity < 0.0)
        or np.any(np.diff(times) <= 0.0)):
      return False

    # A positive model stop decision is the fastest semantic signal. The selected
    # map target anchors that decision to the current road approach.
    action = getattr(model, "action", None)
    if bool(getattr(action, "shouldStop", False)):
      return True

    target_position = max(0.0, target_distance)
    predicted_stop_position = cls._model_stop_position(model, velocity, times)
    if predicted_stop_position is not None:
      delta = predicted_stop_position - target_position
      before_tolerance = max(MODEL_STOP_BEFORE_LINE_TOLERANCE, v_ego * 0.75)
      after_tolerance = max(MODEL_STOP_AFTER_LINE_TOLERANCE, v_ego * 0.25)
      return -before_tolerance <= delta <= after_tolerance

    deceleration = cls.model_predicted_deceleration(velocity, v_ego)
    if deceleration < min_model_decel:
      return False

    windows = cls._model_speed_windows(velocity, v_ego)
    if windows is None:
      return False
    _, future_speed, _ = windows
    late = (times >= MODEL_SLOWING_LATE_WINDOW_START) & (times <= MODEL_SLOWING_LOOKAHEAD)
    future_time = float(np.median(times[late]))
    future_position = float(np.interp(future_time, times, position))
    projected_stop_position = future_position + future_speed ** 2 / (2.0 * deceleration)
    delta = projected_stop_position - target_position
    before_tolerance = max(MODEL_STOP_PROJECTION_BEFORE_TOLERANCE, v_ego)
    after_tolerance = max(MODEL_STOP_PROJECTION_AFTER_TOLERANCE, v_ego * 2.0)
    if not (-before_tolerance <= delta <= after_tolerance):
      return False

    # Generic deceleration plus a curved path is ambiguous. Reject this fallback
    # when the predicted path needs meaningful lateral acceleration.
    lateral_acceleration = cls._max_predicted_lateral_acceleration(model, velocity, times)
    return lateral_acceleration <= MODEL_CURVE_LATERAL_ACCEL_THRESHOLD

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
    self.off_cnt = 0
    self.active = False
    self.a_out = 0.0

  def update(self, model, v_ego, a_model, lead_present, reset_state, map_features=None,
             map_stop_target=None, min_model_decel=MODEL_SLOWING_MIN_DECEL):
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
      self._write_debug_log("model_acceleration_release", speed=round(float(v_ego), 2), a_model=round(float(a_model), 3), target=tracked_map_target)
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

    allowed = (not lead_present) and v_ego >= V_MIN
    mapped_stop = None
    mapped_buffer = RED_LIGHT_BUFFER
    if allowed:
      mapped_stop, self.last_map_confirmed, mapped_buffer = self._map_stop_distance(
        [], tracked_map_target,
      )
    else:
      self.last_map_confirmed = tracked_map_target is not None

    velocity = np.asarray(model.velocity.x, dtype=float)
    times = np.asarray(ModelConstants.T_IDXS, dtype=float)
    model_decel = self.model_predicted_deceleration(velocity, v_ego)
    predicted_stop_position = self._model_stop_position(model, velocity, times)
    lateral_accel = self._max_predicted_lateral_acceleration(model, velocity, times)
    action = getattr(model, "action", None)
    action_should_stop = bool(getattr(action, "shouldStop", False))
    target_distance = mapped_stop - mapped_buffer if mapped_stop is not None else None
    stop_intent = (
      allowed and mapped_stop is not None
      and self.model_predicts_stop_at_target(model, v_ego, target_distance, min_model_decel)
    )
    distance_to_target = max(0.0, target_distance) if target_distance is not None else 0.0
    required_decel = v_ego ** 2 / (2.0 * max(distance_to_target, 1.0)) if stop_intent else 0.0
    map_stop_requested = stop_intent and required_decel >= RED_LIGHT_A_MIN

    if lead_present:
      reason = "lead_present"
    elif v_ego < V_MIN:
      reason = "below_min_speed"
    elif tracked_map_target is None:
      reason = "no_tracked_map_target"
    elif mapped_stop is None:
      reason = "map_target_rejected_by_distance_or_lateral_filter"
    elif not stop_intent:
      reason = "model_stop_condition_false"
    elif required_decel < RED_LIGHT_A_MIN:
      reason = "required_decel_below_min"
    else:
      reason = "BRAKE_REQUESTED"
    self._write_debug_log(
      reason, speed=round(float(v_ego), 2), a_model=round(float(a_model), 3),
      lead=bool(lead_present), allowed=bool(allowed),
      target_kind=tracked_map_target.get("target_kind") if tracked_map_target else None,
      target_id=tracked_map_target.get("target_id") if tracked_map_target else None,
      raw_target_m=round(float(mapped_stop), 2) if mapped_stop is not None else None,
      buffer_m=round(float(mapped_buffer), 2),
      stop_distance_m=round(float(distance_to_target), 2) if mapped_stop is not None else None,
      model_decel=round(float(model_decel), 3), action_should_stop=action_should_stop,
      predicted_stop_m=round(float(predicted_stop_position), 2) if predicted_stop_position is not None else None,
      lateral_accel=round(float(lateral_accel), 3),
      stop_intent=bool(stop_intent), required_decel=round(float(required_decel), 3),
      accel_min=round(float(ACCEL_MIN), 3), active=bool(self.active),
      requested_accel=round(float(max(ACCEL_MIN, -required_decel)), 3) if map_stop_requested else None,
    )

    if map_stop_requested:
      self.off_cnt = 0
      self.active = True
      # Apply the required deceleration immediately, capped at the planner/car limit.
      # LongControl enforces the vehicle interface's live PID limits downstream.
      self.a_out = float(max(ACCEL_MIN, -required_decel))
    elif self.active:
      self.off_cnt += 1

    if not self.active:
      return a_model

    if map_stop_requested:
      self.a_out = float(max(ACCEL_MIN, -required_decel))
    else:
      self.a_out = float(min(0.0, self.a_out + J_OUT * self.dt))

    if not map_stop_requested and self.off_cnt >= OFF_FRAMES and self.a_out > -0.01:
      self.reset()
      return a_model
    return min(a_model, self.a_out)
