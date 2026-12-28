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
# ModelV2 trajectory-based stop detection remains useful below urban-road speeds.
# Keep a low-speed floor for new activations; an active stop is not disabled by it.
V_MIN = 1.0
J_OUT = 2.5
OFF_FRAMES = 10
MODEL_ACCEL_RELEASE_FRAMES = 3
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
    self.accel_release_cnt = 0
    self.last_map_confirmed = False
    self.map_target_tracker = StopTargetTracker()
    self.map_target_tracker_time = 0.0

  def reset(self):
    self.off_cnt = 0
    self.active = False
    self.a_out = 0.0
    self.accel_release_cnt = 0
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
    try:
      vel = np.asarray(vel, dtype=float)
    except (TypeError, ValueError, OverflowError):
      return None
    times = np.asarray(ModelConstants.T_IDXS, dtype=float)
    if vel.ndim != 1:
      return None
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

    # model.action.shouldStop is a standstill/hold decision, not an early signal
    # that the model intends to stop at this mapped target. Stop intent must come
    # from the predicted velocity and position trajectory.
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
      # Only latch a newly observed target that is still ahead of the vehicle.
      # An already latched target is dead-reckoned separately until the tracker
      # marks it passed, so negative distance here must not create a new target.
      if (not np.isfinite(distance) or not np.isfinite(lateral)
          or distance <= 0.0 or distance > MAP_STOP_MAX_DISTANCE
          or lateral > MAP_STOP_LATERAL_TOLERANCE):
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
    """Use ModelV2's predicted speed/position to stop at a mapped control.

    A mapped feature alone never triggers braking. Once trajectory evidence confirms a
    stop at that target, keep the request latched until the target is completed or the
    model clearly predicts acceleration away from it.
    """
    if reset_state or not np.isfinite(v_ego) or not np.isfinite(a_model):
      self.reset()
      return a_model

    tracked_map_target = self._track_map_stop_target(
      map_features, map_stop_target, v_ego,
    )
    # Lead presence is not a blanket veto: the predicted ego stopping position must
    # still match this mapped line, so a lead stopping elsewhere does not qualify.
    mapped_stop, self.last_map_confirmed, mapped_buffer = self._map_stop_distance(
      [], tracked_map_target,
    )

    try:
      min_model_decel = float(min_model_decel)
    except (TypeError, ValueError):
      min_model_decel = MODEL_SLOWING_MIN_DECEL
    if not np.isfinite(min_model_decel):
      min_model_decel = MODEL_SLOWING_MIN_DECEL
    min_model_decel = float(np.clip(
      min_model_decel, MODEL_SLOWING_MIN_DECEL_MIN, MODEL_SLOWING_MIN_DECEL_MAX,
    ))

    velocity = getattr(getattr(model, "velocity", None), "x", [])
    trajectory_accelerating = self.model_predicts_acceleration(velocity, v_ego)
    if a_model > MODEL_ACCEL_RELEASE_MIN:
      self.accel_release_cnt += 1
    else:
      self.accel_release_cnt = 0

    # A predicted speed increase is decisive. The scalar acceleration candidate can
    # briefly go positive while the trajectory is still braking, so require it to
    # persist for a few model frames before treating it as a green-light release.
    release_requested = (
      trajectory_accelerating
      or self.accel_release_cnt >= MODEL_ACCEL_RELEASE_FRAMES
    )
    if release_requested:
      self._release_assist()
      return a_model

    stop_intent = (
      mapped_stop is not None
      and self.model_predicts_stop_at_target(
        model, v_ego, mapped_stop - mapped_buffer, min_model_decel,
      )
    )

    # Do not initiate from a map feature or a standstill hold flag alone.
    if not self.active and not stop_intent:
      return a_model

    if stop_intent:
      self.active = True

    if mapped_stop is not None:
      # Once activated, retain braking while the same tracked physical target remains.
      # This prevents one noisy model frame from dropping the request mid-approach.
      self.off_cnt = 0
      distance_to_target = max(0.0, mapped_stop - mapped_buffer)
      required_decel = v_ego ** 2 / (2.0 * max(distance_to_target, 1.0))
      requested_decel = max(RED_LIGHT_A_MIN, required_decel)
      self.a_out = float(max(ACCEL_MIN, -requested_decel))
    else:
      # The tracker has completed/passed the target. Fade out instead of dropping a
      # previously commanded deceleration in one planner frame.
      self.off_cnt += 1
      self.a_out = float(min(0.0, self.a_out + J_OUT * self.dt))

    if mapped_stop is None and self.off_cnt >= OFF_FRAMES and self.a_out > -0.01:
      self.reset()
      return a_model
    return min(a_model, self.a_out)
