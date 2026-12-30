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
# Don't *start* assisting a stop that needs more than this (late yellow: carry on).
RED_LIGHT_START_A_MAX = 3.0
V_MIN = 6.0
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
MAP_STOP_LINE_BUFFER = 5.0
MAP_TRAFFIC_SIGNAL_BUFFER = 15.0
MAP_STOP_MIN_SPEED_MPS = 6.0
MAP_SIGNAL_STOP_LINE_SWITCH_MARGIN = 30.0
# A lead farther than this past the mapped stop does not veto the assist.
LEAD_PAST_STOP_MARGIN = 5.0

MODEL_STOP_SPEED_THRESHOLD = 0.75
MODEL_STOP_STABLE_SPEED = 1.5
MODEL_STOP_STABLE_DURATION = 0.5
MODEL_STOP_BEFORE_LINE_TOLERANCE = 15.0
MODEL_STOP_AFTER_LINE_TOLERANCE = 25.0
MODEL_STOP_PROJECTION_BEFORE_TOLERANCE = 20.0
MODEL_STOP_PROJECTION_AFTER_TOLERANCE = 40.0
MODEL_CURVE_LATERAL_ACCEL_THRESHOLD = 1.0
MODEL_CURVE_CHECK_LOOKAHEAD = 3.5

# Once Map Stop has engaged, tolerate brief model stop-intent dropouts.
MAP_STOP_DISENGAGE_DELAY = 0.5


class RedLightAssist:
  def __init__(self, dt=0.05):
    self.dt = dt
    self.active = False
    self.a_out = 0.0
    self.last_map_confirmed = False
    self.started_target = None
    self.map_target_tracker = StopTargetTracker()
    self.map_target_tracker_time = 0.0
    self.disengage_timer = 0.0

  def reset(self):
    self.active = False
    self.a_out = 0.0
    self.last_map_confirmed = False
    self.started_target = None
    self.map_target_tracker.reset()
    self.map_target_tracker_time = 0.0
    self.disengage_timer = 0.0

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
  def _model_speed_windows(vel, v_ego, min_speed=MAP_STOP_MIN_SPEED_MPS):
    """Return robust early/future model speeds and their mean prediction interval."""
    try:
      vel = np.asarray(vel, dtype=float)
    except (TypeError, ValueError, OverflowError):
      return None
    times = np.asarray(ModelConstants.T_IDXS, dtype=float)
    if vel.ndim != 1:
      return None
    n = min(len(vel), len(times))
    if n < 4 or not np.isfinite(v_ego) or v_ego < min_speed:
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
  def model_predicted_deceleration(cls, vel, v_ego, min_speed=MAP_STOP_MIN_SPEED_MPS):
    """Average predicted deceleration (m/s^2) across the next 1–2 seconds."""
    windows = cls._model_speed_windows(vel, v_ego, min_speed)
    if windows is None:
      return 0.0
    initial_speed, future_speed, elapsed = windows
    return max(0.0, (initial_speed - future_speed) / elapsed)

  @classmethod
  def model_predicts_acceleration(cls, vel, v_ego, min_speed=MAP_STOP_MIN_SPEED_MPS):
    """Detect a meaningful predicted speed increase, including before action accel turns positive."""
    windows = cls._model_speed_windows(vel, v_ego, min_speed)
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
                                    min_model_decel=MODEL_SLOWING_MIN_DECEL,
                                    min_speed=MAP_STOP_MIN_SPEED_MPS):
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
        or v_ego < min_speed):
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
      after_tolerance = max(MODEL_STOP_AFTER_LINE_TOLERANCE, v_ego * 1.5)
      return -before_tolerance <= delta <= after_tolerance

    deceleration = cls.model_predicted_deceleration(velocity, v_ego, min_speed)
    if deceleration < min_model_decel:
      return False

    windows = cls._model_speed_windows(velocity, v_ego, min_speed)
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
  def _map_stop_distance(map_features, map_stop_target=None,
                         stop_line_buffer=MAP_STOP_LINE_BUFFER,
                         traffic_signal_buffer=MAP_TRAFFIC_SIGNAL_BUFFER):
    """Return the nearest valid mapped stop line/signal and its configured buffer."""
    stop_line_buffer = float(np.clip(stop_line_buffer, 0.0, 30.0))
    traffic_signal_buffer = float(np.clip(traffic_signal_buffer, 0.0, 30.0))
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
            except (TypeError, ValueError, OverflowError, AttributeError):
              continue
            if (feature.get("kind") == "stop_line"
                and np.isfinite(line_distance) and np.isfinite(line_lateral)
                and 0.0 < line_distance < distance
                and distance - line_distance <= MAP_SIGNAL_STOP_LINE_SWITCH_MARGIN
                and line_lateral <= MAP_STOP_LATERAL_TOLERANCE):
              stop_lines.append(line_distance)
          if stop_lines:
            return min(stop_lines), True, stop_line_buffer
        map_buffer = stop_line_buffer if kind == "stop_line" else traffic_signal_buffer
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
        buffer = stop_line_buffer if kind == "stop_line" else traffic_signal_buffer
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
    """Release map braking immediately while retaining the distance estimate."""
    self.active = False
    self.a_out = 0.0
    self.disengage_timer = 0.0

  def update(self, model, v_ego, a_model, lead_present, reset_state, map_features=None,
             map_stop_target=None, min_model_decel=MODEL_SLOWING_MIN_DECEL,
             min_speed=MAP_STOP_MIN_SPEED_MPS,
             stop_line_buffer=MAP_STOP_LINE_BUFFER,
             traffic_signal_buffer=MAP_TRAFFIC_SIGNAL_BUFFER,
             lead_distance=None):
    """Apply map braking only while the current model trajectory predicts this stop.

    The stop-target tracker is a distance estimator: it dead-reckons from vehicle speed
    between map samples and uses fresh map distances as measurement corrections.
    """
    if reset_state or not np.isfinite(v_ego) or not np.isfinite(a_model):
      self.reset()
      return a_model

    try:
      min_speed = float(min_speed)
      if not np.isfinite(min_speed):
        min_speed = MAP_STOP_MIN_SPEED_MPS
    except (TypeError, ValueError, OverflowError):
      min_speed = MAP_STOP_MIN_SPEED_MPS
    min_speed = float(np.clip(min_speed, 3.0, 12.0))
    try:
      stop_line_buffer = float(stop_line_buffer)
      if not np.isfinite(stop_line_buffer):
        stop_line_buffer = MAP_STOP_LINE_BUFFER
    except (TypeError, ValueError, OverflowError):
      stop_line_buffer = MAP_STOP_LINE_BUFFER
    stop_line_buffer = float(np.clip(stop_line_buffer, 0.0, 30.0))
    try:
      traffic_signal_buffer = float(traffic_signal_buffer)
      if not np.isfinite(traffic_signal_buffer):
        traffic_signal_buffer = MAP_TRAFFIC_SIGNAL_BUFFER
    except (TypeError, ValueError, OverflowError):
      traffic_signal_buffer = MAP_TRAFFIC_SIGNAL_BUFFER
    traffic_signal_buffer = float(np.clip(traffic_signal_buffer, 0.0, 30.0))

    tracked_map_target = self._track_map_stop_target(
      map_features, map_stop_target, v_ego,
    )
    mapped_stop, self.last_map_confirmed, mapped_buffer = self._map_stop_distance(
      [], tracked_map_target, stop_line_buffer, traffic_signal_buffer,
    )

    # A lead at or short of the stop belongs to the normal lead planner. One well past
    # it (already through the intersection) must not cancel our own stop. The assist
    # only takes min(), so it never weakens lead braking.
    lead_past_stop = (mapped_stop is not None and lead_distance is not None
                      and np.isfinite(lead_distance)
                      and lead_distance > mapped_stop + LEAD_PAST_STOP_MARGIN)
    if (lead_present and not lead_past_stop) or v_ego < min_speed:
      self._release_assist()
      return a_model

    velocity = getattr(getattr(model, "velocity", None), "x", [])
    # Hand control straight back to the model on either acceleration signal. Do not
    # debounce, fade, or retain map braking against a predicted green-light departure.
    if (a_model > MODEL_ACCEL_RELEASE_MIN
        or self.model_predicts_acceleration(velocity, v_ego, min_speed)):
      self._release_assist()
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

    # The model trajectory remains the activation signal. Once active, briefly
    # tolerate stop-intent dropouts while continuing to track required braking.
    stop_intent = (
      mapped_stop is not None
      and self.model_predicts_stop_at_target(
        model, v_ego, mapped_stop - mapped_buffer, min_model_decel, min_speed,
      )
    )
    distance_to_target = max(0.0, mapped_stop - mapped_buffer) if mapped_stop is not None else 0.0
    required_decel = v_ego ** 2 / (2.0 * max(distance_to_target, 1.0)) if mapped_stop is not None else 0.0
    map_stop_requested = stop_intent and required_decel >= RED_LIGHT_A_MIN

    # The start limit applies once per target, so a one-frame prediction dropout
    # partway through a hard stop can't lock the assist out.
    if map_stop_requested:
      target = (tracked_map_target["target_kind"], tracked_map_target["target_id"])
      if target != self.started_target:
        if required_decel > RED_LIGHT_START_A_MAX:
          map_stop_requested = False
        else:
          self.started_target = target

    if map_stop_requested:
      self.disengage_timer = 0.0
      self.active = True
    elif self.active and mapped_stop is not None:
      self.disengage_timer += max(0.0, float(self.dt))
      if self.disengage_timer < MAP_STOP_DISENGAGE_DELAY:
        # Keep the assist engaged for the debounce window. Recalculate braking
        # from the moving target distance rather than freezing the previous output.
        self.a_out = float(max(ACCEL_MIN, -required_decel))
        return min(a_model, self.a_out)
      self._release_assist()
      return a_model
    else:
      self._release_assist()
      return a_model

    self.a_out = float(max(ACCEL_MIN, -required_decel))
    return min(a_model, self.a_out)

