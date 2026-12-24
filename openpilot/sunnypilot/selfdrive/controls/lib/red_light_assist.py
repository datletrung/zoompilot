"""
Red light assist: combines a model-predicted stop with an optional map-assisted stop trigger.

Map data never triggers braking on its own. Map modes require the model to predict sustained
deceleration toward a mapped traffic signal or stop line. The deceleration threshold is
configurable so it can be tuned from driving observations.
"""
from enum import IntEnum

import numpy as np

from openpilot.selfdrive.modeld.constants import ModelConstants

RED_LIGHT_BUFFER = 15.0
RED_LIGHT_A_MAX = 2.5
RED_LIGHT_A_MIN = 0.3
V_MIN = 6.0
V_END_FRAC = 0.3
RESIDUAL_DECEL = 2.0
J_IN = 1.5
J_OUT = 1.5
ON_FRAMES = 4
OFF_FRAMES = 10
MAP_STOP_LATERAL_TOLERANCE = 12.0
MAP_STOP_MAX_DISTANCE = 250.0
MODEL_SLOWING_EARLY_WINDOW = 0.5
MODEL_SLOWING_LATE_WINDOW_START = 2.0
MODEL_SLOWING_LOOKAHEAD = 3.0
MODEL_SLOWING_MIN_DECEL = 1.0  # m/s^2; persisted as RedLightAssistMinDecel
MODEL_SLOWING_MIN_DECEL_MIN = 0.2
MODEL_SLOWING_MIN_DECEL_MAX = 2.5
MAP_STOP_LINE_BUFFER = 2.0
MAP_TRAFFIC_SIGNAL_BUFFER = 5.0
MAP_SIGNAL_STOP_LINE_SWITCH_MARGIN = 30.0


class RedLightAssistMode(IntEnum):
  off = 0
  model_stop = 1
  map_stop = 2
  model_and_map_stop = 3


MAP_MODES = (RedLightAssistMode.map_stop, RedLightAssistMode.model_and_map_stop)
MODEL_MODES = (RedLightAssistMode.model_stop, RedLightAssistMode.model_and_map_stop)


class RedLightAssist:
  def __init__(self, dt=0.05):
    self.dt = dt
    self.on_cnt = 0
    self.off_cnt = 0
    self.active = False
    self.a_out = 0.0
    self.last_map_confirmed = False

  def reset(self):
    self.on_cnt = self.off_cnt = 0
    self.active = False
    self.a_out = 0.0
    self.last_map_confirmed = False

  @staticmethod
  def model_stop_point(pos, vel, v_ego):
    """Distance (m) at which the model expects to be stopped, or None if it isn't planning a stop."""
    pos, vel = np.asarray(pos, dtype=float), np.asarray(vel, dtype=float)
    if (len(pos) < 2 or len(pos) != len(vel)
        or not np.all(np.isfinite(pos)) or not np.all(np.isfinite(vel))):
      return None
    slow = np.nonzero(vel < 0.5)[0]
    if len(slow):
      return float(pos[slow[0]])
    if vel[-1] < V_END_FRAC * v_ego:
      return float(pos[-1] + vel[-1] ** 2 / (2 * RESIDUAL_DECEL))
    return None

  @staticmethod
  def model_predicted_deceleration(vel, v_ego):
    """Average predicted deceleration (m/s^2) across the near model horizon."""
    vel = np.asarray(vel, dtype=float)
    times = np.asarray(ModelConstants.T_IDXS, dtype=float)
    n = min(len(vel), len(times))
    if n < 4 or not np.isfinite(v_ego) or v_ego < V_MIN:
      return 0.0

    vel, times = vel[:n], times[:n]
    if not np.all(np.isfinite(vel)) or np.any(vel < 0.0):
      return 0.0

    early = times <= MODEL_SLOWING_EARLY_WINDOW
    late = (times >= MODEL_SLOWING_LATE_WINDOW_START) & (times <= MODEL_SLOWING_LOOKAHEAD)
    if not np.any(early) or not np.any(late):
      return 0.0

    initial_speed = min(float(v_ego), float(np.median(vel[early])))
    future_speed = float(np.median(vel[late]))
    initial_time = float(np.median(times[early]))
    future_time = float(np.median(times[late]))
    elapsed = future_time - initial_time
    if elapsed <= 0.0:
      return 0.0
    return max(0.0, (initial_speed - future_speed) / elapsed)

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
          and 0.0 < distance <= MAP_STOP_MAX_DISTANCE
          and lateral <= MAP_STOP_LATERAL_TOLERANCE):
        if kind == "traffic_signals":
          # The renderer normally upgrades a sticky signal node to the stop-line way. Keep
          # this defensive check too: prefer a nearer line for this same intersection if it
          # becomes available one frame after the selected node.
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

  def update(self, model, v_ego, a_model, lead_present, reset_state, map_features=None,
             map_stop_target=None, mode=RedLightAssistMode.model_stop,
             min_model_decel=MODEL_SLOWING_MIN_DECEL):
    """Floor the e2e acceleration candidate when the selected stop mode is active."""
    if reset_state:
      self.reset()
      return a_model

    try:
      mode = RedLightAssistMode(int(mode))
    except (TypeError, ValueError):
      self.reset()
      return a_model

    if mode == RedLightAssistMode.off:
      self.reset()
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
    model_stop = (
      self.model_stop_point(model.position.x, model.velocity.x, v_ego)
      if allowed and mode in MODEL_MODES else None
    )

    mapped_stop = None
    mapped_buffer = RED_LIGHT_BUFFER
    if allowed and mode in MAP_MODES:
      mapped_stop, self.last_map_confirmed, mapped_buffer = self._map_stop_distance(
        map_features, map_stop_target,
      )
    else:
      self.last_map_confirmed = False

    model_decel = self.model_predicted_deceleration(model.velocity.x, v_ego) if allowed else 0.0
    map_stop_requested = (
      mapped_stop is not None
      and model_decel >= min_model_decel
    )
    stopping = model_stop is not None or map_stop_requested

    x_stop = model_stop
    stop_buffer = RED_LIGHT_BUFFER
    if map_stop_requested and (model_stop is None or mapped_stop <= model_stop):
      # Map data may pull a later model stop closer, never move an earlier stop farther away.
      x_stop = mapped_stop
      stop_buffer = mapped_buffer

    if stopping:
      self.on_cnt, self.off_cnt = self.on_cnt + 1, 0
    else:
      self.on_cnt, self.off_cnt = 0, self.off_cnt + 1

    if not self.active and self.on_cnt >= ON_FRAMES:
      self.active = True
      self.a_out = min(a_model, 0.0)
    if not self.active:
      return a_model

    target = 0.0
    if stopping and x_stop is not None:
      distance_to_target = max(x_stop - stop_buffer, 0.5 * x_stop)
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

    if not stopping and self.off_cnt >= OFF_FRAMES and self.a_out > -0.01:
      self.reset()
      return a_model
    return min(a_model, self.a_out)
