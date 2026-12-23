"""
Red light assist: calculates a smooth deceleration request for a model-predicted stop.

The model remains responsible for deciding that a stop is required. A fresh mapped
stop-line target can pull the RLA stopping reference closer when the model predicts
stopping beyond it, but can never move an already-earlier model stop farther away.
"""
import numpy as np

RED_LIGHT_BUFFER = 15.0      # m, aim this far short of the model's predicted stop (model bias seen: 10-25 m)
RED_LIGHT_A_MAX = 2.5        # m/s^2, assist never asks for more than this (below ACCEL_MIN, above model panic)
RED_LIGHT_A_MIN = 0.3        # m/s^2, ignore tiny requests
V_MIN = 6.0             # m/s, below this the model / stop logic owns the final approach
V_END_FRAC = 0.3        # model must plan to shed >=70% of speed inside its horizon to count as "stopping"
RESIDUAL_DECEL = 2.0    # m/s^2, used to extend the model's stop point when it still has speed at 10 s
J_IN = 1.5              # m/s^3, max rate the assist ramps brake in
J_OUT = 1.5             # m/s^3, max rate it fades out (no step when the stop goes away)
ON_FRAMES = 4           # model frames (20 Hz) the stop condition must hold before engaging
OFF_FRAMES = 10         # frames it must be gone before releasing
MAP_STOP_LINE_BEHIND_TOLERANCE = 40.0  # model stop point may be this far beyond a mapped line
MAP_STOP_FEATURE_AHEAD_TOLERANCE = 8.0
MAP_STOP_LATERAL_TOLERANCE = 12.0
MAP_STOP_LINE_BUFFER = 2.0       # m, margin before an intersected OSM stop-line geometry
MAP_TRAFFIC_SIGNAL_BUFFER = 5.0  # m, extra allowance because a signal node may not be the stop line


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
    if len(pos) < 2 or len(pos) != len(vel):
      return None
    slow = np.nonzero(vel < 0.5)[0]
    if len(slow):
      return float(pos[slow[0]])
    if vel[-1] < V_END_FRAC * v_ego:
      return float(pos[-1] + vel[-1] ** 2 / (2 * RESIDUAL_DECEL))
    return None

  @staticmethod
  def _map_stop_distance(model_stop_distance, map_features, map_stop_target=None):
    """Match a selected OSM stop target to the model's stop without creating stops.

    The selected mapsd target is preferred because it tracks one physical feature
    and measures stop-line ways by intersecting their geometry. If it is missing,
    the nearby feature list remains a fallback. Map data may move the target closer,
    never farther away than the model's own earlier stopping point.
    """
    if model_stop_distance is None:
      return None, False, RED_LIGHT_BUFFER

    # Prefer mapsd's selected target: stop-line geometry first, signal node fallback.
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
          and 0.0 < distance <= 250.0 and lateral <= MAP_STOP_LATERAL_TOLERANCE):
        model_minus_map = model_stop_distance - distance
        if -MAP_STOP_FEATURE_AHEAD_TOLERANCE <= model_minus_map <= MAP_STOP_LINE_BEHIND_TOLERANCE:
          map_buffer = MAP_STOP_LINE_BUFFER if kind == "stop_line" else MAP_TRAFFIC_SIGNAL_BUFFER
          return distance, True, map_buffer

    # Compatibility/fallback path for feature payloads when the selected-target
    # parameter is unavailable or cannot be matched to this model-predicted stop.
    if not map_features:
      return None, False, RED_LIGHT_BUFFER

    stop_lines = []
    confirmed = False
    for feature in map_features:
      try:
        distance = float(feature.get("distance_m"))
        lateral = abs(float(feature.get("lateral_m", 0.0)))
        kind = feature.get("kind")
      except (TypeError, ValueError, AttributeError):
        continue

      if not np.isfinite(distance) or not np.isfinite(lateral) or lateral > MAP_STOP_LATERAL_TOLERANCE:
        continue
      model_minus_map = model_stop_distance - distance
      if not (-MAP_STOP_FEATURE_AHEAD_TOLERANCE <= model_minus_map <= MAP_STOP_LINE_BEHIND_TOLERANCE):
        continue

      if kind in ("stop_line", "traffic_signals"):
        stop_lines.append(distance)
        confirmed = True
      elif kind in ("stop", "give_way", "crossing", "level_crossing"):
        confirmed = True

    return (min(stop_lines) if stop_lines else None), confirmed, RED_LIGHT_BUFFER

  def update(self, model, v_ego, a_model, lead_present, reset_state, map_features=None,
             map_stop_target=None):
    """a_model: the e2e accel candidate. Returns the (possibly more negative) candidate."""
    if reset_state:                       # driver override / not engaged: nothing to fade
      self.reset()
      return a_model

    # lead or slow speed: stop owning the brake, but fade out instead of dropping
    allowed = (not lead_present) and v_ego >= V_MIN
    x_stop = self.model_stop_point(model.position.x, model.velocity.x, v_ego) if allowed else None
    stopping = x_stop is not None
    mapped_stop, self.last_map_confirmed, mapped_buffer = self._map_stop_distance(
      x_stop, map_features, map_stop_target,
    )
    stop_buffer = RED_LIGHT_BUFFER
    if mapped_stop is not None and mapped_stop <= x_stop:
      # The mapped checkline may pull a late model stop closer. min() preserves
      # an earlier model stop, so OSM can never relax the planner's stopping target.
      x_stop = mapped_stop
      stop_buffer = mapped_buffer

    if stopping:
      self.on_cnt, self.off_cnt = self.on_cnt + 1, 0
    else:
      self.on_cnt, self.off_cnt = 0, self.off_cnt + 1

    if not self.active and self.on_cnt >= ON_FRAMES:
      self.active = True
      self.a_out = min(a_model, 0.0)      # seed from what the model asks now, ramp from there
    if not self.active:
      return a_model

    target = 0.0                          # default: fade out
    if stopping:
      s = max(x_stop - stop_buffer, 0.5 * x_stop)
      a_req = float(np.clip(v_ego ** 2 / (2.0 * max(s, 1.0)), 0.0, RED_LIGHT_A_MAX))
      if a_req >= RED_LIGHT_A_MIN:
        target = -a_req

    # rate-limited both ways: brake builds at J_IN, fades at J_OUT
    self.a_out = float(np.clip(target, self.a_out - J_IN * self.dt, self.a_out + J_OUT * self.dt))

    if not stopping and self.off_cnt >= OFF_FRAMES and self.a_out > -0.01:
      self.reset()                        # fully faded, safe to drop state
      return a_model
    return min(a_model, self.a_out)
