"""
Red light assist: calculates a smooth deceleration request for a model-predicted stop or
for a mapped signal the model is already slowing toward.

A mapped target never triggers braking by itself. It can trigger when the model predicts a
sustained speed reduction, before the model has committed to a complete stop. Existing
model-predicted stops remain supported, and a mapped target can only move their stopping
reference closer, never farther away.
"""
import numpy as np

from openpilot.selfdrive.modeld.constants import ModelConstants

RED_LIGHT_BUFFER = 15.0      # m, aim this far short of the model's predicted stop (model bias seen: 10-25 m)
RED_LIGHT_A_MAX = 2.5        # m/s^2, assist never asks for more than this
RED_LIGHT_A_MIN = 0.3        # m/s^2, ignore tiny requests
V_MIN = 6.0                 # m/s, below this the model / stop logic owns the final approach
V_END_FRAC = 0.3            # model must plan to shed >=70% of speed inside its horizon to count as "stopping"
RESIDUAL_DECEL = 2.0        # m/s^2, used to extend the model's stop point when it still has speed at 10 s
J_IN = 1.5                  # m/s^3, max rate the assist ramps brake in
J_OUT = 1.5                 # m/s^3, max rate it fades out
ON_FRAMES = 4               # model frames (20 Hz) the stop condition must hold before engaging
OFF_FRAMES = 10             # frames it must be gone before releasing
MAP_STOP_LATERAL_TOLERANCE = 12.0
MAP_STOP_MAX_DISTANCE = 250.0
MODEL_SLOWING_EARLY_WINDOW = 0.5
MODEL_SLOWING_LATE_WINDOW_START = 2.0
MODEL_SLOWING_LOOKAHEAD = 3.0
MODEL_SLOWING_MIN_SPEED_DROP = 1.0  # m/s across the model's first 2-3 s
MAP_STOP_LINE_BUFFER = 2.0  # m, margin before an intersected OSM stop-line geometry
MAP_TRAFFIC_SIGNAL_BUFFER = 5.0  # m, signal node may not be exactly at the stop line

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
    if len(pos) < 2 or len(pos) != len(vel) or not np.all(np.isfinite(pos)) or not np.all(np.isfinite(vel)):
      return None
    slow = np.nonzero(vel < 0.5)[0]
    if len(slow):
      return float(pos[slow[0]])
    if vel[-1] < V_END_FRAC * v_ego:
      return float(pos[-1] + vel[-1] ** 2 / (2 * RESIDUAL_DECEL))
    return None

  @staticmethod
  def model_is_slowing(vel, v_ego):
    """Return true for a sustained, meaningful speed reduction in the near model horizon."""
    vel = np.asarray(vel, dtype=float)
    times = np.asarray(ModelConstants.T_IDXS, dtype=float)
    n = min(len(vel), len(times))
    if n < 4 or not np.isfinite(v_ego) or v_ego < V_MIN:
      return False

    vel, times = vel[:n], times[:n]
    if not np.all(np.isfinite(vel)) or np.any(vel < 0.0):
      return False

    early = times <= MODEL_SLOWING_EARLY_WINDOW
    late = (times >= MODEL_SLOWING_LATE_WINDOW_START) & (times <= MODEL_SLOWING_LOOKAHEAD)
    if not np.any(early) or not np.any(late):
      return False

    # Use medians over windows rather than individual samples so a single noisy model point
    # cannot activate braking. Requiring the lower of model-start and ego speed to drop makes
    # a static model/ego speed offset insufficient evidence of deceleration.
    initial_speed = min(float(v_ego), float(np.median(vel[early])))
    future_speed = float(np.median(vel[late]))
    return initial_speed - future_speed >= MODEL_SLOWING_MIN_SPEED_DROP

  @staticmethod
  def _map_stop_distance(map_features, map_stop_target=None):
    """Return the nearest valid mapped stop line/signal within 250 m and its buffer.

    The mapped target is deliberately independent of the model's stop-point prediction: it
    must be available before the model predicts a complete stop. Map geometry alone is not
    sufficient to activate RLA; update() also requires model-predicted slowing.
    """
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
        map_buffer = MAP_STOP_LINE_BUFFER if kind == "stop_line" else MAP_TRAFFIC_SIGNAL_BUFFER
        return distance, True, map_buffer

    # Compatibility/fallback path for feature payloads when mapsd's selected target is absent
    # or invalid. Keep the nearest stop line/signal on the vehicle's path.
    if not map_features:
      return None, False, RED_LIGHT_BUFFER

    candidates = []
    confirmed = False
    for feature in map_features:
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
        map_buffer = MAP_STOP_LINE_BUFFER if kind == "stop_line" else MAP_TRAFFIC_SIGNAL_BUFFER
        candidates.append((distance, map_buffer))
        confirmed = True
      elif kind in ("stop", "give_way", "crossing", "level_crossing"):
        # Retain the diagnostic confirmation for other mapped stop-control features, but do
        # not treat them as a red-light stopping target.
        confirmed = True

    if candidates:
      nearest = min(candidates, key=lambda candidate: candidate[0])
      return nearest[0], confirmed, nearest[1]
    return None, confirmed, RED_LIGHT_BUFFER

  def update(self, model, v_ego, a_model, lead_present, reset_state, map_features=None,
             map_stop_target=None):
    """a_model: the e2e accel candidate. Returns the (possibly more negative) candidate."""
    if reset_state:                       # driver override / not engaged: nothing to fade
      self.reset()
      return a_model

    # A lead or the existing low-speed handoff keeps RLA from owning the brake.
    allowed = (not lead_present) and v_ego >= V_MIN
    model_stop = self.model_stop_point(model.position.x, model.velocity.x, v_ego) if allowed else None
    mapped_stop, self.last_map_confirmed, mapped_buffer = (
      self._map_stop_distance(map_features, map_stop_target) if allowed else (None, False, RED_LIGHT_BUFFER)
    )
    model_slowing = mapped_stop is not None and self.model_is_slowing(model.velocity.x, v_ego)

    # The model's full-stop prediction remains a valid trigger. Earlier in the approach, a
    # mapped signal plus sustained model slowdown is enough; do not wait for model_stop_point().
    map_stop_requested = mapped_stop is not None and model_slowing
    stopping = model_stop is not None or map_stop_requested
    x_stop = model_stop
    stop_buffer = RED_LIGHT_BUFFER

    if model_stop is not None and mapped_stop is not None and mapped_stop <= model_stop:
      # A mapped checkline may pull a late model stop closer, never move an earlier stop away.
      x_stop = mapped_stop
      stop_buffer = mapped_buffer
    elif model_stop is None and map_stop_requested:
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
    if stopping and x_stop is not None:
      s = max(x_stop - stop_buffer, 0.5 * x_stop)
      a_req = float(np.clip(v_ego ** 2 / (2.0 * max(s, 1.0)), 0.0, RED_LIGHT_A_MAX))
      if a_req >= RED_LIGHT_A_MIN:
        target = -a_req

    # Rate-limited both ways: brake builds at J_IN, fades at J_OUT.
    self.a_out = float(np.clip(target, self.a_out - J_IN * self.dt, self.a_out + J_OUT * self.dt))

    if not stopping and self.off_cnt >= OFF_FRAMES and self.a_out > -0.01:
      self.reset()                        # fully faded, safe to drop state
      return a_model
    return min(a_model, self.a_out)
