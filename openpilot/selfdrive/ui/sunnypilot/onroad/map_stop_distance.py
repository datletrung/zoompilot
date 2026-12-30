"""
On-road display for the next mapped traffic-control target.

MapsD publishes this target from GPS independently of route/navigation state.
The HUD shows every fresh mapped target; green text indicates active Map Stop braking.
"""
import json
import math
import platform
import time

import raylib_nb as rl

from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

STOP_TARGET_MAX_AGE = 1.0
STOP_TARGET_MAX_DISTANCE = 250.0
STOP_TARGET_MAX_LATERAL = 12.0
STOP_SPEED_THRESHOLD = 0.3  # m/s; hide the badge at a standstill.
STOP_TARGET_FADE_IN_SECONDS = 0.22
STOP_TARGET_FADE_OUT_SECONDS = 0.28

STOP_TARGET_LABELS = {
  "traffic_signals": "TRAFFIC LIGHT",
  "stop_line": "STOP LINE",
  "stop": "STOP SIGN",
  "give_way": "YIELD SIGN",
}


def parse_stop_target(raw, now=None):
  """Return a fresh, on-path OSM stop target, or None for missing/stale data."""
  if not raw:
    return None

  try:
    payload = json.loads(raw)
    timestamp = float(payload.get("timestamp", 0.0))
    current_time = time.monotonic() if now is None else float(now)
    age = current_time - timestamp
    if age < 0.0 or age > STOP_TARGET_MAX_AGE or not payload.get("valid", False):
      return None

    kind = payload.get("target_kind")
    if kind not in STOP_TARGET_LABELS:
      return None

    state = payload.get("state")
    if state not in ("approaching", "at_line"):
      return None

    distance = float(payload.get("distance_m"))
    lateral = abs(float(payload.get("lateral_m", 0.0)))
    if not (math.isfinite(distance) and math.isfinite(lateral)) or lateral > STOP_TARGET_MAX_LATERAL:
      return None

    if state == "approaching":
      if not 0.0 < distance <= STOP_TARGET_MAX_DISTANCE:
        return None
    elif not -2.0 <= distance <= 1.0:
      return None

    return {
      "kind": kind,
      "label": STOP_TARGET_LABELS[kind],
      "state": state,
      "distance_m": distance,
    }
  except (TypeError, ValueError, AttributeError, OverflowError):
    return None


def is_vehicle_moving(v_ego):
  """Return True only when vehicle speed is above the standstill threshold."""
  try:
    speed = abs(float(v_ego))
  except (TypeError, ValueError, OverflowError):
    return False

  return math.isfinite(speed) and speed > STOP_SPEED_THRESHOLD


def should_display_stop_target(target, v_ego, assist_active=None):
  """Show a valid mapped target whenever the vehicle is moving, regardless of assist."""
  return target is not None and is_vehicle_moving(v_ego)


def stop_target_text_color(state, assist_active):
  """Return the text-color state for the target's current assist status."""
  if state == "at_line":
    return "amber"
  return "green" if assist_active else "white"


def format_stop_distance(meters, is_metric):
  meters = max(0.0, float(meters))
  if is_metric:
    if meters >= 1000.0:
      return f"{meters / 1000.0:.1f} km"
    return f"{int(meters)} m"

  feet = meters * CV.METER_TO_FOOT
  if feet >= 5280.0:
    return f"{meters * CV.METER_TO_MILE:.1f} mi"
  return f"{int(feet)} ft"


class MapStopDistanceRenderer(Widget):
  def __init__(self):
    super().__init__()
    self._mem_params = Params("/dev/shm/params") if platform.system() != "Darwin" else Params()
    self._target = None
    self._target_alpha = 0.0
    self._last_fade_update = time.monotonic()
    self._assist_active = False
    self._font_bold = gui_app.font(FontWeight.BOLD)

  def _update_target_fade(self, target):
    """Fade the complete HUD cue while retaining its last frame during fade-out."""
    now = time.monotonic()
    dt = max(0.0, now - self._last_fade_update)
    self._last_fade_update = now

    if target is not None:
      self._target = target
      self._target_alpha = min(1.0, self._target_alpha + dt / STOP_TARGET_FADE_IN_SECONDS)
    else:
      self._target_alpha = max(0.0, self._target_alpha - dt / STOP_TARGET_FADE_OUT_SECONDS)
      if self._target_alpha <= 0.0:
        self._target = None

  def update(self):
    if not ui_state.received_since_started("carState"):
      self._assist_active = False
      self._update_target_fade(None)
      return

    assist_active = (
      ui_state.received_since_started("longitudinalPlanSP")
      and ui_state.sm["longitudinalPlanSP"].redLightAssistActive
    )

    self._assist_active = bool(assist_active)
    target = parse_stop_target(self._mem_params.get("OsmStopLineDistance"))
    visible_target = target if should_display_stop_target(
      target, ui_state.sm["carState"].vEgo,
    ) else None
    self._update_target_fade(visible_target)

  def _draw_traffic_light(self, x, y, scale, alpha, colored):
    """Draw the compact Map Stop traffic-light status icon."""
    icon_w = 30.0 * scale
    icon_h = 36.0 * scale
    lamp_radius = 4.0 * scale
    lamp_x = x + icon_w / 2.0
    housing_w = 20.0 * scale
    housing_h = 34.0 * scale
    housing_x = lamp_x - housing_w / 2.0
    housing_y = y + 1.0 * scale
    border = 1.5 * scale

    rl.draw_rectangle_rec(
      rl.Rectangle(housing_x, housing_y, housing_w, housing_h),
      rl.fade(rl.Color(0, 0, 0, 255), alpha),
    )
    outline = rl.fade(rl.Color(205, 210, 218, 255), alpha)
    rl.draw_rectangle_rec(rl.Rectangle(housing_x, housing_y, housing_w, border), outline)
    rl.draw_rectangle_rec(rl.Rectangle(housing_x, housing_y + housing_h - border,
                                       housing_w, border), outline)
    rl.draw_rectangle_rec(rl.Rectangle(housing_x, housing_y, border, housing_h), outline)
    rl.draw_rectangle_rec(rl.Rectangle(housing_x + housing_w - border, housing_y,
                                       border, housing_h), outline)

    if colored:
      colors = (
        rl.Color(235, 82, 82, 255),
        rl.Color(245, 190, 72, 255),
        rl.Color(90, 190, 125, 255),
      )
    else:
      gray = rl.Color(155, 162, 170, 255)
      colors = (gray, gray, gray)

    for i, color in enumerate(colors):
      lamp_y = housing_y + 7.0 * scale + i * 10.0 * scale
      rl.draw_circle_v(
        rl.Vector2(lamp_x, lamp_y), lamp_radius, rl.fade(color, alpha),
      )

  def _read_map_status(self):
    try:
      raw = self._mem_params.get("OsmStopMapStatus")
      if not raw:
        return "waiting_gps", 0.0
      payload = json.loads(raw)
      state = payload.get("state", "waiting_gps")
      timestamp = float(payload.get("timestamp", 0.0))
      if state not in ("waiting_gps", "loading_osm", "ready"):
        state = "waiting_gps"
      return state, timestamp
    except (TypeError, ValueError, AttributeError, OverflowError):
      return "waiting_gps", 0.0

  def _render(self, rect: rl.Rectangle):
    target = self._target
    target_alpha = self._target_alpha
    status, status_timestamp = self._read_map_status()

    # Keep the icon in the same compact position above the Chestnut GPU icon.
    scale = max(0.75, min(rect.width / 1920.0, 1.0))
    icon_h = 36.0 * scale
    x = rect.x + 14.0
    y = rect.y + rect.height - 10.0 - 36.0 - 8.0 * scale - icon_h

    if target is not None and target_alpha > 0.0:
      # A real mapped stop target takes priority over the transient readiness cue.
      self._draw_traffic_light(x, y, scale, target_alpha, colored=True)

      if target["state"] == "at_line":
        distance_text = "AT LINE"
      else:
        distance_text = format_stop_distance(target["distance_m"], ui_state.is_metric)

      color_state = stop_target_text_color(target["state"], self._assist_active)
      if color_state == "green":
        distance_color = rl.fade(rl.Color(0x80, 0xd8, 0xa6, 0xff), target_alpha)
      elif color_state == "amber":
        distance_color = rl.fade(rl.Color(255, 198, 92, 255), target_alpha)
      else:
        distance_color = rl.fade(rl.WHITE, target_alpha)

      icon_w = 30.0 * scale
      gap = 12.0 * scale
      text_size = int(36 * scale)
      text_measure = measure_text_cached(self._font_bold, distance_text, text_size)
      text_y = y + (icon_h - text_measure.y) / 2.0
      rl.draw_text_ex(
        self._font_bold,
        distance_text,
        rl.Vector2(x + icon_w + gap, text_y),
        text_size,
        0,
        distance_color,
      )
      return

    if status == "waiting_gps":
      # Pulse gently while waiting for the first usable GPS fix.
      pulse = 0.25 + 0.65 * (0.5 + 0.5 * math.sin(rl.get_time() * 2.0 * math.pi * 1.2))
      self._draw_traffic_light(x, y, scale, pulse, colored=False)
    elif status == "loading_osm":
      # Database initialization/query is in progress: steady gray icon.
      self._draw_traffic_light(x, y, scale, 0.9, colored=False)
    elif status == "ready":
      # Brief colored confirmation, then disappear unless a real target is nearby.
      elapsed = max(0.0, time.monotonic() - status_timestamp)
      alpha = max(0.0, 1.0 - elapsed / STOP_TARGET_FADE_OUT_SECONDS)
      if alpha > 0.0:
        self._draw_traffic_light(x, y, scale, alpha, colored=True)
