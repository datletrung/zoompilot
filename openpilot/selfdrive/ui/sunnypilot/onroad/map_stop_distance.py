"""
On-road display for the next mapped traffic-control target.

MapsD publishes this target from GPS independently of route/navigation state.
The HUD only shows it while Map Stop Assist is actively adding braking.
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


def should_display_stop_target(target, v_ego, assist_active):
  """Require a valid target, a moving vehicle, and actual Map Stop Assist braking."""
  return target is not None and bool(assist_active) and is_vehicle_moving(v_ego)


def format_stop_distance(meters, is_metric):
  meters = max(0.0, float(meters))
  if is_metric:
    if meters >= 1000.0:
      return f"{meters / 1000.0:.1f} km"
    return f"{int(round(meters / 10.0) * 10)} m"

  feet = meters * CV.METER_TO_FOOT
  if feet >= 5280.0:
    return f"{meters * CV.METER_TO_MILE:.1f} mi"
  return f"{int(round(feet / 50.0) * 50)} ft"


class MapStopDistanceRenderer(Widget):
  def __init__(self):
    super().__init__()
    self._mem_params = Params("/dev/shm/params") if platform.system() != "Darwin" else Params()
    self._target = None
    self._font_bold = gui_app.font(FontWeight.BOLD)

  def update(self):
    if not ui_state.received_since_started("carState"):
      self._target = None
      return

    assist_active = (
      ui_state.received_since_started("longitudinalPlanSP")
      and ui_state.sm["longitudinalPlanSP"].redLightAssistActive
    )
    target = parse_stop_target(self._mem_params.get("OsmStopLineDistance"))
    self._target = target if should_display_stop_target(
      target, ui_state.sm["carState"].vEgo, assist_active,
    ) else None

  def _render(self, rect: rl.Rectangle):
    target = self._target
    if target is None:
      return

    # Prominent, centered badge in the top HUD area on both Tici and Mici.
    scale = max(0.65, min(rect.width / 1600.0, 1.0))
    width = 400.0 * scale
    height = 124.0 * scale
    x = rect.x + (rect.width - width) / 2.0
    y = rect.y + 24.0 * scale

    # A visible warm outline separates the alert from bright and dark camera scenes.
    glow = rl.Color(255, 174, 64, 80)
    bg = rl.Color(6, 10, 16, 238)
    border = rl.Color(255, 181, 66, 255)
    icon_color = rl.Color(245, 248, 250, 255)
    icon_dim = rl.Color(170, 184, 194, 255)
    text_color = rl.Color(255, 255, 255, 255)
    accent = rl.Color(255, 198, 92, 255)

    outer = rl.Rectangle(x - 4.0 * scale, y - 4.0 * scale, width + 8.0 * scale, height + 8.0 * scale)
    badge = rl.Rectangle(x, y, width, height)
    rl.draw_rectangle_rounded(outer, 0.28, 12, glow)
    rl.draw_rectangle_rounded(badge, 0.28, 12, bg)
    rl.draw_rectangle_rounded_lines_ex(badge, 0.28, 12, 4.0 * scale, border)

    # Neutral traffic-light pictogram: no lamp is highlighted because OSM has no phase data.
    icon_x = x + 34.0 * scale
    icon_y = y + 16.0 * scale
    icon_w = 56.0 * scale
    icon_h = 84.0 * scale
    icon_rect = rl.Rectangle(icon_x, icon_y, icon_w, icon_h)
    rl.draw_rectangle_rounded(icon_rect, 0.25, 8, rl.Color(24, 32, 40, 255))
    rl.draw_rectangle_rounded_lines_ex(icon_rect, 0.25, 8, 3.0 * scale, icon_color)

    bulb_radius = 7.5 * scale
    bulb_x = icon_x + icon_w / 2.0
    for i in range(3):
      bulb_y = icon_y + (18.0 + i * 24.0) * scale
      rl.draw_circle_v(rl.Vector2(bulb_x, bulb_y), bulb_radius, icon_dim)
      rl.draw_circle_v(rl.Vector2(bulb_x, bulb_y), bulb_radius * 0.48, icon_color)

    pole = rl.Rectangle(bulb_x - 3.0 * scale, icon_y + icon_h, 6.0 * scale, 9.0 * scale)
    rl.draw_rectangle_rounded(pole, 0.2, 4, icon_dim)

    if target["state"] == "at_line":
      distance_text = "AT LINE"
      distance_color = accent
    else:
      distance_text = format_stop_distance(target["distance_m"], ui_state.is_metric)
      distance_color = text_color

    text_left = x + 122.0 * scale
    text_right = x + width - 24.0 * scale
    text_area_width = text_right - text_left
    text_size = int(76 * scale)
    measured = measure_text_cached(self._font_bold, distance_text, text_size)
    if measured.x > text_area_width:
      text_size = max(24, int(text_size * text_area_width / measured.x))
      measured = measure_text_cached(self._font_bold, distance_text, text_size)

    text_x = text_left + (text_area_width - measured.x) / 2.0
    text_y = y + (height - measured.y) / 2.0
    rl.draw_text_ex(self._font_bold, distance_text, rl.Vector2(text_x, text_y), text_size, 0, distance_color)
