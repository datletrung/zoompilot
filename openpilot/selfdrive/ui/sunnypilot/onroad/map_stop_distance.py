"""
On-road display for the next mapped traffic-control target.

MapsD publishes this target from GPS independently of route/navigation state.
This renderer reads the shared-memory value directly so the distance remains
visible when the navigation panel is not open.
"""
import json
import math
import platform
import time

import raylib_nb as rl

from openpilot.common.constants import CV
from openpilot.common.hardware import HARDWARE
from openpilot.common.params import Params
from openpilot.selfdrive.ui.onroad.hud_renderer import UI_CONFIG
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
    self._font_demi = gui_app.font(FontWeight.SEMI_BOLD)

  def update(self):
    if not ui_state.received_since_started("carState") or not is_vehicle_moving(ui_state.sm["carState"].vEgo):
      self._target = None
      return

    self._target = parse_stop_target(self._mem_params.get("OsmStopLineDistance"))

  @staticmethod
  def _draw_centered(font, text, size, x, y, color):
    text_size = measure_text_cached(font, text, size)
    rl.draw_text_ex(font, text, rl.Vector2(x - text_size.x / 2, y - text_size.y / 2), size, 0, color)

  def _render(self, rect: rl.Rectangle):
    target = self._target
    if target is None:
      return

    is_mici = HARDWARE.get_device_type() == "mici"
    if is_mici:
      scale = max(0.75, min(rect.width / 1920.0, 1.0))
      width = 300.0 * scale
      height = 104.0 * scale
      x = rect.x + rect.width - width - 28.0 * scale
      y = rect.y + 30.0 * scale
    else:
      limit_width = UI_CONFIG.set_speed_width_metric if ui_state.is_metric else UI_CONFIG.set_speed_width_imperial
      sign_right = rect.x + 60 + limit_width + 30 - 6 + limit_width
      width = 250.0
      height = 104.0
      x = sign_right + 20.0
      y = rect.y + 45 - 6

    # Keep the pill within the camera viewport on narrow layouts.
    margin = 12.0
    x = min(x, rect.x + rect.width - width - margin)
    x = max(rect.x + margin, x)

    bg = rl.Color(5, 12, 18, 205)
    border = rl.Color(235, 180, 82, 220)
    accent = rl.Color(255, 198, 92, 255)
    secondary = rl.Color(190, 200, 205, 255)
    rl.draw_rectangle_rounded(rl.Rectangle(x, y, width, height), 0.22, 12, bg)
    rl.draw_rectangle_rounded_lines_ex(rl.Rectangle(x, y, width, height), 0.22, 12, 3, border)

    label = target["label"]
    if target["state"] == "at_line":
      distance_text = "AT LINE"
    else:
      distance_text = format_stop_distance(target["distance_m"], ui_state.is_metric)

    scale = 0.75 if is_mici and rect.width < 1200 else 1.0
    label_size = int(28 * scale)
    distance_size = int(52 * scale)
    label_width = measure_text_cached(self._font_demi, label, label_size).x
    max_label_width = width - 24
    if label_width > max_label_width:
      label_size = int(label_size * max_label_width / label_width)
    self._draw_centered(self._font_demi, label, label_size, x + width / 2, y + 30 * (height / 104.0), secondary)

    distance_color = accent if target["state"] == "at_line" else rl.WHITE
    self._draw_centered(self._font_bold, distance_text, distance_size, x + width / 2,
                        y + 72 * (height / 104.0), distance_color)
