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


def is_turn_maneuver(maneuver_modifier):
  """Return True when the active navigation instruction represents a turn."""
  if not isinstance(maneuver_modifier, str):
    return False

  modifier = maneuver_modifier.lower().replace("-", "").replace("_", "").replace(" ", "")
  return "left" in modifier or "right" in modifier or "uturn" in modifier


def should_display_stop_target(target, v_ego, assist_active, navigation_turn_active=False):
  """Require a valid target, active braking, movement, and no competing turn instruction."""
  return (
    target is not None
    and bool(assist_active)
    and not bool(navigation_turn_active)
    and is_vehicle_moving(v_ego)
  )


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

    # Yield the Map Stop HUD to the stock navigation turn indicator.
    navigation_turn_active = (
      ui_state.sm.valid["navInstruction"]
      and ui_state.sm.alive["navInstruction"]
      and is_turn_maneuver(ui_state.sm["navInstruction"].maneuverModifier)
    )

    target = parse_stop_target(self._mem_params.get("OsmStopLineDistance"))
    self._target = target if should_display_stop_target(
      target,
      ui_state.sm["carState"].vEgo,
      assist_active,
      navigation_turn_active,
    ) else None

  def _render(self, rect: rl.Rectangle):
    target = self._target
    if target is None:
      return

    # Small, borderless HUD cue, sized similarly to the Chestnut status icon.
    scale = max(0.75, min(rect.width / 1920.0, 1.0))
    icon_w = 30.0 * scale
    icon_h = 36.0 * scale
    gap = 12.0 * scale

    if target["state"] == "at_line":
      distance_text = "AT LINE"
      distance_color = rl.Color(255, 198, 92, 255)
    else:
      distance_text = format_stop_distance(target["distance_m"], ui_state.is_metric)
      distance_color = rl.WHITE

    text_size = int(42 * scale)
    text_measure = measure_text_cached(self._font_bold, distance_text, text_size)
    total_width = icon_w + gap + text_measure.x
    x = rect.x + (rect.width - total_width) / 2.0
    y = rect.y + 12.0 * scale

    # Compact traffic-light housing: black face, thin light outline, no stem.
    lamp_radius = 4.0 * scale
    lamp_x = x + icon_w / 2.0
    housing_w = 20.0 * scale
    housing_h = 34.0 * scale
    housing_x = lamp_x - housing_w / 2.0
    housing_y = y + 1.0 * scale
    border = 1.5 * scale

    housing = rl.Rectangle(housing_x, housing_y, housing_w, housing_h)
    rl.draw_rectangle_rec(housing, rl.Color(0, 0, 0, 255))

    # Draw the outline as four thin rectangles for consistent raylib bindings.
    outline = rl.Color(205, 210, 218, 255)
    rl.draw_rectangle_rec(rl.Rectangle(housing_x, housing_y, housing_w, border), outline)
    rl.draw_rectangle_rec(rl.Rectangle(housing_x, housing_y + housing_h - border,
                                       housing_w, border), outline)
    rl.draw_rectangle_rec(rl.Rectangle(housing_x, housing_y, border, housing_h), outline)
    rl.draw_rectangle_rec(rl.Rectangle(housing_x + housing_w - border, housing_y,
                                       border, housing_h), outline)

    lamp_colors = (
      rl.Color(235, 82, 82, 255),
      rl.Color(245, 190, 72, 255),
      rl.Color(90, 190, 125, 255),
    )
    lamp_spacing = 10.0 * scale
    for i, color in enumerate(lamp_colors):
      lamp_y = housing_y + 7.0 * scale + i * lamp_spacing
      rl.draw_circle_v(rl.Vector2(lamp_x, lamp_y), lamp_radius, color)

    text_y = y + (icon_h - text_measure.y) / 2.0
    rl.draw_text_ex(
      self._font_bold,
      distance_text,
      rl.Vector2(x + icon_w + gap, text_y),
      text_size,
      0,
      distance_color,
    )
