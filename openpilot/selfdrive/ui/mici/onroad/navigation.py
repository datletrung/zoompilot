import itertools
import math
import json
import platform
import time

import numpy as np
import raylib_nb as rl

from msgq.visionipc import VisionIpcClient
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.renderer import EGO, ROUTE_INTENSITY, SIZE
from openpilot.selfdrive.ui.onroad.cameraview import CONNECTION_RETRY_INTERVAL
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FontWeight, TextAlignmentVertical
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.label import UnifiedLabel, gui_label

PANEL_WIDTH = 261
STALE_SECONDS = 3
MARKER_MARGIN = 18  # pixels kept below the ego so its marker stays visible

# Recolor the model's grayscale frame for people: dim the white roads and make the grey route pop. Only the route's
# exact level (and its neighbors) is recolored, so antialiased road edges passing through that grey stay grey.
MAP_COLORS = np.repeat(np.round(np.arange(256) * 0.45).astype(np.uint8)[:, None], 3, axis=1)
MAP_COLORS[ROUTE_INTENSITY - 1:ROUTE_INTENSITY + 2] = (72, 235, 132)


def format_distance(meters: float) -> str:
  """m / ft under 1000 m / 300 m, km / mi beyond."""
  if ui_state.is_metric:
    return f'{round(meters / 10) * 10} m' if meters < 1000 else f'{meters / 1000:.1f} km'
  return f'{round(meters * CV.METER_TO_FOOT / 50) * 50} ft' if meters < 300 else f'{meters * CV.METER_TO_MILE:.1f} mi'


class NavigationPanel(Widget):
  """Turn instructions around the map frames mapsd publishes for the model."""

  def __init__(self):
    super().__init__()
    self._client = VisionIpcClient('mapsd', VisionStreamType.VISION_STREAM_MAP, True)
    self._last_connect = 0.0
    self._frame_time = 0.0
    self._texture = None
    self._eta_label = UnifiedLabel('', 34, FontWeight.BOLD, rl.WHITE, scroll=True)
    self._accent = rl.Color(155, 230, 185, 255)
    self._muted = rl.Color(162, 175, 185, 255)
    self._mem_params = Params("/dev/shm/params") if platform.system() != "Darwin" else Params()

  def _update_state(self):
    if not self._client.is_connected():
      if rl.get_time() - self._last_connect < CONNECTION_RETRY_INTERVAL:
        return
      self._last_connect = rl.get_time()
      if not self._client.connect(False) or not self._client.num_buffers:
        return
      self._unload_texture()
      self._texture = rl.load_texture_from_image(rl.Image(None, SIZE, SIZE, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8))
    frame = self._client.recv(timeout_ms=0)
    if frame is not None and self._texture is not None:
      gray = np.frombuffer(frame.data, dtype=np.uint8, count=SIZE * SIZE)
      rl.update_texture(self._texture, MAP_COLORS[gray])
      # Without a usable map, mapsd publishes black frames with a zero timestamp.
      self._frame_time = rl.get_time() if self._client.timestamp_sof else 0.0

  @property
  def routing(self):
    return ui_state.sm.valid['navInstruction'] and ui_state.sm.alive['navInstruction']

  @property
  def map_ready(self):
    return self._texture is not None and 0 <= rl.get_time() - self._frame_time < STALE_SECONDS

  def _get_stop_line_distance(self):
    """Read a fresh stop-target distance published by mapsd."""
    try:
      raw = self._mem_params.get("OsmStopLineDistance")
      if not raw:
        return None
      payload = json.loads(raw)
      age = time.monotonic() - float(payload.get("timestamp", 0.0))
      if age < 0.0 or age > 1.0 or not payload.get("valid", False):
        return None
      return payload
    except (TypeError, ValueError, AttributeError):
      return None

  @staticmethod
  def _stop_target_label(kind):
    return {
      "stop_line": "STOP LINE",
      "traffic_signals": "TRAFFIC SIGNAL",
      "stop": "STOP SIGN",
      "give_way": "GIVE WAY",
    }.get(kind, "STOP CONTROL")

  @staticmethod
  def _format_stop_distance(meters):
    meters = max(0.0, float(meters))
    if ui_state.is_metric:
      return f"{round(meters):.0f} m" if meters < 1000.0 else f"{meters / 1000.0:.2f} km"
    feet = meters * CV.METER_TO_FOOT
    return f"{round(feet):.0f} ft" if feet < 5280.0 else f"{feet / 5280.0:.2f} mi"

  def _draw_loading(self, rect):
    """Draw a rotating globe while mapsd is waiting for a usable map frame."""
    gps_ready = latest_gps_source(ui_state.sm) is not None
    route_ready = self.routing

    cx = rect.x + rect.width / 2
    cy = rect.y + rect.height * 0.39
    radius = min(rect.width * 0.29, rect.height * 0.23, 78)
    radius = max(24, radius)

    globe_color = rl.Color(105, 205, 226, 235)
    faint_color = rl.Color(76, 145, 166, 105)
    bright_color = rl.Color(175, 225, 235, 210)

    # Subtle outer halo and globe outline.
    rl.draw_circle_v(rl.Vector2(cx, cy), radius + 8, rl.Color(40, 105, 125, 24))
    previous = None
    for segment in range(65):
      angle = segment * 2.0 * math.pi / 64
      point = rl.Vector2(cx + radius * math.cos(angle), cy + radius * math.sin(angle))
      if previous is not None:
        rl.draw_line_ex(previous, point, 1.5, faint_color)
      previous = point

    # Latitude rings: projected circles become progressively flatter toward the poles.
    for latitude in (-0.58, 0.0, 0.58):
      ring_y = radius * latitude
      ring_rx = radius * (1.0 if latitude == 0.0 else 0.82)
      ring_ry = max(2.0, radius * (0.30 if latitude == 0.0 else 0.25))
      previous = None
      for segment in range(49):
        angle = segment * 2.0 * 3.141592653589793 / 48
        point = rl.Vector2(cx + ring_rx * math.cos(angle),
                           cy + ring_y + ring_ry * math.sin(angle))
        if previous is not None:
          rl.draw_line_ex(previous, point, 1.3, faint_color)
        previous = point

    # Rotating meridians. Their horizontal radius changes with time to create a globe-turning effect.
    elapsed = rl.get_time()
    rotation = elapsed * 1.15
    for meridian in range(3):
      phase = rotation + meridian * math.pi / 3
      horizontal_scale = abs(math.cos(phase))
      direction = -1.0 if math.sin(phase) < 0 else 1.0
      previous = None
      for segment in range(49):
        angle = -math.pi / 2 + segment * math.pi / 48
        point = rl.Vector2(
          cx + direction * radius * horizontal_scale * math.cos(angle),
          cy + radius * math.sin(angle),
        )
        if previous is not None:
          rl.draw_line_ex(previous, point, 1.6, bright_color if meridian == 0 else faint_color)
        previous = point

    # A small moving highlight travels around the globe's equator.
    highlight_angle = elapsed * 1.15
    highlight = rl.Vector2(cx + radius * math.cos(highlight_angle),
                           cy + radius * 0.16 * math.sin(highlight_angle))
    rl.draw_circle_v(highlight, 3.2, globe_color)

    # GPS and route readiness indicators remain visible beneath the globe.
    dot_y = rect.y + rect.height * 0.76
    dot_spacing = 25
    for i, ready in enumerate((gps_ready, route_ready, False)):
      dot_x = cx + (i - 1) * dot_spacing
      if ready:
        rl.draw_circle_v(rl.Vector2(dot_x, dot_y), 9, rl.Color(53, 190, 112, 65))
        color = rl.Color(83, 220, 139, 255)
      else:
        color = rl.Color(91, 108, 119, 220)
      rl.draw_circle_v(rl.Vector2(dot_x, dot_y), 5.5, color)

  def _render(self, rect):
    x, y = rect.x, rect.y
    rl.draw_rectangle_rec(rect, rl.Color(7, 13, 18, 255))
    instruction = ui_state.sm['navInstruction']
    if self.routing:
      direction = instruction.maneuverModifier
      flip = -1 if 'left' in direction else 1
      # The maneuver arrow on a 1.4x grid, centered in the header's icon box, with round joins for the thick stroke.
      if direction in ('straight', ''):
        shape = [(0, 14), (0, -12), (-6, -5), (0, -12), (6, -5)]
      else:
        shape = [(-flip*9, 14), (-flip*9, -4), (-flip*2, -9), (flip*9, -9), (flip*3, -15), (flip*9, -9), (flip*3, -3)]
      points = [rl.Vector2(x + 31 + 1.4*px, y + 30 + 1.4*py) for px, py in shape]
      for a, b in itertools.pairwise(points):
        rl.draw_line_ex(a, b, 7, self._accent)
      for point in points:
        rl.draw_circle_v(point, 3.5, self._accent)
      gui_label(rl.Rectangle(x+64, y+11, rect.width-72, 40), format_distance(max(0, instruction.maneuverDistance)), 34, rl.WHITE, FontWeight.BOLD,
                alignment_vertical=TextAlignmentVertical.TOP)
    else:
      gui_label(rl.Rectangle(x+12, y+18, rect.width-24, 30), 'Waiting for route', 26, rl.WHITE, FontWeight.BOLD,
                alignment_vertical=TextAlignmentVertical.TOP)
    map_rect = rl.Rectangle(x+8, y+61, rect.width-16, rect.height-111)
    rl.draw_rectangle_rec(map_rect, rl.BLACK)
    if self._texture is not None and self.map_ready:
      # A 1:1 crop of the model's frame, centered horizontally with the ego near the bottom.
      width, height = min(map_rect.width, SIZE), min(map_rect.height, SIZE)
      source = rl.Rectangle((SIZE - width) // 2, min(SIZE - height, max(0, EGO[1] + MARKER_MARGIN - height)), width, height)
      target = rl.Rectangle(map_rect.x + (map_rect.width - width) / 2, map_rect.y + map_rect.height - height, width, height)
      rl.draw_texture_pro(self._texture, source, target, rl.Vector2(0, 0), 0, rl.WHITE)
    else:
      self._draw_loading(map_rect)

    stop_distance = self._get_stop_line_distance()
    if stop_distance is not None:
      target_label = self._stop_target_label(stop_distance.get("target_kind"))
      state = stop_distance.get("state")
      if state == "passed":
        distance_label = f"{target_label} PASSED"
      else:
        distance_label = (
          f"{target_label} {self._format_stop_distance(stop_distance.get('distance_m', 0.0))}"
        )
      strip = rl.Rectangle(map_rect.x, map_rect.y, map_rect.width, 29)
      rl.draw_rectangle_rec(strip, rl.Color(7, 13, 18, 230))
      gui_label(
        rl.Rectangle(strip.x + 9, strip.y + 4, strip.width - 18, 22),
        distance_label, 18, self._accent, FontWeight.BOLD,
        alignment_vertical=TextAlignmentVertical.TOP,
      )

    if self.routing:
      seconds = max(0, instruction.timeRemaining)
      remaining = max(0, instruction.distanceRemaining)
      self._eta_label.set_text(f'{max(1, round(seconds / 60))} min / {format_distance(remaining)}')
      self._eta_label.render(rl.Rectangle(x+9, y+rect.height-45, rect.width-18, 40))

  def _unload_texture(self):
    if self._texture:
      rl.unload_texture(self._texture)
      self._texture = None

  def close(self):
    self._unload_texture()
