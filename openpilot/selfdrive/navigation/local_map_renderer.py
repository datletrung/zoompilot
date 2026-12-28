import json
import logging
import math
import os
import threading
import time
from collections import OrderedDict, defaultdict, deque
from functools import lru_cache
from pathlib import Path

import capnp
import cv2
import numpy as np

from openpilot.common.hardware.hw import Paths
from openpilot.selfdrive.navigation.renderer import SIZE
from openpilot.selfdrive.navigation.stop_index import StopIndex
from openpilot.selfdrive.navigation.stop_path import (
  StopTargetTracker,
  annotate_road_topology,
  project_stop_features_on_roads,
)

EARTH_CIRCUMFERENCE = 40075016.68557849

# -----------------------------------------------------------------------------
# Perspective camera configuration
# -----------------------------------------------------------------------------

# The vehicle marker sits low in the frame, like a phone navigation app.
EGO = (SIZE // 2, int(round(SIZE * 0.75)))
# Ego row the lateral scale was tuned for. focal_x is scaled by focal / ref_focal
# so moving EGO does not change the forward/lateral aspect of the map.
EGO_REFERENCE_Y = int(round(SIZE * 290.0 / 512.0))

MAX_FORWARD_METERS = 550.0
FORWARD_EDGE_CUSHION_METERS = 0.0
MAX_REAR_METERS = 0.0
MAX_SIDE_METERS = 200.0
SCREEN_CUSHION_PIXELS = 12.0

# Camera pitch: 90 degrees = straight down; 0 degrees = horizontal.
CAMERA_PITCH_LOW_SPEED_DEGREES = 72.0
CAMERA_PITCH_HIGH_SPEED_DEGREES = 35.0
CAMERA_TRANSITION_SPEED_MPS = 17.0
CAMERA_PITCH_SMOOTHING_SECONDS = 1.2

# Google-Maps-style zoom: slower = closer. Zoom scales ground distances about the
# vehicle (zoom 2 shows half as much ground, twice as large), so the camera
# geometry and the vehicle's position on screen are unchanged.
# The target zoom is ZOOM_SLOW_FACTOR at/below ZOOM_SLOW_SPEED_MPS and 1.0 at/above
# ZOOM_FAST_SPEED_MPS, interpolated smoothly in log space. Zooming in is gentler
# than zooming out so speed noise does not pump the view.
ZOOM_SLOW_FACTOR = 2.2
ZOOM_SLOW_SPEED_MPS = 2.0
ZOOM_FAST_SPEED_MPS = 17.0
ZOOM_IN_SMOOTHING_SECONDS = 2.0
ZOOM_OUT_SMOOTHING_SECONDS = 1.7
# Route-aware camera anticipation. The renderer derives bends from the supplied
# route geometry; no route-planner maneuver metadata is required.
# As soon as a bend is within TURN_ANTICIPATION_DISTANCE_M the camera snaps
# toward the turn view (fast IN smoothing) and relaxes back slowly (OUT).
TURN_ANTICIPATION_DISTANCE_M = 100.0
TURN_MIN_ANGLE_DEGREES = 22.0
TURN_MAX_ANGLE_DEGREES = 155.0
TURN_ANTICIPATION_PITCH_DEGREES = CAMERA_PITCH_LOW_SPEED_DEGREES
TURN_ANTICIPATION_ZOOM = ZOOM_SLOW_FACTOR
TURN_ANTICIPATION_IN_SMOOTHING_SECONDS = 0.15   # smaller = snappier
TURN_ANTICIPATION_OUT_SMOOTHING_SECONDS = 0.8

CAMERA_HEIGHT_METERS = 800.0
HORIZON_Y_RATIO = 0.08

# GPS position prediction and filtering.
GPS_NEW_FIX_THRESHOLD_METERS = 0.15
GPS_STALE_SECONDS = 2.5
POSITION_PREDICTION_LEAD_SECONDS = 0.18
POSITION_PREDICTION_RENDER_MARGIN_SECONDS = 0.08
MAX_POSITION_PREDICTION_LEAD_SECONDS = 0.5
POSITION_VELOCITY_SMOOTHING_SECONDS = 0.35
POSITION_ALPHA_MOVING = 0.75
POSITION_ALPHA_STATIONARY = 0.12
MAX_POSITION_SPEED_MPS = 55.0

# GpsLocationData.unixTimestampMillis is Unix epoch milliseconds. Cap the
# extrapolation horizon so a bad/system-clock timestamp cannot move the map
# an unreasonable distance. The actual age is still retained in diagnostics.
MAX_GPS_PREDICTION_SECONDS = 2.0
MAX_GPS_PREDICTION_DISTANCE_METERS = 75.0
GPS_FUTURE_TIMESTAMP_TOLERANCE_SECONDS = 1.0
GPS_AGE_STATS_WINDOW = 31


def _adaptive_position_prediction_lead(render_ms):
  """Estimate the forward prediction needed for the next map frame to reach display."""
  try:
    render_seconds = max(0.0, float(render_ms)) / 1000.0
  except (TypeError, ValueError, OverflowError):
    render_seconds = 0.0
  if not math.isfinite(render_seconds):
    render_seconds = 0.0
  return min(
    MAX_POSITION_PREDICTION_LEAD_SECONDS,
    max(
      POSITION_PREDICTION_LEAD_SECONDS,
      render_seconds + POSITION_PREDICTION_RENDER_MARGIN_SECONDS,
    ),
  )

ROAD_WIDTH_REFERENCE_METERS = 65.0
MIN_ROAD_WIDTH_SCALE = 0.30
MAX_ROAD_WIDTH_SCALE = 0.45
# The map is "valid" when a road is within this many screen pixels of the vehicle.
MAX_ROAD_DISTANCE = 100.0

TILE_CACHE_SIZE = 16
STOP_FEATURE_CACHE_SIZE = 128
ROAD_FEATURE_CACHE_SIZE = 8  # only the current area is needed; road ways are much larger than stop features

BACKGROUND = 14
CASING_COLOR = 255

ROUTE_CASING_COLOR = 55
ROUTE_COLOR = 128
ROUTE_WIDTH = 6

# -----------------------------------------------------------------------------
# LOD raster layers.
# Road widths are defined once in metres and converted to raster pixels per
# layer, so every layer draws the same physical road width.
#   res      : metres per raster pixel
#   half     : half-extent of the raster window in metres
#   recenter : rebuild when the vehicle is this far from the raster center
#   classes  : road classes drawn on this layer (LOD baked in)
#   lod      : which cached geometry simplification to rasterize
# -----------------------------------------------------------------------------
FILL_WIDTH_M = {0: 6.0, 1: 8.0, 2: 12.0, 3: 16.0}
CASING_EXTRA_M = 4.0
# Global multiplier on road fill + casing width. Zoom scales roads along with
# everything else, so when zoomed in the roads look too fat; lower this to thin
# them. Applied equally to every layer so there are no width steps at band seams.
ROAD_WIDTH_SCALE = 0.3
LAYER_SPECS = (
  # Single full-detail layer. Its 650 m half-extent covers the complete
  # camera footprint, including the wider/farther high-speed POV.
  dict(
    res=1.0,
    half=650.0,
    recenter=180.0,
    classes=(0, 1, 2, 3),
    lod="full",
  ),
)
# Warp at N x resolution and average down (INTER_AREA). 1 = off (fastest).
SUPERSAMPLE = 1
LAYER_RETRY_SECONDS = 5.0

# Frame-time diagnostics. 20 FPS gives a 50 ms render budget.
TARGET_RENDER_FPS = 20.0
FRAME_BUDGET_MS = 1000.0 / TARGET_RENDER_FPS
RENDER_STATS_WINDOW = 120
RENDER_STATS_LOG_INTERVAL_SECONDS = 5.0

# Traffic-light markers ease in/out instead of popping as the query window changes.
STOP_OVERLAY_FADE_IN_SECONDS = 0.22
STOP_OVERLAY_FADE_OUT_SECONDS = 0.28

# Road hierarchy: 0 = local/service, 1 = residential/collector,
# 2 = arterial, 3 = major/highway.
ROAD_COLORS = {
  0: 125,
  1: 155,
  2: 185,
  3: 215,
}

# Precomputed disk used to test for a road near the vehicle marker.
_CHECK_Y0 = max(0, EGO[1] - int(MAX_ROAD_DISTANCE))
_CHECK_Y1 = min(SIZE, EGO[1] + int(MAX_ROAD_DISTANCE) + 1)
_CHECK_X0 = max(0, EGO[0] - int(MAX_ROAD_DISTANCE))
_CHECK_X1 = min(SIZE, EGO[0] + int(MAX_ROAD_DISTANCE) + 1)
_check_y, _check_x = np.ogrid[_CHECK_Y0:_CHECK_Y1, _CHECK_X0:_CHECK_X1]
_ROAD_CHECK_MASK = (
  (_check_x - EGO[0]) ** 2 + (_check_y - EGO[1]) ** 2
) <= MAX_ROAD_DISTANCE ** 2
_ZERO_EN = np.zeros(2, dtype=np.float64)


# -----------------------------------------------------------------------------
# Camera
# -----------------------------------------------------------------------------
def _screen_y_to_forward(screen_y, camera):
  """Invert the ground-plane projection for a vertical screen coordinate."""

  v = (float(screen_y) - camera["horizon_y"]) / camera["focal"]
  denominator = v * camera["cos"] + camera["sin"]
  if denominator <= 1e-9:
    return math.inf

  forward = camera["height"] * (
    camera["cos"] - v * camera["sin"]
  ) / denominator
  return forward if math.isfinite(forward) else math.inf


def _make_camera(pitch_degrees):
  """Build camera constants and its exact ground-plane viewport footprint."""

  pitch = math.radians(float(pitch_degrees))
  sin_pitch = math.sin(pitch)
  cos_pitch = math.cos(pitch)
  horizon_y = float(SIZE) * HORIZON_Y_RATIO
  focal = max(1.0, (float(EGO[1]) - horizon_y) * math.tan(pitch))

  camera = {
    "ego_x": float(EGO[0]),
    "ego_y": float(EGO[1]),
    "horizon_y": horizon_y,
    "sin": sin_pitch,
    "cos": cos_pitch,
    "height": float(CAMERA_HEIGHT_METERS),
    "focal": focal,
    "reference_depth": (
      ROAD_WIDTH_REFERENCE_METERS * cos_pitch
      + CAMERA_HEIGHT_METERS * sin_pitch
    ),
  }

  near_y = _screen_y_to_forward(float(SIZE) + SCREEN_CUSHION_PIXELS, camera)
  far_y = _screen_y_to_forward(-SCREEN_CUSHION_PIXELS, camera)

  if not math.isfinite(near_y):
    near_y = -MAX_REAR_METERS
  near_y = max(-MAX_REAR_METERS, near_y)

  if not math.isfinite(far_y):
    far_y = MAX_FORWARD_METERS + FORWARD_EDGE_CUSHION_METERS
  else:
    far_y = min(MAX_FORWARD_METERS + FORWARD_EDGE_CUSHION_METERS, far_y)

  camera_plane_y = -CAMERA_HEIGHT_METERS * math.tan(pitch)
  near_y = max(near_y, camera_plane_y + 1.0)

  # Calibrate the horizontal FOV independently so the far edge spans
  # +/-MAX_SIDE_METERS, scaled by focal / ref_focal so the forward/lateral
  # aspect does not change when EGO moves.
  far_depth = far_y * cos_pitch + CAMERA_HEIGHT_METERS * sin_pitch
  ref_focal = max(1.0, (EGO_REFERENCE_Y - horizon_y) * math.tan(pitch))
  focal_x = max(
    1.0,
    (float(SIZE) * 0.5) * far_depth / MAX_SIDE_METERS * (focal / ref_focal),
  )
  camera["focal_x"] = focal_x
  if far_y <= near_y:
    far_y = near_y + 1.0

  def lateral_at(screen_x, forward):
    depth = forward * cos_pitch + CAMERA_HEIGHT_METERS * sin_pitch
    return (float(screen_x) - camera["ego_x"]) * depth / focal_x

  left = -SCREEN_CUSHION_PIXELS
  right = float(SIZE) + SCREEN_CUSHION_PIXELS
  polygon = np.asarray((
    (lateral_at(left, near_y), near_y),
    (lateral_at(right, near_y), near_y),
    (lateral_at(right, far_y), far_y),
    (lateral_at(left, far_y), far_y),
  ), dtype=np.float64)

  area = 0.5 * float(np.sum(
    polygon[:, 0] * np.roll(polygon[:, 1], -1)
    - polygon[:, 1] * np.roll(polygon[:, 0], -1)
  ))
  if area < 0.0:
    polygon = polygon[::-1].copy()

  camera["view_polygon"] = polygon
  camera["view_forward_m"] = max(0.0, float(np.max(polygon[:, 1])))
  camera["view_rear_m"] = max(0.0, -float(np.min(polygon[:, 1])))
  camera["view_side_m"] = float(np.max(np.abs(polygon[:, 0])))
  return camera


@lru_cache(maxsize=128)
def _camera_cached(pitch_tenths):
  """Camera per 0.1 degree of pitch; avoids rebuilding the frustum every frame."""
  return _make_camera(pitch_tenths / 10.0)


def _y_of_forward(forward_m, camera):
  """Screen row of a ground point `forward_m` metres ahead on the centre line."""

  depth = forward_m * camera["cos"] + camera["height"] * camera["sin"]
  return camera["horizon_y"] + camera["focal"] * (
    camera["height"] * camera["cos"] - forward_m * camera["sin"]
  ) / depth


def _layer_matrix(layer, position_en, bearing, camera, zoom=1.0):
  """Raster pixel -> layer ENU -> vehicle (right, forward) -> zoom -> screen, as one 3x3."""

  c, s = camera["cos"], camera["sin"]
  height, focal = camera["height"], camera["focal"]
  ex, hy, fx = camera["ego_x"], camera["horizon_y"], camera["focal_x"]

  ground_to_screen = np.array([
    [fx, ex * c, ex * height * s],
    [0.0, hy * c - focal * s, hy * height * s + focal * height * c],
    [0.0, c, height * s],
  ], dtype=np.float64)

  angle = math.radians(float(bearing))
  rotate = np.array([
    [math.cos(angle), -math.sin(angle), 0.0],
    [math.sin(angle), math.cos(angle), 0.0],
    [0.0, 0.0, 1.0],
  ], dtype=np.float64)
  translate = np.array([
    [1.0, 0.0, -float(position_en[0])],
    [0.0, 1.0, -float(position_en[1])],
    [0.0, 0.0, 1.0],
  ], dtype=np.float64)
  scale = np.diag((float(zoom), float(zoom), 1.0))
  raster_to_enu = np.array([
    [layer["res"], 0.0, -layer["half"]],
    [0.0, -layer["res"], layer["half"]],
    [0.0, 0.0, 1.0],
  ], dtype=np.float64)
  return ground_to_screen @ scale @ rotate @ translate @ raster_to_enu


# -----------------------------------------------------------------------------
# Geometry helpers
# -----------------------------------------------------------------------------
def _road_metadata(way):
  """Estimate road hierarchy from fields present in existing offline tiles.

  Keep every road eligible for rendering on the near layer. Speed and lane
  count affect visual hierarchy and LOD only.
  """

  speed = max(
    float(way.maxSpeed),
    float(way.maxSpeedForward),
    float(way.maxSpeedBackward),
    float(way.advisorySpeed),
  )

  lanes = int(way.lanes)
  if speed >= 30.0 or lanes >= 5:
    return 3
  if speed >= 22.0 or lanes >= 4:
    return 2
  if speed >= 8.0 or lanes >= 2:
    return 1
  return 0


def _mercator(points):
  """Longitude/latitude -> normalized Web Mercator."""

  longitude = points[:, 0]
  latitude = np.clip(points[:, 1], -85.05112878, 85.05112878)
  x = (longitude + 180.0) / 360.0
  y = (1.0 - np.arcsinh(np.tan(np.deg2rad(latitude))) / math.pi) / 2.0
  return np.column_stack((x, y))


def _simplify_mercator(points, tolerance_m, latitude):
  """Simplify tile geometry once at load time, preserving endpoints."""

  if len(points) <= 2:
    return points
  cos_lat = max(0.05, abs(math.cos(math.radians(float(latitude)))))
  epsilon = float(tolerance_m) / (EARTH_CIRCUMFERENCE * cos_lat)
  contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
  simplified = cv2.approxPolyDP(contour, epsilon, False).reshape((-1, 2))
  if len(simplified) < 2:
    return points
  return simplified.astype(np.float64, copy=False)


def _perspective_width(base_width, depth, camera):
  """Scale a stroke according to its camera depth (used for the route)."""

  if not np.isfinite(depth) or depth <= 1.0:
    return max(1, int(round(base_width)))

  scale = camera["reference_depth"] / depth
  scale = min(MAX_ROAD_WIDTH_SCALE, max(MIN_ROAD_WIDTH_SCALE, scale))
  return max(1, int(round(base_width * scale)))


def _draw_polyline(image, points, color, width):
  """Draw finite contiguous portions of a projected polyline in one call."""

  if len(points) < 2:
    return

  valid = np.isfinite(points).all(axis=1)
  indices = np.flatnonzero(valid)
  if len(indices) < 2:
    return

  # Split at NaN separators so OpenCV does not connect unrelated runs.
  runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
  contours = [
    np.rint(points[run]).astype(np.int32)
    for run in runs
    if len(run) >= 2
  ]
  if not contours:
    return

  cv2.polylines(
    image,
    contours,
    False,
    int(color),
    max(1, int(round(width))),
    cv2.LINE_AA,
  )


def _geo_to_local(longitude, latitude, anchor_longitude, anchor_latitude):
  """Convert lon/lat to a local east/north metre frame around an anchor."""

  dlon = math.radians(float(longitude) - float(anchor_longitude))
  dlon = (dlon + math.pi) % (2.0 * math.pi) - math.pi
  dlat = math.radians(float(latitude) - float(anchor_latitude))
  east = 6371000.0 * math.cos(math.radians(anchor_latitude)) * dlon
  north = 6371000.0 * dlat
  return np.asarray((east, north), dtype=np.float64)


def _local_to_geo(east, north, anchor_longitude, anchor_latitude):
  """Convert local east/north metres back to longitude/latitude."""

  latitude = float(anchor_latitude) + math.degrees(float(north) / 6371000.0)
  cos_lat = max(0.01, abs(math.cos(math.radians(anchor_latitude))))
  longitude = float(anchor_longitude) + math.degrees(
    float(east) / (6371000.0 * cos_lat)
  )
  longitude = (longitude + 180.0) % 360.0 - 180.0
  return longitude, latitude


def _project_local(points, position_en, bearing, camera, return_depth=False):
  """Vectorized ENU segment clipping and perspective projection.

  Used for the route only. Segments are clipped against the camera footprint
  and NaN separators keep clipped pieces from being joined by a false line.
  """

  points = np.asarray(points, dtype=np.float32)
  empty = np.empty((0, 2), dtype=np.float32)
  if len(points) < 2:
    return (empty, np.empty((0,), dtype=np.float32)) if return_depth else empty

  delta = points - np.asarray(position_en, dtype=np.float32)
  angle = math.radians(float(bearing))
  sin_a, cos_a = math.sin(angle), math.cos(angle)
  forward = delta[:, 0] * sin_a + delta[:, 1] * cos_a
  right = delta[:, 0] * cos_a - delta[:, 1] * sin_a

  x0, y0 = right[:-1], forward[:-1]
  dx, dy = right[1:] - x0, forward[1:] - y0
  t_enter = np.zeros(len(x0), dtype=np.float32)
  t_exit = np.ones(len(x0), dtype=np.float32)
  valid = np.ones(len(x0), dtype=bool)
  polygon = camera["view_polygon"]

  for i in range(len(polygon)):
    ax, ay = polygon[i]
    bx, by = polygon[(i + 1) % len(polygon)]
    ex, ey = bx - ax, by - ay
    c0 = ex * (y0 - ay) - ey * (x0 - ax)
    cd = ex * dy - ey * dx
    parallel = np.abs(cd) < 1e-9
    valid &= ~(parallel & (c0 < 0.0))
    moving = ~parallel
    t = np.zeros_like(c0)
    t[moving] = -c0[moving] / cd[moving]
    entering = moving & (cd > 0.0)
    leaving = moving & (cd < 0.0)
    t_enter[entering] = np.maximum(t_enter[entering], t[entering])
    t_exit[leaving] = np.minimum(t_exit[leaving], t[leaving])
    valid &= t_enter <= t_exit

  valid &= (t_exit >= 0.0) & (t_enter <= 1.0)
  if not np.any(valid):
    return (empty, np.empty((0,), dtype=np.float32)) if return_depth else empty

  t0 = np.clip(t_enter[valid], 0.0, 1.0)
  t1 = np.clip(t_exit[valid], 0.0, 1.0)
  ax = x0[valid] + t0 * dx[valid]
  ay = y0[valid] + t0 * dy[valid]
  bx = x0[valid] + t1 * dx[valid]
  by = y0[valid] + t1 * dy[valid]

  # Interleave (a0, b0, a1, b1, ...) then put a NaN row after every segment.
  n = len(ax)
  right_c = np.empty(2 * n, dtype=np.float32)
  fwd_c = np.empty(2 * n, dtype=np.float32)
  right_c[0::2], right_c[1::2] = ax, bx
  fwd_c[0::2], fwd_c[1::2] = ay, by
  depth = fwd_c * camera["cos"] + camera["height"] * camera["sin"]
  ok = np.isfinite(depth) & (depth > 1.0)
  depth_safe = np.where(ok, depth, 1.0)
  screen_x = camera["ego_x"] + camera["focal_x"] * right_c / depth_safe
  screen_y = camera["horizon_y"] + camera["focal"] * (
    camera["height"] * camera["cos"] - fwd_c * camera["sin"]
  ) / depth_safe
  screen_x = np.where(ok, screen_x, np.nan)
  screen_y = np.where(ok, screen_y, np.nan)

  out = np.full((3 * n, 2), np.nan, dtype=np.float32)
  out_d = np.full(3 * n, np.nan, dtype=np.float32)
  out[0::3, 0], out[0::3, 1] = screen_x[0::2], screen_y[0::2]
  out[1::3, 0], out[1::3, 1] = screen_x[1::2], screen_y[1::2]
  out_d[0::3], out_d[1::3] = depth[0::2], depth[1::2]
  out, out_d = out[:-1], out_d[:-1]  # drop trailing separator
  return (out, out_d) if return_depth else out



def _point_in_convex_polygon(point, polygon):
  """Return True when a 2D point lies inside a convex polygon."""

  point = np.asarray(point, dtype=np.float64)
  polygon = np.asarray(polygon, dtype=np.float64)
  edges = np.roll(polygon, -1, axis=0) - polygon
  relative = point - polygon
  cross = edges[:, 0] * relative[:, 1] - edges[:, 1] * relative[:, 0]
  return bool(np.all(cross >= -1e-6) or np.all(cross <= 1e-6))


def _find_upcoming_turn(route, longitude, latitude, bearing):
  """Find the first meaningful route bend ahead of the vehicle.

  Returns (distance_m, right_m, forward_m, angle_degrees), or None. The route
  is converted to a local ENU frame, projected onto its nearest segment, and
  scanned forward. Small GPS/geometry wiggles are ignored.
  """

  if route is None:
    return None
  try:
    coordinates = np.asarray(route, dtype=np.float64)
  except (TypeError, ValueError):
    return None
  if coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) < 3:
    return None
  if not np.isfinite(coordinates).all():
    return None
  if (
    np.any(coordinates[:, 0] < -180.0)
    or np.any(coordinates[:, 0] > 180.0)
    or np.any(coordinates[:, 1] < -90.0)
    or np.any(coordinates[:, 1] > 90.0)
  ):
    return None

  points = np.asarray([
    _geo_to_local(lon, lat, longitude, latitude)
    for lon, lat in coordinates
  ], dtype=np.float64)
  if not np.isfinite(points).all():
    return None

  # Remove consecutive duplicate/near-duplicate route points.
  keep = np.concatenate((
    np.asarray([True]),
    np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.5,
  ))
  points = points[keep]
  if len(points) < 3:
    return None

  segments = np.diff(points, axis=0)
  lengths = np.linalg.norm(segments, axis=1)
  usable = lengths > 0.5
  if np.count_nonzero(usable) < 2:
    return None

  # Find the closest point on the route, not merely its closest vertex.
  fractions = np.clip(
    -np.sum(points[:-1] * segments, axis=1) / np.maximum(lengths * lengths, 1e-9),
    0.0, 1.0,
  )
  projections = points[:-1] + segments * fractions[:, None]
  distances = np.linalg.norm(projections, axis=1)
  distances[~usable] = np.inf
  nearest_segment = int(np.argmin(distances))
  if not math.isfinite(float(distances[nearest_segment])):
    return None

  # Distance from the vehicle's projection to each subsequent route vertex.
  distance_to_vertex = float(
    np.linalg.norm(points[nearest_segment + 1] - projections[nearest_segment])
  )
  cumulative = distance_to_vertex
  bearing_rad = math.radians(float(bearing) if bearing is not None else 0.0)
  sin_b, cos_b = math.sin(bearing_rad), math.cos(bearing_rad)

  for vertex_index in range(nearest_segment + 1, len(points) - 1):
    incoming = segments[vertex_index - 1]
    outgoing = segments[vertex_index]
    incoming_len = float(lengths[vertex_index - 1])
    outgoing_len = float(lengths[vertex_index])
    if incoming_len <= 0.5 or outgoing_len <= 0.5:
      cumulative += outgoing_len
      continue

    dot = float(np.dot(incoming, outgoing) / (incoming_len * outgoing_len))
    angle = math.degrees(math.acos(min(1.0, max(-1.0, dot))))
    if (
      TURN_MIN_ANGLE_DEGREES <= angle <= TURN_MAX_ANGLE_DEGREES
      and cumulative <= TURN_ANTICIPATION_DISTANCE_M
    ):
      east, north = points[vertex_index]
      right = east * cos_b - north * sin_b
      forward = east * sin_b + north * cos_b
      return cumulative, float(right), float(forward), float(angle)

    cumulative += outgoing_len
    if cumulative > TURN_ANTICIPATION_DISTANCE_M:
      break

  return None


def _draw_vehicle(image):
  """Vehicle marker at the ego pixel. The map is bearing-up, so it points up."""

  center = np.asarray(EGO, dtype=np.float64)
  points = np.asarray([
    center + np.asarray((0.0, -7.0)),
    center + np.asarray((4.0, 6.0)),
    center + np.asarray((-4.0, 6.0)),
  ], dtype=np.int32)
  cv2.fillConvexPoly(image, points, 245, cv2.LINE_AA)
  cv2.polylines(image, [points], True, 255, 1, cv2.LINE_AA)


def _quantize_road_pixels(image):
  """Convert interpolated grayscale values to valid road palette values.

  The route color (128) is deliberately excluded. It is drawn separately
  after the road warp.
  """
  thresholds = np.asarray((69.5, 140.0, 170.0, 200.0, 235.0))
  palette = np.asarray(
    (BACKGROUND, ROAD_COLORS[0], ROAD_COLORS[1],
     ROAD_COLORS[2], ROAD_COLORS[3], CASING_COLOR),
    dtype=np.uint8,
  )

  indices = np.digitize(image, thresholds)
  return palette[indices]


class LocalMapRenderer:
  def __init__(self, map_root=None, use_stop_index=False):
    if map_root is None:
      map_root = os.environ.get("ZOOMPILOT_OFFLINE_MAP_DIR")
    if map_root is None:
      map_root = Path(Paths.mapd_root()) / "offline"

    self.map_root = Path(map_root)
    schema_path = Path(__file__).with_name("local_map.capnp")
    self.schema = capnp.load(str(schema_path))

    self.stop_index = StopIndex(self.map_root) if use_stop_index else None

    self.cache = OrderedDict()
    # Stop-feature lookups have a different access pattern from road raster
    # builds. Keep their cache independent so background LOD rebuilds cannot
    # evict nearby signals/stop lines every time they load a wider tile window.
    self._stop_feature_cache = OrderedDict()
    self._road_feature_cache = OrderedDict()
    self._stop_target_tracker = StopTargetTracker()
    self._stop_overlay_fades = {}
    self._stop_overlay_fade_time = time.monotonic()
    self._tile_lock = threading.Lock()

    # LOD raster layers and their background rebuild state.
    self._layers = [None] * len(LAYER_SPECS)
    self._layer_pending = [None] * len(LAYER_SPECS)
    self._layer_busy = [False] * len(LAYER_SPECS)
    self._layer_retry_time = [0.0] * len(LAYER_SPECS)

    # Position is stored in a local ENU frame and represents the predicted
    # vehicle position at the latest render time, not the raw GPS fix.
    self._position_anchor = None
    self._position_en = np.zeros(2, dtype=np.float64)
    self._velocity_en = np.zeros(2, dtype=np.float64)
    self._position_state_time = None
    self._last_raw_geo = None
    self._last_raw_local = None
    self._last_gps_fix_monotonic = None
    self._last_gps_timestamp_ms = None
    self._last_fix_measurement_time = None
    self._filtered_speed_mps = 0.0

    self._camera_pitch_degrees = None
    self._last_pitch_update = None
    self._zoom = None
    self._last_zoom_update = None
    self._turn_anticipation = 0.0
    self._last_turn_anticipation_update = None
    self._distance_to_turn = None
    self._turn_angle_degrees = None
    self._render_stats = deque(maxlen=RENDER_STATS_WINDOW)
    self._gps_age_samples = deque(maxlen=GPS_AGE_STATS_WINDOW)
    self._last_stats_log = time.monotonic()
    self.last_render_stats = {}

    self._gps_timestamp_valid = False
    self._gps_age_seconds = 0.0
    self._gps_prediction_seconds = 0.0
    self._gps_prediction_distance_m = 0.0
    self._gps_prediction_clamped = False
    self._last_position_prediction_lead_seconds = POSITION_PREDICTION_LEAD_SECONDS

    if not self.map_root.is_dir():
      raise FileNotFoundError(
        f"Offline map directory does not exist: {self.map_root}"
      )

  # ---------------------------------------------------------------------------
  # Tiles
  # ---------------------------------------------------------------------------
  def _tile_path(self, south, west):
    south = round(south, 6)
    west = round(west, 6)
    group_lat = math.floor(south / 2) * 2
    group_lon = math.floor(west / 2) * 2
    north = south + 0.25
    east = west + 0.25
    filename = f"{south:.6f}_{west:.6f}_{north:.6f}_{east:.6f}"
    return self.map_root / str(group_lat) / str(group_lon) / filename

  @staticmethod
  def _tile_from_records(records):
    """Pack decoded ways into flat arrays so layers can be built with few numpy calls.

    records: list of (mercator_points, lod_medium, lod_far, road_class, geometry_key)
    """

    if not records:
      return None

    def pack(arrays):
      lengths = np.fromiter((len(a) for a in arrays), dtype=np.int64, count=len(arrays))
      offsets = np.concatenate(([0], np.cumsum(lengths)))
      return np.concatenate(arrays, axis=0), offsets

    full = [record[0] for record in records]
    flat_full, off_full = pack(full)
    flat_medium, off_medium = pack([record[1] for record in records])
    flat_far, off_far = pack([record[2] for record in records])

    return {
      "min": np.asarray([points.min(axis=0) for points in full], dtype=np.float64),
      "max": np.asarray([points.max(axis=0) for points in full], dtype=np.float64),
      "class": np.asarray([record[3] for record in records], dtype=np.uint8),
      "geometry_key": [record[4] for record in records],
      "flat_full": flat_full, "off_full": off_full,
      "flat_medium": flat_medium, "off_medium": off_medium,
      "flat_far": flat_far, "off_far": off_far,
    }

  def _load_tile(self, south, west):
    south = round(south, 6)
    west = round(west, 6)
    key = (south, west)

    with self._tile_lock:
      if key in self.cache and key in self._stop_feature_cache and key in self._road_feature_cache:
        self.cache.move_to_end(key)
        self._stop_feature_cache.move_to_end(key)
        self._road_feature_cache.move_to_end(key)
        return self.cache[key]

      # The road-tile LRU and stop-feature LRU are intentionally independent.
      # A road tile can still be cached after its stop features have been
      # evicted; in that case reload the tile so the feature cache is restored.

      path = self._tile_path(south, west)
      if not path.is_file():
        return None

      try:
        data = path.read_bytes()
        offline = self.schema.Offline.from_bytes_packed(data)
        records = []
        stop_features = []
        road_features = []

        # Way.nodes contains Coordinates (latitude/longitude), not MapNode
        # objects. Recover IDs for tagged nodes from Offline.nodes by position.
        # Preserve all OSM node IDs at each coordinate. A single-value dict
        # silently drops way membership when nodes share a rounded location.
        node_ids_by_coordinate = defaultdict(list)
        for node in offline.nodes:
          node_ids_by_coordinate[(
            round(float(node.longitude), 7),
            round(float(node.latitude), 7),
          )].append(int(node.id))

        for way in offline.ways:
          if len(way.nodes) < 2:
            continue

          metadata_text = str(way.metadata) if way.metadata else ""
          tags = {}
          if metadata_text:
            try:
              metadata = json.loads(metadata_text)
              tags = metadata.get("tags", {})
            except (TypeError, ValueError, AttributeError):
              tags = {}

          coordinates = np.asarray(
            [(node.longitude, node.latitude) for node in way.nodes],
            dtype=np.float64,
          )
          if not np.isfinite(coordinates).all():
            continue
          if (
            np.any(coordinates[:, 0] < -180)
            or np.any(coordinates[:, 0] > 180)
            or np.any(coordinates[:, 1] < -90)
            or np.any(coordinates[:, 1] > 90)
          ):
            continue

          if tags.get("road_marking") == "stop_line":
            line_coordinates = coordinates.tolist()
            stop_features.append({
              "kind": "stop_line",
              "id": int(way.id),
              "longitude": float(np.mean(coordinates[:, 0])),
              "latitude": float(np.mean(coordinates[:, 1])),
              "tags": tags,
              "coordinates": line_coordinates,
            })

          highway = tags.get("highway")

          # Keep stop-path geometry separate from visual rendering.
          if highway and highway not in {
            "footway", "path", "cycleway", "steps", "pedestrian",
            "bridleway", "construction", "proposed", "platform",
          }:
            road_features.append({
              "id": int(way.id),
              "highway": highway,
              "node_ids": [
                node_ids_by_coordinate.get((
                  round(float(node.longitude), 7),
                  round(float(node.latitude), 7),
                ), [])
                for node in way.nodes
              ],
              "tags": tags,
              "coordinates": coordinates.tolist(),
              "bbox": (*coordinates.min(axis=0).tolist(), *coordinates.max(axis=0).tolist()),
            })

          # Only rasterize actual drivable roads.
          if highway not in {
            "motorway", "motorway_link",
            "trunk", "trunk_link",
            "primary", "primary_link",
            "secondary", "secondary_link",
            "tertiary", "tertiary_link",
            "unclassified", "residential",
            "living_street", "service",
            "road",
          }:
            continue

          mercator_points = _mercator(coordinates)
          if not np.isfinite(mercator_points).all():
            continue

          road_class = _road_metadata(way)

          quantized = np.rint(
            mercator_points * EARTH_CIRCUMFERENCE
          ).astype(np.int64)

          geometry_key = min(
            quantized.tobytes(),
            quantized[::-1].tobytes(),
          )

          latitude = float(np.mean(coordinates[:, 1]))

          lod_medium = _simplify_mercator(
            mercator_points, 3.0, latitude
          )
          lod_far = _simplify_mercator(
            mercator_points, 8.0, latitude
          )

          records.append((
            mercator_points,
            lod_medium,
            lod_far,
            road_class,
            geometry_key,
          ))

        for node in offline.nodes:
          try:
            tags = json.loads(str(node.tags)) if node.tags else {}
          except (TypeError, ValueError):
            continue
          kind = tags.get("highway")
          if kind not in ("traffic_signals", "stop", "give_way", "crossing"):
            if tags.get("railway") != "level_crossing":
              continue
            kind = "level_crossing"
          node_longitude = float(node.longitude)
          node_latitude = float(node.latitude)
          stop_features.append({
            "kind": kind,
            "id": int(node.id),
            "longitude": node_longitude,
            "latitude": node_latitude,
            "tags": tags,
            "coordinates": [(node_longitude, node_latitude)],
          })

        annotate_road_topology(road_features, stop_features)
        tile = self._tile_from_records(records)
        self._stop_feature_cache[key] = stop_features
        self._stop_feature_cache.move_to_end(key)
        while len(self._stop_feature_cache) > STOP_FEATURE_CACHE_SIZE:
          self._stop_feature_cache.popitem(last=False)
        self._road_feature_cache[key] = road_features
        self._road_feature_cache.move_to_end(key)
        while len(self._road_feature_cache) > ROAD_FEATURE_CACHE_SIZE:
          self._road_feature_cache.popitem(last=False)

      except Exception as exc:
        raise RuntimeError(f"Failed to decode map tile {path}: {exc}") from exc

      self.cache[key] = tile
      self.cache.move_to_end(key)
      while len(self.cache) > TILE_CACHE_SIZE:
        self.cache.popitem(last=False)
      return tile

  def _load_stop_query_data(self, longitude, latitude, max_distance_m,
                            include_source_tiles=False):
    """Load stop features and road topology from the index or tile cache.

    Visual overlays can request source tiles even when their prebuilt index
    is current, so an index-generation omission cannot hide an OSM marker.
    """
    if self.stop_index is not None:
      tiles = [
        self._tile_path(south, west)
        for south, west in self._window_tile_indices(longitude, latitude, max_distance_m)
      ]
      indexed_roads, indexed_features = self.stop_index._load(
        tiles, longitude, latitude, max_distance_m,
      )
      road_by_id = {road.get("id"): road for road in indexed_roads}
      feature_by_key = {
        (feature.get("kind"), feature.get("id")): feature
        for feature in indexed_features
      }

      # A missing/stale prebuilt index must never make the map look as if
      # OSM has no traffic lights. Decode only the affected source tiles; the
      # renderer's tile cache keeps this fallback from repeating the work.
      source_tiles = (
        tiles if include_source_tiles
        else getattr(self.stop_index, "_missing_sources", ())
      )
      for source in source_tiles:
        try:
          south, west = (float(value) for value in source.name.split("_")[:2])
        except (TypeError, ValueError):
          continue
        self._load_tile(south, west)
        key = (round(south, 6), round(west, 6))
        with self._tile_lock:
          source_roads = tuple(self._road_feature_cache.get(key, ()))
          source_features = tuple(self._stop_feature_cache.get(key, ()))
        for road in source_roads:
          road_by_id.setdefault(road.get("id"), road)
        for feature in source_features:
          feature_by_key.setdefault((feature.get("kind"), feature.get("id")), feature)

      roads = list(road_by_id.values())
      features = list(feature_by_key.values())
      annotate_road_topology(roads, features)
      return roads, features

    stop_features = []
    road_features = []
    for south, west in self._window_tile_indices(longitude, latitude, max_distance_m):
      self._load_tile(south, west)
      key = (round(south, 6), round(west, 6))
      with self._tile_lock:
        features = tuple(self._stop_feature_cache.get(key, ()))
        roads = tuple(self._road_feature_cache.get(key, ()))
        if key in self._stop_feature_cache:
          self._stop_feature_cache.move_to_end(key)
        if key in self._road_feature_cache:
          self._road_feature_cache.move_to_end(key)
      stop_features.extend(features)
      road_features.extend(roads)
    annotate_road_topology(road_features, stop_features)
    return road_features, stop_features

  def get_upcoming_stop_features(self, longitude, latitude, bearing, max_distance_m=250.0,
                                 route=None):
    """Return controls associated with the current incoming road approach."""
    longitude, latitude, bearing = float(longitude), float(latitude), float(bearing)
    max_distance_m = max(0.0, float(max_distance_m))
    roads, stop_features = self._load_stop_query_data(longitude, latitude, max_distance_m)
    road_matches = project_stop_features_on_roads(
      roads, stop_features, longitude, latitude, bearing,
      max_distance_m=max_distance_m, route=route,
    )
    return road_matches if road_matches is not None else []

  def get_stop_feature_overlay(self, longitude, latitude, bearing, max_distance_m=250.0,
                               route=None):
    """Return forward traffic lights for map display, including unassociated lights.

    Only associated features are sent to map-assisted stopping. Unassociated
    signals remain visible as dim markers so map-data gaps can be diagnosed.
    """
    longitude, latitude, bearing = float(longitude), float(latitude), float(bearing)
    max_distance_m = max(0.0, float(max_distance_m))
    # Draw from the original OSM tile data, not solely the prebuilt stop
    # index. This guarantees map visibility even if a current index omitted
    # a tagged node; braking eligibility still comes from road association.
    roads, features = self._load_stop_query_data(
      longitude, latitude, max_distance_m, include_source_tiles=True,
    )
    matches = project_stop_features_on_roads(
      roads, features, longitude, latitude, bearing,
      max_distance_m=max_distance_m, route=route,
    )
    matched = {
      (feature.get("kind"), feature.get("id")): feature
      for feature in (matches or ())
    }

    angle = math.radians(bearing)
    sin_b, cos_b = math.sin(angle), math.cos(angle)
    markers = []
    for feature in features:
      if feature.get("kind") != "traffic_signals":
        continue
      try:
        feature_lon = float(feature["longitude"])
        feature_lat = float(feature["latitude"])
        east, north = _geo_to_local(
          feature_lon, feature_lat, longitude, latitude,
        )
      except (KeyError, TypeError, ValueError, OverflowError):
        continue
      forward = float(east * sin_b + north * cos_b)
      lateral = float(east * cos_b - north * sin_b)
      heading_error = abs(math.degrees(math.atan2(lateral, max(forward, 1e-3))))
      if (forward < -10.0 or forward > max_distance_m or abs(lateral) > 120.0
          or heading_error > 55.0):
        continue

      marker = {
        "kind": "traffic_signals",
        "id": feature.get("id"),
        "longitude": feature_lon,
        "latitude": feature_lat,
        "distance_m": math.hypot(east, north),
        "lateral_m": lateral,
        "association": "unassociated",
        "confidence": 0.0,
      }
      association = matched.get(("traffic_signals", feature.get("id")))
      if association is not None:
        marker.update({
          "association": association.get("association", "unassociated"),
          "confidence": association.get("confidence", 0.0),
          "approach_way_id": association.get("approach_way_id"),
          "intersection_id": association.get("intersection_id"),
          "distance_m": association.get("distance_m", marker["distance_m"]),
          "lateral_m": association.get("lateral_m", marker["lateral_m"]),
        })
      markers.append(marker)

    return sorted(markers, key=lambda item: item["distance_m"])

  def _update_stop_overlay_fades(self, features, now=None):
    """Keep recently visible signals briefly so their markers can fade out."""
    now = time.monotonic() if now is None else float(now)
    dt = max(0.0, now - self._stop_overlay_fade_time)
    self._stop_overlay_fade_time = now

    visible = {}
    for feature in features or ():
      key = (feature.get("kind"), feature.get("id"))
      if key[1] is None:
        key = (key[0], feature.get("longitude"), feature.get("latitude"))
      visible[key] = feature

    for key, feature in visible.items():
      state = self._stop_overlay_fades.get(key)
      if state is None:
        # Start transparent even if the renderer was idle before this feature
        # entered the view.
        state = {"feature": dict(feature), "alpha": 0.0, "new": True}
        self._stop_overlay_fades[key] = state
      else:
        state["feature"] = dict(feature)

    faded = []
    for key, state in list(self._stop_overlay_fades.items()):
      appearing = key in visible
      if appearing and state.pop("new", False):
        pass
      else:
        duration = STOP_OVERLAY_FADE_IN_SECONDS if appearing else STOP_OVERLAY_FADE_OUT_SECONDS
        step = dt / max(0.01, duration)
        state["alpha"] = min(1.0, state["alpha"] + step) if appearing else max(0.0, state["alpha"] - step)

      if state["alpha"] <= 0.0 and not appearing:
        del self._stop_overlay_fades[key]
        continue

      marker = dict(state["feature"])
      marker["_overlay_alpha"] = state["alpha"]
      faded.append(marker)

    return faded

  def _draw_stop_feature_overlay(self, image, features, longitude, latitude, bearing, camera, zoom):
    """Draw mapped traffic-light symbols; confirmed, inferred and unknown differ."""
    angle = math.radians(float(bearing))
    sin_b, cos_b = math.sin(angle), math.cos(angle)

    for feature in features or ():
      alpha = min(1.0, max(0.0, float(feature.get("_overlay_alpha", 1.0))))
      if alpha <= 0.0:
        continue
      try:
        east, north = _geo_to_local(
          feature["longitude"], feature["latitude"], longitude, latitude,
        )
      except (KeyError, TypeError, ValueError, OverflowError):
        continue

      right = (east * cos_b - north * sin_b) * zoom
      forward = (east * sin_b + north * cos_b) * zoom
      depth = forward * camera["cos"] + camera["height"] * camera["sin"]
      if not math.isfinite(depth) or depth <= 1.0 or forward < -5.0:
        continue

      screen_x = camera["ego_x"] + camera["focal_x"] * right / depth
      screen_y = camera["horizon_y"] + camera["focal"] * (
        camera["height"] * camera["cos"] - forward * camera["sin"]
      ) / depth
      if not (math.isfinite(screen_x) and math.isfinite(screen_y)):
        continue
      if not (-12 <= screen_x < SIZE + 12 and -12 <= screen_y < SIZE + 12):
        continue

      center_x, center_y = int(round(screen_x)), int(round(screen_y))
      scale = min(1.25, max(0.45, camera["reference_depth"] / depth))
      width = max(6, int(round(10 * scale)))
      height = max(14, int(round(22 * scale)))
      half_width = width // 2
      half_height = height // 2
      x0, y0 = center_x - half_width, center_y - half_height
      x1, y1 = center_x + half_width, center_y + half_height

      # Blend the complete marker, including its dark housing, against the map.
      # This prevents the housing background from popping in ahead of the icon.
      marker_background = image.copy() if alpha < 1.0 else None

      association = feature.get("association", "unassociated")
      if association == "way_member":
        frame, bulbs, thickness = 255, (255, 175, 95), 2
      elif association == "intersection_inferred":
        frame, bulbs, thickness = 195, (195, 140, 85), 1
      elif association == "direction_tag":
        frame, bulbs, thickness = 225, (225, 160, 90), 1
      else:
        frame, bulbs, thickness = 105, (105, 105, 105), 1

      if association == "intersection_inferred":
        cv2.circle(image, (center_x, center_y), max(5, half_height + 3), 145, 1, cv2.LINE_AA)

      cv2.rectangle(image, (x0, y0), (x1, y1), frame, thickness, cv2.LINE_AA)
      cv2.rectangle(
        image, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2),
        BACKGROUND, -1, cv2.LINE_AA,
      )

      bulb_y = (y0 + max(3, int(round(4 * scale))),
                center_y,
                y1 - max(3, int(round(4 * scale))))
      radius = max(1, int(round(1.6 * scale)))
      for y, value in zip(bulb_y, bulbs):
        bulb_thickness = 1 if association == "unassociated" else -1
        cv2.circle(image, (center_x, y), radius, value, bulb_thickness, cv2.LINE_AA)

      cv2.line(
        image, (center_x, y1), (center_x, y1 + max(2, int(round(4 * scale)))),
        frame, 1, cv2.LINE_AA,
      )
      if marker_background is not None:
        blended = cv2.addWeighted(image, alpha, marker_background, 1.0 - alpha, 0.0)
        image[:] = blended



  def update_vehicle_position(self, longitude, latitude, bearing, speed_mps=None,
                              gps_timestamp_ms=None, prediction_lead_seconds=None):
    """Advance the shared GPS estimator and return its present-time vehicle pose.

    Call once per mapsd cycle and pass the returned state to render() so the
    map and stop-line distance use the exact same latency-corrected position.
    """
    (
      predicted_longitude,
      predicted_latitude,
      current_speed,
      pitch_degrees,
      zoom,
    ) = self._update_speed_and_pitch(
      longitude,
      latitude,
      bearing,
      speed_mps,
      gps_timestamp_ms,
      prediction_lead_seconds,
    )

    pose_bearing = float(bearing) if bearing is not None else 0.0
    if current_speed >= 1.5:
      pose_bearing = math.degrees(math.atan2(
        float(self._velocity_en[0]), float(self._velocity_en[1]),
      )) % 360.0

    return {
      "longitude": float(predicted_longitude),
      "latitude": float(predicted_latitude),
      "bearing": float(pose_bearing),
      "speed_mps": float(current_speed),
      "pitch_degrees": float(pitch_degrees),
      "zoom": float(zoom),
      "position_prediction_lead_seconds": float(self._last_position_prediction_lead_seconds),
    }

  def get_stop_line_distance(self, longitude, latitude, bearing,
                             max_distance_m=250.0, stop_features=None):
    """Return the active stop target, retaining it through temporary map gaps."""
    if stop_features is None:
      stop_features = self.get_upcoming_stop_features(
        longitude, latitude, bearing, max_distance_m=max_distance_m,
      )

    candidates = [
      item for item in stop_features
      if item.get("kind") in ("stop_line", "traffic_signals")
    ]
    selected = self._stop_target_tracker.update(
      candidates, self._filtered_speed_mps,
    )
    if selected is None:
      return {
        "valid": False,
        "state": self._stop_target_tracker.last_state,
        "timestamp": time.monotonic(),
      }

    distance = float(selected["distance_m"])
    return {
      "valid": True,
      "state": "at_line" if distance <= 1.0 else "approaching",
      "target_kind": selected["kind"],
      "target_id": selected.get("id"),
      "distance_m": distance,
      "lateral_m": float(selected.get("lateral_m", 0.0)),
      "approach_way_id": selected.get("approach_way_id"),
      "association": selected.get("association"),
      "confidence": selected.get("confidence"),
      "intersection_id": selected.get("intersection_id"),
      "route_movement": selected.get("route_movement"),
      "route_turn_degrees": selected.get("route_turn_degrees"),
      "timestamp": time.monotonic(),
    }


  @staticmethod
  def _window_tile_indices(longitude, latitude, half_m):
    """Offline tiles (0.25 degree grid) that overlap a square window."""

    half_m = float(half_m) + 200.0
    lat_scale = 111320.0
    lon_scale = max(111320.0 * abs(math.cos(math.radians(latitude))), 1000.0)
    min_lat = latitude - half_m / lat_scale
    max_lat = latitude + half_m / lat_scale
    min_lon = longitude - half_m / lon_scale
    max_lon = longitude + half_m / lon_scale

    return [
      (lat_index / 4, lon_index / 4)
      for lat_index in range(math.floor(min_lat * 4), math.floor(max_lat * 4) + 1)
      for lon_index in range(math.floor(min_lon * 4), math.floor(max_lon * 4) + 1)
    ]

  # ---------------------------------------------------------------------------
  # LOD raster layers
  # ---------------------------------------------------------------------------
  def _build_layer(self, longitude, latitude, spec):
    """Rasterize roads around (longitude, latitude) into a top-down uint8 image."""

    res, half = spec["res"], spec["half"]
    size = int(round(2.0 * half / res))

    anchor = _mercator(
      np.asarray([[longitude, latitude]], dtype=np.float64)
    )[0]

    meters_per_world = EARTH_CIRCUMFERENCE * max(
      math.cos(math.radians(latitude)), 0.01
    )
    window = half / meters_per_world

    fill_px = {
      road_class: max(
        1,
        int(round(FILL_WIDTH_M[road_class] * ROAD_WIDTH_SCALE / res)),
      )
      for road_class in spec["classes"]
    }

    casing_px = int(round(CASING_EXTRA_M * ROAD_WIDTH_SCALE / res))
    image = np.full((size, size), BACKGROUND, dtype=np.uint8)

    seen = set()
    by_class = {}
    way_count = 0

    # The raster window in normalized Web Mercator coordinates.
    min_x = anchor[0] - window
    max_x = anchor[0] + window
    min_y = anchor[1] - window
    max_y = anchor[1] + window

    # Load only offline tiles that overlap the raster window.
    tile_indices = self._window_tile_indices(
      longitude,
      latitude,
      half,
    )

    lod = spec["lod"]

    if lod == "full":
      flat_key = "flat_full"
      offsets_key = "off_full"
    elif lod == "medium":
      flat_key = "flat_medium"
      offsets_key = "off_medium"
    else:
      flat_key = "flat_far"
      offsets_key = "off_far"

    classes = set(spec["classes"])

    for south, west in tile_indices:
      tile = self._load_tile(south, west)

      if tile is None:
        continue

      # Skip tiles whose overall geometry bounds do not overlap the window.
      tile_min = tile["min"]
      tile_max = tile["max"]

      tile_overlaps = (
        (tile_max[:, 0] >= min_x)
        & (tile_min[:, 0] <= max_x)
        & (tile_max[:, 1] >= min_y)
        & (tile_min[:, 1] <= max_y)
      )

      candidate_indices = np.flatnonzero(tile_overlaps)

      if len(candidate_indices) == 0:
        continue

      flat = tile[flat_key]
      offsets = tile[offsets_key]
      road_classes = tile["class"]
      geometry_keys = tile["geometry_key"]

      for way_index in candidate_indices:
        road_class = int(road_classes[way_index])

        if road_class not in classes:
          continue

        # Suppress duplicate ways found in overlapping offline tiles.
        geometry_key = geometry_keys[way_index]

        if geometry_key in seen:
          continue

        seen.add(geometry_key)

        start = int(offsets[way_index])
        end = int(offsets[way_index + 1])

        points = flat[start:end]

        if len(points) < 2:
          continue

        # Reject ways whose own bounding box does not overlap the window.
        if (
          np.max(points[:, 0]) < min_x
          or np.min(points[:, 0]) > max_x
          or np.max(points[:, 1]) < min_y
          or np.min(points[:, 1]) > max_y
        ):
          continue

        # Convert normalized Mercator coordinates into raster pixels.
        #
        # X increases eastward.
        # Image Y increases southward, so northward roads have smaller Y.
        local_x = (points[:, 0] - anchor[0]) * meters_per_world
        local_y = (points[:, 1] - anchor[1]) * meters_per_world

        pixel_x = (local_x + half) / res
        pixel_y = (local_y + half) / res

        pixel_points = np.column_stack((
          pixel_x,
          pixel_y,
        ))

        if not np.isfinite(pixel_points).all():
          continue

        pixel_points = np.rint(pixel_points).astype(np.int32)

        # Clip individual segments against the raster bounds.
        # This avoids sending enormous off-screen coordinates to OpenCV
        # and prevents disconnected clipped sections from being joined.
        contours = []

        for segment_index in range(len(pixel_points) - 1):
          p1 = tuple(map(int, pixel_points[segment_index]))
          p2 = tuple(map(int, pixel_points[segment_index + 1]))

          intersects, clipped_p1, clipped_p2 = cv2.clipLine(
            (0, 0, size, size),
            p1,
            p2,
          )

          if not intersects:
            continue

          contours.append(
            np.asarray(
              [clipped_p1, clipped_p2],
              dtype=np.int32,
            ).reshape((-1, 1, 2))
          )

        if not contours:
          continue

        by_class.setdefault(road_class, []).extend(contours)
        way_count += 1

    # Draw all casings first. This ensures road intersections retain
    # their casing underneath the road fills.
    #
    # CASING_EXTRA_M is the additional width on EACH side of a road.
    if casing_px > 0:
      for road_class in sorted(by_class):
        cv2.polylines(
          image,
          by_class[road_class],
          False,
          CASING_COLOR,
          fill_px[road_class] + 2 * casing_px,
          cv2.LINE_8,
        )

    # Draw all road fills over the casings.
    # LINE_8 preserves discrete grayscale palette values.
    for road_class in sorted(by_class):
      cv2.polylines(
        image,
        by_class[road_class],
        False,
        ROAD_COLORS[road_class],
        fill_px[road_class],
        cv2.LINE_8,
      )

    return {
      "img": image,
      "res": res,
      "half": half,
      "anchor": anchor,
      "meters_per_world": meters_per_world,
      "ways": way_count,
    }

  @staticmethod
  def _layer_offset(layer, origin):
    """Vehicle position in a layer's local east/north metres."""

    dx = (origin[0] - layer["anchor"][0] + 0.5) % 1.0 - 0.5
    dy = origin[1] - layer["anchor"][1]
    scale = layer["meters_per_world"]
    return np.asarray((dx * scale, -dy * scale), dtype=np.float64)

  def _layer_worker(self, index, longitude, latitude):
    try:
      self._layer_pending[index] = self._build_layer(
        longitude, latitude, LAYER_SPECS[index]
      )
    except Exception:
      logging.exception("mapsd renderer: layer %d rebuild failed", index)
      self._layer_retry_time[index] = time.monotonic() + LAYER_RETRY_SECONDS
      self._layer_busy[index] = False

  def _start_layer_worker(self, index, longitude, latitude):
    """Start one background layer build without blocking the render thread."""

    if self._layer_busy[index]:
      return

    self._layer_busy[index] = True
    try:
      threading.Thread(
        target=self._layer_worker,
        args=(index, longitude, latitude),
        daemon=True,
      ).start()
    except Exception:
      self._layer_busy[index] = False
      self._layer_retry_time[index] = time.monotonic() + LAYER_RETRY_SECONDS
      logging.exception("mapsd renderer: could not start layer %d worker", index)

  def _update_layers(self, longitude, latitude, origin):
    """Initialize and recenter the single full-detail layer in the background."""

    now = time.monotonic()

    # Publish a completed background build.
    pending = self._layer_pending[0]
    if pending is not None:
      self._layers[0] = pending
      self._layer_pending[0] = None
      self._layer_busy[0] = False

    if self._layer_busy[0]:
      return

    spec = LAYER_SPECS[0]
    layer = self._layers[0]
    missing = layer is None
    needs_recenter = (
      layer is not None
      and float(np.linalg.norm(self._layer_offset(layer, origin)))
      > spec["recenter"]
    )

    if (missing or needs_recenter) and now >= self._layer_retry_time[0]:
      self._start_layer_worker(0, longitude, latitude)

  def prefetch(self, route, bearing=0.0, speed_mps=None):
    """Start progressive layer initialization without blocking navigation startup."""

    if route is None or len(route) == 0:
      return

    longitude, latitude = route[0]
    origin = _mercator(
      np.asarray([[longitude, latitude]], dtype=np.float64)
    )[0]
    self._update_layers(longitude, latitude, origin)

  def _warp_roads(self, origin, bearing, camera, zoom=1.0):
    """Warp the single full-detail road layer over the complete camera view."""

    layer = self._layers[0]
    if layer is None:
      return np.full((SIZE, SIZE), BACKGROUND, dtype=np.uint8)

    matrix = _layer_matrix(
      layer, self._layer_offset(layer, origin), bearing, camera, zoom
    )
    ss = max(1, int(SUPERSAMPLE))
    if ss > 1:
      scale = np.diag((float(ss), float(ss), 1.0))
      matrix = scale @ matrix

    warped = cv2.warpPerspective(
      layer["img"],
      matrix,
      (SIZE * ss, SIZE * ss),
      flags=cv2.INTER_LINEAR,
      borderMode=cv2.BORDER_CONSTANT,
      borderValue=BACKGROUND,
    )
    warped = _quantize_road_pixels(warped)

    if ss > 1:
      warped = cv2.resize(warped, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    return warped

  # ---------------------------------------------------------------------------
  # GPS prediction, smoothing and camera pitch
  # ---------------------------------------------------------------------------
  @staticmethod
  def _timestamp_age(timestamp_ms, wall_now):
    """Return (valid, actual_age, prediction_age, clamped) for Unix ms."""

    try:
      timestamp_ms = int(timestamp_ms)
    except (TypeError, ValueError, OverflowError):
      return False, 0.0, 0.0, False

    if timestamp_ms <= 0:
      return False, 0.0, 0.0, False

    age = float(wall_now) - timestamp_ms / 1000.0
    if not math.isfinite(age) or age < -GPS_FUTURE_TIMESTAMP_TOLERANCE_SECONDS:
      return False, 0.0, 0.0, False

    age = max(0.0, age)
    prediction_age = min(age, MAX_GPS_PREDICTION_SECONDS)
    return True, age, prediction_age, age > MAX_GPS_PREDICTION_SECONDS

  def _update_speed_and_pitch(
    self, longitude, latitude, bearing, speed_mps, gps_timestamp_ms=None,
    prediction_lead_seconds=None,
  ):
    """Correct GPS latency, smooth the position, and update camera pitch.

    A unique timestamp identifies a new measurement. Its raw coordinates are
    advanced by the measured GPS age using the velocity at that fix. The
    resulting present-time position is fused into the running state. Repeated
    messages with the same timestamp never re-apply the old measurement.
    Between updates, the state advances using monotonic render time.
    """

    monotonic_now = time.monotonic()
    wall_now = time.time()
    raw_longitude = float(longitude)
    raw_latitude = float(latitude)
    raw_bearing = float(bearing) if bearing is not None else 0.0

    if not (
      math.isfinite(raw_longitude)
      and math.isfinite(raw_latitude)
      and -180.0 <= raw_longitude <= 180.0
      and -90.0 <= raw_latitude <= 90.0
    ):
      raise ValueError("Invalid GPS longitude/latitude")
    if not math.isfinite(raw_bearing):
      raw_bearing = 0.0

    timestamp_valid, gps_age, prediction_age, prediction_clamped = (
      self._timestamp_age(gps_timestamp_ms, wall_now)
    )
    self._gps_timestamp_valid = timestamp_valid
    self._gps_age_seconds = gps_age
    self._gps_prediction_seconds = prediction_age
    self._gps_prediction_clamped = prediction_clamped

    initializing = self._position_anchor is None
    if initializing:
      self._position_anchor = (raw_longitude, raw_latitude)
      self._position_en = np.zeros(2, dtype=np.float64)
      self._velocity_en = np.zeros(2, dtype=np.float64)
      self._position_state_time = monotonic_now
      self._last_raw_geo = (raw_longitude, raw_latitude)
      self._last_raw_local = np.zeros(2, dtype=np.float64)
      self._last_gps_fix_monotonic = monotonic_now
      self._last_fix_measurement_time = (
        gps_timestamp_ms / 1000.0 if timestamp_valid else wall_now
      )
      self._last_gps_timestamp_ms = int(gps_timestamp_ms) if timestamp_valid else None

    dt = max(0.0, monotonic_now - self._position_state_time)
    dt = min(dt, 1.0)

    # Advance the existing present-time state to this render instant first.
    if not initializing:
      self._position_en += self._velocity_en * dt
      self._position_state_time = monotonic_now

    measurement = _geo_to_local(
      raw_longitude,
      raw_latitude,
      self._position_anchor[0],
      self._position_anchor[1],
    )

    # Timestamp is the primary fix identity. This is essential when GPS sends
    # the same coordinates in multiple messages or a stale message is replayed.
    if timestamp_valid:
      new_fix = initializing or (
        self._last_gps_timestamp_ms is None
        or int(gps_timestamp_ms) > self._last_gps_timestamp_ms
      )
      out_of_order_fix = (
        self._last_gps_timestamp_ms is not None
        and int(gps_timestamp_ms) < self._last_gps_timestamp_ms
      )
    else:
      new_fix = initializing or (
        float(np.linalg.norm(measurement - self._last_raw_local))
        >= GPS_NEW_FIX_THRESHOLD_METERS
      )
      out_of_order_fix = False
      prediction_age = 0.0
      self._gps_prediction_seconds = 0.0
      self._gps_age_seconds = 0.0
      self._gps_timestamp_valid = False

    input_speed_valid = False
    input_speed = 0.0
    if speed_mps is not None:
      try:
        input_speed = float(speed_mps)
        input_speed_valid = (
          math.isfinite(input_speed)
          and 0.0 <= input_speed <= MAX_POSITION_SPEED_MPS
        )
      except (TypeError, ValueError, OverflowError):
        input_speed_valid = False

    if new_fix and not out_of_order_fix:
      if timestamp_valid:
        measurement_time = int(gps_timestamp_ms) / 1000.0
      else:
        measurement_time = wall_now

      previous_measurement_time = self._last_fix_measurement_time
      if previous_measurement_time is None:
        fix_dt = max(0.05, dt)
      else:
        fix_dt = max(0.05, measurement_time - previous_measurement_time)

      raw_delta = measurement - self._last_raw_local
      raw_distance = float(np.linalg.norm(raw_delta))

      if input_speed_valid:
        angle = math.radians(raw_bearing)
        target_velocity = np.asarray((
          input_speed * math.sin(angle),
          input_speed * math.cos(angle),
        ), dtype=np.float64)
        if initializing:
          self._velocity_en = target_velocity.copy()
        else:
          velocity_alpha = 1.0 - math.exp(
            -min(2.0, max(0.05, fix_dt))
            / max(0.05, POSITION_VELOCITY_SMOOTHING_SECONDS)
          )
          self._velocity_en += velocity_alpha * (
            target_velocity - self._velocity_en
          )
      elif not initializing and raw_distance >= 2.0 and raw_distance / fix_dt >= 2.5:
        observed_velocity = raw_delta / fix_dt
        observed_speed = float(np.linalg.norm(observed_velocity))
        if observed_speed > MAX_POSITION_SPEED_MPS:
          observed_velocity *= MAX_POSITION_SPEED_MPS / observed_speed
        velocity_alpha = 1.0 - math.exp(-min(2.0, fix_dt) / 0.45)
        self._velocity_en += velocity_alpha * (
          observed_velocity - self._velocity_en
        )

      # The GPS measurement describes the vehicle at its timestamp, not at
      # message receipt. Project it forward conservatively. A timestamp can
      # be valid but still be far older than expected (e.g. clock-domain or
      # provider buffering issues), and a straight-line bearing extrapolation
      # is especially inaccurate through turns. Bound both time and distance.
      prediction_speed = float(np.linalg.norm(self._velocity_en))
      effective_prediction_age = prediction_age
      if prediction_speed > 0.1:
        effective_prediction_age = min(
          effective_prediction_age,
          MAX_GPS_PREDICTION_DISTANCE_METERS / prediction_speed,
        )
      else:
        effective_prediction_age = 0.0
      self._gps_prediction_seconds = effective_prediction_age
      self._gps_prediction_clamped = (
        self._gps_prediction_clamped
        or effective_prediction_age + 1e-6 < prediction_age
      )
      prediction_offset = self._velocity_en * effective_prediction_age
      predicted_measurement = measurement + prediction_offset

      if initializing:
        self._position_en = predicted_measurement.copy()
      else:
        residual = predicted_measurement - self._position_en
        residual_distance = float(np.linalg.norm(residual))
        max_residual = max(12.0, min(80.0, fix_dt * 35.0 + 8.0))
        if residual_distance > max_residual:
          residual *= max_residual / residual_distance
          residual_distance = max_residual

        moving = max(
          float(np.linalg.norm(self._velocity_en)),
          input_speed if input_speed_valid else 0.0,
        ) >= 2.5
        alpha = POSITION_ALPHA_MOVING if moving else POSITION_ALPHA_STATIONARY
        if residual_distance > 20.0:
          alpha *= 0.5
        self._position_en += alpha * residual

      self._last_raw_local = measurement
      self._last_raw_geo = (raw_longitude, raw_latitude)
      self._last_gps_fix_monotonic = monotonic_now
      self._last_fix_measurement_time = measurement_time
      self._last_gps_timestamp_ms = int(gps_timestamp_ms) if timestamp_valid else None
      if timestamp_valid:
        self._gps_age_samples.append(gps_age)

    # A duplicate timestamp must not pull position backward, and an
    # out-of-order fix is ignored.

    # Without fresh measurements, decay velocity after the receive stream has
    # stopped. This uses monotonic receipt time, not GPS epoch age, so a stable
    # multi-second GPS processing delay does not incorrectly stop prediction.
    if (
      self._last_gps_fix_monotonic is not None
      and monotonic_now - self._last_gps_fix_monotonic > GPS_STALE_SECONDS
    ):
      decay_dt = min(max(dt, 0.0), 0.25)
      self._velocity_en *= math.exp(-decay_dt / 1.0)

    current_speed = float(np.linalg.norm(self._velocity_en))
    self._filtered_speed_mps = current_speed

    # Re-anchor periodically to keep the local equirectangular frame accurate.
    if float(np.linalg.norm(self._position_en)) > 5000.0:
      new_anchor = _local_to_geo(
        self._position_en[0],
        self._position_en[1],
        self._position_anchor[0],
        self._position_anchor[1],
      )
      self._position_anchor = new_anchor
      self._position_en = np.zeros(2, dtype=np.float64)
      self._last_raw_local = _geo_to_local(
        self._last_raw_geo[0],
        self._last_raw_geo[1],
        new_anchor[0],
        new_anchor[1],
      )

    if prediction_lead_seconds is None:
      prediction_lead_seconds = _adaptive_position_prediction_lead(
        self.last_render_stats.get("total_ms", 0.0),
      )
    try:
      prediction_lead_seconds = float(prediction_lead_seconds)
    except (TypeError, ValueError, OverflowError):
      prediction_lead_seconds = POSITION_PREDICTION_LEAD_SECONDS
    if not math.isfinite(prediction_lead_seconds):
      prediction_lead_seconds = POSITION_PREDICTION_LEAD_SECONDS
    prediction_lead_seconds = float(np.clip(
      prediction_lead_seconds, 0.0, MAX_POSITION_PREDICTION_LEAD_SECONDS,
    ))
    self._last_position_prediction_lead_seconds = prediction_lead_seconds
    predicted_position = self._position_en + self._velocity_en * prediction_lead_seconds
    predicted_longitude, predicted_latitude = _local_to_geo(
      predicted_position[0],
      predicted_position[1],
      self._position_anchor[0],
      self._position_anchor[1],
    )

    self._gps_prediction_distance_m = (
      current_speed * self._gps_prediction_seconds
    )

    # ---------------------------------------------------------------
    # Smooth camera pitch
    # ---------------------------------------------------------------

    speed_ratio = min(
      1.0,
      max(0.0, current_speed / CAMERA_TRANSITION_SPEED_MPS),
    )
    speed_ratio = speed_ratio * speed_ratio * (3.0 - 2.0 * speed_ratio)

    target_pitch = (
      CAMERA_PITCH_LOW_SPEED_DEGREES
      + (
        CAMERA_PITCH_HIGH_SPEED_DEGREES
        - CAMERA_PITCH_LOW_SPEED_DEGREES
      ) * speed_ratio
    )

    pitch_dt = (
      0.0 if self._last_pitch_update is None
      else max(0.0, monotonic_now - self._last_pitch_update)
    )
    self._last_pitch_update = monotonic_now

    pitch_alpha = 1.0 - math.exp(
      -pitch_dt / max(0.01, CAMERA_PITCH_SMOOTHING_SECONDS)
    )

    if self._camera_pitch_degrees is None:
      self._camera_pitch_degrees = target_pitch
    else:
      self._camera_pitch_degrees += pitch_alpha * (
        target_pitch - self._camera_pitch_degrees
      )

    # ---------------------------------------------------------------
    # Smooth zoom (slower = closer)
    # ---------------------------------------------------------------

    zoom_ratio = min(1.0, max(0.0, (
      (current_speed - ZOOM_SLOW_SPEED_MPS)
      / (ZOOM_FAST_SPEED_MPS - ZOOM_SLOW_SPEED_MPS)
    )))
    zoom_ratio = zoom_ratio * zoom_ratio * (3.0 - 2.0 * zoom_ratio)
    log_target_zoom = math.log(ZOOM_SLOW_FACTOR) * (1.0 - zoom_ratio)

    zoom_dt = (
      0.0 if self._last_zoom_update is None
      else max(0.0, monotonic_now - self._last_zoom_update)
    )
    self._last_zoom_update = monotonic_now

    if self._zoom is None:
      self._zoom = math.exp(log_target_zoom)
    else:
      log_zoom = math.log(self._zoom)
      tau = (
        ZOOM_IN_SMOOTHING_SECONDS if log_target_zoom > log_zoom
        else ZOOM_OUT_SMOOTHING_SECONDS
      )
      log_zoom += (1.0 - math.exp(-zoom_dt / max(0.01, tau))) * (
        log_target_zoom - log_zoom
      )
      self._zoom = math.exp(log_zoom)

    return (
      predicted_longitude,
      predicted_latitude,
      current_speed,
      self._camera_pitch_degrees,
      self._zoom,
    )

  def _apply_turn_anticipation(self, route, longitude, latitude, bearing,
                               base_pitch, base_zoom):
    """Snap the camera toward a closer, more top-down view for an upcoming bend.

    As soon as a bend is within TURN_ANTICIPATION_DISTANCE_M the target is full
    anticipation, reached quickly (IN smoothing) and released slowly (OUT).
    The bend must remain inside the actual camera footprint. If the full
    anticipation target would hide it, a short binary search finds the largest
    safe blend. This only changes the rendered camera; the speed-based camera
    state remains untouched and resumes naturally after the bend.
    """

    now = time.monotonic()
    turn = _find_upcoming_turn(route, longitude, latitude, bearing)
    target_factor = 0.0
    self._distance_to_turn = None
    self._turn_angle_degrees = None

    if turn is not None:
      distance_m, turn_right, turn_forward, angle_degrees = turn
      self._distance_to_turn = distance_m
      self._turn_angle_degrees = angle_degrees
      # _find_upcoming_turn only returns bends within the anticipation distance.
      target_factor = 1.0

      def visible(factor):
        pitch = base_pitch + (
          TURN_ANTICIPATION_PITCH_DEGREES - base_pitch
        ) * factor
        zoom = base_zoom + (TURN_ANTICIPATION_ZOOM - base_zoom) * factor
        camera = _camera_cached(int(round(pitch * 10.0)))
        point = (turn_right * zoom, turn_forward * zoom)
        return _point_in_convex_polygon(point, camera["view_polygon"])

      if target_factor > 0.0 and not visible(0.0):
        target_factor = 0.0
      elif target_factor > 0.0 and not visible(target_factor):
        low, high = 0.0, target_factor
        for _ in range(10):
          middle = (low + high) * 0.5
          if visible(middle):
            low = middle
          else:
            high = middle
        target_factor = low

    dt = (
      0.0 if self._last_turn_anticipation_update is None
      else max(0.0, now - self._last_turn_anticipation_update)
    )
    self._last_turn_anticipation_update = now
    tau = (
      TURN_ANTICIPATION_IN_SMOOTHING_SECONDS
      if target_factor > self._turn_anticipation
      else TURN_ANTICIPATION_OUT_SMOOTHING_SECONDS
    )
    alpha = 1.0 - math.exp(-dt / max(0.01, tau))
    self._turn_anticipation += alpha * (
      target_factor - self._turn_anticipation
    )
    # Never retain more anticipation than the current geometry says is safe.
    self._turn_anticipation = min(
      target_factor, max(0.0, self._turn_anticipation)
    )

    factor = self._turn_anticipation
    pitch = base_pitch + (
      TURN_ANTICIPATION_PITCH_DEGREES - base_pitch
    ) * factor
    zoom = base_zoom + (TURN_ANTICIPATION_ZOOM - base_zoom) * factor
    return pitch, zoom

  # ---------------------------------------------------------------------------
  # Diagnostics and rendering
  # ---------------------------------------------------------------------------
  def _record_render_stats(self, stats):
    """Keep a rolling frame-time window and log it periodically."""

    self._render_stats.append(stats)
    # This is consumed by the next render's position extrapolation. Keep it
    # current every frame rather than only refreshing it during periodic logs.
    self.last_render_stats = dict(stats)
    now = time.monotonic()
    if now - self._last_stats_log < RENDER_STATS_LOG_INTERVAL_SECONDS:
      return

    self._last_stats_log = now
    totals = np.asarray(
      [item["total_ms"] for item in self._render_stats], dtype=np.float64
    )
    if len(totals):
      avg_ms = float(np.mean(totals))
      p95_ms = float(np.percentile(totals, 95))
      max_ms = float(np.max(totals))
      over_budget = int(np.count_nonzero(totals > FRAME_BUDGET_MS))
      gps_age_median = (
        float(np.median(self._gps_age_samples))
        if self._gps_age_samples else 0.0
      )
      logging.info(
        "mapsd renderer: total last/avg/p95/max=%.1f/%.1f/%.1f/%.1fms "
        "budget=%.1fms over_budget=%d/%d | stages layers=%.1fms warp=%.1fms "
        "check=%.1fms route+ego=%.1fms | "
        "tiles=%d ways=%d rebuilding=%d speed=%.1fm/s pitch=%.1fdeg zoom=%.2f "
        "gps_age=%.2fs gps_age_med=%.2fs gps_predict=%.2fs/%.1fm "
        "display_lead=%.2fs timestamp_valid=%s clamped=%s "
        "footprint=F%.0f/S%.0f/R%.0fm",
        stats["total_ms"], avg_ms, p95_ms, max_ms, FRAME_BUDGET_MS,
        over_budget, len(totals), stats["layer_update_ms"],
        stats["warp_ms"], stats["check_ms"], stats["route_draw_ms"],
        stats["tile_count"], stats["road_count"], stats["layers_rebuilding"],
        stats["speed_mps"], stats["pitch_degrees"], stats["zoom"], stats["gps_age_seconds"],
        gps_age_median, stats["gps_prediction_seconds"],
        stats["gps_prediction_distance_m"], stats["position_prediction_lead_seconds"],
        stats["gps_timestamp_valid"],
        stats["gps_prediction_clamped"], stats["view_forward_m"],
        stats["view_side_m"], stats["view_rear_m"],
      )

  def render(
    self,
    longitude,
    latitude,
    bearing,
    route,
    speed_mps=None,
    gps_timestamp_ms=None,
    route_tracker=None,
    position_state=None,
  ):
    """Render the map around a latency-corrected GPS position.

    Args:
      longitude, latitude: Raw GPS fix coordinates.
      bearing: GPS bearing in degrees clockwise from north.
      route: Navigation route as (longitude, latitude) pairs.
      speed_mps: GPS speed in metres per second.
      gps_timestamp_ms: GpsLocationData.unixTimestampMillis (Unix epoch ms).
      route_tracker: Optional RouteTracker. Snapping occurs after GPS-age
        prediction, preventing the route snap from using the lagging fix.

    The timestamp is optional for backward compatibility. Without it, GPS-age
    compensation is disabled and the position filter falls back to coordinate
    changes received by this process.

    Returns (image, valid). `valid` is True when a road is within
    MAX_ROAD_DISTANCE pixels of the vehicle marker.
    """

    total_start = time.perf_counter()
    if position_state is None:
      (
        predicted_longitude,
        predicted_latitude,
        current_speed,
        pitch_degrees,
        zoom,
      ) = self._update_speed_and_pitch(
        longitude,
        latitude,
        bearing,
        speed_mps,
        gps_timestamp_ms,
      )
      render_bearing = float(bearing) if bearing is not None else 0.0
      if route_tracker is not None:
        snapped_pose = route_tracker.snap(predicted_longitude, predicted_latitude)
        if snapped_pose is not None and len(snapped_pose) >= 3:
          predicted_longitude = float(snapped_pose[0])
          predicted_latitude = float(snapped_pose[1])
          render_bearing = float(snapped_pose[2])
    else:
      predicted_longitude = float(position_state["longitude"])
      predicted_latitude = float(position_state["latitude"])
      current_speed = float(position_state["speed_mps"])
      pitch_degrees = float(position_state["pitch_degrees"])
      zoom = float(position_state["zoom"])
      render_bearing = float(position_state["bearing"])

    pitch_degrees, zoom = self._apply_turn_anticipation(
      route,
      predicted_longitude,
      predicted_latitude,
      render_bearing,
      pitch_degrees,
      zoom,
    )

    camera = _camera_cached(int(round(pitch_degrees * 10)))
    origin = _mercator(
      np.asarray([[predicted_longitude, predicted_latitude]], dtype=np.float64)
    )[0]
    cos_latitude = math.cos(math.radians(predicted_latitude))

    stage_start = time.perf_counter()
    self._update_layers(predicted_longitude, predicted_latitude, origin)
    layer_update_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    image = self._warp_roads(origin, render_bearing, camera, zoom)
    warp_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    road_window = image[_CHECK_Y0:_CHECK_Y1, _CHECK_X0:_CHECK_X1]
    road_near_vehicle = bool(np.any((road_window != BACKGROUND) & _ROAD_CHECK_MASK))
    check_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    if route is not None and len(route) >= 2:
      route_coordinates = np.asarray(route, dtype=np.float64)
      delta = _mercator(route_coordinates) - origin
      delta[:, 0] = (delta[:, 0] + 0.5) % 1.0 - 0.5
      meters_per_world = EARTH_CIRCUMFERENCE * max(cos_latitude, 0.01)
      # Route points are scaled by zoom like the road layers.
      route_en = np.column_stack((
        delta[:, 0] * meters_per_world,
        -delta[:, 1] * meters_per_world,
      )) * zoom
      route_pixels, route_depths = _project_local(
        route_en, _ZERO_EN, render_bearing, camera, return_depth=True,
      )

      route_valid = (
        np.isfinite(route_pixels).all(axis=1)
        & np.isfinite(route_depths)
      )
      if np.any(route_valid):
        route_width = _perspective_width(
          ROUTE_WIDTH * zoom ** 0.5,
          float(np.median(route_depths[route_valid])),
          camera,
        )
        route_casing_width = max(route_width + 3, int(round(route_width * 1.8)))
        _draw_polyline(image, route_pixels, ROUTE_CASING_COLOR, route_casing_width)
        _draw_polyline(image, route_pixels, ROUTE_COLOR, route_width)

    stop_marker_count = 0
    if self.stop_index is not None:
      try:
        stop_markers = self.get_stop_feature_overlay(
          predicted_longitude, predicted_latitude, render_bearing,
          max_distance_m=250.0, route=route,
        )
      except Exception:
        logging.exception("mapsd renderer: traffic-signal overlay failed")
        stop_markers = []

      faded_stop_markers = self._update_stop_overlay_fades(stop_markers)
      self._draw_stop_feature_overlay(
        image, faded_stop_markers, predicted_longitude, predicted_latitude,
        render_bearing, camera, zoom,
      )
      stop_marker_count = len(stop_markers)

    _draw_vehicle(image)
    route_draw_ms = (time.perf_counter() - stage_start) * 1000.0

    total_ms = (time.perf_counter() - total_start) * 1000.0

    stats = {
      "layer_update_ms": layer_update_ms,
      "warp_ms": warp_ms,
      "check_ms": check_ms,
      "route_draw_ms": route_draw_ms,
      "stop_marker_count": stop_marker_count,
      "total_ms": total_ms,
      "road_count": sum(layer["ways"] for layer in self._layers if layer is not None),
      "tile_count": len(self.cache),
      "layers_rebuilding": sum(1 for busy in self._layer_busy if busy),
      "speed_mps": current_speed,
      "pitch_degrees": pitch_degrees,
      "zoom": zoom,
      "turn_anticipation": self._turn_anticipation,
      "distance_to_turn_m": self._distance_to_turn,
      "turn_angle_degrees": self._turn_angle_degrees,
      "view_forward_m": camera["view_forward_m"] / zoom,
      "view_side_m": camera["view_side_m"] / zoom,
      "view_rear_m": camera["view_rear_m"] / zoom,
      "predicted_longitude": predicted_longitude,
      "predicted_latitude": predicted_latitude,
      "render_bearing": render_bearing,
      "position_prediction_lead_seconds": (
        float(position_state.get("position_prediction_lead_seconds", POSITION_PREDICTION_LEAD_SECONDS))
        if position_state is not None else float(self._last_position_prediction_lead_seconds)
      ),
      "gps_timestamp_valid": self._gps_timestamp_valid,
      "gps_age_seconds": self._gps_age_seconds,
      "gps_prediction_seconds": self._gps_prediction_seconds,
      "gps_prediction_distance_m": self._gps_prediction_distance_m,
      "gps_prediction_clamped": self._gps_prediction_clamped,
      "gps_timestamp_ms": int(gps_timestamp_ms or 0),
    }
    # Aliases for the stage names used by the previous vector renderer.
    stats["map_query_ms"] = layer_update_ms
    stats["projection_ms"] = warp_ms
    stats["road_draw_ms"] = 0.0
    stats["nearest_ms"] = check_ms
    stats["projected_road_count"] = stats["road_count"]
    self.last_render_stats = stats
    self._record_render_stats(stats)
    return image, road_near_vehicle

  def close(self):
    self.cache.clear()
    self._layers = [None] * len(LAYER_SPECS)
    self._layer_pending = [None] * len(LAYER_SPECS)
