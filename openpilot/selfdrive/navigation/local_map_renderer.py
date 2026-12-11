"""Perspective offline navigation renderer for SunnyLink Cap'n Proto map data.

Features:
- Forward-facing perspective projection with speed-adaptive camera pitch.
- Speed-adaptive camera-frustum coverage with a forward safety margin.
- No road-name or reference labels.
- LRU-cached decoded map tiles.
- Precomputed Web Mercator road geometry with cached distance-based simplification.
- Vectorized spatial filtering before projection.
- Vectorized segment clipping against the camera viewport.
- Batched OpenCV polyline drawing.
- Estimated road hierarchy with perspective-scaled road widths.
- Duplicate-way suppression across overlapping offline tiles.
- Dark road casings and contrasting road interiors.
- Grayscale output; the route uses Green so navigation.py recolors it green.
- GPS-age compensation using GpsLocationData.unixTimestampMillis.
- Per-stage render timing and rolling frame-budget diagnostics.

The renderer uses only fields already present in the installed SunnyLink
offline map data. Road hierarchy affects visual weight, never road eligibility.

GPS timestamps are Unix epoch milliseconds. They are compared with time.time()
(not logMonoTime, which is monotonic nanoseconds). A newly received GPS fix is
predicted forward by its measured age exactly once. The renderer then advances
that predicted state between render frames. Route snapping is performed after
prediction when a route_tracker is supplied.
"""

import logging
import math
import os
import time
from collections import OrderedDict, deque
from pathlib import Path

import capnp
import cv2
import numpy as np

from openpilot.common.hardware.hw import Paths
from openpilot.selfdrive.navigation.renderer import SIZE, EGO, draw_vehicle
from openpilot.selfdrive.navigation.route import nearest_segment

EARTH_CIRCUMFERENCE = 40075016.68557849

# -----------------------------------------------------------------------------
# Perspective camera configuration
# -----------------------------------------------------------------------------

MIN_FORWARD_METERS = 500.0
MAX_FORWARD_METERS = 3000.0
FORWARD_EDGE_CUSHION_METERS = 250.0
MAX_REAR_METERS = 250.0
SCREEN_CUSHION_PIXELS = 28.0
QUERY_CUSHION_METERS = 100.0

# Camera pitch: 90 degrees = straight down; 0 degrees = horizontal.
CAMERA_PITCH_LOW_SPEED_DEGREES = 82.0
CAMERA_PITCH_HIGH_SPEED_DEGREES = 45.0
CAMERA_TRANSITION_SPEED_MPS = 20.0
CAMERA_PITCH_SMOOTHING_SECONDS = 1.5

CAMERA_HEIGHT_METERS = 1000.0
HORIZON_Y_RATIO = 0.05

# GPS position prediction and filtering.
GPS_NEW_FIX_THRESHOLD_METERS = 0.15
GPS_STALE_SECONDS = 2.5
POSITION_PREDICTION_LEAD_SECONDS = 0.18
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

ROAD_WIDTH_REFERENCE_METERS = 65.0
MIN_ROAD_WIDTH_SCALE = 0.30
MAX_ROAD_WIDTH_SCALE = 1.65
MAX_ROAD_DISTANCE = 100.0

TILE_CACHE_SIZE = 16

BACKGROUND = 14
CASING_COLOR = 255

ROUTE_CASING_COLOR = 55
ROUTE_COLOR = 128
ROUTE_CASING_WIDTH = 11
ROUTE_WIDTH = 6

# Frame-time diagnostics. 20 FPS gives a 50 ms render budget.
TARGET_RENDER_FPS = 20.0
FRAME_BUDGET_MS = 1000.0 / TARGET_RENDER_FPS
RENDER_STATS_WINDOW = 120
RENDER_STATS_LOG_INTERVAL_SECONDS = 5.0

# Road hierarchy: 0 = local/service, 1 = residential/collector,
# 2 = arterial, 3 = major/highway.
ROAD_COLORS = {
  0: 125,
  1: 155,
  2: 185,
  3: 215,
}

BASE_WIDTHS = {
  0: 2.0,
  1: 2.8,
  2: 3.8,
  3: 5.0,
}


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


def _forward_coverage_m(speed_mps):
  """Linearly interpolate forward coverage based on vehicle speed."""

  speed_ratio = min(
    1.0,
    max(0.0, float(speed_mps or 0.0) / CAMERA_TRANSITION_SPEED_MPS),
  )

  return MIN_FORWARD_METERS + speed_ratio * (MAX_FORWARD_METERS - MIN_FORWARD_METERS)

def _make_camera(pitch_degrees, max_forward_m=MAX_FORWARD_METERS):
  """Build camera constants and its exact ground-plane viewport footprint."""

  pitch = math.radians(float(pitch_degrees))
  sin_pitch = math.sin(pitch)
  cos_pitch = math.cos(pitch)
  horizon_y = float(SIZE) * HORIZON_Y_RATIO
  focal = (float(EGO[1]) - horizon_y) * math.tan(pitch)
  focal = max(1.0, focal)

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
    far_y = max_forward_m + FORWARD_EDGE_CUSHION_METERS
  else:
    far_y = min(max_forward_m + FORWARD_EDGE_CUSHION_METERS, far_y)

  camera_plane_y = -CAMERA_HEIGHT_METERS * math.tan(pitch)
  near_y = max(near_y, camera_plane_y + 1.0)
  if far_y <= near_y:
    far_y = near_y + 1.0

  def lateral_at(screen_x, forward):
    depth = forward * cos_pitch + CAMERA_HEIGHT_METERS * sin_pitch
    return (float(screen_x) - camera["ego_x"]) * depth / focal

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
  camera["query_cushion_m"] = QUERY_CUSHION_METERS
  return camera


def _road_metadata(way):
  """Estimate road hierarchy from fields present in existing offline tiles.

  Keep every road eligible for rendering. Speed and lane count affect visual
  hierarchy only; they are never used to discard a way.
  """

  speed = max(
    float(way.maxSpeed),
    float(way.maxSpeedForward),
    float(way.maxSpeedBackward),
    float(way.advisorySpeed),
  )

  lanes = int(way.lanes)
  if speed >= 30.0 or lanes >= 5:
    road_class = 3
  elif speed >= 22.0 or lanes >= 4:
    road_class = 2
  elif speed >= 13.0 or lanes >= 3:
    road_class = 1
  elif speed >= 8.0 or lanes >= 2:
    road_class = 1
  else:
    road_class = 0

  return road_class, BASE_WIDTHS[road_class], road_class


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


def _project(points, origin, cos_latitude, bearing, camera, return_depth=False):
  """Project road geometry onto a forward-facing perspective screen.

  Segment clipping is vectorized across the entire way. The viewport is a
  convex polygon, so each segment can be clipped by applying the polygon's
  half-plane inequalities to arrays of segment start/end coordinates.

  NaN separators are retained between clipped segments. This prevents
  unrelated visible portions of a road from being connected by a false line.
  """

  if len(points) < 2:
    empty = np.empty((0, 2), dtype=np.float64)
    if return_depth:
      return empty, np.empty((0,), dtype=np.float64)
    return empty

  # Convert the geometry from normalized Mercator coordinates into local
  # east/north metres, then rotate into vehicle-relative right/forward axes.
  delta = points - origin
  delta[:, 0] = (delta[:, 0] + 0.5) % 1.0 - 0.5

  metres_per_world = EARTH_CIRCUMFERENCE * max(cos_latitude, 0.01)
  east = delta[:, 0] * metres_per_world
  north = -delta[:, 1] * metres_per_world

  angle = math.radians(float(bearing))
  sin_bearing = math.sin(angle)
  cos_bearing = math.cos(angle)

  forward = east * sin_bearing + north * cos_bearing
  right = east * cos_bearing - north * sin_bearing

  # Each row represents one original line segment.
  x0 = right[:-1]
  y0 = forward[:-1]
  dx = right[1:] - x0
  dy = forward[1:] - y0

  segment_count = len(x0)
  polygon = camera["view_polygon"]

  # Parametric clipping:
  #
  #   P(t) = P0 + t * (P1 - P0)
  #
  # For a counter-clockwise convex polygon, every point inside must satisfy:
  #
  #   cross(edge, P(t) - edge_start) >= 0
  #
  # This produces a lower and upper bound for t. Intersecting those bounds
  # across the four viewport edges gives the clipped segment.
  t_min = np.zeros(segment_count, dtype=np.float64)
  t_max = np.ones(segment_count, dtype=np.float64)
  segment_valid = np.ones(segment_count, dtype=bool)

  for i in range(len(polygon)):
    ax, ay = polygon[i]
    bx, by = polygon[(i + 1) % len(polygon)]

    edge_x = bx - ax
    edge_y = by - ay

    c0 = edge_x * (y0 - ay) - edge_y * (x0 - ax)
    cd = edge_x * dy - edge_y * dx

    parallel = np.abs(cd) < 1e-12

    # A parallel segment outside this half-plane cannot intersect the view.
    segment_valid &= ~(parallel & (c0 < -1e-10))

    non_parallel = ~parallel
    if not np.any(non_parallel):
      continue

    t = np.zeros(segment_count, dtype=np.float64)
    t[non_parallel] = -c0[non_parallel] / cd[non_parallel]

    moving_inside = non_parallel & (cd > 0.0)
    moving_outside = non_parallel & (cd < 0.0)

    t_min[moving_inside] = np.maximum(
      t_min[moving_inside],
      t[moving_inside],
    )
    t_max[moving_outside] = np.minimum(
      t_max[moving_outside],
      t[moving_outside],
    )

    segment_valid &= t_min <= t_max + 1e-12

  segment_valid &= (
    (t_max >= 0.0)
    & (t_min <= 1.0)
    & np.isfinite(t_min)
    & np.isfinite(t_max)
  )

  valid_indices = np.flatnonzero(segment_valid)
  if len(valid_indices) == 0:
    empty = np.empty((0, 2), dtype=np.float64)
    if return_depth:
      return empty, np.empty((0,), dtype=np.float64)
    return empty

  # Clamp the final interval to the original segment.
  clipped_t0 = np.maximum(0.0, t_min[valid_indices])
  clipped_t1 = np.minimum(1.0, t_max[valid_indices])

  clipped_x0 = x0[valid_indices] + clipped_t0 * dx[valid_indices]
  clipped_y0 = y0[valid_indices] + clipped_t0 * dy[valid_indices]
  clipped_x1 = x0[valid_indices] + clipped_t1 * dx[valid_indices]
  clipped_y1 = y0[valid_indices] + clipped_t1 * dy[valid_indices]

  # Project both clipped endpoints in one vectorized operation.
  clipped_right = np.column_stack((clipped_x0, clipped_x1)).reshape(-1)
  clipped_forward = np.column_stack((clipped_y0, clipped_y1)).reshape(-1)

  depth = (
    clipped_forward * camera["cos"]
    + camera["height"] * camera["sin"]
  )

  valid_depth = np.isfinite(depth) & (depth > 1.0)
  if not np.all(valid_depth):
    valid_segments = valid_depth.reshape(-1, 2).all(axis=1)
    if not np.any(valid_segments):
      empty = np.empty((0, 2), dtype=np.float64)
      if return_depth:
        return empty, np.empty((0,), dtype=np.float64)
      return empty

    clipped_right = np.column_stack((
      clipped_right.reshape(-1, 2)[valid_segments, 0],
      clipped_right.reshape(-1, 2)[valid_segments, 1],
    )).reshape(-1)
    clipped_forward = np.column_stack((
      clipped_forward.reshape(-1, 2)[valid_segments, 0],
      clipped_forward.reshape(-1, 2)[valid_segments, 1],
    )).reshape(-1)
    depth = depth.reshape(-1, 2)[valid_segments].reshape(-1)

  screen_x = (
    camera["ego_x"]
    + camera["focal"] * clipped_right / depth
  )
  screen_y = (
    camera["horizon_y"]
    + camera["focal"] * (
      camera["height"] * camera["cos"]
      - clipped_forward * camera["sin"]
    ) / depth
  )

  projected_endpoints = np.column_stack((screen_x, screen_y))
  valid_projection = np.isfinite(projected_endpoints).all(axis=1)

  # A segment with either endpoint invalid is discarded as a whole.
  valid_segments = valid_projection.reshape(-1, 2).all(axis=1)
  if not np.any(valid_segments):
    empty = np.empty((0, 2), dtype=np.float64)
    if return_depth:
      return empty, np.empty((0,), dtype=np.float64)
    return empty

  projected_endpoints = projected_endpoints.reshape(-1, 2, 2)[valid_segments]
  projected_depths = depth.reshape(-1, 2)[valid_segments]

  # Interleave segments with NaN separators. The resulting layout is:
  #
  #   endpoint0, endpoint1, NaN, endpoint0, endpoint1, NaN, ...
  #
  # The final separator is omitted.
  count = len(projected_endpoints)
  output_count = count * 3 - 1

  pixels = np.full((output_count, 2), np.nan, dtype=np.float64)
  depths = np.full(output_count, np.nan, dtype=np.float64)

  output_indices = np.arange(count) * 3
  pixels[output_indices] = projected_endpoints[:, 0]
  pixels[output_indices + 1] = projected_endpoints[:, 1]
  depths[output_indices] = projected_depths[:, 0]
  depths[output_indices + 1] = projected_depths[:, 1]

  if return_depth:
    return pixels, depths
  return pixels


def _perspective_width(base_width, depth, camera):
  """Scale a road stroke according to its camera depth."""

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

  # Split at NaN separators. Only runs containing at least two points can
  # form a line. Keep the arrays separate so OpenCV does not connect runs.
  split_positions = np.flatnonzero(np.diff(indices) > 1) + 1
  runs = np.split(indices, split_positions)
  runs = [run for run in runs if len(run) >= 2]

  if not runs:
    return

  line_width = max(1, int(round(width)))

  # OpenCV accepts a list of contours in one polylines call. This avoids
  # making one Python-to-OpenCV call for every disconnected segment.
  contours = [
    np.rint(points[run]).astype(np.int32)
    for run in runs
  ]

  cv2.polylines(
    image,
    contours,
    False,
    int(color),
    line_width,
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


def _vehicle_view_offsets(camera, bearing):
  """Return exact ENU bounds of the camera polygon for tile/road queries."""

  angle = math.radians(float(bearing))
  sin_bearing = math.sin(angle)
  cos_bearing = math.cos(angle)
  right = camera["view_polygon"][:, 0]
  forward = camera["view_polygon"][:, 1]
  east = right * cos_bearing + forward * sin_bearing
  north = -right * sin_bearing + forward * cos_bearing
  cushion = camera["query_cushion_m"]

  return (
    float(np.min(east) - cushion),
    float(np.max(east) + cushion),
    float(np.min(north) - cushion),
    float(np.max(north) + cushion),
  )


class LocalMapRenderer:
  def __init__(self, map_root=None):
    if map_root is None:
      map_root = os.environ.get("ZOOMPILOT_OFFLINE_MAP_DIR")
    if map_root is None:
      map_root = Path(Paths.mapd_root()) / "offline"

    self.map_root = Path(map_root)
    schema_path = Path(__file__).with_name("local_map.capnp")
    self.schema = capnp.load(str(schema_path))

    self.cache = OrderedDict()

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
    self._render_stats = deque(maxlen=RENDER_STATS_WINDOW)
    self._gps_age_samples = deque(maxlen=GPS_AGE_STATS_WINDOW)
    self._last_stats_log = time.monotonic()
    self.last_render_stats = {}
    self._last_visible_tile_count = 0

    self._gps_timestamp_valid = False
    self._gps_age_seconds = 0.0
    self._gps_prediction_seconds = 0.0
    self._gps_prediction_distance_m = 0.0
    self._gps_prediction_clamped = False

    if not self.map_root.is_dir():
      raise FileNotFoundError(
        f"Offline map directory does not exist: {self.map_root}"
      )

  def _tile_path(self, south, west):
    south = round(south, 6)
    west = round(west, 6)
    group_lat = math.floor(south / 2) * 2
    group_lon = math.floor(west / 2) * 2
    north = south + 0.25
    east = west + 0.25
    filename = f"{south:.6f}_{west:.6f}_{north:.6f}_{east:.6f}"
    return self.map_root / str(group_lat) / str(group_lon) / filename

  def _load_tile(self, south, west):
    south = round(south, 6)
    west = round(west, 6)
    key = (south, west)

    if key in self.cache:
      self.cache.move_to_end(key)
      return self.cache[key]

    path = self._tile_path(south, west)
    if not path.is_file():
      return None

    try:
      data = path.read_bytes()
      offline = self.schema.Offline.from_bytes_packed(data)
      records = []

      for way in offline.ways:
        if len(way.nodes) < 2:
          continue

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

        mercator_points = _mercator(coordinates)
        if not np.isfinite(mercator_points).all():
          continue

        metadata = _road_metadata(way)
        if metadata is None:
          continue
        road_class, width, priority = metadata
        quantized = np.rint(
          mercator_points * EARTH_CIRCUMFERENCE
        ).astype(np.int64)
        forward_key = quantized.tobytes()
        reverse_key = quantized[::-1].tobytes()
        geometry_key = min(forward_key, reverse_key)

        latitude = float(np.mean(coordinates[:, 1]))
        # Build simplified variants once, while decoding the tile. The full
        # geometry remains available for nearby roads and route intersections.
        lod_medium = _simplify_mercator(mercator_points, 1.5, latitude)
        lod_far = _simplify_mercator(mercator_points, 4.0, latitude)

        records.append((
          mercator_points,
          lod_medium,
          lod_far,
          mercator_points.min(axis=0),
          mercator_points.max(axis=0),
          road_class,
          width,
          priority,
          geometry_key,
        ))

      if records:
        tile = {
          "points": [record[0] for record in records],
          "points_medium": [record[1] for record in records],
          "points_far": [record[2] for record in records],
          "min": np.asarray([record[3] for record in records], dtype=np.float64),
          "max": np.asarray([record[4] for record in records], dtype=np.float64),
          "class": np.asarray([record[5] for record in records], dtype=np.uint8),
          "width": np.asarray([record[6] for record in records], dtype=np.float32),
          "priority": np.asarray([record[7] for record in records], dtype=np.uint8),
          "geometry_key": [record[8] for record in records],
        }
      else:
        tile = None

    except Exception as exc:
      raise RuntimeError(f"Failed to decode map tile {path}: {exc}") from exc

    self.cache[key] = tile
    self.cache.move_to_end(key)
    while len(self.cache) > TILE_CACHE_SIZE:
      self.cache.popitem(last=False)
    return tile

  def _visible_tile_indices(self, longitude, latitude, bearing, camera):
    """Return map tiles intersecting the camera footprint plus query cushion."""

    east_min, east_max, north_min, north_max = _vehicle_view_offsets(
      camera, bearing
    )
    lat_scale = 111320.0
    lon_scale = max(111320.0 * abs(math.cos(math.radians(latitude))), 1000.0)
    min_lat = latitude + north_min / lat_scale
    max_lat = latitude + north_max / lat_scale
    min_lon = longitude + east_min / lon_scale
    max_lon = longitude + east_max / lon_scale

    south_start = math.floor(min_lat * 4)
    south_end = math.floor(max_lat * 4)
    west_start = math.floor(min_lon * 4)
    west_end = math.floor(max_lon * 4)
    return [
      (lat_index / 4, lon_index / 4)
      for lat_index in range(south_start, south_end + 1)
      for lon_index in range(west_start, west_end + 1)
    ]

  def prefetch(self, route, bearing=0.0, speed_mps=None):
    """Load tiles around the route origin using the current camera footprint."""

    if route is None or len(route) == 0:
      return

    longitude, latitude = route[0]
    camera = _make_camera(
      CAMERA_PITCH_HIGH_SPEED_DEGREES,
      _forward_coverage_m(speed_mps),
    )
    for south, west in self._visible_tile_indices(
      longitude, latitude, bearing, camera
    ):
      self._load_tile(south, west)

  def _visible_roads(self, longitude, latitude, bearing, camera):
    origin = _mercator(
      np.asarray([[longitude, latitude]], dtype=np.float64)
    )[0]
    cos_latitude = math.cos(math.radians(latitude))
    meters_per_world = EARTH_CIRCUMFERENCE * max(cos_latitude, 0.01)
    east_min, east_max, north_min, north_max = _vehicle_view_offsets(
      camera, bearing
    )

    view_min = np.asarray((
      origin[0] + east_min / meters_per_world,
      origin[1] - north_max / meters_per_world,
    ), dtype=np.float64)
    view_max = np.asarray((
      origin[0] + east_max / meters_per_world,
      origin[1] - north_min / meters_per_world,
    ), dtype=np.float64)

    visible = []
    seen_geometries = set()
    tile_indices = self._visible_tile_indices(
      longitude, latitude, bearing, camera
    )
    self._last_visible_tile_count = len(tile_indices)

    for south, west in tile_indices:
      tile = self._load_tile(south, west)
      if tile is None:
        continue

      mask = (
        (tile["max"][:, 0] >= view_min[0])
        & (tile["min"][:, 0] <= view_max[0])
        & (tile["max"][:, 1] >= view_min[1])
        & (tile["min"][:, 1] <= view_max[1])
      )

      for index in np.flatnonzero(mask):
        geometry_key = tile["geometry_key"][index]
        if geometry_key in seen_geometries:
          continue
        seen_geometries.add(geometry_key)

        # Choose a cached geometry level using approximate ground distance.
        # This changes only vertex density; it never removes a road.
        center = (tile["min"][index] + tile["max"][index]) * 0.5
        dx = (center[0] - origin[0]) * meters_per_world
        dy = (center[1] - origin[1]) * meters_per_world
        distance_m = math.hypot(dx, dy)
        if distance_m >= 800.0:
          points = tile["points_far"][index]
        elif distance_m >= 250.0:
          points = tile["points_medium"][index]
        else:
          points = tile["points"][index]

        visible.append((
          points,
          int(tile["class"][index]),
          float(tile["width"][index]),
          int(tile["priority"][index]),
        ))

    return visible, origin, cos_latitude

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
    self, longitude, latitude, bearing, speed_mps, gps_timestamp_ms=None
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

    elif not out_of_order_fix:
      # A duplicate timestamp must not pull position backward. A valid speed
      # sample can still be used to maintain the motion estimate, but only if
      # it belongs to a newly timestamped fix; therefore no velocity update is
      # performed here.
      pass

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

    predicted_position = (
      self._position_en
      + self._velocity_en * POSITION_PREDICTION_LEAD_SECONDS
    )
    predicted_longitude, predicted_latitude = _local_to_geo(
      predicted_position[0],
      predicted_position[1],
      self._position_anchor[0],
      self._position_anchor[1],
    )

    self._gps_prediction_distance_m = (
      current_speed * self._gps_prediction_seconds
    )

    speed_ratio = min(1.0, max(0.0, current_speed / CAMERA_TRANSITION_SPEED_MPS))
    speed_ratio = speed_ratio * speed_ratio * (3.0 - 2.0 * speed_ratio)
    target_pitch = (
      CAMERA_PITCH_LOW_SPEED_DEGREES
      + (CAMERA_PITCH_HIGH_SPEED_DEGREES - CAMERA_PITCH_LOW_SPEED_DEGREES)
      * speed_ratio
    )

    pitch_dt = (
      0.0 if self._last_pitch_update is None
      else max(0.0, monotonic_now - self._last_pitch_update)
    )
    self._last_pitch_update = monotonic_now
    pitch_alpha = 1.0 - math.exp(
      -pitch_dt / max(0.05, CAMERA_PITCH_SMOOTHING_SECONDS)
    )

    if self._camera_pitch_degrees is None:
      self._camera_pitch_degrees = target_pitch
    else:
      self._camera_pitch_degrees += pitch_alpha * (
        target_pitch - self._camera_pitch_degrees
      )

    return (
      predicted_longitude,
      predicted_latitude,
      current_speed,
      self._camera_pitch_degrees,
    )

  def _record_render_stats(self, stats):
    """Keep a rolling frame-time window and log it periodically."""

    self._render_stats.append(stats)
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
        "budget=%.1fms over_budget=%d/%d | stages map=%.1fms project=%.1fms "
        "roads=%.1fms nearest=%.1fms route+ego=%.1fms | "
        "tiles=%d ways=%d projected=%d speed=%.1fm/s pitch=%.1fdeg "
        "gps_age=%.2fs gps_age_med=%.2fs gps_predict=%.2fs/%.1fm "
        "timestamp_valid=%s clamped=%s footprint=F%.0f/S%.0f/R%.0fm",
        stats["total_ms"], avg_ms, p95_ms, max_ms, FRAME_BUDGET_MS,
        over_budget, len(totals), stats["map_query_ms"],
        stats["projection_ms"], stats["road_draw_ms"], stats["nearest_ms"],
        stats["route_draw_ms"], stats["tile_count"], stats["road_count"],
        stats["projected_road_count"], stats["speed_mps"],
        stats["pitch_degrees"], stats["gps_age_seconds"], gps_age_median,
        stats["gps_prediction_seconds"], stats["gps_prediction_distance_m"],
        stats["gps_timestamp_valid"], stats["gps_prediction_clamped"],
        stats["view_forward_m"], stats["view_side_m"], stats["view_rear_m"],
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
    """

    total_start = time.perf_counter()
    (
      predicted_longitude,
      predicted_latitude,
      current_speed,
      pitch_degrees,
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

    camera = _make_camera(pitch_degrees, _forward_coverage_m(current_speed))
    image = np.full((SIZE, SIZE), BACKGROUND, dtype=np.uint8)

    stage_start = time.perf_counter()
    roads, origin, cos_latitude = self._visible_roads(
      predicted_longitude, predicted_latitude, render_bearing, camera
    )
    map_query_ms = (time.perf_counter() - stage_start) * 1000.0

    projected = []
    segment_starts = []
    segment_ends = []

    stage_start = time.perf_counter()
    for points, road_class, width, priority in roads:
      pixels, depths = _project(
        points,
        origin,
        cos_latitude,
        render_bearing,
        camera,
        return_depth=True,
      )

      finite = np.isfinite(pixels).all(axis=1)
      if not np.any(finite):
        continue

      finite_pixels = pixels[finite]
      if (
        finite_pixels[:, 0].max() < -20
        or finite_pixels[:, 0].min() > SIZE + 20
        or finite_pixels[:, 1].max() < -20
        or finite_pixels[:, 1].min() > SIZE + 20
      ):
        continue

      visible_depths = depths[finite]
      median_depth = float(np.median(visible_depths))
      perspective_width = _perspective_width(width, median_depth, camera)
      projected.append((pixels, road_class, perspective_width))

      if len(pixels) > 1:
        pair_valid = finite[:-1] & finite[1:]
        if np.any(pair_valid):
          segment_starts.append(pixels[:-1][pair_valid])
          segment_ends.append(pixels[1:][pair_valid])

    projection_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    projected.sort(key=lambda item: item[1])
    for pixels, road_class, width in projected:
      _draw_polyline(image, pixels, CASING_COLOR, width + 1.8)
    for pixels, road_class, width in projected:
      _draw_polyline(image, pixels, ROAD_COLORS[road_class], width)
    road_draw_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    road_distance = math.inf
    if segment_starts:
      starts = np.concatenate(segment_starts)
      ends = np.concatenate(segment_ends)
      if len(starts):
        _, _, road_distance = nearest_segment(starts, ends, EGO)
    nearest_ms = (time.perf_counter() - stage_start) * 1000.0

    stage_start = time.perf_counter()
    if route is not None and len(route) >= 2:
      route_coordinates = np.asarray(route, dtype=np.float64)
      route_pixels, route_depths = _project(
        _mercator(route_coordinates),
        origin,
        cos_latitude,
        render_bearing,
        camera,
        return_depth=True,
      )

      route_valid = (
        np.isfinite(route_pixels).all(axis=1)
        & np.isfinite(route_depths)
      )
      if np.any(route_valid):
        route_width = _perspective_width(
          ROUTE_WIDTH,
          float(np.median(route_depths[route_valid])),
          camera,
        )
        route_casing_width = max(route_width + 3, int(round(route_width * 1.8)))
        _draw_polyline(image, route_pixels, ROUTE_CASING_COLOR, route_casing_width)
        _draw_polyline(image, route_pixels, ROUTE_COLOR, route_width)

    draw_vehicle(image)
    route_draw_ms = (time.perf_counter() - stage_start) * 1000.0

    valid = bool(projected) and road_distance <= MAX_ROAD_DISTANCE
    total_ms = (time.perf_counter() - total_start) * 1000.0

    stats = {
      "map_query_ms": map_query_ms,
      "projection_ms": projection_ms,
      "road_draw_ms": road_draw_ms,
      "nearest_ms": nearest_ms,
      "route_draw_ms": route_draw_ms,
      "total_ms": total_ms,
      "road_count": len(roads),
      "projected_road_count": len(projected),
      "tile_count": self._last_visible_tile_count,
      "speed_mps": current_speed,
      "pitch_degrees": pitch_degrees,
      "view_forward_m": camera["view_forward_m"],
      "view_side_m": camera["view_side_m"],
      "view_rear_m": camera["view_rear_m"],
      "predicted_longitude": predicted_longitude,
      "predicted_latitude": predicted_latitude,
      "render_bearing": render_bearing,
      "gps_timestamp_valid": self._gps_timestamp_valid,
      "gps_age_seconds": self._gps_age_seconds,
      "gps_prediction_seconds": self._gps_prediction_seconds,
      "gps_prediction_distance_m": self._gps_prediction_distance_m,
      "gps_prediction_clamped": self._gps_prediction_clamped,
      "gps_timestamp_ms": int(gps_timestamp_ms or 0),
    }
    self.last_render_stats = stats
    self._record_render_stats(stats)
    return image, valid

  def close(self):
    self.cache.clear()
