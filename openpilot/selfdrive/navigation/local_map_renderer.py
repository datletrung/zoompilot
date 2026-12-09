"""Fast offline navigation renderer for SunnyLink Cap'n Proto map data.

Features:
- LRU-cached decoded map tiles.
- Precomputed Web Mercator road geometry.
- Vectorized spatial filtering before projection.
- Estimated road hierarchy with restrained pixel-based road widths.
- Duplicate-way suppression across overlapping offline tiles.
- Dark road casings and contrasting road interiors.
- Grayscale output; the route uses Green so navigation.py recolors it green.
- Road-name and reference labels with collision suppression.

The current SunnyLink Offline schema contains road ways only.
Water, buildings, parks, land-use polygons, and explicit OSM highway
classification require additional source data.
"""

import math
import os
import re
from collections import OrderedDict
from pathlib import Path

import capnp
import cv2
import numpy as np

from openpilot.common.hardware.hw import Paths
from openpilot.selfdrive.navigation.renderer import (SIZE, EGO, draw_vehicle)
from openpilot.selfdrive.navigation.route import nearest_segment

EARTH_CIRCUMFERENCE = 40075016.68557849

VIEW_RADIUS_METERS = 230.0
MAX_ROAD_DISTANCE = 100.0

TILE_CACHE_SIZE = 6
MAX_LABELS = 16
LABEL_CELL_SIZE = 30

BACKGROUND = 14
CASING_COLOR = 255

ROUTE_CASING_COLOR = 55
ROUTE_COLOR = 128
ROUTE_CASING_WIDTH = 11
ROUTE_WIDTH = 6

# Road hierarchy:
# 0 = local/service
# 1 = residential/collector
# 2 = arterial
# 3 = major/highway

ROAD_COLORS = {
  0: 125,
  1: 155,
  2: 185,
  3: 215,
}

# Road widths are screen pixels (cv2.polylines uses pixel widths).
# Keep them restrained so nearby roads and divided carriageways remain distinct.
BASE_WIDTHS = {
  0: 2.0,
  1: 2.8,
  2: 3.8,
  3: 5.0,
}

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.28
FONT_THICKNESS = 1

HIGHWAY_REF_RE = re.compile(
  r"^(I[- ]?\d+|US[- ]?\d+|SR[- ]?\d+|"
  r"Hwy\.?\s*\d+|Highway\s+\d+|"
  r"M[- ]?\d+|A[- ]?\d+)$",
  re.IGNORECASE,
)


def _safe_text(value):
  if value is None:
    return ""

  try:
    return str(value).strip()
  except Exception:
    return ""


def _road_metadata(way):
  """Return estimated class, width, label, and display priority."""

  speed = max(
    float(way.maxSpeed),
    float(way.maxSpeedForward),
    float(way.maxSpeedBackward),
    float(way.advisorySpeed),
  )

  lanes = int(way.lanes)
  name = _safe_text(way.name)
  ref = _safe_text(way.ref)

  # This is a heuristic because the downloaded schema does not
  # preserve OSM highway classification.
  if HIGHWAY_REF_RE.match(ref) or speed >= 30.0 or lanes >= 5:
    road_class = 3
  elif speed >= 22.0 or lanes >= 4:
    road_class = 2
  elif speed >= 13.0 or lanes >= 3:
    road_class = 1
  elif speed >= 8.0 or lanes >= 2:
    road_class = 1
  else:
    road_class = 0

  # `lanes` describes the road's lane count; it is not a drawing
  # instruction. Expanding every way by lanes made nearby roads merge
  # into oversized overlapping strokes. Use one restrained width per class.
  width = BASE_WIDTHS[road_class]

  # Highway reference takes precedence for major roads.
  if ref and road_class >= 2:
    label = ref
  else:
    label = name or ref

  label = label[:28]

  return road_class, width, label, road_class


def _mercator(points):
  """Longitude/latitude -> normalized Web Mercator."""

  longitude = points[:, 0]
  latitude = np.clip(points[:, 1], -85.05112878, 85.05112878)

  x = (longitude + 180.0) / 360.0
  y = (1.0 - np.arcsinh(np.tan(np.deg2rad(latitude))) / math.pi) / 2.0

  return np.column_stack((x, y))


def _project(points, origin, cos_latitude, bearing):
  """Project precomputed Mercator coordinates into screen pixels."""

  delta = points - origin

  # Antimeridian wrapping.
  delta[:, 0] = (delta[:, 0] + 0.5) % 1.0 - 0.5

  delta *= EARTH_CIRCUMFERENCE * cos_latitude

  angle = math.radians(bearing)
  c = math.cos(angle)
  s = math.sin(angle)

  rotation = np.array([
    [c, -s],
    [s, c],
  ])

  return EGO + delta @ rotation


def _draw_polyline(image, points, color, width):
  if len(points) < 2:
    return

  points = np.rint(points).astype(np.int32)

  cv2.polylines(
    image,
    [points],
    False,
    int(color),
    max(1, int(round(width))),
    cv2.LINE_AA,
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
          [
            (node.longitude, node.latitude)
            for node in way.nodes
          ],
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

        road_class, width, label, priority = _road_metadata(way)

        records.append((
          mercator_points,
          mercator_points.min(axis=0),
          mercator_points.max(axis=0),
          road_class,
          width,
          label,
          priority,
        ))

      if records:
        tile = {
          "points": [record[0] for record in records],
          "min": np.asarray([record[1] for record in records], dtype=np.float64),
          "max": np.asarray([record[2] for record in records], dtype=np.float64),
          "class": np.asarray([record[3] for record in records], dtype=np.uint8),
          "width": np.asarray([record[4] for record in records], dtype=np.float32),
          "label": [record[5] for record in records],
          "priority": np.asarray([record[6] for record in records], dtype=np.uint8),
        }
      else:
        tile = None

    except Exception as exc:
      raise RuntimeError(
        f"Failed to decode map tile {path}: {exc}"
      ) from exc

    self.cache[key] = tile
    self.cache.move_to_end(key)

    while len(self.cache) > TILE_CACHE_SIZE:
      self.cache.popitem(last=False)

    return tile

  def _visible_tile_indices(self, longitude, latitude):
    lat_radius = VIEW_RADIUS_METERS / 111320.0
    lon_radius = lat_radius / max(math.cos(math.radians(latitude)), 0.1)

    min_lat = latitude - lat_radius
    max_lat = latitude + lat_radius
    min_lon = longitude - lon_radius
    max_lon = longitude + lon_radius

    south_start = math.floor(min_lat * 4)
    south_end = math.floor(max_lat * 4)
    west_start = math.floor(min_lon * 4)
    west_end = math.floor(max_lon * 4)

    return [
      (lat_index / 4, lon_index / 4)
      for lat_index in range(south_start, south_end + 1)
      for lon_index in range(west_start, west_end + 1)
    ]

  def prefetch(self, route):
    """Load only the first route area's tiles."""

    if route is None or len(route) == 0:
      return

    longitude, latitude = route[0]

    for south, west in self._visible_tile_indices(longitude, latitude):
      self._load_tile(south, west)

  def _visible_roads(self, longitude, latitude):
    origin = _mercator(
      np.asarray([[longitude, latitude]], dtype=np.float64)
    )[0]

    cos_latitude = math.cos(math.radians(latitude))
    meters_per_world = EARTH_CIRCUMFERENCE * max(cos_latitude, 0.01)
    radius = VIEW_RADIUS_METERS / meters_per_world

    # A square bounding region is deliberately used so all headings
    # and the forward-shifted vehicle marker remain covered.
    view_min = origin - radius
    view_max = origin + radius

    visible = []
    seen_geometries = set()

    for south, west in self._visible_tile_indices(longitude, latitude):
      tile = self._load_tile(south, west)

      if tile is None:
        continue

      # Vectorized road bounding-box filtering.
      mask = (
        (tile["max"][:, 0] >= view_min[0])
        & (tile["min"][:, 0] <= view_max[0])
        & (tile["max"][:, 1] >= view_min[1])
        & (tile["min"][:, 1] <= view_max[1])
      )

      indices = np.flatnonzero(mask)

      for index in indices:
        points = tile["points"][index]

        # The offline archive has overlapping tile bounds. The same OSM way
        # can therefore be loaded from more than one tile. Build a direction-
        # independent, approximately metre-quantized geometry key and draw it
        # only once. This removes duplicate copies without merging parallel
        # carriageways or separate nearby streets.
        quantized = np.rint(points * EARTH_CIRCUMFERENCE).astype(np.int64)
        forward_key = quantized.tobytes()
        reverse_key = quantized[::-1].tobytes()
        geometry_key = min(forward_key, reverse_key)

        if geometry_key in seen_geometries:
          continue

        seen_geometries.add(geometry_key)
        visible.append((
          points,
          int(tile["class"][index]),
          float(tile["width"][index]),
          tile["label"][index],
          int(tile["priority"][index]),
        ))

    return visible, origin, cos_latitude

  def _draw_labels(self, image, labels):
    """Draw one label per distinct road name, with collision suppression."""

    occupied = set()
    drawn = 0

    # A road is commonly split into many OSM ways at intersections and
    # tile boundaries. Those ways often carry the same name, so drawing a
    # label for every segment creates repeated text such as "Balboa Avenue".
    # Keep only the best candidate for each normalized label in this frame.
    best_by_name = {}

    for priority, text, x, y in labels:
      if not text:
        continue

      normalized = " ".join(text.casefold().split())
      if not normalized:
        continue

      # Prefer major-road labels, then prefer the candidate closest to the
      # center of the viewport (where it is most useful to the driver).
      center_distance = (x - SIZE / 2) ** 2 + (y - SIZE / 2) ** 2
      score = (priority, -center_distance)

      previous = best_by_name.get(normalized)
      if previous is None or score > previous[0]:
        best_by_name[normalized] = (score, priority, text, x, y)

    candidates = [
      (priority, text, x, y)
      for _, priority, text, x, y in best_by_name.values()
    ]

    # Draw major roads first; among equal priorities, draw nearer labels first.
    candidates.sort(
      key=lambda item: (
        item[0],
        -((item[2] - SIZE / 2) ** 2 + (item[3] - SIZE / 2) ** 2),
      ),
      reverse=True,
    )

    for priority, text, x, y in candidates:
      if drawn >= MAX_LABELS:
        break

      (text_width, text_height), baseline = cv2.getTextSize(
        text,
        FONT,
        FONT_SCALE,
        FONT_THICKNESS,
      )

      if (
        x < 5
        or y < text_height + 4
        or x + text_width >= SIZE - 5
        or y + baseline >= SIZE - 5
      ):
        continue

      # Test every grid cell covered by the label's bounding box rather
      # than only its anchor point. This prevents long labels from touching.
      left = x - 3
      top = y - text_height - 3
      right = x + text_width + 3
      bottom = y + baseline + 2

      cells = {
        (cx, cy)
        for cx in range(left // LABEL_CELL_SIZE, right // LABEL_CELL_SIZE + 1)
        for cy in range(top // LABEL_CELL_SIZE, bottom // LABEL_CELL_SIZE + 1)
      }

      if occupied.intersection(cells):
        continue

      occupied.update(cells)

      cv2.rectangle(image, (left, top), (right, bottom), 20, -1)

      cv2.putText(
        image,
        text,
        (x, y),
        FONT,
        FONT_SCALE,
        245 if priority >= 2 else 220,
        FONT_THICKNESS,
        cv2.LINE_AA,
      )

      drawn += 1

  def render(self, longitude, latitude, bearing, route):
    image = np.full((SIZE, SIZE), BACKGROUND, dtype=np.uint8)

    roads, origin, cos_latitude = self._visible_roads(longitude, latitude)

    projected = []
    labels = []
    segment_starts = []
    segment_ends = []

    for points, road_class, width, label, priority in roads:
      pixels = _project(points, origin, cos_latitude, bearing)

      if (
        pixels[:, 0].max() < -20
        or pixels[:, 0].min() > SIZE + 20
        or pixels[:, 1].max() < -20
        or pixels[:, 1].min() > SIZE + 20
      ):
        continue

      projected.append((pixels, road_class, width))

      if len(pixels) > 1:
        segment_starts.append(pixels[:-1])
        segment_ends.append(pixels[1:])

      # Put one label near the middle of each road.
      if label and len(pixels) >= 2:
        midpoint = pixels[len(pixels) // 2]
        x, y = int(midpoint[0]), int(midpoint[1])

        if 0 <= x < SIZE and 0 <= y < SIZE:
          labels.append((priority, label, x, y))

    # Draw thin/local roads first, major roads last.
    projected.sort(key=lambda item: item[1])

    # Dark casing pass.
    for pixels, road_class, width in projected:
      _draw_polyline(image, pixels, CASING_COLOR, width + 1.8)

    # Road interior pass.
    for pixels, road_class, width in projected:
      _draw_polyline(image, pixels, ROAD_COLORS[road_class], width)

    road_distance = math.inf

    if segment_starts:
      starts = np.concatenate(segment_starts)
      ends = np.concatenate(segment_ends)

      if len(starts):
        _, _, road_distance = nearest_segment(starts, ends, EGO)

    # Labels go above roads but below the route.
    self._draw_labels(image, labels)

    # Draw the complete route with an outline.
    if route is not None and len(route) >= 2:
      route_coordinates = np.asarray(route, dtype=np.float64)

      route_pixels = _project(
        _mercator(route_coordinates),
        origin,
        cos_latitude,
        bearing,
      )

      _draw_polyline(image, route_pixels, ROUTE_CASING_COLOR, ROUTE_CASING_WIDTH)
      _draw_polyline(image, route_pixels, ROUTE_COLOR, ROUTE_WIDTH)

    draw_vehicle(image)

    valid = bool(projected) and road_distance <= MAX_ROAD_DISTANCE

    return image, valid

  def close(self):
    self.cache.clear()
