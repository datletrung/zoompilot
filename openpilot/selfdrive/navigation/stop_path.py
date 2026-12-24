"""Road-relative matching of OSM stop controls for map-assisted stopping."""
import math

import numpy as np

EARTH_RADIUS_M = 6371008.8
ROAD_MATCH_MAX_LATERAL_M = 15.0
ROAD_MATCH_MAX_HEADING_ERROR_DEG = 55.0
FEATURE_MATCH_MAX_LATERAL_M = 12.0
SIGNAL_TO_STOP_LINE_SWITCH_MARGIN_M = 30.0


def _geo_to_local(point, origin):
  """Convert (longitude, latitude) to local east/north metres around origin."""
  longitude, latitude = map(float, point)
  origin_longitude, origin_latitude = map(float, origin)
  scale = math.pi / 180.0 * EARTH_RADIUS_M
  east = (longitude - origin_longitude) * scale * math.cos(math.radians(origin_latitude))
  north = (latitude - origin_latitude) * scale
  return np.asarray((east, north), dtype=np.float64)


def _project_point(path, point):
  """Project a point onto a polyline, returning (station, lateral, segment, fraction)."""
  if len(path) < 2:
    return None
  starts, ends = path[:-1], path[1:]
  vectors = ends - starts
  lengths_sq = np.einsum("ij,ij->i", vectors, vectors)
  valid = lengths_sq > 1e-6
  if not np.any(valid):
    return None
  fractions = np.zeros(len(vectors), dtype=np.float64)
  fractions[valid] = np.clip(
    np.einsum("ij,ij->i", point - starts[valid], vectors[valid]) / lengths_sq[valid],
    0.0, 1.0,
  )
  closest = starts + fractions[:, None] * vectors
  lateral = np.linalg.norm(closest - point, axis=1)
  lateral[~valid] = np.inf
  segment = int(np.argmin(lateral))
  lengths = np.sqrt(lengths_sq)
  station = float(np.sum(lengths[:segment]) + fractions[segment] * lengths[segment])
  return station, float(lateral[segment]), segment, float(fractions[segment])


def _select_road_path(roads, origin, bearing):
  """Choose the nearby OSM road way whose local tangent best matches vehicle heading.

  The selected way is oriented in the direction of travel. Returning None means there is
  no sufficiently close, direction-consistent road and callers may use heading projection.
  """
  angle = math.radians(float(bearing))
  heading = np.asarray((math.sin(angle), math.cos(angle)), dtype=np.float64)
  min_alignment = math.cos(math.radians(ROAD_MATCH_MAX_HEADING_ERROR_DEG))
  best = None

  for road in roads:
    try:
      coordinates = np.asarray(road.get("coordinates", ()), dtype=np.float64)
    except (TypeError, ValueError, AttributeError):
      continue
    if coordinates.ndim != 2 or coordinates.shape[0] < 2 or coordinates.shape[1] != 2:
      continue
    if not np.isfinite(coordinates).all():
      continue

    # Most ways in the surrounding quarter-degree tiles cannot possibly be the current road.
    # Reject their bounding boxes before allocating local geometry or scanning segments.
    lat_pad = ROAD_MATCH_MAX_LATERAL_M / (math.pi / 180.0 * EARTH_RADIUS_M)
    lon_pad = lat_pad / max(abs(math.cos(math.radians(origin[1]))), 0.01)
    if (coordinates[:, 0].min() > origin[0] + lon_pad
        or coordinates[:, 0].max() < origin[0] - lon_pad
        or coordinates[:, 1].min() > origin[1] + lat_pad
        or coordinates[:, 1].max() < origin[1] - lat_pad):
      continue

    path = np.asarray([_geo_to_local(point, origin) for point in coordinates])
    vectors = path[1:] - path[:-1]
    lengths = np.linalg.norm(vectors, axis=1)
    valid = lengths > 1.0
    if not np.any(valid):
      continue
    tangents = np.zeros_like(vectors)
    tangents[valid] = vectors[valid] / lengths[valid, None]
    alignment = tangents @ heading

    # Evaluate only segments whose tangent agrees with the current direction, allowing
    # either source-way orientation. This prevents nearby cross streets/frontage roads from
    # winning merely because their geometry passes close to the GPS point.
    for index in np.flatnonzero(valid & (np.abs(alignment) >= min_alignment)):
      vector = vectors[index]
      fraction = float(np.clip(-np.dot(path[index], vector) / (lengths[index] ** 2), 0.0, 1.0))
      nearest = path[index] + fraction * vector
      lateral = float(np.linalg.norm(nearest))
      if lateral > ROAD_MATCH_MAX_LATERAL_M:
        continue
      direction_alignment = float(alignment[index])
      heading_penalty = (1.0 - abs(direction_alignment)) * 8.0
      score = lateral + heading_penalty
      if best is None or score < best["score"]:
        oriented = path.copy()
        node_ids = list(road.get("node_ids", ()))
        if direction_alignment < 0.0:
          oriented = oriented[::-1].copy()
          node_ids.reverse()
        projection = _project_point(oriented, np.zeros(2, dtype=np.float64))
        if projection is None:
          continue
        best = {
          "score": score,
          "path": oriented,
          "node_ids": node_ids,
          "ego_station": projection[0],
        }
  return best


def _segment_intersection_fraction(a, b, c, d):
  """Return the fraction along AB where AB intersects CD, or None."""
  r, s = b - a, d - c
  denominator = r[0] * s[1] - r[1] * s[0]
  if abs(float(denominator)) < 1e-8:
    return None
  offset = c - a
  t = (offset[0] * s[1] - offset[1] * s[0]) / denominator
  u = (offset[0] * r[1] - offset[1] * r[0]) / denominator
  if -1e-6 <= t <= 1.0 + 1e-6 and -1e-6 <= u <= 1.0 + 1e-6:
    return float(np.clip(t, 0.0, 1.0))
  return None


def _feature_station(feature, path, road, origin):
  """Find a stop feature's station on the selected road path and its lateral offset."""
  kind = feature.get("kind")
  coordinates = feature.get("coordinates") or ()
  if not coordinates:
    longitude, latitude = feature.get("longitude"), feature.get("latitude")
    if longitude is None or latitude is None:
      return None
    coordinates = [(longitude, latitude)]

  try:
    points = np.asarray([_geo_to_local(point, origin) for point in coordinates], dtype=np.float64)
  except (TypeError, ValueError):
    return None

  # OSM signal nodes that are members of the current road way are an exact topological match.
  feature_id = feature.get("id")
  node_ids = road.get("node_ids", ())
  if kind != "stop_line" and feature_id in node_ids:
    node_index = node_ids.index(feature_id)
    if node_index < len(path):
      station = float(np.sum(np.linalg.norm(np.diff(path[:node_index + 1], axis=0), axis=1)))
      return station, 0.0

  if kind == "stop_line" and len(points) >= 2:
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    stations = np.r_[0.0, np.cumsum(lengths)]
    intersections = []
    for road_index, (start, end) in enumerate(zip(path[:-1], path[1:])):
      road_length = lengths[road_index]
      if road_length < 1.0:
        continue
      for line_start, line_end in zip(points[:-1], points[1:]):
        fraction = _segment_intersection_fraction(start, end, line_start, line_end)
        if fraction is not None:
          intersections.append(float(stations[road_index] + fraction * road_length))
    if intersections:
      return min(intersections), 0.0

  # Nodes and non-intersecting stop-line geometries use their closest point on the road.
  point = np.mean(points, axis=0) if len(points) > 1 else points[0]
  projection = _project_point(path, point)
  if projection is None or projection[1] > FEATURE_MATCH_MAX_LATERAL_M:
    return None
  return projection[0], projection[1]


def project_stop_features_on_roads(roads, features, longitude, latitude, bearing,
                                   max_distance_m=250.0):
  """Return road-relative stop features, or None when no usable current road was found.

  An empty list means a road was found but none of the supplied stop controls matched it.
  """
  origin = (float(longitude), float(latitude))
  road = _select_road_path(roads, origin, bearing)
  if road is None:
    return None

  path = road["path"]
  ego_station = road["ego_station"]
  matches = []
  for feature in features:
    kind = feature.get("kind")
    if kind not in ("stop_line", "traffic_signals", "stop", "give_way", "crossing", "level_crossing"):
      continue
    station = _feature_station(feature, path, road, origin)
    if station is None:
      continue
    feature_station, lateral = station
    distance = feature_station - ego_station
    if not (-25.0 <= distance <= max_distance_m):
      continue
    item = {key: value for key, value in feature.items() if key != "coordinates"}
    item["distance_m"] = float(distance)
    item["lateral_m"] = float(lateral)
    matches.append(item)

  return sorted(matches, key=lambda item: item["distance_m"])[:32]


def select_stop_target(candidates, current_key=None):
  """Keep a physical target stable, but let a newly available same-intersection stop line win."""
  by_key = {(item.get("kind"), item.get("id")): item for item in candidates}
  selected = by_key.get(current_key) if current_key is not None else None
  stop_lines = [
    item for item in candidates
    if item.get("kind") == "stop_line" and item.get("distance_m", -1.0) >= 0.0
  ]

  if selected is not None and selected.get("distance_m", -100.0) >= -20.0:
    if selected.get("kind") != "stop_line":
      better_lines = [
        line for line in stop_lines
        if 0.0 <= selected["distance_m"] - line["distance_m"] <= SIGNAL_TO_STOP_LINE_SWITCH_MARGIN_M
      ]
      if better_lines:
        return min(better_lines, key=lambda item: item["distance_m"])
    return selected

  upcoming = [item for item in candidates if item.get("distance_m", -1.0) >= 0.0]
  if not upcoming:
    return None
  nearest = min(upcoming, key=lambda item: item["distance_m"])
  if nearest.get("kind") != "stop_line":
    better_lines = [
      line for line in stop_lines
      if 0.0 <= nearest["distance_m"] - line["distance_m"] <= SIGNAL_TO_STOP_LINE_SWITCH_MARGIN_M
    ]
    if better_lines:
      return min(better_lines, key=lambda item: item["distance_m"])
  return nearest
