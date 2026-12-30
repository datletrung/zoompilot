"""Road-relative matching of OSM stop controls for map-assisted stopping."""
import math
import time
from collections import defaultdict

import numpy as np

EARTH_RADIUS_M = 6371008.8
ROAD_MATCH_MAX_LATERAL_M = 15.0
ROAD_MATCH_MAX_HEADING_ERROR_DEG = 55.0
FEATURE_MATCH_MAX_LATERAL_M = 12.0
SIGNAL_JUNCTION_MAX_DISTANCE_M = 35.0
SIGNAL_JUNCTION_MAX_LATERAL_M = 35.0
SIGNAL_JUNCTION_MAX_STATION_ERROR_M = 20.0
SIGNAL_JUNCTION_MAX_HEADING_ERROR_DEG = 65.0
OFF_WAY_SIGN_MATCH_MAX_LATERAL_M = 4.0
ROUTE_MATCH_MAX_LATERAL_M = 25.0
ROUTE_HEADING_MAX_ERROR_DEG = 65.0
ROUTE_TURN_SAMPLE_DISTANCE_M = 8.0
ROUTE_TURN_MIN_DEGREES = 25.0
SIGNAL_TO_STOP_LINE_SWITCH_MARGIN_M = 30.0
STOP_TARGET_STOPPED_SPEED_MPS = 0.35
STOP_TARGET_STOPPED_HOLD_SECONDS = 0.5
STOP_TARGET_PASSED_DISTANCE_M = -2.0
STOP_TARGET_MAX_REANCHOR_CORRECTION_MPS = 3.0


def _geo_to_local(point, origin):
  """Convert (longitude, latitude) to local east/north metres around origin."""
  longitude, latitude = map(float, point)
  origin_longitude, origin_latitude = map(float, origin)
  scale = math.pi / 180.0 * EARTH_RADIUS_M
  east = (longitude - origin_longitude) * scale * math.cos(math.radians(origin_latitude))
  north = (latitude - origin_latitude) * scale
  return np.asarray((east, north), dtype=np.float64)


def _compass_bearing(value):
  """Parse a cardinal or numeric OSM direction as a compass bearing."""
  if value is None:
    return None
  text = str(value).strip().upper()
  cardinal = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
    "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
    "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
    "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
  }
  if text in cardinal:
    return cardinal[text]
  try:
    bearing = float(text)
  except (TypeError, ValueError, OverflowError):
    return None
  return bearing % 360.0 if math.isfinite(bearing) else None


def _angle_difference(a, b):
  """Smallest signed clockwise angle from bearing b to bearing a."""
  return (float(a) - float(b) + 180.0) % 360.0 - 180.0


def _route_context(route, origin, gps_bearing):
  """Find the route segment near the vehicle that agrees with current travel heading."""
  if route is None:
    return None
  try:
    coordinates = np.asarray(route, dtype=np.float64)
  except (TypeError, ValueError):
    return None
  if (coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) < 2
      or not np.isfinite(coordinates).all()):
    return None
  if (np.any(coordinates[:, 0] < -180.0) or np.any(coordinates[:, 0] > 180.0)
      or np.any(coordinates[:, 1] < -90.0) or np.any(coordinates[:, 1] > 90.0)):
    return None

  points = np.asarray([_geo_to_local(point, origin) for point in coordinates], dtype=np.float64)
  vectors = np.diff(points, axis=0)
  lengths = np.linalg.norm(vectors, axis=1)
  if not np.isfinite(lengths).all():
    return None

  gps_angle = math.radians(float(gps_bearing))
  gps_heading = np.asarray((math.sin(gps_angle), math.cos(gps_angle)))
  min_alignment = math.cos(math.radians(ROUTE_HEADING_MAX_ERROR_DEG))
  cumulative = np.r_[0.0, np.cumsum(lengths)]
  best = None

  for index, (vector, length) in enumerate(zip(vectors, lengths)):
    if length <= 1.0:
      continue
    tangent = vector / length
    alignment = float(np.dot(tangent, gps_heading))
    if alignment < min_alignment:
      continue
    fraction = float(np.clip(-np.dot(points[index], vector) / (length * length), 0.0, 1.0))
    nearest = points[index] + fraction * vector
    lateral = float(np.linalg.norm(nearest))
    if lateral > ROUTE_MATCH_MAX_LATERAL_M:
      continue
    ego_offset = float(np.dot(nearest, gps_heading))
    heading = math.degrees(math.atan2(float(vector[0]), float(vector[1]))) % 360.0
    score = lateral + (1.0 - alignment) * 5.0
    if best is None or score < best["score"]:
      best = {
        "points": points,
        "lengths": lengths,
        "cumulative": cumulative,
        "progress": float(cumulative[index] + fraction * length),
        "ego_offset_m": ego_offset,
        "bearing": heading,
        "score": score,
      }
  return best


def _bearing_at_station(path, station):
  """Return the forward bearing of a polyline at a distance along it."""
  if len(path) < 2:
    return None
  lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
  usable = np.flatnonzero(lengths > 1.0)
  if not len(usable):
    return None
  cumulative = np.r_[0.0, np.cumsum(lengths)]
  index = int(np.searchsorted(cumulative, max(0.0, float(station)), side="right") - 1)
  index = min(max(index, 0), len(lengths) - 1)
  if lengths[index] <= 1.0:
    index = int(usable[np.argmin(np.abs(usable - index))])
  vector = path[index + 1] - path[index]
  return math.degrees(math.atan2(float(vector[0]), float(vector[1]))) % 360.0


def _route_bearing_at_station(context, station):
  if context is None:
    return None
  lengths = context["lengths"]
  if not len(lengths):
    return None
  index = int(np.searchsorted(context["cumulative"], max(0.0, float(station)), side="right") - 1)
  index = min(max(index, 0), len(lengths) - 1)
  if lengths[index] <= 1.0:
    return None
  vector = context["points"][index + 1] - context["points"][index]
  return math.degrees(math.atan2(float(vector[0]), float(vector[1]))) % 360.0


def _route_movement(route_context, path, feature_station, distance_m):
  """Classify the route's movement at a mapped stop, when route geometry is usable."""
  if route_context is None:
    return None, None
  # Use the approach tangent just before the stop location, not the outgoing
  # segment that may already bend through the intersection.
  incoming = _bearing_at_station(path, max(0.0, feature_station - 3.0))
  route_station = (
    route_context["progress"]
    + max(0.0, float(distance_m) - route_context["ego_offset_m"])
    + ROUTE_TURN_SAMPLE_DISTANCE_M
  )
  outgoing = _route_bearing_at_station(route_context, route_station)
  if incoming is None or outgoing is None:
    return None, None

  turn = _angle_difference(outgoing, incoming)
  if abs(turn) < ROUTE_TURN_MIN_DEGREES:
    return "straight", float(turn)
  return ("right" if turn > 0.0 else "left"), float(turn)


def _road_node_index(node_ids, feature_id):
  """Find the vertex for an OSM node ID.

  Each vertex may contain multiple IDs when distinct OSM nodes share the same
  rounded coordinate in the offline tile. Older indexes stored a single ID.
  """
  for index, value in enumerate(node_ids or ()):
    if isinstance(value, (list, tuple, set)):
      if feature_id in value:
        return index
    elif value == feature_id:
      return index
  return None


def annotate_road_topology(roads, features=None):
  """Attach shared OSM-node junctions and node-to-way membership.

  Offline way geometry stores coordinates, while Offline.nodes retains OSM IDs.
  The index reconstructs those IDs at each way vertex; shared IDs are the
  reliable signal that two drivable ways meet at an intersection.
  """
  ways_by_node = defaultdict(set)

  for road in roads or ():
    way_id = road.get("id", road.get("way_id"))
    if way_id is None:
      continue
    for vertex_ids in road.get("node_ids", ()):
      node_values = vertex_ids if isinstance(vertex_ids, (list, tuple, set)) else (vertex_ids,)
      for node_id in node_values:
        if node_id is not None:
          ways_by_node[node_id].add(way_id)

  for road in roads or ():
    way_id = road.get("id", road.get("way_id"))
    node_ids = road.get("node_ids", ())
    coordinates = road.get("coordinates", ())
    junctions = {}
    for index, (vertex_ids, coordinate) in enumerate(zip(node_ids, coordinates)):
      node_values = vertex_ids if isinstance(vertex_ids, (list, tuple, set)) else (vertex_ids,)
      for node_id in node_values:
        if node_id is None:
          continue
        connected_way_ids = ways_by_node.get(node_id, set()) - {way_id}
        if connected_way_ids:
          junctions[node_id] = {
            "node_id": node_id,
            "longitude": float(coordinate[0]),
            "latitude": float(coordinate[1]),
            "way_ids": sorted(connected_way_ids),
            "vertex_index": index,
          }
    road["junctions"] = list(junctions.values())

  for feature in features or ():
    feature_id = feature.get("id")
    way_ids = sorted(ways_by_node.get(feature_id, ()))
    feature["way_ids"] = way_ids
    feature["intersection_ids"] = [feature_id] if len(way_ids) > 1 else []

  return roads, features



def _feature_direction_matches(feature, road, travel_bearing):
  """Check OSM direction tags against the selected, travel-oriented road way."""
  tags = feature.get("tags") or {}
  direction = tags.get("traffic_signals:direction")
  if direction is None:
    direction = tags.get("direction")
  if direction is None:
    # A node actually belonging to the chosen way is already topologically associated.
    return _road_node_index(road.get("node_ids", ()), feature.get("id")) is not None

  value = str(direction).strip().lower()
  node_ids = road.get("node_ids", ())
  is_way_member = _road_node_index(node_ids, feature.get("id")) is not None
  if value in ("both",):
    return is_way_member
  if value in ("forward", "backward"):
    if not is_way_member:
      return False
    # The selected path is oriented in the direction the vehicle is travelling.
    return (value == "backward") == bool(road.get("reversed", False))

  facing = _compass_bearing(direction)
  if facing is None:
    return is_way_member
  # A stand-alone signal's direction describes the direction it faces, opposite
  # to the travel direction it controls.
  return abs(_angle_difference((facing + 180.0) % 360.0, travel_bearing)) <= 60.0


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


def _select_road_paths(roads, origin, bearing):
  """Return nearby road approaches within the vehicle's heading corridor.

  Keep every plausible approach instead of choosing one globally. At intersections,
  the closest road segment is not necessarily the way containing the signal node.
  """
  angle = math.radians(float(bearing))
  heading = np.asarray((math.sin(angle), math.cos(angle)), dtype=np.float64)
  min_alignment = math.cos(math.radians(ROAD_MATCH_MAX_HEADING_ERROR_DEG))
  matches_by_way = {}

  # Same for every road, so compute once.
  lat_pad = ROAD_MATCH_MAX_LATERAL_M / (math.pi / 180.0 * EARTH_RADIUS_M)
  lon_pad = lat_pad / max(abs(math.cos(math.radians(origin[1]))), 0.01)

  for road in roads:
    # Cheap rejection with the bounds cached at tile load, before any NumPy work.
    bbox = road.get("bbox")
    if bbox is not None and (bbox[0] > origin[0] + lon_pad or bbox[2] < origin[0] - lon_pad
                             or bbox[1] > origin[1] + lat_pad or bbox[3] < origin[1] - lat_pad):
      continue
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
    if (coordinates[:, 0].min() > origin[0] + lon_pad
        or coordinates[:, 0].max() < origin[0] - lon_pad
        or coordinates[:, 1].min() > origin[1] + lat_pad
        or coordinates[:, 1].max() < origin[1] - lat_pad):
      continue

    road_tags = road.get("tags") or {}
    oneway = str(road_tags.get("oneway", "")).strip().lower()
    if road_tags.get("junction") == "roundabout" and oneway not in ("no", "false", "0"):
      oneway = "yes"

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
      # Respect the OSM way direction before orienting geometry for projection.
      if oneway in ("yes", "1", "true") and direction_alignment < 0.0:
        continue
      if oneway == "-1" and direction_alignment > 0.0:
        continue
      heading_penalty = (1.0 - abs(direction_alignment)) * 8.0
      score = lateral + heading_penalty
      oriented = path.copy()
      node_ids = list(road.get("node_ids", ()))
      if direction_alignment < 0.0:
        oriented = oriented[::-1].copy()
        node_ids.reverse()
      projection = _project_point(oriented, np.zeros(2, dtype=np.float64))
      if projection is None:
        continue
      candidate = {
        "score": score,
        "path": oriented,
        "node_ids": node_ids,
        "way_id": road.get("id"),
        "tags": road.get("tags") or {},
        "junctions": road.get("junctions", ()),
        "reversed": direction_alignment < 0.0,
        "ego_station": projection[0],
      }
      way_key = road.get("id")
      previous = matches_by_way.get(way_key)
      if previous is None or score < previous["score"]:
        matches_by_way[way_key] = candidate

  # Bound work at complex junctions while retaining distinct plausible approaches.
  matches = sorted(matches_by_way.values(), key=lambda item: item["score"])
  return matches[:16]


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


def _inferred_signal_station(feature, path, road, point, origin, travel_bearing):
  """Associate an unplaced signal with a connected approach junction.

  This is deliberately stricter than a larger lateral-distance threshold:
  the signal must be near a shared OSM node on this exact approach, at nearly
  the same station along the road. Signals mapped onto another road are not
  reassigned to this approach.
  """
  projection = _project_point(path, point)
  if projection is None or projection[1] > SIGNAL_JUNCTION_MAX_LATERAL_M:
    return None

  candidates = []
  for junction in road.get("junctions", ()):
    try:
      junction_point = _geo_to_local(
        (junction["longitude"], junction["latitude"]), origin,
      )
    except (KeyError, TypeError, ValueError, OverflowError):
      continue

    junction_distance = float(np.linalg.norm(point - junction_point))
    if junction_distance > SIGNAL_JUNCTION_MAX_DISTANCE_M:
      continue

    junction_projection = _project_point(path, junction_point)
    if junction_projection is None:
      continue
    station_error = abs(projection[0] - junction_projection[0])
    if station_error > SIGNAL_JUNCTION_MAX_STATION_ERROR_M:
      continue

    approach_bearing = _bearing_at_station(
      path, max(0.0, junction_projection[0] - 8.0),
    )
    if approach_bearing is None:
      continue
    heading_error = abs(_angle_difference(approach_bearing, travel_bearing))
    if heading_error > SIGNAL_JUNCTION_MAX_HEADING_ERROR_DEG:
      continue

    score = junction_distance + station_error * 0.75 + heading_error * 0.05
    candidates.append((score, junction))

  if not candidates:
    return None

  candidates.sort(key=lambda item: item[0])
  # Two similarly plausible intersections mean the map does not identify
  # which one this signal belongs to. Leave it visible as unassociated.
  if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 5.0:
    return None

  junction = candidates[0][1]
  return (
    projection[0],
    projection[1],
    "intersection_inferred",
    0.7,
    junction.get("node_id"),
  )


def _feature_station(feature, path, road, origin, travel_bearing):
  """Return station, lateral offset, association, confidence and intersection ID."""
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

  feature_id = feature.get("id")
  node_ids = road.get("node_ids", ())
  node_index = _road_node_index(node_ids, feature_id) if kind != "stop_line" else None
  if node_index is not None:
    if not _feature_direction_matches(feature, road, travel_bearing):
      return None
    if node_index < len(path):
      station = float(np.sum(np.linalg.norm(np.diff(path[:node_index + 1], axis=0), axis=1)))
      intersection_ids = feature.get("intersection_ids") or ()
      intersection_id = intersection_ids[0] if intersection_ids else None
      return station, 0.0, "way_member", 1.0, intersection_id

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
    # A stop line must physically cross the selected approach.
    if intersections:
      return min(intersections), 0.0, "stop_line", 1.0, None
    return None

  if kind == "traffic_signals":
    tags = feature.get("tags") or {}
    direction = tags.get("traffic_signals:direction")
    if direction is None:
      direction = tags.get("direction")

    feature_way_ids = set(feature.get("way_ids") or ())
    approach_way_id = road.get("way_id")
    # If OSM explicitly places this signal on a way, do not transfer it to a
    # different approach solely because its compass direction happens to align.
    if feature_way_ids and approach_way_id not in feature_way_ids:
      return None

    if direction is None:
      # Only genuinely unplaced nodes are inferred through intersection topology.
      if feature_way_ids:
        return None
      point = np.mean(points, axis=0) if len(points) > 1 else points[0]
      return _inferred_signal_station(
        feature, path, road, point, origin, travel_bearing,
      )

    if not _feature_direction_matches(feature, road, travel_bearing):
      return None

  elif kind in ("stop", "give_way"):
    if not _feature_direction_matches(feature, road, travel_bearing):
      return None

  point = np.mean(points, axis=0) if len(points) > 1 else points[0]
  projection = _project_point(path, point)
  max_lateral = (
    FEATURE_MATCH_MAX_LATERAL_M if kind == "traffic_signals"
    else OFF_WAY_SIGN_MATCH_MAX_LATERAL_M if kind in ("stop", "give_way")
    else FEATURE_MATCH_MAX_LATERAL_M
  )
  if projection is None or projection[1] > max_lateral:
    return None

  association = "direction_tag" if kind == "traffic_signals" else "mapped_geometry"
  return projection[0], projection[1], association, 0.9, None

def project_stop_features_on_roads(roads, features, longitude, latitude, bearing,
                                   max_distance_m=250.0, route=None):
  """Return road-relative stop features, or None when no usable current road was found.

  An empty list means a road was found but none of the supplied stop controls matched it.
  """
  origin = (float(longitude), float(latitude))
  annotate_road_topology(roads, features)
  route_context = _route_context(route, origin, bearing)
  approach_bearing = route_context["bearing"] if route_context is not None else float(bearing)
  roads = _select_road_paths(roads, origin, approach_bearing)
  if not roads:
    return None

  # Evaluate controls against every plausible road aligned with the current
  # heading. This avoids losing a signal because a parallel/nearby way won a
  # single-road score by a fraction of a metre.
  best_by_feature = {}
  for road in roads:
    path = road["path"]
    ego_station = road["ego_station"]
    for feature in features:
      kind = feature.get("kind")
      if kind not in ("stop_line", "traffic_signals", "stop", "give_way", "crossing", "level_crossing"):
        continue
      station = _feature_station(feature, path, road, origin, approach_bearing)
      if station is None:
        continue
      feature_station, lateral, association, confidence, intersection_id = station
      distance = feature_station - ego_station
      if not (-25.0 <= distance <= max_distance_m):
        continue

      movement, turn_degrees = _route_movement(
        route_context, path, feature_station, distance,
      )
      item = {key: value for key, value in feature.items() if key not in ("coordinates", "tags")}
      item["distance_m"] = float(distance)
      item["lateral_m"] = float(lateral)
      item["approach_way_id"] = road.get("way_id")
      item["association"] = association
      item["confidence"] = float(confidence)
      if intersection_id is not None:
        item["intersection_id"] = intersection_id
      if movement is not None:
        item["route_movement"] = movement
        item["route_turn_degrees"] = turn_degrees
      key = (kind, feature.get("id"))
      previous = best_by_feature.get(key)
      score = float(lateral) + max(0.0, float(road["score"])) * 0.1 - float(confidence) * 0.5
      if previous is None or score < previous[0]:
        best_by_feature[key] = (score, item)

  matches = [entry[1] for entry in best_by_feature.values()]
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

class StopTargetTracker:
  """Latch one mapped stop through target dropouts and noisy distance updates."""

  def __init__(self):
    self.target = None
    self.target_keys = set()
    self.completed_keys = set()
    self.last_update_time = None
    self.last_speed_mps = 0.0
    self.stopped_since = None
    self.last_state = "unavailable"

  def reset(self):
    self.target = None
    self.target_keys.clear()
    self.completed_keys.clear()
    self.last_update_time = None
    self.last_speed_mps = 0.0
    self.stopped_since = None
    self.last_state = "unavailable"

  @staticmethod
  def _key(item):
    return item.get("kind"), item.get("id")

  @staticmethod
  def _distance(item):
    try:
      distance = float(item.get("distance_m"))
    except (TypeError, ValueError, OverflowError, AttributeError):
      return None
    return distance if math.isfinite(distance) else None

  @staticmethod
  def _same_approach(first, second):
    first_way = first.get("approach_way_id")
    second_way = second.get("approach_way_id")
    return first_way is not None and first_way == second_way

  @staticmethod
  def _copy(item):
    return dict(item)

  def _complete_target(self, state):
    if self.target is not None:
      self.target_keys.add(self._key(self.target))
      self.completed_keys.update(self.target_keys)
    self.target = None
    self.target_keys.clear()
    self.last_state = state

  def _smooth_measurement(self, candidate, dt):
    """Correct dead-reckoning gradually instead of accepting a sudden map jump."""
    predicted = self._distance(self.target)
    measured = self._distance(candidate)
    if predicted is None or measured is None:
      return self._copy(candidate)
    correction_limit = max(0.05, STOP_TARGET_MAX_REANCHOR_CORRECTION_MPS * dt)
    correction = float(np.clip(measured - predicted, -correction_limit, correction_limit))
    updated = self._copy(candidate)
    updated["distance_m"] = predicted + correction
    return updated

  def update(self, candidates, speed_mps, now=None):
    """Return the latched target until the car stops or has passed that target."""
    if now is None:
      now = time.monotonic()
    try:
      now = float(now)
      speed = float(speed_mps)
    except (TypeError, ValueError, OverflowError):
      now = time.monotonic()
      speed = 0.0
    if not math.isfinite(now):
      now = time.monotonic()
    if not math.isfinite(speed):
      speed = 0.0
    speed = max(0.0, speed)

    dt = 0.0 if self.last_update_time is None else max(0.0, now - self.last_update_time)
    travelled = 0.5 * (self.last_speed_mps + speed) * dt
    if self.target is not None:
      distance = self._distance(self.target)
      if distance is not None:
        self.target["distance_m"] = distance - travelled

    self.last_update_time = now
    self.last_speed_mps = speed

    stopped = speed <= STOP_TARGET_STOPPED_SPEED_MPS
    if stopped:
      if self.stopped_since is None:
        self.stopped_since = now
    else:
      self.stopped_since = None

    valid_candidates = []
    for item in candidates or ():
      if not isinstance(item, dict) or item.get("kind") not in ("stop_line", "traffic_signals"):
        continue
      if self._distance(item) is None:
        continue
      valid_candidates.append(item)

    if self.target is not None:
      current_key = self._key(self.target)
      self.target_keys.add(current_key)

      exact = next((item for item in valid_candidates if self._key(item) == current_key), None)
      if exact is not None:
        self.target = self._smooth_measurement(exact, dt)

      # Track both OSM representations of the same intersection when they are
      # simultaneously visible. A later dropout of either representation must
      # not allow the other one to relatch as a new stop.
      current_kind = self.target.get("kind")
      for item in valid_candidates:
        if item.get("kind") == current_kind or not self._same_approach(self.target, item):
          continue
        line = self.target if current_kind == "stop_line" else item
        signal = item if current_kind == "stop_line" else self.target
        line_distance = self._distance(line)
        signal_distance = self._distance(signal)
        if (line_distance is not None and signal_distance is not None
            and 0.0 <= signal_distance - line_distance <= SIGNAL_TO_STOP_LINE_SWITCH_MARGIN_M):
          self.target_keys.add(self._key(item))

      # A physical stop-line way is a better braking reference than the signal
      # node, but only when it belongs to the same incoming road and is closer.
      if current_kind == "traffic_signals":
        stop_lines = [
          item for item in valid_candidates
          if item.get("kind") == "stop_line"
          and self._same_approach(self.target, item)
          and 0.0 <= self._distance(self.target) - self._distance(item)
          <= SIGNAL_TO_STOP_LINE_SWITCH_MARGIN_M
        ]
        if stop_lines:
          selected_line = min(stop_lines, key=lambda item: self._distance(item))
          self.target = self._copy(selected_line)
          self.target_keys.add(self._key(selected_line))

      distance = self._distance(self.target)
      if distance is None or distance <= STOP_TARGET_PASSED_DISTANCE_M:
        self._complete_target("passed")
        return None

      if (stopped and self.stopped_since is not None
          and now - self.stopped_since >= STOP_TARGET_STOPPED_HOLD_SECONDS):
        self._complete_target("stopped")
        return None

      self.last_state = "at_line" if distance <= 1.0 else "approaching"
      return self._copy(self.target)

    if stopped:
      self.last_state = "stopped" if self.stopped_since is not None else "unavailable"
      return None

    upcoming = [
      item for item in valid_candidates
      if self._distance(item) >= 0.0 and self._key(item) not in self.completed_keys
    ]
    selected = select_stop_target(upcoming)
    if selected is None:
      self.last_state = "unavailable"
      return None

    self.target = self._copy(selected)
    self.target_keys = {self._key(selected)}
    self.last_state = "at_line" if self._distance(self.target) <= 1.0 else "approaching"
    return self._copy(self.target)


