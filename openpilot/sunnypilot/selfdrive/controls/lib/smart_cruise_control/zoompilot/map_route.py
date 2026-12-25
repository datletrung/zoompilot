"""Route availability policy for ZoomPilot map-based curve slowdown."""

import math
from enum import IntEnum


class MapSlowdownMode(IntEnum):
  off = 0
  always_on = 1
  route_available_only = 2


def read_map_slowdown_mode(params) -> MapSlowdownMode:
  """Read the persisted policy; default to the legacy always-on behavior."""
  try:
    raw_value = params.get("MapSlowdownMode", return_default=True)
    if raw_value is None or raw_value == "":
      return MapSlowdownMode.always_on
    return MapSlowdownMode(int(raw_value))
  except (TypeError, ValueError):
    return MapSlowdownMode.always_on


def map_slowdown_enabled(mode: MapSlowdownMode | int, route_available: bool) -> bool:
  """Whether map-derived curve targets may influence longitudinal planning."""
  try:
    mode = MapSlowdownMode(mode)
  except (TypeError, ValueError):
    mode = MapSlowdownMode.always_on

  if mode == MapSlowdownMode.off:
    return False
  if mode == MapSlowdownMode.route_available_only:
    return route_available
  return True

# Map target distances are radial GPS distances while maneuverDistance is measured along the
# navigation route. This window associates a target with its upcoming intersection/turn without
# filtering ordinary curve targets elsewhere on the active route.
_MANEUVER_MATCH_TOLERANCE = 75.0
_TURN_TYPES = {"turn", "fork", "end of road", "roundabout", "roundabout turn", "rotary", "exit roundabout", "exit rotary"}
_TURN_MODIFIERS = {"left", "right", "slight left", "slight right", "sharp left", "sharp right", "uturn", "u-turn", "u turn"}


_EARTH_RADIUS_M = 6371008.8
_MAX_ROUTE_SNAP_DISTANCE_M = 25.0


def distance_to_route(latitude: float, longitude: float, route_coordinates) -> float:
  """Minimum cross-track distance from an OSM target to the active navigation polyline."""
  if route_coordinates is None or len(route_coordinates) < 2:
    return math.inf

  lat_scale = math.cos(math.radians(latitude))
  best = math.inf
  try:
    for i in range(len(route_coordinates) - 1):
      start, end = route_coordinates[i], route_coordinates[i + 1]
      ax = math.radians(float(start.longitude) - longitude) * _EARTH_RADIUS_M * lat_scale
      ay = math.radians(float(start.latitude) - latitude) * _EARTH_RADIUS_M
      bx = math.radians(float(end.longitude) - longitude) * _EARTH_RADIUS_M * lat_scale
      by = math.radians(float(end.latitude) - latitude) * _EARTH_RADIUS_M
      dx, dy = bx - ax, by - ay
      length_sq = dx * dx + dy * dy
      fraction = 0.0 if length_sq <= 1e-9 else max(0.0, min(1.0, -(ax * dx + ay * dy) / length_sq))
      best = min(best, math.hypot(ax + fraction * dx, ay + fraction * dy))
  except (AttributeError, IndexError, TypeError, ValueError):
    return math.inf
  return best


def target_on_route(latitude: float, longitude: float, route_coordinates) -> bool:
  return distance_to_route(latitude, longitude, route_coordinates) <= _MAX_ROUTE_SNAP_DISTANCE_M


def is_turn_maneuver(instruction) -> bool:
  if instruction is None:
    return False
  maneuver_type = str(instruction.maneuverType).strip().lower()
  modifier = str(instruction.maneuverModifier).strip().lower().replace("_", " ")
  return maneuver_type in _TURN_TYPES and modifier in _TURN_MODIFIERS


def map_target_allowed(distance: float, mode: MapSlowdownMode | int, route_available: bool,
                       instruction, turn_slowdown_enabled: bool, target_latitude: float | None = None,
                       target_longitude: float | None = None, route_coordinates=None) -> bool:
  """Filter map targets at the upcoming maneuver when route intent is known.

  In Route Available Only mode, targets elsewhere on the route still support ordinary curve
  slowdown. A target close to a straight-through maneuver is rejected (map matching can select
  a side street there); a target at an actual turn is accepted only with the turn-slowdown toggle.
  """
  if not map_slowdown_enabled(mode, route_available):
    return False

  try:
    mode = MapSlowdownMode(mode)
  except (TypeError, ValueError):
    mode = MapSlowdownMode.always_on
  if mode != MapSlowdownMode.route_available_only:
    return True
  if instruction is None or target_latitude is None or target_longitude is None:
    return False
  if not target_on_route(target_latitude, target_longitude, route_coordinates):
    return False

  try:
    maneuver_distance = float(instruction.maneuverDistance)
  except (AttributeError, TypeError, ValueError):
    return True
  if not math.isfinite(maneuver_distance) or maneuver_distance < 0:
    return True
  if abs(distance - maneuver_distance) > _MANEUVER_MATCH_TOLERANCE:
    return True

  return turn_slowdown_enabled and is_turn_maneuver(instruction)
