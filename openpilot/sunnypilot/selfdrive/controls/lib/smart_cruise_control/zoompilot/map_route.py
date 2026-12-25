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
_TURN_TYPES = {"turn", "fork", "roundabout", "rotary"}
_TURN_MODIFIERS = {"left", "right", "slight left", "slight right", "sharp left", "sharp right", "uturn"}


def is_turn_maneuver(instruction) -> bool:
  if instruction is None:
    return False
  maneuver_type = str(instruction.maneuverType).strip().lower()
  modifier = str(instruction.maneuverModifier).strip().lower().replace("_", " ")
  return maneuver_type in _TURN_TYPES and modifier in _TURN_MODIFIERS


def map_target_allowed(distance: float, mode: MapSlowdownMode | int, route_available: bool,
                       instruction, turn_slowdown_enabled: bool) -> bool:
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
  if instruction is None:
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
