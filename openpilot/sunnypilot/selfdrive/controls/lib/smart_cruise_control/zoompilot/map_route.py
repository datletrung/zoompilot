"""Route availability policy for ZoomPilot map-based curve slowdown."""

from enum import IntEnum


class MapSlowdownMode(IntEnum):
  off = 0
  always_on = 1
  route_available_only = 2


def read_map_slowdown_mode(params) -> MapSlowdownMode:
  """Read the persisted policy; default to the legacy always-on behavior."""
  try:
    value = int(params.get("MapSlowdownMode", return_default=True) or 0)
    return MapSlowdownMode(value)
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
