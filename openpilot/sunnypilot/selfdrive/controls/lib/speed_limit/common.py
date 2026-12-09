"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from openpilot.sunnypilot import IntEnumBase


# Inclusive upper bounds for the four per-speed offset tiers. Keep these canonical in
# km/h so a posted speed limit selects the same tier regardless of the driver's UI unit.
SPEED_LIMIT_OFFSET_TIER_LIMITS_KPH = (50, 60, 80)
SPEED_LIMIT_OFFSET_TIER_PARAMS = (
  "SpeedLimitOffsetTier1",
  "SpeedLimitOffsetTier2",
  "SpeedLimitOffsetTier3",
  "SpeedLimitOffsetTier4",
)


class Policy(IntEnumBase):
  car_state_only = 0
  map_data_only = 1
  car_state_priority = 2
  map_data_priority = 3
  combined = 4


class OffsetType(IntEnumBase):
  off = 0
  fixed = 1
  percentage = 2
  per_speed = 3


class Mode(IntEnumBase):
  off = 0
  information = 1
  warning = 2
  assist = 3
