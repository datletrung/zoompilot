"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import time

import openpilot.cereal.messaging as messaging
from openpilot.cereal import custom
from openpilot.common.constants import CV
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD, get_sanitize_int_param
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.slowdown_profile import read_profile
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit import LIMIT_MAX_MAP_DATA_AGE, MAP_LOOKAHEAD_MAX
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.common import (
  Policy, OffsetType, SPEED_LIMIT_OFFSET_TIER_LIMITS_KPH, SPEED_LIMIT_OFFSET_TIER_PARAMS,
)
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.source_auto import AutoSource, CarLimitHold, car_shows_limit, is_auto

SpeedLimitSource = custom.LongitudinalPlanSP.SpeedLimit.Source

ALL_SOURCES = tuple(SpeedLimitSource.schema.enumerants.values())

class SpeedLimitResolver:
  limit_solutions: dict[custom.LongitudinalPlanSP.SpeedLimit.Source, float]
  distance_solutions: dict[custom.LongitudinalPlanSP.SpeedLimit.Source, float]
  v_ego: float
  speed_limit: float
  speed_limit_last: float
  speed_limit_final: float
  speed_limit_final_last: float
  distance: float
  source: custom.LongitudinalPlanSP.SpeedLimit.Source
  speed_limit_offset: float

  def __init__(self, CP=None, CP_SP=None):
    self.params = Params()
    self.frame = -1
    self.slowdown_decel = read_profile(self.params)
    self._latched_lower_limit = 0.
    self._pending_lower_limit = 0.
    self._pending_lower_limit_trigger_distance = 0.
    self._pending_lower_limit_distance = 0.

    # Keep the last usable map solution through short GPS/map-data gaps. The
    # map's validity flag is authoritative: mapd publishes invalid messages
    # while it is holding its last GPS position.
    self._last_valid_map_data_time: float | None = None
    self._last_valid_map_speed_limit = 0.
    self._last_map_data_recv_time: float | None = None
    self._map_data_stale = False

    # Integrate vehicle motion between valid map updates so a frozen GPS
    # position cannot freeze the distance to an upcoming speed-limit change.
    self._last_odometry_time: float | None = None
    self._last_odometry_speed = 0.

    self._car_reports = car_shows_limit(CP, CP_SP)
    self._car_hold = CarLimitHold()
    self._auto = AutoSource()

    self._gps_location_service = get_gps_location_service(self.params)
    self.limit_solutions = {}  # Store for speed limit solutions from different sources
    self.distance_solutions = {}  # Store for distance to current speed limit start for different sources

    self.policy = self.params.get("SpeedLimitPolicy", return_default=True)
    self.policy = get_sanitize_int_param(
      "SpeedLimitPolicy",
      Policy.min().value,
      Policy.max().value,
      self.params
    )
    self._policy_to_sources_map = {
      Policy.car_state_only: [SpeedLimitSource.car],
      Policy.map_data_only: [SpeedLimitSource.map],
      Policy.car_state_priority: [SpeedLimitSource.car, SpeedLimitSource.map],
      Policy.map_data_priority: [SpeedLimitSource.map, SpeedLimitSource.car],
      Policy.combined: [SpeedLimitSource.car, SpeedLimitSource.map],
    }
    self.source = SpeedLimitSource.none
    for source in ALL_SOURCES:
      self._reset_limit_sources(source)

    self.is_metric = self.params.get_bool("IsMetric")
    self.offset_type = get_sanitize_int_param(
      "SpeedLimitOffsetType",
      OffsetType.min().value,
      OffsetType.max().value,
      self.params
    )
    self.offset_value = self.params.get("SpeedLimitValueOffset", return_default=True)
    self.tier_offsets = self._read_tier_offsets()
    self.lookahead_higher = self._read_map_lookahead()

    self.v_ego = 0.
    self.speed_limit = 0.
    self.speed_limit_last = 0.
    self.speed_limit_final = 0.
    self.speed_limit_final_last = 0.
    self.speed_limit_offset = 0.

  def update_speed_limit_states(self) -> None:
    self.speed_limit_final = self.speed_limit + self.speed_limit_offset

    if self.speed_limit > 0.:
      self.speed_limit_last = self.speed_limit
      self.speed_limit_final_last = self.speed_limit_final

  @property
  def speed_limit_valid(self) -> bool:
    return self.speed_limit > 0.

  @property
  def speed_limit_last_valid(self) -> bool:
    return self.speed_limit_last > 0.

  def update_params(self):
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.policy = self.params.get("SpeedLimitPolicy", return_default=True)
      self.is_metric = self.params.get_bool("IsMetric")
      self.offset_type = get_sanitize_int_param(
        "SpeedLimitOffsetType",
        OffsetType.min().value,
        OffsetType.max().value,
        self.params
      )
      self.offset_value = self.params.get("SpeedLimitValueOffset", return_default=True)
      self.tier_offsets = self._read_tier_offsets()
      self.lookahead_higher = self._read_map_lookahead()
      self.slowdown_decel = read_profile(self.params)

  def _read_tier_offsets(self) -> list[int]:
    return [int(self.params.get(p, return_default=True)) for p in SPEED_LIMIT_OFFSET_TIER_PARAMS]

  def _get_per_speed_offset(self, speed_limit: float) -> float:
    if speed_limit <= 0.:
      return 0.

    # Tier selection is canonical in km/h; only the offset amount follows the driver's unit.
    # Rounding keeps exact posted limits (for example 50 km/h) out of the next tier.
    limit_kph = round(speed_limit * CV.MS_TO_KPH)
    tier = next((i for i, upper in enumerate(SPEED_LIMIT_OFFSET_TIER_LIMITS_KPH) if limit_kph <= upper),
                len(SPEED_LIMIT_OFFSET_TIER_LIMITS_KPH))
    offset_to_ms = CV.KPH_TO_MS if self.is_metric else CV.MPH_TO_MS
    return float(self.tier_offsets[tier] * offset_to_ms)

  def _read_map_lookahead(self) -> int:
    return max(0, min(MAP_LOOKAHEAD_MAX, self.params.get("SpeedLimitMapLookaheadHigher", return_default=True) or 0))

  def _get_speed_limit_offset_for(self, speed_limit: float) -> float:
    if self.offset_type == OffsetType.off:
      return 0.
    elif self.offset_type == OffsetType.fixed:
      return float(self.offset_value * (CV.KPH_TO_MS if self.is_metric else CV.MPH_TO_MS))
    elif self.offset_type == OffsetType.percentage:
      return float(self.offset_value * 0.01 * speed_limit)
    elif self.offset_type == OffsetType.per_speed:
      return self._get_per_speed_offset(speed_limit)
    else:
      raise NotImplementedError("Offset not supported")

  def _get_speed_limit_offset(self) -> float:
    return self._get_speed_limit_offset_for(self.speed_limit)

  def _get_lower_limit_lookahead_distance(self, next_speed_limit: float) -> float:
    # The profile deceleration defines the trigger distance. Once the lower
    # limit is selected, its target is latched while the map's remaining distance
    # continues updating every cycle for the required-deceleration calculation.
    target_speed = max(0., next_speed_limit + self._get_speed_limit_offset_for(next_speed_limit))
    decel = abs(self.slowdown_decel)
    if decel <= 0. or self.v_ego <= target_speed:
      return 0.

    return (self.v_ego ** 2 - target_speed ** 2) / (2. * decel)

  def _reset_limit_sources(self, source: custom.LongitudinalPlanSP.SpeedLimit.Source) -> None:
    self.limit_solutions[source] = 0.
    self.distance_solutions[source] = 0.

  def _get_from_car_state(self, sm: messaging.SubMaster) -> None:
    self._reset_limit_sources(SpeedLimitSource.car)
    self.limit_solutions[SpeedLimitSource.car] = self._car_hold.update(sm['carStateSP'].speedLimit)
    self.distance_solutions[SpeedLimitSource.car] = 0.

  def _get_from_map_data(self, sm: messaging.SubMaster) -> None:
    self._reset_limit_sources(SpeedLimitSource.map)
    self._process_map_data(sm)

  def _advance_pending_lower_limit_distance(self, now: float) -> None:
    """Count down a pending transition using measured vehicle motion, not the GPS fix."""
    if self._last_odometry_time is not None and self._pending_lower_limit > 0.:
      dt = max(0., now - self._last_odometry_time)
      average_speed = (max(0., self._last_odometry_speed) + max(0., self.v_ego)) * 0.5
      self._pending_lower_limit_distance = max(0., self._pending_lower_limit_distance - average_speed * dt)

    self._last_odometry_time = now
    self._last_odometry_speed = max(0., self.v_ego)

  def _reset_map_data_state(self) -> None:
    self._latched_lower_limit = 0.
    self._pending_lower_limit = 0.
    self._pending_lower_limit_trigger_distance = 0.
    self._pending_lower_limit_distance = 0.
    self._last_valid_map_data_time = None
    self._last_valid_map_speed_limit = 0.
    self._last_map_data_recv_time = None

  def _process_map_data(self, sm: messaging.SubMaster) -> None:
    map_data = sm['liveMapDataSP']
    now = time.monotonic()
    self._advance_pending_lower_limit_distance(now)

    # recv_time uses the monotonic clock. liveMapDataSP.valid is set by mapd
    # from gpsLocationSP.gpsOK, so it catches a fresh message carrying a stale
    # position just as importantly as a message that stopped arriving.
    map_data_recv_time = sm.recv_time['liveMapDataSP']
    gps_recv_time = sm.recv_time[self._gps_location_service]
    map_data_age = max(0., now - map_data_recv_time)
    gps_fix_age = max(0., now - gps_recv_time)
    map_data_valid = bool(sm.valid.get('liveMapDataSP', True))
    gps_service_valid = bool(sm.valid.get(self._gps_location_service, True))

    if (not map_data_valid or not gps_service_valid or
        map_data_age > LIMIT_MAX_MAP_DATA_AGE or gps_fix_age > LIMIT_MAX_MAP_DATA_AGE):
      if not self._map_data_stale:
        cloudlog.debug(
          f"Speed limit map data invalid: map_valid={map_data_valid}, gps_valid={gps_service_valid}, "
          + f"map_age={map_data_age:.1f}s, gps_age={gps_fix_age:.1f}s, "
          + f"map_limit={(map_data.speedLimit if map_data.speedLimitValid else 0.):.2f}m/s, "
          + f"ahead_limit={(map_data.speedLimitAhead if map_data.speedLimitAheadValid else 0.):.2f}m/s, "
          + f"ahead_distance={map_data.speedLimitAheadDistance:.1f}m, "
          + f"pending_limit={self._pending_lower_limit:.2f}m/s, "
          + f"pending_distance={self._pending_lower_limit_distance:.1f}m"
        )
      self._map_data_stale = True

      # Keep a cached map solution only for the same bounded period as before.
      # During that grace period, odometry continues advancing the last known
      # upcoming transition; after it expires, discard the stale map solution.
      if (self._last_valid_map_data_time is None or
          now - self._last_valid_map_data_time > LIMIT_MAX_MAP_DATA_AGE):
        self._reset_map_data_state()
        return

      self.limit_solutions[SpeedLimitSource.map] = self._last_valid_map_speed_limit
      self.distance_solutions[SpeedLimitSource.map] = 0.
      if (self._pending_lower_limit > 0. and self._latched_lower_limit <= 0. and
          self._pending_lower_limit_distance <= self._pending_lower_limit_trigger_distance):
        self._latched_lower_limit = self._pending_lower_limit
        cloudlog.debug(
          "Speed limit lookahead activated during map-data gap: "
          + f"limit={self._latched_lower_limit:.2f}m/s, "
          + f"remaining_distance={self._pending_lower_limit_distance:.1f}m"
        )

      if self._latched_lower_limit > 0.:
        self.limit_solutions[SpeedLimitSource.map] = self._latched_lower_limit
        self.distance_solutions[SpeedLimitSource.map] = self._pending_lower_limit_distance
      return

    if self._map_data_stale:
      cloudlog.debug("Speed limit map data recovered; using fresh map position again")
    self._map_data_stale = False
    map_data_updated = (
      self._last_map_data_recv_time is None or map_data_recv_time > self._last_map_data_recv_time
    )
    if map_data_updated:
      self._last_map_data_recv_time = map_data_recv_time
    self._last_valid_map_data_time = map_data_recv_time

    speed_limit = map_data.speedLimit if map_data.speedLimitValid else 0.
    self._last_valid_map_speed_limit = speed_limit
    next_speed_limit = map_data.speedLimitAhead if map_data.speedLimitAheadValid else 0.

    self._calculate_map_data_limits(sm, speed_limit, next_speed_limit, map_data_updated)

  def _calculate_map_data_limits(
    self, sm: messaging.SubMaster, speed_limit: float, next_speed_limit: float, map_data_updated: bool,
  ) -> None:
    map_data = sm['liveMapDataSP']

    # speedLimitAheadDistance is a GPS snapshot from mapd (1 Hz). Correct its
    # receive age once, then integrate vehicle motion until the next valid
    # map message instead of repeatedly recomputing from a frozen GPS fix.
    distance_since_map_data = self.v_ego * max(0., time.monotonic() - sm.recv_time['liveMapDataSP'])
    distance_to_speed_limit_ahead = max(0., map_data.speedLimitAheadDistance - distance_since_map_data)

    self.limit_solutions[SpeedLimitSource.map] = speed_limit
    self.distance_solutions[SpeedLimitSource.map] = 0.

    # The map's current limit catching up confirms that the transition happened.
    # Until then, retain the selected lower limit even if the ahead field briefly drops out.
    if self._latched_lower_limit > 0. and speed_limit > 0. and speed_limit <= self._latched_lower_limit + 0.1:
      self._latched_lower_limit = 0.
      self._pending_lower_limit = 0.
      self._pending_lower_limit_trigger_distance = 0.
      self._pending_lower_limit_distance = 0.

    v_start = max(self.v_ego, speed_limit)
    is_lower_limit_ahead = (0. < next_speed_limit < v_start and
                            (speed_limit <= 0. or next_speed_limit < speed_limit))

    if self._latched_lower_limit > 0.:
      # A newly reported, even-lower limit supersedes the currently latched target.
      if map_data_updated and is_lower_limit_ahead and next_speed_limit < self._latched_lower_limit:
        self._latched_lower_limit = next_speed_limit
        self._pending_lower_limit = next_speed_limit
        self._pending_lower_limit_trigger_distance = self._get_lower_limit_lookahead_distance(next_speed_limit)
        self._pending_lower_limit_distance = distance_to_speed_limit_ahead
      elif map_data_updated and next_speed_limit > 0. and next_speed_limit == self._pending_lower_limit:
        self._pending_lower_limit_distance = distance_to_speed_limit_ahead

      self.limit_solutions[SpeedLimitSource.map] = self._latched_lower_limit
      self.distance_solutions[SpeedLimitSource.map] = self._pending_lower_limit_distance

    else:
      if map_data_updated:
        if is_lower_limit_ahead:
          # Freeze the profile-derived trigger distance for this upcoming limit.
          if self._pending_lower_limit != next_speed_limit:
            self._pending_lower_limit = next_speed_limit
            self._pending_lower_limit_trigger_distance = self._get_lower_limit_lookahead_distance(next_speed_limit)
          self._pending_lower_limit_distance = distance_to_speed_limit_ahead
        elif next_speed_limit > 0.:
          self._pending_lower_limit = 0.
          self._pending_lower_limit_trigger_distance = 0.
          self._pending_lower_limit_distance = 0.

      # Evaluate the pending trigger even while speedLimitAheadValid is briefly false.
      if self._pending_lower_limit > 0. and self._pending_lower_limit_distance <= self._pending_lower_limit_trigger_distance:
        self._latched_lower_limit = self._pending_lower_limit
        cloudlog.debug(
          f"Speed limit lookahead activated: limit={self._latched_lower_limit:.2f}m/s, "
          + f"remaining_distance={self._pending_lower_limit_distance:.1f}m, "
          + f"trigger_distance={self._pending_lower_limit_trigger_distance:.1f}m"
        )
        self.limit_solutions[SpeedLimitSource.map] = self._latched_lower_limit
        self.distance_solutions[SpeedLimitSource.map] = self._pending_lower_limit_distance

    # Preserve the existing higher-limit lookahead behavior unchanged.
    if (
      self._latched_lower_limit <= 0.
      and not is_lower_limit_ahead
      and next_speed_limit > speed_limit
      and 0 < self.lookahead_higher
      and distance_to_speed_limit_ahead <= self.lookahead_higher * v_start
    ):
      self.limit_solutions[SpeedLimitSource.map] = next_speed_limit
      self.distance_solutions[SpeedLimitSource.map] = distance_to_speed_limit_ahead

  def _get_source_solution_according_to_policy(self) -> custom.LongitudinalPlanSP.SpeedLimit.Source:
    # Auto (source_auto.py) takes every policy but car-only and map-only, so below runs only for those two
    if is_auto(self.policy, self._car_reports):
      return self._auto.pick(self.limit_solutions[SpeedLimitSource.car], self.limit_solutions[SpeedLimitSource.map],
                             self.distance_solutions[SpeedLimitSource.map], self.v_ego)

    sources_for_policy = self._policy_to_sources_map[Policy(self.policy)]

    if Policy(self.policy) != Policy.combined:
      # They are ordered in the order of preference, so we pick the first that's non-zero
      for source in sources_for_policy:
        if self.limit_solutions[source] > 0.:
          return source
      return SpeedLimitSource.none

    sources_with_limits = [(s, limit) for s, limit in [(s, self.limit_solutions[s]) for s in sources_for_policy] if limit > 0.]
    if sources_with_limits:
      return min(sources_with_limits, key=lambda x: x[1])[0]

    return SpeedLimitSource.none

  def _resolve_limit_sources(self, sm: messaging.SubMaster) -> tuple[float, float, custom.LongitudinalPlanSP.SpeedLimit.Source]:
    """Get limit solutions from each data source"""
    self._get_from_car_state(sm)
    self._get_from_map_data(sm)

    source = self._get_source_solution_according_to_policy()
    speed_limit = self.limit_solutions[source] if source else 0.
    distance = self.distance_solutions[source] if source else 0.

    return speed_limit, distance, source

  def update(self, v_ego: float, sm: messaging.SubMaster) -> None:
    self.v_ego = v_ego
    self.update_params()

    self.speed_limit, self.distance, self.source = self._resolve_limit_sources(sm)
    self.speed_limit_offset = self._get_speed_limit_offset()

    self.update_speed_limit_states()

    self.frame += 1
