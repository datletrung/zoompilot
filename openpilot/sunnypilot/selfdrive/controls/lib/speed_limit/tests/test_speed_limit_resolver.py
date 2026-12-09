"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import random
import time

from openpilot.common.constants import CV
from openpilot.common.parameterized import parameterized

from openpilot.cereal import custom
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit import LIMIT_MAX_MAP_DATA_AGE

from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_resolver import SpeedLimitResolver, ALL_SOURCES
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.common import OffsetType, Policy
from openpilot.common.test import OpenpilotTestCase

SpeedLimitSource = custom.LongitudinalPlanSP.SpeedLimit.Source


def create_mock(properties, mocker):
  mock = mocker.MagicMock()
  for _property, value in properties.items():
    setattr(mock, _property, value)
  return mock


def setup_sm_mock(mocker):
  cruise_speed_limit = random.uniform(0, 120)
  live_map_data_limit = random.uniform(0, 120)

  car_state = create_mock({
    'gasPressed': False,
    'brakePressed': False,
    'standstill': False,
  }, mocker)
  car_state_sp = create_mock({
    'speedLimit': cruise_speed_limit,
  }, mocker)
  live_map_data = create_mock({
    'speedLimit': live_map_data_limit,
    'speedLimitValid': True,
    'speedLimitAhead': 0.,
    'speedLimitAheadValid': 0.,
    'speedLimitAheadDistance': 0.,
  }, mocker)
  sm_mock = mocker.MagicMock()
  sm_mock.__getitem__.side_effect = lambda key: {
    'carState': car_state,
    'liveMapDataSP': live_map_data,
    'carStateSP': car_state_sp,
  }[key]
  sm_mock.recv_time = {'gpsLocation': time.monotonic(), 'liveMapDataSP': time.monotonic()}
  return sm_mock


parametrized_policies = parameterized.expand(
  [
    (Policy.car_state_only, 'carStateSP', SpeedLimitSource.car),
    (Policy.car_state_priority, 'carStateSP', SpeedLimitSource.car),
    (Policy.map_data_only, 'liveMapDataSP', SpeedLimitSource.map),
    # map-first and combined fold into Auto, which follows the car while it shows a limit (source_auto.py)
    (Policy.map_data_priority, 'carStateSP', SpeedLimitSource.car),
    (Policy.combined, 'carStateSP', SpeedLimitSource.car),
  ],
  names=["policy", "sm_key", "function_key"]
)


def resolver_class():
  return SpeedLimitResolver


class TestSpeedLimitResolverValidation(OpenpilotTestCase):

  @parameterized.expand(list(Policy), names=["policy"])
  def test_initial_state(self, resolver_class, policy):
    resolver = resolver_class()
    resolver.policy = policy
    for source in ALL_SOURCES:
      if source in resolver.limit_solutions:
        assert resolver.limit_solutions[source] == 0.
        assert resolver.distance_solutions[source] == 0.

  @parameterized.expand([
    (True, 50, 0), (True, 51, 1), (True, 60, 1), (True, 61, 2), (True, 80, 2), (True, 81, 3),
    (False, 50, 0), (False, 51, 1), (False, 60, 1), (False, 61, 2), (False, 80, 2), (False, 81, 3),
  ], names=["is_metric", "limit_kph", "tier"])
  def test_per_speed_offset_uses_canonical_tiers_and_display_unit_offsets(
    self, resolver_class, is_metric, limit_kph, tier,
  ):
    resolver = resolver_class()
    offset_to_ms = CV.KPH_TO_MS if is_metric else CV.MPH_TO_MS
    resolver.is_metric = is_metric
    resolver.offset_type = OffsetType.per_speed
    resolver.speed_limit = limit_kph * CV.KPH_TO_MS
    resolver.tier_offsets = [5, 10, 15, 20]

    self.assertAlmostEqual(resolver._get_speed_limit_offset(), resolver.tier_offsets[tier] * offset_to_ms, places=6)

  @parametrized_policies
  def test_resolver(self, resolver_class, policy, sm_key, function_key, mocker):
    resolver = resolver_class()
    resolver.policy = policy
    sm_mock = setup_sm_mock(mocker)
    source_speed_limit = sm_mock[sm_key].speedLimit

    # Assert the resolver
    resolver.update(source_speed_limit, sm_mock)
    assert resolver.speed_limit == source_speed_limit
    assert resolver.source == ALL_SOURCES[function_key]

  @parametrized_policies
  def test_parser(self, resolver_class, policy, sm_key, function_key, mocker):
    resolver = resolver_class()
    resolver.policy = policy
    sm_mock = setup_sm_mock(mocker)
    source_speed_limit = sm_mock[sm_key].speedLimit

    # Assert the parsing
    resolver.update(source_speed_limit, sm_mock)
    assert resolver.limit_solutions[ALL_SOURCES[function_key]] == source_speed_limit
    assert resolver.distance_solutions[ALL_SOURCES[function_key]] == 0.

  @parameterized.expand(list(Policy), names=["policy"])
  def test_resolve_interaction_in_update(self, resolver_class, policy, mocker):
    v_ego = 50
    resolver = resolver_class()
    resolver.policy = policy

    sm_mock = setup_sm_mock(mocker)
    resolver.update(v_ego, sm_mock)

    # After resolution
    assert resolver.speed_limit is not None
    assert resolver.distance is not None
    assert resolver.source is not None

  @parameterized.expand(list(Policy), names=["policy"])
  def test_old_map_data_ignored(self, resolver_class, policy, mocker):
    resolver = resolver_class()
    resolver.policy = policy
    sm_mock = setup_sm_mock(mocker)
    sm_mock.recv_time['gpsLocation'] = time.monotonic() - 2 * LIMIT_MAX_MAP_DATA_AGE
    resolver._get_from_map_data(sm_mock)
    assert resolver.limit_solutions[SpeedLimitSource.map] == 0.
    assert resolver.distance_solutions[SpeedLimitSource.map] == 0.

  @parameterized.expand([
    (80., 300., 0., 80., 0.),  # beyond the calculated braking distance: still the current limit
    (80., 130., 0., 50., 130.),  # 80 -> 50 km/h needs about 125 m at the Normal profile decel
    (80., 120., 0., 80., 0.),  # just inside that calculated braking distance: do not activate yet
    (100., 250., 0., 50., 250.),  # higher current speed requires a longer lookahead
    (100., 200., 0., 80., 0.),  # fixed profile distance alone must not activate too late
    (80., 50., 0., 50., 50.),  # within the lookahead: lower limit ahead, with its distance
    (80., 50., 1., 50., 50. - 80 * CV.KPH_TO_MS),  # less the distance driven since the map data was received
    (45., 50., 0., 50., 50.),  # already slower than the limit ahead: profile minimum lookahead still applies
    (45., 300., 0., 80., 0.),  # beyond the profile minimum lookahead
  ], names=["v_kph", "ahead_distance", "map_data_age", "limit_kph", "distance"])
  def test_map_data_lower_limit_ahead(self, resolver_class, v_kph, ahead_distance, map_data_age, limit_kph, distance, mocker):
    resolver = resolver_class()
    resolver.policy = Policy.map_data_only
    sm_mock = setup_sm_mock(mocker)
    live_map_data = sm_mock['liveMapDataSP']
    live_map_data.speedLimit = 80 * CV.KPH_TO_MS
    live_map_data.speedLimitAhead = 50 * CV.KPH_TO_MS
    live_map_data.speedLimitAheadValid = True
    live_map_data.speedLimitAheadDistance = ahead_distance
    sm_mock.recv_time['liveMapDataSP'] = time.monotonic() - map_data_age

    resolver.update(v_kph * CV.KPH_TO_MS, sm_mock)
    assert resolver.source == SpeedLimitSource.map
    self.assertAlmostEqual(resolver.speed_limit, limit_kph * CV.KPH_TO_MS, places=5)
    self.assertAlmostEqual(resolver.distance, distance, delta=0.1)
