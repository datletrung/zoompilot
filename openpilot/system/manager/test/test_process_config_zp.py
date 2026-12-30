from types import SimpleNamespace

import pytest

from openpilot.system.manager.process_config import map_navigation


class FakeParams:
  def __init__(self, navigation_enabled=False, rla_mode=0):
    self.navigation_enabled = navigation_enabled
    self.rla_mode = rla_mode

  def get_bool(self, key):
    assert key == "NavigationEnabled"
    return self.navigation_enabled

  def get(self, key, return_default=False):
    assert key == "RedLightAssistMode"
    return str(self.rla_mode)


@pytest.mark.parametrize("mode", [0, 1])
def test_mapsd_stays_off_without_navigation_for_non_map_rla_modes(mode):
  assert not map_navigation(True, FakeParams(False, mode), SimpleNamespace(openpilotLongitudinalControl=True))


@pytest.mark.parametrize("mode", [2, 3])
def test_map_rla_modes_start_mapsd_without_navigation(mode):
  assert map_navigation(True, FakeParams(False, mode), SimpleNamespace(openpilotLongitudinalControl=True))


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_navigation_always_starts_mapsd(mode):
  assert map_navigation(True, FakeParams(True, mode), SimpleNamespace(openpilotLongitudinalControl=False))


@pytest.mark.parametrize("mode", [2, 3])
def test_map_rla_modes_do_not_start_mapsd_offroad(mode):
  assert not map_navigation(False, FakeParams(False, mode), SimpleNamespace(openpilotLongitudinalControl=True))


def test_invalid_mode_does_not_start_mapsd_without_navigation():
  params = FakeParams(False, 99)
  params.rla_mode = "invalid"
  assert not map_navigation(True, params, SimpleNamespace(openpilotLongitudinalControl=True))


def test_map_modes_do_not_start_mapsd_without_longitudinal_control():
  assert not map_navigation(True, FakeParams(False, 2), SimpleNamespace(openpilotLongitudinalControl=False))



def test_mapsd_does_not_run_offroad_even_with_navigation_enabled():
  assert not map_navigation(False, FakeParams(True, 3), SimpleNamespace(openpilotLongitudinalControl=False))

