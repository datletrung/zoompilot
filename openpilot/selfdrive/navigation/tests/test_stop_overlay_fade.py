import pytest

from openpilot.selfdrive.navigation.local_map_renderer import (
  LocalMapRenderer,
  STOP_OVERLAY_FADE_IN_SECONDS,
  STOP_OVERLAY_FADE_OUT_SECONDS,
)


def _renderer_for_fade_test():
  renderer = LocalMapRenderer.__new__(LocalMapRenderer)
  renderer._stop_overlay_fades = {}
  renderer._stop_overlay_fade_time = 0.0
  return renderer


def test_traffic_light_overlay_fades_in_and_fades_out():
  renderer = _renderer_for_fade_test()
  marker = {
    "kind": "traffic_signals",
    "id": 123,
    "longitude": -63.1,
    "latitude": 46.2,
  }

  appearing = renderer._update_stop_overlay_fades([marker], now=0.0)
  assert len(appearing) == 1
  assert appearing[0]["_overlay_alpha"] == 0.0

  halfway_in = renderer._update_stop_overlay_fades(
    [marker], now=STOP_OVERLAY_FADE_IN_SECONDS / 2,
  )
  assert halfway_in[0]["_overlay_alpha"] == pytest.approx(0.5)

  fully_visible = renderer._update_stop_overlay_fades(
    [marker], now=STOP_OVERLAY_FADE_IN_SECONDS,
  )
  assert fully_visible[0]["_overlay_alpha"] == pytest.approx(1.0)

  halfway_out = renderer._update_stop_overlay_fades(
    [], now=STOP_OVERLAY_FADE_IN_SECONDS + STOP_OVERLAY_FADE_OUT_SECONDS / 2,
  )
  assert halfway_out[0]["_overlay_alpha"] == pytest.approx(0.5)

  gone = renderer._update_stop_overlay_fades(
    [], now=STOP_OVERLAY_FADE_IN_SECONDS + STOP_OVERLAY_FADE_OUT_SECONDS,
  )
  assert gone == []
  assert renderer._stop_overlay_fades == {}


def test_reappearing_traffic_light_reverses_fade_out_without_popping():
  renderer = _renderer_for_fade_test()
  marker = {
    "kind": "traffic_signals",
    "id": 456,
    "longitude": -63.1,
    "latitude": 46.2,
  }

  renderer._update_stop_overlay_fades([marker], now=0.0)
  fading_out = renderer._update_stop_overlay_fades(
    [], now=STOP_OVERLAY_FADE_IN_SECONDS,
  )
  alpha_before_reappearing = fading_out[0]["_overlay_alpha"]

  reappearing = renderer._update_stop_overlay_fades(
    [marker], now=STOP_OVERLAY_FADE_IN_SECONDS + 0.05,
  )
  assert reappearing[0]["_overlay_alpha"] > alpha_before_reappearing

