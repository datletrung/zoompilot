"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Curve Speed, for the tizi Cruise panel: how fast Slow for Curves takes turns, under its two toggles.
"""
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.sunnypilot.widgets import get_highlighted_description
from openpilot.system.ui.sunnypilot.widgets.list_view import multiple_button_item_sp, toggle_item_sp


class CurveSpeed:
  """Not a panel: CruiseLayout lists `item` after the Slow for Curves toggles and drives update_state."""
  def __init__(self, scc_v_toggle, scc_m_toggle):
    self._scc_toggles = (scc_v_toggle, scc_m_toggle)
    # stored value is the index into curve_speed_profile.SCALES
    self.item = multiple_button_item_sp(
      title=lambda: tr("Curve Speed"),
      description=lambda: tr("How fast Slow for Curves takes turns. Gentle slows more, Sporty slows less."),
      buttons=[lambda: tr("Gentle"), lambda: tr("Normal"), lambda: tr("Sporty")],
      param="CurveSpeedProfile",
      button_width=280,
      inline=False)

  def update_state(self, cruise_available: bool):
    # nothing reads it with both curve features off
    scc_on = any(toggle.action_item.get_state() for toggle in self._scc_toggles)
    self.item.action_item.set_enabled(cruise_available and scc_on)

MAP_SLOWDOWN_MODE_BUTTONS = [tr("Off"), tr("Always On"), tr("Route Available Only")]
MAP_SLOWDOWN_MODE_DESCRIPTIONS = [
  tr("Off: Disable map-based curve slowdown."),
  tr("Always On: Use map-based curve targets whether or not navigation is active."),
  tr("Route Available Only: Use map targets that match the active navigation route. This avoids slowing for map targets on intersecting side roads."),
]


class MapSlowdownSettings:
  """Map curve slowdown policy and route-turn opt-in for the Cruise panel."""

  def __init__(self, map_toggle):
    self._map_toggle = map_toggle
    self.mode_item = multiple_button_item_sp(
      title=lambda: tr("Map Slowdown"),
      description=self._mode_description,
      buttons=MAP_SLOWDOWN_MODE_BUTTONS,
      param="MapSlowdownMode",
      button_width=330,
      inline=False,
    )
    self.turn_toggle = toggle_item_sp(
      title=lambda: tr("Slow for Route Turns"),
      description=lambda: tr("When Route Available Only is selected, allow map targets at upcoming navigation turns. Targets around straight-through intersections remain ignored."),
      param="MapTurnSlowdown",
    )
    self.items = [self.mode_item, self.turn_toggle]

  @staticmethod
  def _mode_description():
    return get_highlighted_description(
      ui_state.params, "MapSlowdownMode", MAP_SLOWDOWN_MODE_DESCRIPTIONS,
    )

  def update_state(self, cruise_available: bool):
    map_enabled = self._map_toggle.action_item.get_state()
    try:
      mode = int(ui_state.params.get("MapSlowdownMode", return_default=True) or 1)
    except (TypeError, ValueError):
      mode = 1
    self.mode_item.set_visible(map_enabled)
    self.turn_toggle.set_visible(map_enabled and mode == 2)
    can_change = cruise_available and map_enabled and not ui_state.engaged
    self.mode_item.action_item.set_enabled(can_change)
    self.turn_toggle.action_item.set_enabled(can_change)

  def show_event(self):
    self.mode_item.show_description(True)
    self.turn_toggle.show_description(True)
