"""
Map Stop Assist settings for the Cruise panel.
"""
from openpilot.common.constants import CV
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.sunnypilot.widgets.list_view import option_item_sp, toggle_item_sp


class RedLightAssistSettings:
  def __init__(self):
    self.enabled_item = toggle_item_sp(
      title=lambda: tr("Map Stop Assist"),
      description=lambda: tr(
        "Use mapped traffic signals and stop lines to assist braking. The model must predict a stop toward the mapped target. A lead vehicle or predicted acceleration immediately returns control to the model."
      ),
      param="RedLightAssist",
    )
    self.min_decel_item = option_item_sp(
      title=lambda: tr("Minimum model deceleration"),
      param="RedLightAssistMinDecel",
      min_value=20,
      max_value=250,
      value_change_step=10,
      description=lambda: tr(
        "Minimum average model-predicted deceleration over the next 1–2 seconds before Map Stop Assist can add braking. This is a trigger threshold, not a limit on available assist braking."
      ),
      use_float_scaling=True,
      label_callback=lambda value: f"{value / 100.0:.1f} m/s²",
      inline=True,
    )
    self.min_speed_item = option_item_sp(
      title=lambda: tr("Minimum activation speed"),
      param="RedLightAssistMinSpeed",
      min_value=300,
      max_value=1200,
      value_change_step=50,
      description=lambda: tr("Map Stop Assist will not activate below this vehicle speed."),
      use_float_scaling=True,
      label_callback=self._speed_label,
      inline=True,
    )
    self.traffic_buffer_item = option_item_sp(
      title=lambda: tr("Traffic-light buffer"),
      param="RedLightAssistTrafficLightBuffer",
      min_value=500,
      max_value=3000,
      value_change_step=100,
      description=lambda: tr("Distance to stop before a mapped traffic signal."),
      use_float_scaling=True,
      label_callback=lambda value: f"{value / 100.0:.1f} m",
      inline=True,
    )
    self.stop_line_buffer_item = option_item_sp(
      title=lambda: tr("Stop-line buffer"),
      param="RedLightAssistStopLineBuffer",
      min_value=0,
      max_value=1500,
      value_change_step=50,
      description=lambda: tr("Distance to stop before a mapped physical stop line."),
      use_float_scaling=True,
      label_callback=lambda value: f"{value / 100.0:.1f} m",
      inline=True,
    )

  @staticmethod
  def _speed_label(value):
    speed_kph = value / 100.0 * 3.6
    if ui_state.is_metric:
      return f"{speed_kph:.0f} km/h"
    return f"{speed_kph * CV.KPH_TO_MPH:.0f} mph"

  @property
  def items(self):
    return [
      self.enabled_item,
      self.min_decel_item,
      self.min_speed_item,
      self.traffic_buffer_item,
      self.stop_line_buffer_item,
    ]

  def update_state(self, has_longitudinal: bool):
    can_change = has_longitudinal and not ui_state.engaged
    self.enabled_item.action_item.set_enabled(can_change)
    enabled = ui_state.params.get_bool("RedLightAssist")
    for item in (
      self.min_decel_item, self.min_speed_item,
      self.traffic_buffer_item, self.stop_line_buffer_item,
    ):
      item.action_item.set_enabled(can_change)
      item.set_visible(enabled)

  def show_event(self):
    self.enabled_item.show_description(True)

