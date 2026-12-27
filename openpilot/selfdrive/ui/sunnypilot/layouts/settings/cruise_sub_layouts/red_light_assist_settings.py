"""
Map Stop Assist and trigger sensitivity settings for the Cruise panel.
"""
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.sunnypilot.widgets.list_view import option_item_sp, toggle_item_sp


class RedLightAssistSettings:
  def __init__(self):
    self.enabled_item = toggle_item_sp(
      title=lambda: tr("Map Stop Assist"),
      description=lambda: tr("Use mapped traffic signals and stop lines to assist braking. The model must predict sustained deceleration toward the mapped target. If the model predicts acceleration, map braking releases immediately."),
      param="RedLightAssist",
    )
    self.min_decel_item = option_item_sp(
      title=lambda: tr("Minimum Deceleration to Latch"),
      param="RedLightAssistMinDecel",
      min_value=20,
      max_value=250,
      value_change_step=10,
      description=lambda: tr("Minimum average model-predicted deceleration over the next 1–2 seconds before Map Stop Assist can latch. Higher values are more selective."),
      use_float_scaling=True,
      label_callback=lambda value: f"{value / 100.0:.1f} m/s²",
      inline=True,
    )
    self.min_latch_time_item = option_item_sp(
      title=lambda: tr("Minimum Latch Time"),
      param="RedLightAssistMinLatchTime",
      min_value=10,
      max_value=200,
      value_change_step=10,
      description=lambda: tr("How long the mapped target and model deceleration must remain valid before braking begins."),
      use_float_scaling=True,
      label_callback=lambda value: f"{value / 100.0:.1f} s",
      inline=True,
    )

  @property
  def items(self):
    return [self.enabled_item, self.min_decel_item, self.min_latch_time_item]

  def update_state(self, has_longitudinal: bool):
    can_change = has_longitudinal and not ui_state.engaged
    self.enabled_item.action_item.set_enabled(can_change)
    self.min_decel_item.action_item.set_enabled(can_change)
    self.min_latch_time_item.action_item.set_enabled(can_change)

    enabled = ui_state.params.get_bool("RedLightAssist")
    self.min_decel_item.set_visible(enabled)
    self.min_latch_time_item.set_visible(enabled)

  def show_event(self):
    self.enabled_item.show_description(True)
