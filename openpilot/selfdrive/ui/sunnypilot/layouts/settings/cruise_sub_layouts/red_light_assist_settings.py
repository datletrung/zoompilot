"""
Red Light Assist mode and map-trigger sensitivity settings for the tizi Cruise panel.
"""
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.selfdrive.controls.lib.red_light_assist import RedLightAssistMode
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.sunnypilot.widgets import get_highlighted_description
from openpilot.system.ui.sunnypilot.widgets.list_view import multiple_button_item_sp, option_item_sp


RED_LIGHT_ASSIST_MODE_BUTTONS = [
  tr("Off"), tr("Model Stop"), tr("Map Stop"), tr("Model + Map Stop"),
]

RED_LIGHT_ASSIST_MODE_DESCRIPTIONS = [
  tr("Off: Red Light Assist is disabled."),
  tr("Model Stop: Assist only when the model predicts a complete stop."),
  tr("Map Stop: A mapped signal or stop line plus sustained model deceleration triggers braking before the model predicts a stop."),
  tr("Model + Map Stop: Use both model-predicted stops and early map-assisted braking."),
]


class RedLightAssistSettings:
  def __init__(self):
    self.mode_item = multiple_button_item_sp(
      title=lambda: tr("Red Light Assist"),
      description=self._mode_description,
      buttons=RED_LIGHT_ASSIST_MODE_BUTTONS,
      param="RedLightAssistMode",
      button_width=380,
      inline=False,
    )
    self.min_decel_item = option_item_sp(
      title=lambda: tr("Map Trigger Deceleration"),
      param="RedLightAssistMinDecel",
      min_value=20,
      max_value=250,
      value_change_step=10,
      description=lambda: tr("Minimum average model-predicted deceleration over the next 2–3 seconds before a mapped signal can trigger braking. Higher values are more selective."),
      use_float_scaling=True,
      label_callback=lambda value: f"{value / 100.0:.1f} m/s²",
      inline=True,
    )

  @staticmethod
  def _mode_description():
    return get_highlighted_description(
      ui_state.params, "RedLightAssistMode", RED_LIGHT_ASSIST_MODE_DESCRIPTIONS,
    )

  @property
  def items(self):
    return [self.mode_item, self.min_decel_item]

  def update_state(self, has_longitudinal: bool):
    can_change = has_longitudinal and not ui_state.engaged
    self.mode_item.action_item.set_enabled(can_change)
    self.min_decel_item.action_item.set_enabled(can_change)
    try:
      mode = RedLightAssistMode(int(ui_state.params.get("RedLightAssistMode", return_default=True) or 0))
    except (TypeError, ValueError):
      mode = RedLightAssistMode.off
    self.min_decel_item.set_visible(mode in (
      RedLightAssistMode.map_stop, RedLightAssistMode.model_and_map_stop,
    ))

  def show_event(self):
    self.mode_item.show_description(True)
