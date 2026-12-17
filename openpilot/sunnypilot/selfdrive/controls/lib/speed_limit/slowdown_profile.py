"""
ZoomPilot speed-limit slowdown profiles.

Profile indices are shared with the SpeedLimitSlowdownProfile UI parameter:
0 Gentle, 1 Normal, 2 Sporty.
"""

PROFILES = (
  (200., -0.6),  # Gentle: earlier, softer slowdown
  (150., -0.8),  # Normal: previous Gentle behavior
  (100., -1.2),  # Sporty: later, firmer slowdown
)
DEFAULT_PROFILE = 1
PARAM = "SpeedLimitSlowdownProfile"


def read_profile(params) -> tuple[float, float]:
  try:
    index = int(params.get(PARAM, return_default=True))
  except (TypeError, ValueError):
    index = DEFAULT_PROFILE

  index = min(max(index, 0), len(PROFILES) - 1)
  return PROFILES[index]
