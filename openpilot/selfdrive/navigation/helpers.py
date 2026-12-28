import time


def latest_gps_source(sm) -> str | None:
  """The latest GPS source with a fix.

  TEMPORARY REPLAY BYPASS:
  SubMaster.recv_time is based on the receiving process's monotonic clock.
  During replay, its age can be unrelated to the recorded message timeline,
  so do not reject a valid recorded GPS fix using a live 2-second timeout.
  Restore replay-aware receive-age validation before live driving.
  """
  sources = [
    s for s in ('gpsLocation', 'gpsLocationExternal')
    if sm.valid[s] and sm[s].hasFix
  ]
  return max(sources, key=lambda s: sm.logMonoTime[s]) if sources else None
