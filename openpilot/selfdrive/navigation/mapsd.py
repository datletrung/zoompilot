
#!/usr/bin/env python3

import time
import numpy as np

import openpilot.cereal.messaging as messaging

from msgq.visionipc import VisionIpcServer
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog

from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.renderer import SIZE
from openpilot.selfdrive.navigation.route import RouteTracker

RETRY_SECONDS = 10


class MapsD:
  def __init__(self):
    self.renderer = None
    self.tracker = None

    self.route = np.empty((0, 2), dtype=np.float64)

    self.prefetched = False
    self.retry_at = 0.0

  def update(self, sm) -> tuple[np.ndarray, int]:
    """
    Render the latest route and GPS position using local offline map data.

    Returns:
      - Grayscale map image and GPS timestamp when rendering succeeds.
      - Black image and timestamp zero when rendering is unavailable.
    """

    # ------------------------------------------------------------
    # Update route
    # ------------------------------------------------------------

    if sm.updated['navRoute']:
      route = np.array(
        [
          (c.longitude, c.latitude)
          for c in sm['navRoute'].coordinates
        ],
        dtype=np.float64,
      ).reshape((-1, 2))

      if not np.array_equal(route, self.route):
        self.route = route

        self.tracker = (
          RouteTracker(route)
          if len(route) >= 2
          else None
        )

        # A new route needs a new tile prefetch.
        self.prefetched = False

    now = time.monotonic()

    source = latest_gps_source(sm)

    # ------------------------------------------------------------
    # No valid route
    # ------------------------------------------------------------

    if self.tracker is None:
      return np.zeros((SIZE, SIZE), dtype=np.uint8), 0

    # ------------------------------------------------------------
    # Retry cooldown
    # ------------------------------------------------------------

    if now < self.retry_at:
      return np.zeros((SIZE, SIZE), dtype=np.uint8), 0

    try:
      # ----------------------------------------------------------
      # Initialize local renderer
      # ----------------------------------------------------------

      if self.renderer is None:
        cloudlog.info("mapsd: initializing local offline map renderer")

        # Import the optional offline-rendering stack only when a route is
        # available. mapsd must still start and publish empty frames on cars
        # without the local map dependencies or offline map archive.
        from openpilot.selfdrive.navigation.local_map_renderer import LocalMapRenderer

        self.renderer = LocalMapRenderer()

        cloudlog.info(
          f"mapsd: local map directory: {self.renderer.map_root}"
        )

      # ----------------------------------------------------------
      # Prefetch route area
      # ----------------------------------------------------------

      if not self.prefetched:
        cloudlog.info("mapsd: prefetching offline map tiles")

        self.renderer.prefetch(self.route)

        self.prefetched = True

        cloudlog.info("mapsd: offline map prefetch completed")

      # ----------------------------------------------------------
      # GPS position
      # ----------------------------------------------------------

      if source is None:
        return np.zeros((SIZE, SIZE), dtype=np.uint8), 0

      gps = sm[source]

      # Snap GPS position to the navigation route.
      pose = self.tracker.snap(
        gps.longitude,
        gps.latitude,
      )

      # ----------------------------------------------------------
      # Render map
      # ----------------------------------------------------------

      image, valid = self.renderer.render(
        *pose,
        self.route,
      )

      if valid:
        return image, sm.logMonoTime[source]

      return np.zeros((SIZE, SIZE), dtype=np.uint8), 0

    except Exception:
      cloudlog.exception("mapsd.render_failed")

      self.close()

      self.retry_at = now + RETRY_SECONDS

      return np.zeros((SIZE, SIZE), dtype=np.uint8), 0

  def close(self):
    if self.renderer is not None:
      try:
        self.renderer.close()
      except Exception:
        cloudlog.exception("mapsd.renderer_close_failed")

    self.renderer = None
    self.prefetched = False


def main():
  rk = Ratekeeper(20.0)

  sm = messaging.SubMaster([
    'gpsLocation',
    'gpsLocationExternal',
    'navRoute',
  ])

  server = VisionIpcServer('mapsd')

  server.create_buffers_with_sizes(
    VisionStreamType.VISION_STREAM_MAP,
    4,
    SIZE, SIZE, SIZE * SIZE,
    SIZE, SIZE * SIZE,
  )

  server.start_listener()

  mapsd = MapsD()

  try:
    while True:
      sm.update(0)

      image, timestamp = mapsd.update(sm)

      server.send(
        VisionStreamType.VISION_STREAM_MAP,
        image.tobytes(),
        rk.frame,
        timestamp,
        time.monotonic_ns(),
      )

      rk.keep_time()

  finally:
    mapsd.close()


if __name__ == "__main__":
  main()

