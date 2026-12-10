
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

    self.blank_image = np.zeros((SIZE, SIZE), dtype=np.uint8)

  def _blank(self):
    """Return a blank frame when map rendering is unavailable."""
    return self.blank_image, 0

  @staticmethod
  def _get_float(value, default=None):
    """Safely convert a value to a finite float."""
    try:
      result = float(value)
      return result if np.isfinite(result) else default
    except (TypeError, ValueError, OverflowError):
      return default

  def _update_route(self, sm):
    """Update the route without allowing unavailable route data to crash mapsd."""
    try:
      if 'navRoute' not in sm.updated or not sm.updated['navRoute']:
        return

      route_msg = sm['navRoute']
      coordinates = route_msg.coordinates

      if coordinates is None:
        route = np.empty((0, 2), dtype=np.float64)
      else:
        points = []

        for coordinate in coordinates:
          longitude = self._get_float(coordinate.longitude)
          latitude = self._get_float(coordinate.latitude)

          if longitude is None or latitude is None:
            continue

          if not (-180.0 <= longitude <= 180.0):
            continue

          if not (-90.0 <= latitude <= 90.0):
            continue

          points.append((longitude, latitude))

        route = np.asarray(points, dtype=np.float64).reshape((-1, 2))

      if not np.array_equal(route, self.route):
        self.route = route

        try:
          self.tracker = RouteTracker(route) if len(route) >= 2 else None
        except Exception:
          cloudlog.exception("mapsd.route_tracker_init_failed")
          self.tracker = None

        self.prefetched = False

        if self.tracker is None:
          cloudlog.info("mapsd: route unavailable or contains fewer than two valid points")
        else:
          cloudlog.info(f"mapsd: received route with {len(route)} points")

    except Exception:
      # Route data can be temporarily unavailable during startup or updates.
      # Do not crash the map process because of a route message.
      cloudlog.exception("mapsd.route_update_failed")
      self.tracker = None
      self.prefetched = False

  def _get_gps(self, sm):
    """Get a usable GPS fix, or return None if GPS is not ready."""
    try:
      source = latest_gps_source(sm)

      if source is None:
        return None

      gps = sm[source]

      longitude = self._get_float(gps.longitude)
      latitude = self._get_float(gps.latitude)
      bearing = self._get_float(gps.bearingDeg)
      speed_mps = self._get_float(gps.speed)
      gps_timestamp_ms = gps.unixTimestampMillis

      if longitude is None or latitude is None:
        return None

      if not (-180.0 <= longitude <= 180.0):
        return None

      if not (-90.0 <= latitude <= 90.0):
        return None

      if bearing is None or speed_mps is None:
        return None

      try:
        gps_timestamp_ms = int(gps_timestamp_ms)
      except (TypeError, ValueError, OverflowError):
        return None

      if gps_timestamp_ms <= 0:
        return None

      # Validate the messaging timestamp separately. This is a monotonic
      # timestamp used for VisionIPC synchronization, not GPS age prediction.
      try:
        log_mono_time = int(sm.logMonoTime[source])
      except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return None

      if log_mono_time <= 0:
        return None

      return (
        longitude,
        latitude,
        bearing,
        max(0.0, speed_mps),
        gps_timestamp_ms,
        log_mono_time,
      )

    except Exception:
      # GPS services may not have published their first message yet.
      return None

  def update(self, sm) -> tuple[np.ndarray, int]:
    """Render the latest route and GPS position using local offline map data.

    Returns:
      - Grayscale map image and GPS message monotonic timestamp on success.
      - Black image and timestamp zero when rendering is unavailable.

    gps.unixTimestampMillis is passed separately to the renderer for GPS-age
    prediction. sm.logMonoTime[source] remains the VisionIPC frame timestamp.
    """

    # -----------------------------------------------------------------------
    # Update route
    # -----------------------------------------------------------------------

    self._update_route(sm)

    # -----------------------------------------------------------------------
    # Check route and GPS availability
    # -----------------------------------------------------------------------

    if self.tracker is None or len(self.route) < 2:
      return self._blank()

    gps_data = self._get_gps(sm)

    if gps_data is None:
      return self._blank()

    if time.monotonic() < self.retry_at:
      return self._blank()

    (
      longitude,
      latitude,
      bearing,
      speed_mps,
      gps_timestamp_ms,
      log_mono_time,
    ) = gps_data

    try:
      # ---------------------------------------------------------------------
      # Initialize local renderer
      # ---------------------------------------------------------------------

      if self.renderer is None:
        cloudlog.info("mapsd: initializing local offline map renderer")

        from openpilot.selfdrive.navigation.local_map_renderer import LocalMapRenderer

        self.renderer = LocalMapRenderer()

        cloudlog.info(
          f"mapsd: local map directory: {self.renderer.map_root}"
        )

      # ---------------------------------------------------------------------
      # Prefetch route area
      # ---------------------------------------------------------------------

      if not self.prefetched:
        cloudlog.info("mapsd: prefetching offline map tiles")

        self.renderer.prefetch(self.route)

        self.prefetched = True

        cloudlog.info("mapsd: offline map prefetch completed")

      # ---------------------------------------------------------------------
      # Render
      # ---------------------------------------------------------------------

      image, valid = self.renderer.render(
        longitude,
        latitude,
        bearing,
        self.route,
        speed_mps=speed_mps,
        gps_timestamp_ms=gps_timestamp_ms,
        route_tracker=self.tracker,
      )

      if valid and image is not None:
        image = np.asarray(image)

        if image.shape == (SIZE, SIZE):
          return image, log_mono_time

        cloudlog.warning(
          f"mapsd: renderer returned unexpected image shape {image.shape}"
        )

      return self._blank()

    except Exception:
      cloudlog.exception("mapsd.render_failed")

      self.close()
      self.retry_at = time.monotonic() + RETRY_SECONDS

      return self._blank()

  def close(self):
    """Release renderer resources safely."""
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

