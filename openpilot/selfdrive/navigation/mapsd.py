
#!/usr/bin/env python3

import json
import platform
import time
import threading
import numpy as np

import openpilot.cereal.messaging as messaging

from msgq.visionipc import VisionIpcServer
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog

from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.renderer import SIZE
from openpilot.selfdrive.navigation.route import RouteTracker

RETRY_SECONDS = 10

class MapRenderWorker:
  """Render map frames asynchronously, isolated from stop-feature processing."""

  def __init__(self, blank_image):
    self.blank_image = blank_image
    self._lock = threading.Lock()
    self._condition = threading.Condition(self._lock)
    self._pending = None
    self._image = blank_image
    self._timestamp = 0
    self._renderer = None
    self._tracker = None
    self._prefetched_revision = -1
    self._retry_at = 0.0
    self._closed = False
    self._thread = threading.Thread(target=self._run, name="mapsd-renderer", daemon=True)
    self._thread.start()

  def submit(self, snapshot):
    # Replace pending work with the newest state; never accumulate old frames.
    with self._condition:
      if not self._closed:
        self._pending = snapshot
        self._condition.notify()

  def get_frame(self):
    with self._lock:
      return self._image, self._timestamp

  def _close_renderer(self):
    if self._renderer is not None:
      try:
        self._renderer.close()
      except Exception:
        cloudlog.exception("mapsd.renderer_close_failed")
    self._renderer = None
    self._tracker = None
    self._prefetched_revision = -1

  def _run(self):
    while True:
      with self._condition:
        while self._pending is None and not self._closed:
          self._condition.wait()
        if self._closed:
          break
        snapshot = self._pending
        self._pending = None

      if time.monotonic() < self._retry_at:
        continue

      route = snapshot["route"]
      if len(route) < 2:
        with self._lock:
          self._image, self._timestamp = self.blank_image, 0
        continue

      try:
        if self._renderer is None:
          from openpilot.selfdrive.navigation.local_map_renderer import LocalMapRenderer
          self._renderer = LocalMapRenderer()
          cloudlog.info(f"mapsd: renderer map directory: {self._renderer.map_root}")

        revision = snapshot["route_revision"]
        if revision != self._prefetched_revision:
          from openpilot.selfdrive.navigation.route import RouteTracker
          self._tracker = RouteTracker(route)
          cloudlog.info("mapsd: renderer prefetching offline map tiles")
          self._renderer.prefetch(route)
          self._prefetched_revision = revision

        # This instance owns its GPS estimator and all render caches.
        position_state = self._renderer.update_vehicle_position(
          snapshot["longitude"], snapshot["latitude"], snapshot["bearing"],
          snapshot["speed_mps"], snapshot["gps_timestamp_ms"],
        )
        if self._tracker is not None:
          snapped_pose = self._tracker.snap(
            position_state["longitude"], position_state["latitude"],
          )
          if snapped_pose is not None and len(snapped_pose) >= 3:
            position_state["longitude"] = float(snapped_pose[0])
            position_state["latitude"] = float(snapped_pose[1])
            position_state["bearing"] = float(snapped_pose[2])

        image, valid = self._renderer.render(
          snapshot["longitude"], snapshot["latitude"], snapshot["bearing"], route,
          speed_mps=snapshot["speed_mps"],
          gps_timestamp_ms=snapshot["gps_timestamp_ms"],
          route_tracker=None, position_state=position_state,
        )
        if valid and image is not None:
          image = np.asarray(image)
          if image.shape == (SIZE, SIZE):
            with self._lock:
              self._image = image
              self._timestamp = snapshot["log_mono_time"]
            continue
          cloudlog.warning(f"mapsd: renderer returned unexpected image shape {image.shape}")

      except Exception:
        cloudlog.exception("mapsd.render_failed")
        self._close_renderer()
        self._retry_at = time.monotonic() + RETRY_SECONDS

    self._close_renderer()

  def close(self):
    with self._condition:
      self._closed = True
      self._pending = None
      self._condition.notify_all()
    self._thread.join(timeout=1.0)


class MapsD:
  def __init__(self):
    self.stop_renderer = None
    self.stop_retry_at = 0.0
    self.renderer_worker = MapRenderWorker(np.zeros((SIZE, SIZE), dtype=np.uint8))
    self.route_revision = 0
    self.route = np.empty((0, 2), dtype=np.float64)
    self.mem_params = Params("/dev/shm/params") if platform.system() != "Darwin" else Params()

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

        self.route_revision += 1

        if len(route) < 2:
          cloudlog.info("mapsd: route unavailable or contains fewer than two valid points")
        else:
          cloudlog.info(f"mapsd: received route with {len(route)} points")

    except Exception:
      # Route data can be temporarily unavailable during startup or updates.
      # Do not crash the map process because of a route message.
      cloudlog.exception("mapsd.route_update_failed")
      self.route = np.empty((0, 2), dtype=np.float64)
      self.route_revision += 1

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
        source,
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
    """Calculate stop controls on the main loop and queue rendering separately."""

    self._update_route(sm)
    gps_data = self._get_gps(sm)
    if gps_data is None:
      self.mem_params.remove("OsmStopFeatures")
      self.mem_params.remove("OsmStopLineDistance")
      return self.renderer_worker.get_frame()

    (
      gps_source, longitude, latitude, bearing, speed_mps,
      gps_timestamp_ms, log_mono_time,
    ) = gps_data

    # Stop-feature processing has its own renderer instance and runs on the
    # main 20 Hz loop. It never waits for raster generation or frame delivery.
    try:
      if self.stop_renderer is None and time.monotonic() >= self.stop_retry_at:
        from openpilot.selfdrive.navigation.local_map_renderer import LocalMapRenderer
        self.stop_renderer = LocalMapRenderer()
        cloudlog.info(f"mapsd: stop-data map directory: {self.stop_renderer.map_root}")

      if self.stop_renderer is not None:
        stop_pose = self.stop_renderer.update_vehicle_position(
          longitude, latitude, bearing, speed_mps, gps_timestamp_ms,
        )
        stop_features = self.stop_renderer.get_upcoming_stop_features(
          stop_pose["longitude"], stop_pose["latitude"], stop_pose["bearing"],
          max_distance_m=250.0, route=self.route,
        )
        self.mem_params.put(
          "OsmStopFeatures",
          json.dumps({"timestamp": time.monotonic(), "features": stop_features}).encode(),
          block=True,
        )
        stop_line_distance = self.stop_renderer.get_stop_line_distance(
          stop_pose["longitude"], stop_pose["latitude"], stop_pose["bearing"],
          max_distance_m=250.0, stop_features=stop_features,
        )
        self.mem_params.put(
          "OsmStopLineDistance", json.dumps(stop_line_distance).encode(), block=True,
        )

    except Exception:
      cloudlog.exception("mapsd.stop_calculation_failed")
      self.mem_params.remove("OsmStopFeatures")
      self.mem_params.remove("OsmStopLineDistance")
      if self.stop_renderer is not None:
        try:
          self.stop_renderer.close()
        except Exception:
          cloudlog.exception("mapsd.stop_renderer_close_failed")
      self.stop_renderer = None
      self.stop_retry_at = time.monotonic() + RETRY_SECONDS

    # Latest-only handoff prevents slow rendering from accumulating stale
    # frames. Its estimator, map caches and failures are isolated from stop data.
    self.renderer_worker.submit({
      "longitude": longitude, "latitude": latitude, "bearing": bearing,
      "speed_mps": speed_mps, "gps_timestamp_ms": gps_timestamp_ms,
      "log_mono_time": log_mono_time, "route": self.route.copy(),
      "route_revision": self.route_revision,
    })

    return self.renderer_worker.get_frame()

  def close(self):
    """Release stop-data and asynchronous renderer resources safely."""
    if self.stop_renderer is not None:
      try:
        self.stop_renderer.close()
      except Exception:
        cloudlog.exception("mapsd.stop_renderer_close_failed")
      self.stop_renderer = None
    if self.renderer_worker is not None:
      self.renderer_worker.close()
      self.renderer_worker = None
    self.mem_params.remove("OsmStopFeatures")
    self.mem_params.remove("OsmStopLineDistance")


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

