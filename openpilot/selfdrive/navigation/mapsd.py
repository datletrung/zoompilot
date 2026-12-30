
#!/usr/bin/env python3

import json
import platform
import threading
import time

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
STOP_FEATURE_QUERY_INTERVAL_SECONDS = 0.2  # planner dead-reckons between samples
STOP_FEATURE_MAX_GPS_AGE_SECONDS = 2.0  # Match LocalMapRenderer.MAX_GPS_PREDICTION_SECONDS

class MapRenderWorker:
  """Render map frames asynchronously, isolated from stop-feature processing."""

  def __init__(self, blank_image):
    self.blank_image = blank_image
    self._lock = threading.Lock()
    self._condition = threading.Condition(self._lock)
    self._pending = None
    self._image = blank_image
    self._timestamp = 0
    self._epoch = 0
    self._gps_active = False
    self._renderer = None
    self._tracker = None
    self._prefetched_revision = -1
    self._retry_at = 0.0
    self._last_diag_log = 0.0
    self._last_success_log = 0.0
    self._closed = False
    self._thread = threading.Thread(target=self._run, name="mapsd-renderer", daemon=True)
    self._thread.start()

  def submit(self, snapshot):
    # Replace pending work with the newest state; never accumulate old frames.
    with self._condition:
      if not self._closed:
        self._gps_active = True
        self._pending = (self._epoch, snapshot)
        self._condition.notify()

  def clear(self):
    with self._condition:
      if not self._gps_active:
        return
      self._gps_active = False
      self._epoch += 1
      self._pending = None
      self._image = self.blank_image
      self._timestamp = 0
      self._condition.notify_all()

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
        epoch, snapshot = self._pending
        self._pending = None

      if time.monotonic() < self._retry_at:
        continue

      route = snapshot["route"]

      try:
        if self._renderer is None:
          from openpilot.selfdrive.navigation.local_map_renderer import LocalMapRenderer
          self._renderer = LocalMapRenderer()
          cloudlog.info(f"mapsd: renderer map directory: {self._renderer.map_root}")

        revision = snapshot["route_revision"]
        if revision != self._prefetched_revision:
          self._tracker = RouteTracker(route) if len(route) >= 2 else None
          if len(route) >= 2:
            cloudlog.info(f"mapsd: renderer prefetching route tiles ({len(route)} route points)")
          else:
            cloudlog.info("mapsd: no navigation route; rendering offline map around GPS position")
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
          stop_overlay_features=snapshot.get("stop_overlay_features", ()),
        )
        if valid and image is not None:
          image = np.asarray(image)
          if image.shape == (SIZE, SIZE):
            with self._condition:
              newer_pending = (
                self._pending is not None
                and self._pending[1]["log_mono_time"] > snapshot["log_mono_time"]
              )
              if epoch == self._epoch and not newer_pending:
                self._image = image
                self._timestamp = snapshot["log_mono_time"]
            now = time.monotonic()
            if now - self._last_success_log >= 10.0:
              self._last_success_log = now
              stats = getattr(self._renderer, "last_render_stats", {})
              cloudlog.info(
                "mapsd: map frame published route_points=%d tiles=%s roads=%s "
                "render_ms=%s gps=(%.6f,%.6f) speed=%.1f",
                len(route), stats.get("tile_count"), stats.get("road_count"),
                round(stats.get("total_ms", 0.0), 1),
                snapshot["longitude"], snapshot["latitude"], snapshot["speed_mps"],
              )
            continue
          cloudlog.warning(f"mapsd: renderer returned unexpected image shape {image.shape}")

        now = time.monotonic()
        if now - self._last_diag_log >= 5.0:
          self._last_diag_log = now
          stats = getattr(self._renderer, "last_render_stats", {}) if self._renderer is not None else {}
          cloudlog.warning(
            "mapsd: renderer produced no valid map frame valid=%s image_none=%s "
            "route_points=%d tiles=%s roads=%s gps=(%.6f,%.6f) bearing=%.1f",
            valid, image is None, len(route), stats.get("tile_count"),
            stats.get("road_count"), snapshot["longitude"], snapshot["latitude"],
            snapshot["bearing"],
          )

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


def _advance_stop_feature_distances(features, speed_mps, elapsed_seconds):
  """Advance each mapped feature from query time to the time it is published."""
  try:
    speed = max(0.0, float(speed_mps))
    elapsed = max(0.0, float(elapsed_seconds))
  except (TypeError, ValueError, OverflowError):
    return [dict(feature) for feature in features or []]
  if not np.isfinite(speed) or not np.isfinite(elapsed):
    return [dict(feature) for feature in features or []]

  travelled = speed * elapsed
  advanced = []
  for feature in features or []:
    item = dict(feature)
    try:
      distance = float(item.get("distance_m"))
      if np.isfinite(distance):
        # Keep negative values: they tell the target tracker the feature was passed.
        item["distance_m"] = distance - travelled
    except (TypeError, ValueError, OverflowError):
      pass
    advanced.append(item)
  return advanced


class StopFeatureWorker:
  """Offload OSM approach matching from mapsd's 20 Hz map-frame loop."""

  def __init__(self, mem_params):
    self.mem_params = mem_params
    self._condition = threading.Condition()
    self._pending = None
    self._epoch = 0
    self._gps_active = False
    self._closed = False
    self._renderer = None
    self._retry_at = 0.0
    self._last_query_log = time.monotonic()
    self._query_durations = []
    self._thread = threading.Thread(target=self._run, name="mapsd-stop-features", daemon=True)
    self._thread.start()

  def submit(self, snapshot):
    # Latest-only queue: slow processing never creates a backlog of old GPS poses.
    with self._condition:
      if not self._closed:
        self._gps_active = True
        self._pending = (self._epoch, snapshot)
        self._condition.notify()

  def clear(self):
    # Invalidate in-flight results before clearing Params, so an older GPS
    # snapshot cannot republish a stop target after GPS becomes unavailable.
    with self._condition:
      if not self._gps_active:
        return
      self._gps_active = False
      self._epoch += 1
      self._pending = None
      self._condition.notify_all()
      self.mem_params.remove("OsmStopFeatures")
      self.mem_params.remove("OsmStopLineDistance")

  def _close_renderer(self):
    if self._renderer is not None:
      try:
        self._renderer.close()
      except Exception:
        cloudlog.exception("mapsd.stop_renderer_close_failed")
    self._renderer = None

  def _publish(self, epoch, features, overlay_features, target):
    with self._condition:
      if self._closed or epoch != self._epoch:
        return
      published_at = time.monotonic()
      try:
        current_status = json.loads(self.mem_params.get("OsmStopMapStatus") or b"{}")
      except (TypeError, ValueError):
        current_status = {}
      if current_status.get("state") != "ready":
        self.mem_params.put("OsmStopMapStatus", json.dumps({
          "state": "ready", "timestamp": published_at,
        }).encode(), block=True)
      self.mem_params.put(
        "OsmStopFeatures",
        json.dumps({
          "timestamp": published_at,
          "features": features,
          "overlay_features": overlay_features,
        }).encode(),
        block=True,
      )
      if target is not None and target.get("valid", False):
        target = dict(target)
        target["timestamp"] = published_at
        self.mem_params.put("OsmStopLineDistance", json.dumps(target).encode(), block=True)
      else:
        self.mem_params.remove("OsmStopLineDistance")

  def _run(self):
    next_query_at = 0.0
    while True:
      with self._condition:
        while self._pending is None and not self._closed:
          self._condition.wait()
        if self._closed:
          break
        wait_seconds = next_query_at - time.monotonic()
        if wait_seconds > 0.0:
          self._condition.wait(timeout=wait_seconds)
          continue
        epoch, snapshot = self._pending
        self._pending = None

      if time.monotonic() < self._retry_at:
        continue

      query_started = time.monotonic()
      try:
        if self._renderer is None:
          from openpilot.selfdrive.navigation.local_map_renderer import LocalMapRenderer
          self._renderer = LocalMapRenderer(use_stop_index=True)
          cloudlog.info(f"mapsd: stop-data map directory: {self._renderer.map_root}")

        # Start with GPS-age compensation only. The measured query/processing
        # time below advances every result to its publication instant.
        stop_pose = self._renderer.update_vehicle_position(
          snapshot["longitude"], snapshot["latitude"], snapshot["bearing"],
          snapshot["speed_mps"], snapshot["gps_timestamp_ms"],
          prediction_lead_seconds=0.0,
        )
        features, overlay_features = self._renderer.get_stop_feature_data(
          stop_pose["longitude"], stop_pose["latitude"], stop_pose["bearing"],
          max_distance_m=250.0, route=snapshot["route"],
        )

        features_ready_at = time.monotonic()
        query_elapsed = max(0.0, features_ready_at - query_started)
        features = _advance_stop_feature_distances(
          features, stop_pose["speed_mps"], query_elapsed,
        )
        overlay_features = _advance_stop_feature_distances(
          overlay_features, stop_pose["speed_mps"], query_elapsed,
        )
        target = self._renderer.get_stop_line_distance(
          stop_pose["longitude"], stop_pose["latitude"], stop_pose["bearing"],
          max_distance_m=250.0, stop_features=features,
        )

        # Account for the small cost of target selection and serialization setup
        # separately; features above already represent features_ready_at.
        if target is not None and target.get("valid", False):
          extra_elapsed = max(0.0, time.monotonic() - features_ready_at)
          try:
            target["distance_m"] = float(target["distance_m"]) - (
              max(0.0, float(stop_pose["speed_mps"])) * extra_elapsed
            )
          except (TypeError, ValueError, OverflowError):
            pass

        self._publish(epoch, features, overlay_features, target)
        finished_at = time.monotonic()
        duration = max(0.0, finished_at - query_started)
        self._query_durations.append(duration)
        if len(self._query_durations) > 50:
          self._query_durations.pop(0)
        if finished_at - self._last_query_log >= 5.0:
          self._last_query_log = finished_at
          average_ms = 1000.0 * sum(self._query_durations) / max(1, len(self._query_durations))
          maximum_ms = 1000.0 * max(self._query_durations, default=0.0)
          target_distance = (
            float(target["distance_m"])
            if target is not None and target.get("valid", False) else None
          )
          cloudlog.info(
            f"mapsd stop query: last={duration * 1000.0:.1f}ms "
            f"avg={average_ms:.1f}ms max={maximum_ms:.1f}ms "
            f"distance_prediction={query_elapsed * 1000.0:.1f}ms "
            f"features={len(features)} target_distance_m={target_distance} "
            f"route_points={len(snapshot['route'])}"
          )
        next_query_at = time.monotonic() + STOP_FEATURE_QUERY_INTERVAL_SECONDS

      except Exception:
        cloudlog.exception("mapsd.stop_calculation_failed")
        with self._condition:
          still_current = epoch == self._epoch and not self._closed
        if still_current:
          self.mem_params.put("OsmStopMapStatus", json.dumps({
            "state": "loading_osm", "timestamp": time.monotonic(),
          }).encode(), block=True)
          self.mem_params.remove("OsmStopFeatures")
          self.mem_params.remove("OsmStopLineDistance")
        self._close_renderer()
        self._retry_at = time.monotonic() + RETRY_SECONDS
        next_query_at = self._retry_at

    self._close_renderer()

  def close(self):
    with self._condition:
      self._closed = True
      self._pending = None
      self._condition.notify_all()
    self._thread.join(timeout=2.0)
    self.mem_params.remove("OsmStopFeatures")
    self.mem_params.remove("OsmStopLineDistance")


class MapsD:
  def __init__(self):
    self.renderer_worker = MapRenderWorker(np.zeros((SIZE, SIZE), dtype=np.uint8))
    self.route_revision = 0
    self.route = np.empty((0, 2), dtype=np.float64)
    self.mem_params = Params("/dev/shm/params") if platform.system() != "Darwin" else Params()
    self.stop_worker = StopFeatureWorker(self.mem_params)
    self._last_gps_diag_log = 0.0
    self._last_gps_success_log = 0.0
    self._gps_status = "not checked"
    self.mem_params.put("OsmStopMapStatus", json.dumps({
      "state": "waiting_gps", "timestamp": time.monotonic(),
    }).encode(), block=True)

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
    def unavailable(reason):
      self._gps_status = reason
      return None

    try:
      source = latest_gps_source(sm)

      if source is None:
        return unavailable("no GPS source has published")

      gps = sm[source]

      longitude = self._get_float(gps.longitude)
      latitude = self._get_float(gps.latitude)
      bearing = self._get_float(gps.bearingDeg)
      speed_mps = self._get_float(gps.speed)
      gps_timestamp_ms = gps.unixTimestampMillis

      if longitude is None or latitude is None:
        return unavailable(f"{source} has invalid coordinates")

      if not (-180.0 <= longitude <= 180.0):
        return unavailable(f"{source} longitude out of range: {longitude}")

      if not (-90.0 <= latitude <= 90.0):
        return unavailable(f"{source} latitude out of range: {latitude}")

      if bearing is None or speed_mps is None:
        return unavailable(f"{source} bearing or speed is invalid")

      try:
        gps_timestamp_ms = int(gps_timestamp_ms)
      except (TypeError, ValueError, OverflowError):
        return unavailable(f"{source} GPS timestamp is invalid")

      if gps_timestamp_ms <= 0:
        return unavailable(f"{source} GPS timestamp is not positive")
      # TEMPORARY REPLAY BYPASS:
      # unixTimestampMillis is from the recorded log, so comparing it with
      # the replay host's wall clock incorrectly rejects historical GPS fixes.
      # Restore a replay-aware freshness check before using this in live driving.
      gps_age = None

      # Validate the messaging timestamp separately. This is a monotonic
      # timestamp used for VisionIPC synchronization, not GPS age prediction.
      try:
        log_mono_time = int(sm.logMonoTime[source])
      except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return unavailable(f"{source} messaging monotonic timestamp is unavailable")

      if log_mono_time <= 0:
        return unavailable(f"{source} messaging monotonic timestamp is not positive")

      self._gps_status = f"{source} valid (GPS age check temporarily bypassed)"
      return (
        source,
        longitude,
        latitude,
        bearing,
        max(0.0, speed_mps),
        gps_timestamp_ms,
        log_mono_time,
      )

    except Exception as e:
      # GPS services may not have published their first message yet.
      return unavailable(f"GPS validation raised {type(e).__name__}: {e}")

  def _get_stop_overlay_features(self, speed_mps):
    """Read already-computed signal markers; never query SQLite from rendering."""
    raw = self.mem_params.get("OsmStopFeatures")
    if not raw:
      return []
    try:
      payload = json.loads(raw)
      age = time.monotonic() - float(payload.get("timestamp", 0.0))
      if age < 0.0 or age > 1.5:
        return []
      markers = payload.get("overlay_features", [])
      if not isinstance(markers, list):
        return []
      return _advance_stop_feature_distances(markers, speed_mps, age)
    except (TypeError, ValueError, AttributeError):
      return []

  def update(self, sm) -> tuple[np.ndarray, int]:
    """Queue stop-feature matching and map rendering without blocking on either."""

    self._update_route(sm)
    gps_data = self._get_gps(sm)
    if gps_data is None:
      now = time.monotonic()
      if now - self._last_gps_diag_log >= 5.0:
        self._last_gps_diag_log = now
        cloudlog.warning(
          "mapsd: no usable GPS; clearing map and stop overlay: %s route_points=%d",
          self._gps_status, len(self.route),
        )
      self.mem_params.put("OsmStopMapStatus", json.dumps({
        "state": "waiting_gps", "timestamp": now,
      }).encode(), block=True)
      self.stop_worker.clear()
      self.renderer_worker.clear()
      return self.renderer_worker.get_frame()

    (
      gps_source, longitude, latitude, bearing, speed_mps,
      gps_timestamp_ms, log_mono_time,
    ) = gps_data
    now = time.monotonic()
    if now - self._last_gps_success_log >= 10.0:
      self._last_gps_success_log = now
      cloudlog.info(
        "mapsd: GPS active source=%s status=%s route_points=%d "
        "position=(%.6f,%.6f) bearing=%.1f speed=%.1f",
        gps_source, self._gps_status, len(self.route), longitude, latitude,
        bearing, speed_mps,
      )

    # Show the loading indicator until the first successful OSM stop-data query.
    # The worker changes this to ready after its database-backed lookup completes.
    current_status = self.mem_params.get("OsmStopMapStatus")
    try:
      status_payload = json.loads(current_status) if current_status else {}
    except (TypeError, ValueError):
      status_payload = {}
    if status_payload.get("state") != "ready":
      self.mem_params.put("OsmStopMapStatus", json.dumps({
        "state": "loading_osm", "timestamp": now,
      }).encode(), block=True)

    # Stop-feature lookup runs independently; expensive road projection never
    # blocks this 20 Hz map-frame loop.
    self.stop_worker.submit({
      "longitude": longitude, "latitude": latitude, "bearing": bearing,
      "speed_mps": speed_mps, "gps_timestamp_ms": gps_timestamp_ms,
      "route": self.route.copy(),
    })

    # Latest-only handoff prevents slow rendering from accumulating stale
    # frames. Its estimator, map caches and failures are isolated from stop data.
    self.renderer_worker.submit({
      "longitude": longitude, "latitude": latitude, "bearing": bearing,
      "speed_mps": speed_mps, "gps_timestamp_ms": gps_timestamp_ms,
      "log_mono_time": log_mono_time, "route": self.route.copy(),
      "route_revision": self.route_revision,
      "stop_overlay_features": self._get_stop_overlay_features(speed_mps),
    })

    return self.renderer_worker.get_frame()

  def close(self):
    """Release map rendering and stop-feature worker resources."""
    if self.stop_worker is not None:
      self.stop_worker.close()
      self.stop_worker = None
    if self.renderer_worker is not None:
      self.renderer_worker.close()
      self.renderer_worker = None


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

