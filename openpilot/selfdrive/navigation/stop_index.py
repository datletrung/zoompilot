"""Prebuilt index for stop-line / traffic-signal lookup.

The offroad builder decodes each map tile once and keeps only signals, stop lines and
the roads near them, bucketed in small grid cells. mapsd then reads a handful of
cells instead of decoding and searching whole 0.25 degree tiles.
"""
import json
import math
import os
import sqlite3
import time
import zlib
from collections import defaultdict
from pathlib import Path

import capnp

from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.stop_path import annotate_road_topology, project_stop_features_on_roads

VERSION = 3  # persist shared-node intersection topology for off-way signal association
CELL = 0.005          # degrees, about 550 m north-south
KEEP_RADIUS = 2       # roads are kept this many cells around a signal / stop line
NON_DRIVABLE = {"footway", "path", "cycleway", "steps", "pedestrian", "bridleway",
                "construction", "proposed", "platform"}


def default_map_root():
  return Path(os.environ.get("ZOOMPILOT_OFFLINE_MAP_DIR") or Path(Paths.mapd_root()) / "offline")


def index_root(map_root):
  return map_root.parent / (map_root.name + "_stop_index")


def _stamp(source):
  stat = source.stat()
  return f"{VERSION}:{stat.st_size}:{stat.st_mtime_ns}"


def _cell(longitude, latitude):
  return math.floor(longitude / CELL), math.floor(latitude / CELL)


def _cells_between(lon0, lat0, lon1, lat1):
  (i0, j0), (i1, j1) = _cell(lon0, lat0), _cell(lon1, lat1)
  return ((i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1))


def _is_current(database, stamp):
  if not database.is_file():
    return False
  try:
    connection = sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)
    try:
      return connection.execute("SELECT stamp FROM meta").fetchone() == (stamp,)
    finally:
      connection.close()
  except sqlite3.Error:
    return False


def _decode(schema, source):
  """Same road and feature filters as LocalMapRenderer._load_tile, without drawing work."""
  offline = schema.Offline.from_bytes_packed(source.read_bytes(), traversal_limit_in_words=2**62)
  # Keep every node ID at a rounded coordinate. OSM can contain distinct
  # nodes at the same location; collapsing this to one ID loses way membership.
  node_ids = defaultdict(list)
  for node in offline.nodes:
    node_ids[(round(node.longitude, 7), round(node.latitude, 7))].append(int(node.id))
  roads, features = [], []

  for way in offline.ways:
    if len(way.nodes) < 2:
      continue
    try:
      tags = json.loads(str(way.metadata)).get("tags", {}) if way.metadata else {}
    except (TypeError, ValueError, AttributeError):
      continue
    stop_line = tags.get("road_marking") == "stop_line"
    highway = tags.get("highway")
    drivable = bool(highway) and highway not in NON_DRIVABLE
    if not (stop_line or drivable):
      continue
    coordinates = [(n.longitude, n.latitude) for n in way.nodes]
    if not all(-180 <= x <= 180 and -90 <= y <= 90 for x, y in coordinates):
      continue
    longitudes, latitudes = zip(*coordinates, strict=True)
    if stop_line:
      features.append({"kind": "stop_line", "id": int(way.id), "tags": tags, "coordinates": coordinates,
                       "longitude": sum(longitudes) / len(longitudes), "latitude": sum(latitudes) / len(latitudes)})
    if drivable:
      roads.append({"seq": len(roads), "id": int(way.id), "highway": highway, "tags": tags,
                    "node_ids": [node_ids.get((round(x, 7), round(y, 7)), []) for x, y in coordinates],
                    "coordinates": coordinates,
                    "bbox": (min(longitudes), min(latitudes), max(longitudes), max(latitudes))})

  for node in offline.nodes:
    try:
      tags = json.loads(str(node.tags)) if node.tags else {}
    except (TypeError, ValueError):
      continue
    if tags.get("highway") == "traffic_signals":
      features.append({"kind": "traffic_signals", "id": int(node.id), "tags": tags,
                       "longitude": node.longitude, "latitude": node.latitude,
                       "coordinates": [(node.longitude, node.latitude)]})
  annotate_road_topology(roads, features)
  return roads, features


def build_tile(schema, source, database):
  stamp = _stamp(source)
  roads, features = _decode(schema, source)
  south, west, north, east = (float(v) for v in source.name.split("_"))

  cells = defaultdict(lambda: ([], []))
  active = set()
  for feature in features:
    i, j = _cell(feature["longitude"], feature["latitude"])
    cells[i, j][1].append(feature)
    active.update((i + di, j + dj) for di in range(-KEEP_RADIUS, KEEP_RADIUS + 1)
                  for dj in range(-KEEP_RADIUS, KEEP_RADIUS + 1))

  # A signal just across the border lives in the neighbouring tile, so keep every road near the edge.
  margin = KEEP_RADIUS * CELL
  def near_edge(i, j):
    x, y = i * CELL, j * CELL
    return not (west + margin <= x <= east - margin - CELL and south + margin <= y <= north - margin - CELL)

  for road in roads:
    touched = set()
    for (x0, y0), (x1, y1) in zip(road["coordinates"], road["coordinates"][1:], strict=False):
      touched.update(_cells_between(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
    for key in touched:
      if key in active or near_edge(*key):
        cells[key][0].append(road)

  database.parent.mkdir(parents=True, exist_ok=True)
  temporary = database.with_suffix(".tmp")
  temporary.unlink(missing_ok=True)
  connection = sqlite3.connect(temporary)
  try:
    connection.execute("CREATE TABLE meta (stamp TEXT)")
    connection.execute("CREATE TABLE cells (i INTEGER, j INTEGER, data BLOB, PRIMARY KEY (i, j))")
    connection.execute("INSERT INTO meta VALUES (?)", (stamp,))
    connection.executemany("INSERT INTO cells VALUES (?, ?, ?)",
                           ((i, j, zlib.compress(json.dumps(data, separators=(",", ":")).encode(), 1)) for (i, j), data in cells.items()))
    connection.commit()
  finally:
    connection.close()
  os.replace(temporary, database)


def build_all(map_root, should_continue=None, progress=False):
  """Build every missing or stale tile index once, optionally aborting between tiles."""
  if not map_root.is_dir():
    if progress:
      print(f"stop_index: map directory does not exist: {map_root}", flush=True)
    return 0
  if should_continue is None:
    should_continue = lambda: True

  sources = [p for p in sorted(map_root.glob("*/*/*")) if len(p.name.split("_")) == 4]
  total = len(sources)
  schema = capnp.load(str(Path(__file__).with_name("local_map.capnp")))
  built = skipped = failed = 0
  completed = True
  if progress:
    print(f"stop_index: scanning {total} map tiles in {map_root}", flush=True)

  for position, source in enumerate(sources, 1):
    if not should_continue():
      completed = False
      message = f"stop_index: offroad build interrupted at {position - 1}/{total}; remaining tiles deferred"
      cloudlog.warning(message)
      if progress:
        print(message, flush=True)
      break

    database = index_root(map_root) / source.relative_to(map_root).with_name(source.name + ".db")
    try:
      if _is_current(database, _stamp(source)):
        skipped += 1
      else:
        build_tile(schema, source, database)
        built += 1
    except Exception:
      failed += 1
      cloudlog.exception("stop_index.build_failed")
      if progress:
        print(f"stop_index: FAILED {position}/{total}: {source.name}", flush=True)

    if progress and (position == 1 or position % 10 == 0 or position == total):
      print(
        f"stop_index: {position}/{total} tiles checked; "
        f"built={built}, current={skipped}, failed={failed}",
        flush=True,
      )

  # Only prune orphaned indexes after a complete pass. Never clean up after an
  # onroad transition, when this build may have been interrupted.
  if completed and should_continue():
    removed = 0
    for database in index_root(map_root).glob("*/*/*.db"):
      if not (map_root / database.relative_to(index_root(map_root)).with_name(database.name[:-3])).is_file():
        database.unlink(missing_ok=True)
        removed += 1
    if progress and removed:
      print(f"stop_index: removed {removed} obsolete index databases", flush=True)

  if progress:
    status = "complete" if completed and should_continue() else "interrupted"
    print(
      f"stop_index: {status}; total={total}, built={built}, "
      f"already_current={skipped}, failed={failed}",
      flush=True,
    )
  return built


class StopIndex:
  def __init__(self, map_root):
    self.map_root = Path(map_root)
    self._key = None
    self._data = ([], [])
    self._warned = set()
    self._missing_sources = ()

  def _load(self, tiles, longitude, latitude, half_m):
    half_lat = (half_m + 200.0) / 111320.0
    half_lon = (half_m + 200.0) / max(111320.0 * abs(math.cos(math.radians(latitude))), 1000.0)
    i0, j0 = _cell(longitude - half_lon, latitude - half_lat)
    i1, j1 = _cell(longitude + half_lon, latitude + half_lat)

    available = []
    missing_sources = []
    for source in tiles:
      if not source.is_file():
        continue
      database = index_root(self.map_root) / source.relative_to(self.map_root).with_name(source.name + ".db")
      stamp = _stamp(source)
      if _is_current(database, stamp):
        available.append((database, stamp))
      else:
        missing_sources.append(source)
        if source not in self._warned:
          self._warned.add(source)
          cloudlog.warning(f"stop_index: no current index for {source.name}, using source tile fallback")

    self._missing_sources = tuple(missing_sources)
    key = (tuple(available), i0, j0, i1, j1)
    if key == self._key:
      return self._data

    roads, features = {}, {}
    for database, _ in available:
      connection = sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)
      try:
        rows = connection.execute("SELECT data FROM cells WHERE i BETWEEN ? AND ? AND j BETWEEN ? AND ?",
                                  (i0, i1, j0, j1)).fetchall()
      finally:
        connection.close()
      decoded = [json.loads(zlib.decompress(row[0])) for row in rows]
      # Keep source order so ties between roads resolve the same way as before.
      for road in sorted((r for cell_roads, _ in decoded for r in cell_roads), key=lambda r: r["seq"]):
        roads.setdefault(road["id"], road)
      for _, cell_features in decoded:
        for feature in cell_features:
          features.setdefault((feature["kind"], feature["id"]), feature)

    road_items = list(roads.values())
    feature_items = list(features.values())
    # Recompute after combining adjacent tiles so junctions crossing tile
    # boundaries retain their connected-way relationships.
    annotate_road_topology(road_items, feature_items)
    self._key, self._data = key, (road_items, feature_items)
    return self._data

  def query(self, tiles, longitude, latitude, bearing, max_distance_m=250.0, route=None):
    roads, features = self._load(tiles, longitude, latitude, max_distance_m)
    matches = project_stop_features_on_roads(roads, features, longitude, latitude, bearing,
                                             max_distance_m=max_distance_m, route=route)
    return matches if matches is not None else []


def main():
  """One-shot index build; on-device execution is strictly offroad-only."""
  try:
    os.nice(19)
  except (AttributeError, OSError):
    pass

  params = Params()

  # A desktop/WSL run is a separate offline maintenance environment. On comma,
  # the manager's IsOffroad state is mandatory and is rechecked between tiles.
  def is_safe_to_build():
    return PC or params.get_bool("IsOffroad")

  if not is_safe_to_build():
    message = "stop_index: REFUSED — device is not confirmed offroad"
    print(message, flush=True)
    cloudlog.warning(message)
    return

  started = time.monotonic()
  map_root = default_map_root()
  print(f"stop_index: starting one-shot build (offroad/desktop); map_root={map_root}", flush=True)
  built = build_all(map_root, should_continue=is_safe_to_build, progress=True)
  elapsed = time.monotonic() - started
  if is_safe_to_build():
    message = f"stop_index: finished; newly_built={built}; elapsed={elapsed:.1f}s"
  else:
    message = f"stop_index: STOPPED after onroad transition; newly_built={built}; elapsed={elapsed:.1f}s"
  print(message, flush=True)
  cloudlog.info(message)


if __name__ == "__main__":
  main()
