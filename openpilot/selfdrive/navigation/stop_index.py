"""Runtime reader for the prebuilt OSM stop-control SQLite index.

The database is generated off-device with datletrung/mapd/scripts/build_stop_index.py.
Onroad lookups read only nearby SQLite cells. Compact road tiles are not decoded
for traffic-light detection or stop matching.
"""
import json
import math
import sqlite3
import zlib
from pathlib import Path

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.stop_path import annotate_road_topology, project_stop_features_on_roads

VERSION = 4  # cell format stores all geometry-aligned way node IDs
CELL = 0.005


def index_root(map_root):
  map_root = Path(map_root)
  return map_root.parent / (map_root.name + "_stop_index")


def _cell(longitude, latitude):
  return math.floor(longitude / CELL), math.floor(latitude / CELL)


class StopIndex:
  def __init__(self, map_root):
    self.map_root = Path(map_root)
    self._key = None
    self._data = ([], [])
    self._warned = set()

  def _load(self, tiles, longitude, latitude, half_m):
    half_lat = (half_m + 200.0) / 111320.0
    half_lon = (half_m + 200.0) / max(
      111320.0 * abs(math.cos(math.radians(latitude))), 1000.0,
    )
    i0, j0 = _cell(longitude - half_lon, latitude - half_lat)
    i1, j1 = _cell(longitude + half_lon, latitude + half_lat)

    databases = []
    for source in tiles:
      # Source tile existence defines coverage only. Its size, mtime and
      # contents are deliberately not used to validate the independent DB.
      if not source.is_file():
        continue
      database = (
        index_root(self.map_root)
        / source.relative_to(self.map_root).with_name(source.name + ".db")
      )
      if database.is_file():
        databases.append(database)
      elif database not in self._warned:
        self._warned.add(database)
        cloudlog.warning(
          f"stop_index: missing {database.name}; build the index on WSL and transfer it",
        )

    key = (tuple(databases), i0, j0, i1, j1)
    if key == self._key:
      return self._data

    roads, features = {}, {}
    for database in databases:
      try:
        connection = sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)
        try:
          version = connection.execute("SELECT stamp FROM meta").fetchone()
          version_number = str(version[0]).split(":", 1)[0] if version else ""
          if version_number != str(VERSION):
            if database not in self._warned:
              self._warned.add(database)
              cloudlog.warning(
                f"stop_index: {database.name} has an incompatible DB version; expected {VERSION}",
              )
            continue
          rows = connection.execute(
            "SELECT data FROM cells WHERE i BETWEEN ? AND ? AND j BETWEEN ? AND ?",
            (i0, i1, j0, j1),
          ).fetchall()
        finally:
          connection.close()
      except sqlite3.Error:
        if database not in self._warned:
          self._warned.add(database)
          cloudlog.warning(f"stop_index: could not read {database.name}")
        continue

      decoded = [json.loads(zlib.decompress(row[0])) for row in rows]
      for road in sorted(
        (road for cell_roads, _ in decoded for road in cell_roads),
        key=lambda road: road["seq"],
      ):
        roads.setdefault(road["id"], road)
      for _, cell_features in decoded:
        for feature in cell_features:
          features.setdefault((feature["kind"], feature["id"]), feature)

    road_items = list(roads.values())
    feature_items = list(features.values())
    annotate_road_topology(road_items, feature_items)
    self._key, self._data = key, (road_items, feature_items)
    return self._data

  def query(self, tiles, longitude, latitude, bearing, max_distance_m=250.0, route=None):
    roads, features = self._load(tiles, longitude, latitude, max_distance_m)
    matches = project_stop_features_on_roads(
      roads, features, longitude, latitude, bearing,
      max_distance_m=max_distance_m, route=route,
    )
    return matches if matches is not None else []

