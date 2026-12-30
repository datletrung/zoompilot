import json
import sqlite3
import zlib

from openpilot.selfdrive.navigation.stop_index import StopIndex, _cell, index_root


def _write_index(map_root, source, stamp):
  database = index_root(map_root) / source.relative_to(map_root).with_name(source.name + ".db")
  database.parent.mkdir(parents=True)
  road = {
    "seq": 0,
    "id": 100,
    "highway": "primary",
    "node_ids": [10, 11],
    "coordinates": [[-63.1000, 46.2000], [-63.0990, 46.2000]],
    "bbox": [-63.1000, 46.2000, -63.0990, 46.2000],
  }
  feature = {
    "kind": "traffic_signals",
    "id": 11,
    "tags": {},
    "longitude": -63.0990,
    "latitude": 46.2000,
    "coordinates": [[-63.0990, 46.2000]],
  }
  i, j = _cell(-63.0995, 46.2000)
  connection = sqlite3.connect(database)
  try:
    connection.execute("CREATE TABLE meta (stamp TEXT)")
    connection.execute("CREATE TABLE cells (i INTEGER, j INTEGER, data BLOB, PRIMARY KEY (i, j))")
    connection.execute("INSERT INTO meta VALUES (?)", (stamp,))
    data = json.dumps([[road], [feature]], separators=(",", ":")).encode()
    connection.execute("INSERT INTO cells VALUES (?, ?, ?)", (i, j, zlib.compress(data, 1)))
    connection.commit()
  finally:
    connection.close()
  return database


def test_compact_tile_mtime_does_not_invalidate_offline_stop_index(tmp_path):
  map_root = tmp_path / "offline"
  source = map_root / "46" / "-64" / "46.000000_-64.000000_46.250000_-63.750000"
  source.parent.mkdir(parents=True)
  source.write_bytes(b"compact v1.12 map tile")
  _write_index(map_root, source, "4:extended-source-fingerprint")

  # Replacing the enriched build-source tile with a compact road tile must not
  # invalidate the separately generated stop index.
  source.write_bytes(b"replacement compact road-only tile with a different size")
  index = StopIndex(map_root)
  roads, features = index._load([source], -63.0995, 46.2000, 250.0)

  assert [road["id"] for road in roads] == [100]
  assert [feature["id"] for feature in features] == [11]
  assert features[0]["way_ids"] == [100]


def test_stop_index_rejects_an_old_database_format(tmp_path):
  map_root = tmp_path / "offline"
  source = map_root / "46" / "-64" / "46.000000_-64.000000_46.250000_-63.750000"
  source.parent.mkdir(parents=True)
  source.write_bytes(b"compact map tile")
  _write_index(map_root, source, "3:old-format")

  roads, features = StopIndex(map_root)._load([source], -63.0995, 46.2000, 250.0)
  assert roads == []
  assert features == []

