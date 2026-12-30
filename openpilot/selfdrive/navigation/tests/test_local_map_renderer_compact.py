import threading
from collections import OrderedDict
from types import SimpleNamespace

from openpilot.selfdrive.navigation.local_map_renderer import LocalMapRenderer


def test_compact_v112_tile_loads_without_node_list_or_way_metadata(tmp_path):
  coordinates = [
    SimpleNamespace(longitude=-63.10, latitude=46.20),
    SimpleNamespace(longitude=-63.099, latitude=46.20),
  ]
  way = SimpleNamespace(
    nodes=coordinates,
    maxSpeed=20.0,
    maxSpeedForward=20.0,
    maxSpeedBackward=20.0,
    advisorySpeed=0.0,
    lanes=2,
  )
  # There is deliberately no Offline.nodes or Way.metadata field in this fake
  # object: those fields do not exist in the compact v1.12.0 schema.
  offline = SimpleNamespace(ways=[way])
  schema = SimpleNamespace(
    Offline=SimpleNamespace(from_bytes_packed=lambda _data: offline),
  )

  renderer = LocalMapRenderer.__new__(LocalMapRenderer)
  renderer.map_root = tmp_path
  renderer.schema = schema
  renderer.cache = OrderedDict()
  renderer._tile_lock = threading.Lock()

  path = renderer._tile_path(46.0, -64.0)
  path.parent.mkdir(parents=True)
  path.write_bytes(b"compact-map-tile")

  tile = renderer._load_tile(46.0, -64.0)

  assert tile is not None
  assert len(tile["class"]) == 1
  assert tile["flat_full"].shape[0] == 2

