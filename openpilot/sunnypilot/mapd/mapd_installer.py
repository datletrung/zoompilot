#!/usr/bin/env python3
"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import logging
import os
import stat
import time
import traceback
import requests
from pathlib import Path
from urllib.request import urlopen

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.common.hardware.hw import Paths
from openpilot.common.spinner import Spinner
from openpilot.common.version import is_prebuilt
from openpilot.sunnypilot.mapd import MAPD_PATH, MAPD_BIN_DIR

VERSION = "v1.12.0"
URL = f"https://github.com/pfeiferj/mapd/releases/download/{VERSION}/mapd"


def update_installed_version(version: str, params: Params | None = None,
                              migrate_legacy_tiles: bool = False) -> None:
  if params is None:
    params = Params()

  previous_version = str(params.get("MapdVersion") or "")
  # Request migration only after the v1.12.0 binary has actually been installed
  # (or confirmed as the prebuilt binary). A manager startup/version display
  # must never delete map files when a binary download failed.
  if (migrate_legacy_tiles and previous_version == "v1.13.1"
      and version == "v1.12.0"):
    params.put_bool("MapdCompactTileMigrationRequired", True, block=True)

  params.put("MapdVersion", version, block=True)


class MapdInstallManager:
  def __init__(self, spinner_ref: Spinner):
    self._spinner = spinner_ref
    self._params = Params()

  def download(self) -> bool:
    self.ensure_directories_exist()
    if not self._download_file():
      logging.getLogger("mapd").error("mapd download failed; installed version was not changed")
      return False

    update_installed_version(VERSION, self._params, migrate_legacy_tiles=True)
    return True

  def check_and_download(self) -> bool:
    if not self.download_needed():
      return True
    return self.download()

  def download_needed(self) -> bool:
    return not os.path.exists(MAPD_PATH) or self.get_installed_version() != VERSION

  @staticmethod
  def ensure_directories_exist() -> None:
    if not os.path.exists(Paths.mapd_root()):
      os.makedirs(Paths.mapd_root())
    if not os.path.exists(MAPD_BIN_DIR):
      os.makedirs(MAPD_BIN_DIR)

  @staticmethod
  def _safe_write_and_set_executable(file_path: Path, content: bytes) -> None:
    if not content:
      raise ValueError("Downloaded mapd binary is empty")

    with open(file_path, 'wb') as output:
      output.write(content)
      output.flush()
      os.fsync(output.fileno())

    current_permissions = stat.S_IMODE(os.lstat(file_path).st_mode)
    os.chmod(file_path, current_permissions | stat.S_IEXEC)

  def _download_file(self, num_retries: int = 5) -> bool:
    temp_file = Path(MAPD_PATH + ".tmp")
    download_timeout = 60
    logger = logging.getLogger("mapd")

    for cnt in range(num_retries):
      try:
        response = requests.get(URL, stream=True, timeout=download_timeout)
        response.raise_for_status()
        self._safe_write_and_set_executable(temp_file, response.content)
        # Replace the existing binary only after the new download is fully written.
        temp_file.replace(MAPD_PATH)
        return True
      except (requests.exceptions.RequestException, OSError, ValueError) as e:
        self._spinner.update(f"mapd download failed: {e}. Retrying... [{cnt + 1}/{num_retries}]")
        if temp_file.exists():
          temp_file.unlink()
        if cnt + 1 < num_retries:
          time.sleep(0.5)

    if temp_file.exists():
      temp_file.unlink()
    logger.error("Failed to download mapd after %s attempts", num_retries)
    return False

  def get_installed_version(self) -> str:
    return str(self._params.get("MapdVersion") or "")

  def wait_for_internet_connection(self, return_on_failure: bool = False) -> bool:
    max_retries = 10
    for retries in range(max_retries + 1):
      self._spinner.update(f"Waiting for internet connection... [{retries}/{max_retries}]")
      time.sleep(2)
      try:
        _ = urlopen('https://sentry.io', timeout=10)
        return True
      except Exception as e:
        print(f'Wait for internet failed: {e}')
        if return_on_failure and retries == max_retries:
          return False

    return False

  def non_prebuilt_install(self) -> None:
    sm = messaging.SubMaster(['deviceState'])
    metered = sm['deviceState'].networkMetered

    if metered:
      self._spinner.update("Can't proceed with mapd install since network is metered!")
      time.sleep(5)
      return

    try:
      self.ensure_directories_exist()
      if not self.download_needed():
        self._spinner.update("Mapd is good!")
        time.sleep(0.1)
        return

      if self.wait_for_internet_connection(return_on_failure=True):
        self._spinner.update(f"Downloading datletrung's mapd [{self.get_installed_version()}] => [{VERSION}].")
        time.sleep(0.1)
        if not self.check_and_download():
          self._spinner.update("mapd download failed. The installed version was not changed; try again on the next boot.")
          time.sleep(5)
      else:
        self._spinner.update("No internet connection. mapd was not updated.")
        time.sleep(5)

      self._spinner.close()

    except Exception:
      for i in range(6):
        self._spinner.update("Failed to download OSM maps won't work until properly downloaded!" +
                             "Try again manually rebooting. " +
                             f"Boot will continue in {5 - i}s...")
        time.sleep(1)

      traceback.print_exc()


if __name__ == "__main__":
  spinner = Spinner()
  install_manager = MapdInstallManager(spinner)
  install_manager.ensure_directories_exist()
  if is_prebuilt():
    debug_msg = f"[DEBUG] This is prebuilt, no mapd install required. VERSION: [{VERSION}], Param [{install_manager.get_installed_version()}]"
    spinner.update(debug_msg)
    update_installed_version(VERSION, migrate_legacy_tiles=True)
  else:
    spinner.update(f"Checking if mapd is installed and valid. Prebuilt [{is_prebuilt()}]")
    install_manager.non_prebuilt_install()
