"""Read/write the multilabeller HDF5 format.

Layout (unchanged from the Tk version)::

    /                       attrs: date = "YYYY_MM_DD_HH_MM"
    /<image name>/img       uint8 image, as read by cv2.imread (BGR)
    /<image name>/contours/cnt_000000   (N, 1, 2) int contour in image pixels
"""

from __future__ import annotations

import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, Tuple

import h5py
import numpy as np

H5Entry = Tuple[str, np.ndarray, list]  # (image key, image, list of contours)


def list_images(path) -> list[str]:
    with h5py.File(path, "r") as h5:
        return [k for k in h5.keys() if isinstance(h5[k], h5py.Group) and "img" in h5[k]]


def read_image(path, key: str) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        return np.array(h5[key]["img"][...])


def read_contours(path, key: str) -> list[np.ndarray]:
    with h5py.File(path, "r") as h5:
        return _read_group_contours(h5[key])


def read_all_contours(path) -> dict[str, list[np.ndarray]]:
    with h5py.File(path, "r") as h5:
        return {
            key: _read_group_contours(h5[key])
            for key in h5.keys()
            if isinstance(h5[key], h5py.Group)
        }


def _read_group_contours(group) -> list[np.ndarray]:
    if "contours" not in group:
        return []
    cnts = group["contours"]
    return [np.array(cnts[k][...], dtype=np.int32) for k in sorted(cnts.keys())]


def _replace(src, dst, attempts: int = 10):
    """os.replace, retried: on Windows, antivirus/OneDrive/indexers can hold the
    destination for a moment. A file kept open by another program (e.g. HDFView)
    still fails after the retries, with a clear PermissionError."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise PermissionError(
                    f"Could not replace {dst}: is it open in another program?"
                )
            time.sleep(0.2)


def write_h5(path, entries: Iterable[H5Entry]) -> tuple[int, int]:
    """Write ``entries`` to ``path`` atomically.

    The data goes to a temporary file in the same folder that replaces ``path``
    only when complete, so ``path`` may also be the file the images are being
    read from. Returns (number of images, number of contours).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".h5.tmp", dir=path.parent)
    os.close(fd)
    n_images = n_contours = 0
    try:
        with h5py.File(tmp, "w") as h5:
            h5.attrs["date"] = datetime.now().strftime("%Y_%m_%d_%H_%M")
            for key, image, contours in entries:
                group = h5.create_group(key)
                group.create_dataset("img", data=np.asarray(image))
                cnt_group = group.create_group("contours")
                for i, cnt in enumerate(contours):
                    cnt_group.create_dataset(
                        f"cnt_{i:06d}", data=np.asarray(cnt, dtype=np.int32)
                    )
                n_images += 1
                n_contours += len(contours)
        _replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return n_images, n_contours
