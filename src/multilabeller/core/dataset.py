"""Image sources: a folder of image files or an existing .h5 file."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import io_h5

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


class ImageSource:
    kind = "base"

    def __init__(self, path):
        self.path = Path(path)
        self.keys: list[str] = []

    @property
    def name(self) -> str:
        return self.path.stem

    def __len__(self):
        return len(self.keys)

    def load_image(self, key: str) -> np.ndarray:
        raise NotImplementedError


class FolderSource(ImageSource):
    kind = "folder"

    def __init__(self, path):
        super().__init__(path)
        if not self.path.is_dir():
            raise NotADirectoryError(self.path)
        self.keys = sorted(
            f.name
            for f in self.path.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )

    def load_image(self, key: str) -> np.ndarray:
        # Same decoding as cv2.imread(path, IMREAD_COLOR) in the Tk version, so the
        # stored "img" stays identical (BGR). Reading the bytes with numpy first
        # also works for non-ASCII paths on Windows, where cv2.imread fails.
        data = np.fromfile(str(self.path / key), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            raise IOError(f"Could not read image {self.path / key}")
        return image


class H5Source(ImageSource):
    kind = "h5"

    def __init__(self, path):
        super().__init__(path)
        self.keys = io_h5.list_images(self.path)

    def load_image(self, key: str) -> np.ndarray:
        return io_h5.read_image(self.path, key)

    def load_contours(self, key: str) -> list[np.ndarray]:
        return io_h5.read_contours(self.path, key)
