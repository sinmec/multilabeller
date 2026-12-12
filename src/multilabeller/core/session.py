"""An annotation session: an image source, the annotations of every image and
where they are saved. No GUI code here."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import io_h5
from .annotations import FILE, Annotation
from .dataset import FolderSource, H5Source, ImageSource
from .shapes import from_contour, to_contour


def _annotations_from_contours(contours) -> list[Annotation]:
    out = []
    for cnt in contours:
        cnt = np.asarray(cnt)
        if cnt.size < 6:  # fewer than 3 points: not a region
            continue
        out.append(Annotation(from_contour(cnt), FILE))
    return out


class Session:
    def __init__(self, source: ImageSource, save_path: Path | None = None):
        if len(source) == 0:
            raise ValueError(f"No images found in {source.path}")
        self.source = source
        self.save_path = Path(save_path) if save_path else None
        self.index = 0
        self.dirty = False
        self._annotations: dict[str, list[Annotation]] = {}
        # Images that must be written even without contours (they were in the
        # file we loaded from).
        self._keep_keys: set[str] = set()
        self._image_cache: tuple[str, np.ndarray] | None = None

    # ------------------------------------------------------------------ open
    @classmethod
    def open_folder(cls, folder, output_dir) -> "Session":
        """Open a folder of images. Annotations are saved to
        ``<output_dir>/<folder name>.h5`` (the file the Tk version produced);
        if that file exists, its contours are loaded so work can continue."""
        source = FolderSource(folder)
        session = cls(source, Path(output_dir) / f"{source.name}.h5")
        if session.save_path.is_file():
            existing = io_h5.read_all_contours(session.save_path)
            for key, contours in existing.items():
                if key in source.keys:
                    session._annotations[key] = _annotations_from_contours(contours)
                    session._keep_keys.add(key)
        return session

    @classmethod
    def open_h5(cls, path) -> "Session":
        """Open an existing .h5 file. ``save_path`` stays unset so the GUI asks
        where to save (by default it does not overwrite the input)."""
        source = H5Source(path)
        session = cls(source)
        session._keep_keys = set(source.keys)
        return session

    # ------------------------------------------------------------ navigation
    @property
    def keys(self) -> list[str]:
        return self.source.keys

    @property
    def current_key(self) -> str:
        return self.keys[self.index]

    def go_to(self, index: int) -> str:
        self.index = index % len(self.keys)
        return self.current_key

    def next(self) -> str:
        return self.go_to(self.index + 1)

    def previous(self) -> str:
        return self.go_to(self.index - 1)

    def image(self, key: str | None = None) -> np.ndarray:
        key = key or self.current_key
        if self._image_cache is None or self._image_cache[0] != key:
            self._image_cache = (key, self.source.load_image(key))
        return self._image_cache[1]

    # ----------------------------------------------------------- annotations
    def annotations(self, key: str | None = None) -> list[Annotation]:
        key = key or self.current_key
        if key not in self._annotations:
            if isinstance(self.source, H5Source):
                contours = self.source.load_contours(key)
                self._annotations[key] = _annotations_from_contours(contours)
            else:
                self._annotations[key] = []
        return list(self._annotations[key])

    def set_annotations(self, key: str, annotations: list[Annotation]) -> None:
        self._annotations[key] = list(annotations)
        self.dirty = True

    def count(self, key: str) -> int | None:
        """Number of annotations, or None if the image was not loaded yet."""
        if key in self._annotations:
            return len(self._annotations[key])
        return None

    # ------------------------------------------------------------------ save
    def keys_to_save(self) -> list[str]:
        if isinstance(self.source, H5Source):
            return list(self.keys)
        return [
            k
            for k in self.keys
            if k in self._keep_keys or self._annotations.get(k)
        ]

    def save(self, path=None) -> tuple[int, int]:
        path = Path(path) if path else self.save_path
        if path is None:
            raise ValueError("No output path chosen")

        def entries():
            for key in self.keys_to_save():
                contours = [to_contour(a.shape) for a in self.annotations(key)]
                yield key, self.source.load_image(key), contours

        result = io_h5.write_h5(path, entries())
        self.save_path = path
        self._keep_keys.update(self.keys_to_save())
        self.dirty = False
        return result
