"""Detector plugin interface.

A detector receives an image (or a crop of it) and returns object outlines.
To add your own network, subclass :class:`Detector`::

    from multilabeller.core.detectors import Detector

    class BubbleUNet(Detector):
        name = "Bubble U-Net"

        def load(self):                      # called once, in a worker thread
            self.model = ...                 # load weights here (not in __init__)

        def detect(self, image):
            mask = self.model.predict(image) # image: HxWx3 uint8, BGR
            return contours_from_mask(mask)  # list of (N, 2) arrays, pixel coords

and register it in one of two ways:

* list the file in ``config.yml``::

      detectors:
        plugins: ["/path/to/my_detectors.py"]   # or an importable module name

* or, from an installed package, an entry point in its ``pyproject.toml``::

      [project.entry-points."multilabeller.detectors"]
      bubble_unet = "my_package.detectors:BubbleUNet"
"""

from __future__ import annotations

import cv2
import numpy as np


class Detector:
    #: Name shown in the GUI. Must be unique.
    name: str = "Detector"
    description: str = ""

    def __init__(self, config: dict | None = None):
        """``config`` is the full application config. Keep this cheap: heavy
        work (loading weights, moving to GPU) belongs in :meth:`load`."""
        self.config = config or {}
        self._loaded = False

    def available(self) -> tuple[bool, str]:
        """(True, "") if usable, otherwise (False, reason shown to the user)."""
        return True, ""

    def load(self) -> None:
        """Load models. Called once, lazily, from a worker thread."""

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()
            self._loaded = True

    def detect(self, image: np.ndarray) -> list[np.ndarray]:
        """Return the outlines found in ``image``.

        ``image`` is an ``HxWx3`` (BGR, as ``cv2.imread``) or ``HxW`` uint8 array.
        Each outline is an ``(N, 2)`` or OpenCV ``(N, 1, 2)`` array of (x, y)
        pixel coordinates relative to ``image``.
        """
        raise NotImplementedError


def contours_from_mask(mask: np.ndarray, min_area: float = 0.0) -> list[np.ndarray]:
    """Outlines of the connected regions of a binary or label mask.

    For a label mask (0 = background, 1..K = objects) each label gives its own
    outline, so touching objects stay separate.
    """
    mask = np.asarray(mask)
    labels = np.unique(mask)
    labels = labels[labels != 0]
    if mask.dtype == bool or len(labels) <= 1:
        layers = [(mask != 0)]
    else:
        layers = [(mask == lab) for lab in labels]

    out = []
    for layer in layers:
        found, _ = cv2.findContours(
            layer.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        for cnt in found:
            if len(cnt) >= 3 and cv2.contourArea(cnt) >= min_area:
                out.append(cnt[:, 0, :])
    return out


def to_rgb(image: np.ndarray) -> np.ndarray:
    """BGR/gray image -> RGB uint8 (what most networks expect)."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
