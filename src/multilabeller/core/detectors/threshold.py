"""Otsu threshold detector: no dependencies beyond OpenCV.

Useful as a quick pre-detection on high-contrast images and as a minimal
example of a detector plugin.
"""

from __future__ import annotations

import cv2
import numpy as np

from .base import Detector, contours_from_mask, to_gray


class ThresholdDetector(Detector):
    name = "Threshold (Otsu)"
    description = "Otsu threshold + connected regions. Objects = minority class."

    def detect(self, image: np.ndarray) -> list[np.ndarray]:
        options = self.config.get("detectors", {}).get("threshold", {})
        min_area = float(options.get("min_area", 20))
        invert = options.get("invert", "auto")

        gray = cv2.GaussianBlur(to_gray(image), (5, 5), 0)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if invert == "auto":
            invert = mask.mean() > 127  # objects are the smaller class
        if invert:
            mask = 255 - mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return contours_from_mask(mask > 0, min_area=min_area)
