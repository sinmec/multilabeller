"""Segment Anything (automatic mask generator), optional.

Needs ``torch`` and ``segment_anything`` plus a checkpoint file. Without them the
detector is listed as unavailable and the rest of the application works.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np

from ..config import PACKAGE_DIR
from .base import Detector, to_rgb

CHECKPOINTS = {
    "vit_b": "sam_vit_b_01ec64.pth",
    "vit_l": "sam_vit_l_0b3195.pth",
    "vit_h": "sam_vit_h_4b8939.pth",
}
DOWNLOAD_URL = (
    "https://github.com/facebookresearch/segment-anything#model-checkpoints"
)


class SamDetector(Detector):
    name = "SAM (automatic)"
    description = "Segment Anything automatic masks; drops masks touching the border."

    def _options(self):
        sam = self.config.get("SAM", {})
        model = sam.get("model", "vit_b")
        checkpoint = sam.get("checkpoint") or str(
            PACKAGE_DIR / "SAM" / CHECKPOINTS.get(model, "")
        )
        device = sam.get("device", "cpu")
        if device == "gpu":
            device = "cuda"
        return model, Path(checkpoint), device

    def available(self):
        for module in ("torch", "segment_anything"):
            if importlib.util.find_spec(module) is None:
                return False, f"Python package '{module}' is not installed"
        model, checkpoint, _ = self._options()
        if model not in CHECKPOINTS:
            return False, f"Unknown SAM model '{model}'"
        if not checkpoint.is_file():
            return False, f"Checkpoint not found: {checkpoint} (download: {DOWNLOAD_URL})"
        return True, ""

    def load(self):
        import torch
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

        model, checkpoint, device = self._options()
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("SAM device is 'cuda' but CUDA is not available")
        sam = sam_model_registry[model](checkpoint=str(checkpoint))
        sam.to(device=device)
        self.mask_generator = SamAutomaticMaskGenerator(sam)

    def detect(self, image: np.ndarray) -> list[np.ndarray]:
        masks = self.mask_generator.generate(to_rgb(image))
        h, w = image.shape[:2]
        out = []
        for m in masks:
            found, _ = cv2.findContours(
                m["segmentation"].astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_NONE,
            )
            if not found:
                continue
            cnt = max(found, key=cv2.contourArea)[:, 0, :]
            if len(cnt) < 3:
                continue
            # Same rule as before: objects cut by the region border are dropped.
            if cnt[:, 0].min() == 0 or cnt[:, 1].min() == 0:
                continue
            if cnt[:, 0].max() > w - 2 or cnt[:, 1].max() > h - 2:
                continue
            out.append(cnt)
        return out
