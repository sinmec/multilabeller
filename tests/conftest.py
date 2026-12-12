import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def image_folder(tmp_path):
    """Three 200x160 images with a dark disc each."""
    folder = tmp_path / "frames"
    folder.mkdir()
    for i in range(3):
        img = np.full((160, 200, 3), 230, np.uint8)
        cv2.circle(img, (60 + 30 * i, 80), 25, (20, 20, 20), -1)
        cv2.imwrite(str(folder / f"img_{i:03d}.png"), img)
    (folder / "notes.txt").write_text("not an image")
    return folder
