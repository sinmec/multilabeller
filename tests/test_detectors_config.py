import textwrap

import cv2
import numpy as np

from multilabeller.core.config import load_config, tk_to_qt_key
from multilabeller.core.detectors import contours_from_mask, discover


def test_bundled_config_loads_and_converts_tk_keys():
    config = load_config()
    sc = config["shortcuts"]
    assert sc["save_contour"] == "Space" and sc["delete_contour"] == "Backspace"
    assert sc["circle_mode"] == "b"
    assert tk_to_qt_key("<F9>") == "F9"


def test_user_config_overrides_and_relative_paths(tmp_path):
    user = tmp_path / "my.yml"
    user.write_text("output_path: out\nshortcuts:\n  circle_mode: k\n")
    config = load_config(user)
    assert config["output_path"] == str(tmp_path / "out")
    assert config["shortcuts"]["circle_mode"] == "k"
    assert config["shortcuts"]["ellipse_mode"] == "e"  # untouched


def test_threshold_detector_finds_discs():
    img = np.full((120, 160, 3), 220, np.uint8)
    cv2.circle(img, (40, 60), 15, (30, 30, 30), -1)
    cv2.circle(img, (110, 60), 20, (30, 30, 30), -1)
    detectors, errors = discover(load_config())
    det = next(d for d in detectors if d.name.startswith("Threshold"))
    det.ensure_loaded()
    found = det.detect(img)
    assert len(found) == 2
    areas = sorted(cv2.contourArea(c.reshape(-1, 1, 2).astype(np.float32)) for c in found)
    assert abs(areas[0] - np.pi * 15**2) < 0.15 * np.pi * 15**2
    assert abs(areas[1] - np.pi * 20**2) < 0.15 * np.pi * 20**2


def test_label_mask_keeps_touching_objects_apart():
    mask = np.zeros((20, 40), np.uint8)
    mask[5:15, 5:20] = 1
    mask[5:15, 20:35] = 2
    assert len(contours_from_mask(mask)) == 2
    assert len(contours_from_mask(mask > 0)) == 1


def test_plugin_file_is_discovered(tmp_path):
    plugin = tmp_path / "my_net.py"
    plugin.write_text(textwrap.dedent("""
        import numpy as np
        from multilabeller.core.detectors import Detector

        class Square(Detector):
            name = "My network"
            def load(self):
                self.size = 10
            def detect(self, image):
                s = self.size
                return [np.array([[0, 0], [s, 0], [s, s], [0, s]])]
    """))
    broken = tmp_path / "broken.py"
    broken.write_text("raise RuntimeError('boom')\n")
    config = load_config()
    config["detectors"]["plugins"] = [str(plugin), str(broken)]
    detectors, errors = discover(config)
    det = next(d for d in detectors if d.name == "My network")
    det.ensure_loaded()
    assert det.detect(None)[0].shape == (4, 2)
    assert len(errors) == 1 and "broken.py" in errors[0]


def test_sam_reports_unavailable_without_checkpoint(tmp_path):
    config = load_config()
    config["SAM"]["checkpoint"] = str(tmp_path / "missing.pth")
    detectors, _ = discover(config)
    sam = next(d for d in detectors if d.name.startswith("SAM"))
    ok, reason = sam.available()
    assert not ok and reason
