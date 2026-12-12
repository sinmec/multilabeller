import h5py
import numpy as np
import pytest

from multilabeller.core import io_h5
from multilabeller.core.annotations import Annotation
from multilabeller.core.session import Session
from multilabeller.core.shapes import Circle, Polygon


def write_legacy_h5(path, images):
    """A file exactly like the Tk exporter writes (int64 contours)."""
    with h5py.File(path, "w") as h5:
        h5.attrs["date"] = "2024_01_01_00_00"
        for key, (img, contours) in images.items():
            g = h5.create_group(key)
            g.create_dataset("img", data=img)
            c = g.create_group("contours")
            for i, cnt in enumerate(contours):
                c.create_dataset(f"cnt_{i:06d}", data=np.array(cnt))


SQUARE = np.array([[[10, 10]], [[40, 10]], [[40, 40]], [[10, 40]]])


def test_read_legacy_file(tmp_path):
    img = np.zeros((50, 60, 3), np.uint8)
    path = tmp_path / "legacy.h5"
    write_legacy_h5(path, {"a.png": (img, [SQUARE, SQUARE + 5]), "b.png": (img, [])})
    assert io_h5.list_images(path) == ["a.png", "b.png"]
    cnts = io_h5.read_all_contours(path)
    assert len(cnts["a.png"]) == 2 and cnts["b.png"] == []
    assert cnts["a.png"][1].dtype == np.int32
    assert np.array_equal(cnts["a.png"][1], SQUARE + 5)


def test_h5_session_edit_and_save_preserves_everything(tmp_path):
    img = (np.arange(50 * 60 * 3) % 251).astype(np.uint8).reshape(50, 60, 3)
    src = tmp_path / "in.h5"
    write_legacy_h5(src, {"a.png": (img, [SQUARE]), "b.png": (img, [SQUARE, SQUARE + 2])})

    s = Session.open_h5(src)
    assert s.save_path is None
    anns = s.annotations("a.png")
    assert len(anns) == 1 and np.array_equal(anns[0].shape.points, SQUARE[:, 0, :])
    s.set_annotations("a.png", anns + [Annotation(Circle(30, 25, 8))])
    assert s.dirty

    out = tmp_path / "out.h5"
    n_img, n_cnt = s.save(out)
    assert (n_img, n_cnt) == (2, 4) and not s.dirty
    with h5py.File(out, "r") as h5:
        assert np.array_equal(h5["a.png/img"][...], img)
        assert sorted(h5["a.png/contours"].keys()) == ["cnt_000000", "cnt_000001"]
        assert np.array_equal(h5["b.png/contours/cnt_000001"][...], SQUARE + 2)
        assert "date" in h5.attrs

    # overwriting the file we read from is safe (atomic write)
    s2 = Session.open_h5(out)
    s2.set_annotations("b.png", [])
    s2.save(out)
    assert io_h5.read_all_contours(out)["b.png"] == []
    assert np.array_equal(io_h5.read_image(out, "b.png"), img)


def test_folder_session(image_folder, tmp_path):
    out_dir = tmp_path / "output"
    s = Session.open_folder(image_folder, out_dir)
    assert s.keys == ["img_000.png", "img_001.png", "img_002.png"]
    assert s.save_path == out_dir / "frames.h5"
    assert s.image().shape == (160, 200, 3)

    assert s.next() == "img_001.png"
    assert s.previous() == "img_000.png"
    assert s.previous() == "img_002.png"  # wraps around (the Tk version crashed here)
    assert s.next() == "img_000.png"

    s.set_annotations("img_001.png", [Annotation(Polygon([[1, 1], [9, 1], [9, 9]]))])
    s.save()
    # only annotated images are written
    assert io_h5.list_images(s.save_path) == ["img_001.png"]

    # reopening the folder continues from the saved file
    s2 = Session.open_folder(image_folder, out_dir)
    assert s2.count("img_001.png") == 1 and not s2.dirty
    # an image whose contours were all deleted is still written (empty)
    s2.set_annotations("img_001.png", [])
    s2.save()
    assert io_h5.read_all_contours(s2.save_path) == {"img_001.png": []}


def test_save_without_path_raises(tmp_path):
    img = np.zeros((5, 5, 3), np.uint8)
    write_legacy_h5(tmp_path / "x.h5", {"a": (img, [])})
    with pytest.raises(ValueError):
        Session.open_h5(tmp_path / "x.h5").save()


def test_empty_folder(tmp_path):
    with pytest.raises(ValueError):
        Session.open_folder(tmp_path, tmp_path / "out")


def test_non_ascii_paths(tmp_path):
    import cv2
    folder = tmp_path / "medições_ç"
    folder.mkdir()
    img = np.full((20, 30, 3), 7, np.uint8)
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(str(folder / "imagem_ã.png"))
    s = Session.open_folder(folder, tmp_path / "saída")
    assert np.array_equal(s.image(), img)
    s.set_annotations(s.current_key, [Annotation(Circle(10, 10, 4))])
    s.save()
    assert io_h5.list_images(s.save_path) == ["imagem_ã.png"]
