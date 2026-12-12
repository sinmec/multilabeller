"""Drives the real main window with synthetic mouse/keyboard events (offscreen)."""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QThreadPool  # noqa: E402
from PySide6.QtGui import QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from multilabeller.core import io_h5  # noqa: E402
from multilabeller.core.annotations import is_detector_source  # noqa: E402
from multilabeller.core.config import load_config  # noqa: E402
from multilabeller.core.shapes import Circle, Ellipse, Polygon  # noqa: E402
from multilabeller.gui_qt.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, image_folder, tmp_path):
    config = load_config()
    config["output_path"] = str(tmp_path / "output")
    config["detectors"]["plugins"] = []
    w = MainWindow(config)
    w.resize(1200, 800)
    w.show()
    app.processEvents()
    w.open_path(image_folder)
    app.processEvents()
    yield w
    w.canvas.session.dirty = False
    w.close()


class Mouse:
    def __init__(self, win):
        self.win = win
        self.view = win.canvas.view
        self.vp = self.view.viewport()

    def _pt(self, x, y):
        return QPointF(self.view.mapFromScene(QPointF(x, y)))

    def _send(self, kind, x, y, button, buttons, mods=Qt.NoModifier):
        p = self._pt(x, y)
        ev = QMouseEvent(kind, p, QPointF(self.vp.mapToGlobal(p.toPoint())), button, buttons, mods)
        QApplication.sendEvent(self.vp, ev)

    def press(self, x, y, button=Qt.LeftButton, mods=Qt.NoModifier):
        self._send(QEvent.MouseButtonPress, x, y, button, button, mods)

    def move(self, x, y, buttons=Qt.NoButton):
        self._send(QEvent.MouseMove, x, y, Qt.NoButton, buttons)

    def release(self, x, y, button=Qt.LeftButton):
        self._send(QEvent.MouseButtonRelease, x, y, button, Qt.NoButton)

    def click(self, x, y, button=Qt.LeftButton, mods=Qt.NoModifier):
        self.move(x, y)
        self.press(x, y, button, mods)
        self.release(x, y, button)

    def double_click(self, x, y):
        self.click(x, y)
        self._send(QEvent.MouseButtonDblClick, x, y, Qt.LeftButton, Qt.LeftButton)
        self.release(x, y)

    def drag(self, start, end, steps=5):
        self.move(*start)
        self.press(*start)
        for t in np.linspace(0, 1, steps + 1)[1:]:
            self.move(start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1]), Qt.LeftButton)
        self.release(*end)

    def wheel(self, x, y, steps=1, mods=Qt.NoModifier):
        p = self._pt(x, y)
        ev = QWheelEvent(
            p, QPointF(self.vp.mapToGlobal(p.toPoint())), QPoint(), QPoint(0, 120 * steps),
            Qt.NoButton, mods, Qt.NoScrollPhase, False,
        )
        QApplication.sendEvent(self.vp, ev)


def shapes(win):
    return [a.shape for a in win.canvas.annotations]


def test_draw_undo_redo_and_save(win, tmp_path):
    m = Mouse(win)
    a = win.actions

    win.set_tool("polygon")
    for p in [(20, 20), (60, 20), (60, 50), (20, 50)]:
        m.click(*p)
    a["delete"].trigger()  # Backspace while drawing removes the last vertex
    a["commit"].trigger()  # Space
    (poly,) = shapes(win)
    assert isinstance(poly, Polygon)
    assert np.allclose(poly.points, [[20, 20], [60, 20], [60, 50]], atol=1)

    a["undo"].trigger()
    assert shapes(win) == []
    a["redo"].trigger()
    assert len(shapes(win)) == 1

    # polygon closed by clicking on the first vertex
    for p in [(100, 100), (140, 100), (140, 140), (100, 100)]:
        m.click(*p)
    assert len(shapes(win)) == 2

    # freehand drag
    win.set_tool("polygon")
    m.drag((150, 20), (190, 60), steps=10)
    a["commit"].trigger()
    assert len(shapes(win)[-1].points) > 4

    win.set_tool("circle")
    m.click(100, 60)
    m.click(140, 60)
    c = shapes(win)[-1]
    assert isinstance(c, Circle) and c.r == pytest.approx(20, abs=1)

    win.set_tool("ellipse")
    m.click(20, 100)
    m.click(80, 100)
    m.move(50, 110)
    m.click(50, 110)
    e = shapes(win)[-1]
    assert isinstance(e, Ellipse)
    assert e.a == pytest.approx(30, abs=1) and e.b == pytest.approx(10, abs=1)

    win.set_tool("wheel_circle")
    m.move(170, 130)
    m.wheel(170, 130, steps=2)
    m.click(170, 130)
    w = shapes(win)[-1]
    assert isinstance(w, Circle) and w.r == pytest.approx(10 * 1.1**2, rel=1e-3)
    zoom = win.canvas.view.zoom
    m.wheel(170, 130, steps=1, mods=Qt.ControlModifier)  # Ctrl+wheel still zooms
    assert win.canvas.view.zoom > zoom

    assert win.isWindowModified()
    a["save"].trigger()
    saved = io_h5.read_all_contours(win.canvas.session.save_path)
    assert len(saved["img_000.png"]) == 6
    assert not win.isWindowModified()


def test_select_move_edit_delete(win):
    m = Mouse(win)
    canvas = win.canvas
    canvas.add_shape(Polygon([[20, 20], [80, 20], [80, 80], [20, 80]]))
    canvas.add_shape(Circle(150, 100, 15))
    win.set_tool("select")

    # click inside selects; the inner (smaller) object wins
    m.click(150, 100)
    assert [i.annotation.shape for i in canvas.selected_items()] == [shapes(win)[1]]

    # drag moves the selection
    m.drag((150, 100), (160, 110))
    assert shapes(win)[1].cx == pytest.approx(160, abs=0.5)
    win.actions["undo"].trigger()
    assert shapes(win)[1].cx == pytest.approx(150)

    # vertex handle drag
    m.click(50, 50)
    m.drag((80, 80), (90, 95))
    assert np.allclose(shapes(win)[0].points[2], [90, 95], atol=0.6)

    # double-click on an edge inserts a vertex, right-click on it removes it
    m.double_click(50, 20)
    assert len(shapes(win)[0].points) == 5
    m.click(50, 20, button=Qt.RightButton)
    assert len(shapes(win)[0].points) == 4

    # rubber band selects both, Backspace deletes
    m.drag((5, 5), (195, 155))
    assert len(canvas.selected_items()) == 2
    win.actions["delete"].trigger()
    assert shapes(win) == []


def test_edited_detector_output_becomes_manual(win, app):
    panel = win.detector_panel
    panel.combo.setCurrentIndex([d.name for d in panel.detectors].index("Threshold (Otsu)"))
    panel.visible_only.setChecked(False)
    win.actions["detect"].trigger()
    QThreadPool.globalInstance().waitForDone(10000)
    app.processEvents()
    anns = win.canvas.annotations
    assert len(anns) == 1 and is_detector_source(anns[0].source)
    pts = anns[0].shape.points
    assert pts[:, 0].mean() == pytest.approx(60, abs=2)  # disc of image 0 at (60, 80)

    m = Mouse(win)
    win.set_tool("select")
    m.click(60, 80)
    m.drag((60, 80), (62, 80))
    assert win.canvas.annotations[0].source == "manual"


def test_navigation_visibility_and_close_prompt(win, app, monkeypatch):
    win.canvas.add_shape(Circle(60, 80, 20))
    win.actions["next"].trigger()
    assert win.canvas.key == "img_001.png" and shapes(win) == []
    assert win.image_list.item(0).text().endswith("(1)")
    win.actions["previous"].trigger()
    win.actions["previous"].trigger()
    assert win.canvas.key == "img_002.png"
    win.image_list.setCurrentRow(0)
    assert win.canvas.key == "img_000.png" and len(shapes(win)) == 1

    win.actions["toggle_contours"].trigger()
    assert not any(i.isVisible() for i in win.canvas.items.values())
    win.actions["toggle_contours"].trigger()
    assert all(i.isVisible() for i in win.canvas.items.values())

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Cancel)
    assert not win.close()  # unsaved changes, user cancelled
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Save)
    assert win.close()
    assert io_h5.list_images(win.canvas.session.save_path) == ["img_000.png"]
