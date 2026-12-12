from __future__ import annotations

import traceback
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QTextBrowser,
)

from ..core.detectors import discover
from ..core.session import Session
from .canvas import AnnotationCanvas
from .panels import DetectorPanel, ImageList, MiniMap
from .tools import CircleTool, EllipseTool, PolygonTool, SelectTool, WheelCircleTool


class MainWindow(QMainWindow):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.shortcuts = config["shortcuts"]
        self.canvas = AnnotationCanvas(config, self)
        self.setCentralWidget(self.canvas.view)
        self.resize(1400, 900)

        radius = config.get("gui", {}).get("wheel_circle_radius", 10)
        self.tools = {
            "select": SelectTool(self.canvas),
            "polygon": PolygonTool(self.canvas),
            "circle": CircleTool(self.canvas),
            "wheel_circle": WheelCircleTool(self.canvas, radius),
            "ellipse": EllipseTool(self.canvas),
        }

        self.detectors, errors = discover(config)
        for err in errors:
            print(f"[detectors] {err}")

        self._build_docks()
        self._build_actions()
        self._build_status_bar()

        self.canvas.message.connect(lambda m: self.statusBar().showMessage(m, 5000))
        self.canvas.annotationsChanged.connect(self._annotations_changed)
        self.canvas.imageChanged.connect(self._image_changed)
        self.canvas.view.cursorMoved.connect(self._cursor_moved)
        self.canvas.view.viewChanged.connect(self._update_zoom_label)

        self.set_tool("select")
        self._update_title()
        if errors:
            self.statusBar().showMessage(
                f"{len(errors)} detector plugin(s) failed to load (see terminal)", 10000
            )

    # ================================================================ build
    def _build_docks(self):
        self.minimap = MiniMap(self.canvas)
        self.image_list = ImageList(self.canvas, self.go_to)
        self.detector_panel = DetectorPanel(self.canvas, self.detectors, self.config)
        for title, widget, area in [
            ("Overview", self.minimap, Qt.LeftDockWidgetArea),
            ("Images", self.image_list, Qt.LeftDockWidgetArea),
            ("Detectors", self.detector_panel, Qt.RightDockWidgetArea),
        ]:
            dock = QDockWidget(title, self)
            dock.setObjectName(title)
            dock.setWidget(widget)
            self.addDockWidget(area, dock)
        self.minimap.setMinimumHeight(220)

    def _action(self, text, slot, shortcut=None, checkable=False, tip=None):
        action = QAction(text, self)
        if shortcut:
            seqs = shortcut if isinstance(shortcut, list) else [shortcut]
            action.setShortcuts([QKeySequence(s) for s in seqs if s])
        action.setCheckable(checkable)
        action.setShortcutContext(Qt.WindowShortcut)
        if tip:
            action.setStatusTip(tip)
        action.triggered.connect(slot)
        self.addAction(action)  # shortcuts work even if hidden from menus
        return action

    def _build_actions(self):
        sc = self.shortcuts
        a = self.actions = {}
        a["open_folder"] = self._action("Open images folder...", self.open_folder, "Ctrl+O")
        a["open_h5"] = self._action("Open .h5 file...", self.open_h5, "Ctrl+Shift+O")
        a["save"] = self._action("Save", self.save, QKeySequence.Save)
        a["save_as"] = self._action("Save as...", self.save_as, "Ctrl+Shift+S")
        a["quit"] = self._action("Quit", self.close, "Ctrl+Q")

        a["undo"] = self.canvas.undo_stack.createUndoAction(self, "Undo")
        a["undo"].setShortcuts(QKeySequence.Undo)
        a["redo"] = self.canvas.undo_stack.createRedoAction(self, "Redo")
        a["redo"].setShortcuts([QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
        self.addAction(a["undo"])
        self.addAction(a["redo"])

        a["commit"] = self._action("Finish shape", self.commit_shape, [sc["save_contour"], "Return"])
        a["delete"] = self._action("Delete selected / last vertex", self.delete, [sc["delete_contour"], "Delete"])
        a["cancel"] = self._action("Cancel / deselect", self.cancel, "Esc")
        a["select_all"] = self._action("Select all", self.canvas.select_all, "Ctrl+A")
        a["simplify"] = self._action(
            "Simplify selected", self.simplify_selected, sc["simplify_contour"],
            tip="Reduce the number of vertices of the selected contours",
        )
        a["to_polygon"] = self._action(
            "Convert selected to polygon", self.canvas.convert_selected_to_polygon,
            sc["convert_to_polygon"],
        )

        a["toggle_contours"] = self._action(
            "Show contours", self.toggle_contours, sc["contour_visibility_mode"], checkable=True
        )
        a["toggle_contours"].setChecked(True)
        a["fit"] = self._action("Fit image", self.canvas.view.fit, [sc["fit_view"], "Ctrl+0"])
        a["zoom_in"] = self._action("Zoom in", lambda: self.canvas.view.zoom_by(1.25), QKeySequence.ZoomIn)
        a["zoom_out"] = self._action("Zoom out", lambda: self.canvas.view.zoom_by(0.8), QKeySequence.ZoomOut)
        a["next"] = self._action("Next image", self.next_image, sc["next_image"])
        a["previous"] = self._action("Previous image", self.previous_image, sc["previous_image"])
        a["detect"] = self._action("Run detector", self.detector_panel.run, sc["apply_SAM"])

        group = QActionGroup(self)
        tool_keys = {
            "select": sc["selection_mode"],
            "polygon": sc["drawed_contour_mode"],
            "circle": sc["circle_mode"],
            "wheel_circle": sc["wheel_circle_mode"],
            "ellipse": sc["ellipse_mode"],
        }
        self.tool_actions = {}
        for name, key in tool_keys.items():
            tool = self.tools[name]
            act = self._action(f"{tool.label}", lambda _=False, n=name: self.set_tool(n), key, True, tool.help)
            act.setToolTip(f"{tool.label} ({key})\n{tool.help}")
            group.addAction(act)
            self.tool_actions[name] = act

        menu = self.menuBar()
        m = menu.addMenu("&File")
        for k in ["open_folder", "open_h5", None, "save", "save_as", None, "quit"]:
            m.addSeparator() if k is None else m.addAction(a[k])
        m = menu.addMenu("&Edit")
        for k in ["undo", "redo", None, "commit", "delete", "cancel", "select_all", None, "simplify", "to_polygon"]:
            m.addSeparator() if k is None else m.addAction(a[k])
        m = menu.addMenu("&Tools")
        for act in self.tool_actions.values():
            m.addAction(act)
        m.addSeparator()
        m.addAction(a["detect"])
        m = menu.addMenu("&View")
        for k in ["toggle_contours", "fit", "zoom_in", "zoom_out", None, "previous", "next"]:
            m.addSeparator() if k is None else m.addAction(a[k])
        docks = m.addMenu("Panels")
        for dock in self.findChildren(QDockWidget):
            docks.addAction(dock.toggleViewAction())
        m = menu.addMenu("&Help")
        m.addAction(self._action("Shortcuts and mouse", self.show_help, "F1"))

        tb = self.addToolBar("Main")
        tb.setObjectName("main_toolbar")
        for k in ["open_folder", "open_h5", "save"]:
            tb.addAction(a[k])
        tb.addSeparator()
        tb.addAction(a["previous"])
        tb.addAction(a["next"])
        tb.addSeparator()
        for act in self.tool_actions.values():
            tb.addAction(act)
        tb.addSeparator()
        for k in ["undo", "redo", "toggle_contours", "fit", "detect"]:
            tb.addAction(a[k])

    def _build_status_bar(self):
        self.tool_label = QLabel()
        self.pos_label = QLabel()
        self.zoom_label = QLabel()
        self.count_label = QLabel()
        for w in (self.tool_label, self.count_label, self.pos_label, self.zoom_label):
            self.statusBar().addPermanentWidget(w)

    # ============================================================ sessions
    def open_path(self, path):
        path = Path(path)
        if path.is_dir():
            self._open(lambda: Session.open_folder(path, self.config["output_path"]))
        elif path.suffix.lower() == ".h5":
            self._open(lambda: Session.open_h5(path))
        else:
            QMessageBox.warning(self, "Open", f"Not a folder or .h5 file:\n{path}")

    def open_folder(self):
        if not self.maybe_save():
            return
        folder = QFileDialog.getExistingDirectory(self, "Images folder")
        if folder:
            self._open(lambda: Session.open_folder(folder, self.config["output_path"]), ask=False)

    def open_h5(self):
        if not self.maybe_save():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open .h5", "", "HDF5 files (*.h5);;All files (*)")
        if path:
            self._open(lambda: Session.open_h5(path), ask=False)

    def _open(self, factory, ask=True):
        if ask and not self.maybe_save():
            return
        try:
            session = factory()
        except Exception as exc:
            traceback.print_exc()
            QMessageBox.critical(self, "Open", str(exc))
            return
        self.canvas.set_session(session)
        self.image_list.populate()
        loaded = sum(1 for k in session.keys if session.count(k))
        msg = f"{len(session.keys)} images from {session.source.path}"
        if session.source.kind == "folder" and loaded:
            msg += f" — annotations of {loaded} images loaded from {session.save_path}"
        self.statusBar().showMessage(msg, 10000)
        self._update_title()

    def save(self) -> bool:
        session = self.canvas.session
        if session is None:
            return False
        if session.save_path is None:
            return self.save_as()
        return self._save_to(session.save_path)

    def save_as(self) -> bool:
        session = self.canvas.session
        if session is None:
            return False
        if session.save_path is not None:
            default = session.save_path
        else:  # .h5 input: do not overwrite it by default
            default = session.source.path.with_name(session.source.path.stem + "_modified.h5")
        path, _ = QFileDialog.getSaveFileName(self, "Save as", str(default), "HDF5 files (*.h5)")
        if not path:
            return False
        if not path.lower().endswith(".h5"):
            path += ".h5"
        return self._save_to(Path(path))

    def _save_to(self, path: Path) -> bool:
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            n_images, n_contours = self.canvas.session.save(path)
        except Exception as exc:
            traceback.print_exc()
            QMessageBox.critical(self, "Save", f"Could not save {path}:\n{exc}")
            return False
        finally:
            QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(f"Saved {n_contours} contours of {n_images} images to {path}", 10000)
        self._update_title()
        return True

    def maybe_save(self) -> bool:
        """False if the user cancelled."""
        session = self.canvas.session
        if session is None or not session.dirty:
            return True
        answer = QMessageBox.question(
            self,
            "Unsaved changes",
            "Save the changes before continuing?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
        )
        if answer == QMessageBox.Save:
            return self.save()
        return answer == QMessageBox.Discard

    def closeEvent(self, event):
        if self.maybe_save():
            event.accept()
        else:
            event.ignore()

    # ========================================================== navigation
    def go_to(self, index: int):
        session = self.canvas.session
        if session is None or index == session.index:
            return
        session.go_to(index)
        self.canvas.show_current_image()

    def next_image(self):
        if self.canvas.session:
            self.go_to((self.canvas.session.index + 1) % len(self.canvas.session.keys))

    def previous_image(self):
        if self.canvas.session:
            self.go_to((self.canvas.session.index - 1) % len(self.canvas.session.keys))

    # ============================================================= editing
    def set_tool(self, name: str):
        self.canvas.set_tool(self.tools[name])
        self.tool_actions[name].setChecked(True)
        self.tool_label.setText(f"Tool: {self.tools[name].label}")
        self.statusBar().showMessage(f"{self.tools[name].label} — F1: shortcuts and mouse help", 5000)

    def commit_shape(self):
        if self.canvas.tool:
            self.canvas.tool.commit()

    def delete(self):
        if self.canvas.tool and self.canvas.tool.backspace():
            return
        self.canvas.delete_selected()

    def cancel(self):
        if self.canvas.tool:
            self.canvas.tool.cancel()

    def simplify_selected(self):
        self.canvas.simplify_selected(self.detector_panel.simplify.value() or 1.0)

    def toggle_contours(self):
        visible = not self.canvas.contours_visible
        self.canvas.set_contours_visible(visible)
        self.actions["toggle_contours"].setChecked(visible)
        self.minimap.invalidate()
        self.statusBar().showMessage("Contours visible" if visible else "Contours hidden", 3000)

    # ========================================================= status/help
    def _annotations_changed(self, key):
        self._update_title()
        self._update_count()

    def _image_changed(self, key):
        self._update_title()
        self._update_count()

    def _update_count(self):
        self.count_label.setText(f"{len(self.canvas.items)} contours")

    def _update_title(self):
        session = self.canvas.session
        if session is None:
            self.setWindowTitle("multilabeller")
            return
        self.setWindowTitle(
            f"{session.current_key} ({session.index + 1}/{len(session.keys)}) — "
            f"{session.source.path.name} — multilabeller[*]"
        )
        self.setWindowModified(session.dirty)

    def _cursor_moved(self, pos):
        session = self.canvas.session
        if session is None:
            return
        x, y = int(pos.x()), int(pos.y())
        image = session.image()
        if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
            value = image[y, x]
            value = value[::-1] if getattr(value, "shape", ()) == (3,) else value  # BGR -> RGB
            self.pos_label.setText(f"x={x} y={y}  {value}")
        else:
            self.pos_label.setText(f"x={x} y={y}")

    def _update_zoom_label(self):
        self.zoom_label.setText(f"{self.canvas.view.zoom * 100:.0f}%")

    def show_help(self):
        sc = self.shortcuts
        rows = [
            (sc["selection_mode"], self.tools["select"].label, self.tools["select"].help),
            (sc["drawed_contour_mode"], self.tools["polygon"].label, self.tools["polygon"].help),
            (sc["circle_mode"], self.tools["circle"].label, self.tools["circle"].help),
            (sc["wheel_circle_mode"], self.tools["wheel_circle"].label, self.tools["wheel_circle"].help),
            (sc["ellipse_mode"], self.tools["ellipse"].label, self.tools["ellipse"].help),
            (f"{sc['save_contour']} / Enter", "Finish shape", ""),
            (f"{sc['delete_contour']} / Delete", "Delete selected", "While drawing a contour: remove the last vertex."),
            ("Esc", "Cancel / deselect", ""),
            (sc["contour_visibility_mode"], "Show/hide contours", ""),
            (sc["apply_SAM"], "Run detector", "On the visible area (see the Detectors panel)."),
            (sc["simplify_contour"], "Simplify selected", ""),
            (sc["convert_to_polygon"], "Circle/ellipse → polygon", "To edit them vertex by vertex."),
            (f"{sc['previous_image']} / {sc['next_image']}", "Previous / next image", ""),
            (f"{sc['fit_view']} / Ctrl+0", "Fit image", ""),
            ("Ctrl+Z / Ctrl+Shift+Z", "Undo / redo", ""),
            ("Ctrl+S", "Save", ""),
            ("Wheel", "Zoom", "Ctrl+wheel zooms in the wheel-circle and ellipse tools."),
            ("Middle button drag", "Pan", ""),
        ]
        html = "<table cellpadding=4>" + "".join(
            f"<tr><td><b>{k}</b></td><td>{label}</td><td>{desc}</td></tr>" for k, label, desc in rows
        ) + "</table>"
        html += (
            "<p>Colours: <span style='color:#ff2828'>red</span> = manual/loaded, "
            "<span style='color:#ffc800'>yellow</span> = detector output not yet edited, "
            "<span style='color:#00dcff'>cyan</span> = selected.</p>"
            "<p>Shortcuts are set in <code>config.yml</code> (section <code>shortcuts</code>).</p>"
        )
        box = QTextBrowser()
        box.setHtml(html)
        box.setWindowTitle("Shortcuts and mouse")
        box.resize(900, 600)
        box.setParent(self, Qt.Dialog)
        box.show()
