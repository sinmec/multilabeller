"""The annotation canvas: scene, zoomable view, and the controller that keeps
the scene in sync with the session and records every change on the undo stack."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap, QUndoCommand, QUndoStack
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView

from ..core.annotations import MANUAL, Annotation
from ..core.session import Session
from ..core.shapes import Polygon, Shape, area, to_polygon
from .items import AnnotationItem, HandleItem

MAX_ZOOM = 64.0


def numpy_to_qimage(image: np.ndarray) -> QImage:
    """Image as stored (BGR / gray, as cv2 reads it) -> QImage."""
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 2:
        img = np.ascontiguousarray(img)
        h, w = img.shape
        return QImage(img.data, w, h, img.strides[0], QImage.Format_Grayscale8).copy()
    if img.shape[2] == 4:
        rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        h, w = rgba.shape[:2]
        return QImage(rgba.data, w, h, rgba.strides[0], QImage.Format_RGBA8888).copy()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()


class ReplaceAnnotationsCommand(QUndoCommand):
    def __init__(self, canvas: "AnnotationCanvas", key: str, before, after, text: str):
        super().__init__(text)
        self.canvas, self.key, self.before, self.after = canvas, key, before, after

    def redo(self):
        self.canvas._apply(self.key, self.after)

    def undo(self):
        self.canvas._apply(self.key, self.before)


class AnnotationView(QGraphicsView):
    """Zoom with the wheel, pan with the middle button; everything else is
    forwarded to the active tool."""

    viewChanged = Signal()
    cursorMoved = Signal(QPointF)

    def __init__(self, canvas: "AnnotationCanvas"):
        super().__init__(canvas.scene)
        self.canvas = canvas
        self._pan_from = None
        self.setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setViewportUpdateMode(QGraphicsView.SmartViewportUpdate)
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setBackgroundBrush(QColor(40, 40, 40))
        self.setFocusPolicy(Qt.StrongFocus)

    # ---------------------------------------------------------------- zoom
    @property
    def zoom(self) -> float:
        return self.transform().m11()

    def zoom_by(self, factor: float):
        rect = self.canvas.image_rect()
        min_zoom = 0.5 * min(
            self.viewport().width() / max(rect.width(), 1),
            self.viewport().height() / max(rect.height(), 1),
            1.0,
        )
        new = min(max(self.zoom * factor, min_zoom), MAX_ZOOM)
        self.scale(new / self.zoom, new / self.zoom)
        self._zoom_changed()

    def fit(self):
        rect = self.canvas.image_rect()
        if rect.isEmpty():
            return
        self.fitInView(rect, Qt.KeepAspectRatio)
        self._zoom_changed()

    def _zoom_changed(self):
        # Crisp pixels when zoomed in, smooth when zoomed out.
        pix = self.canvas.pixmap_item
        if pix is not None:
            mode = Qt.FastTransformation if self.zoom >= 2 else Qt.SmoothTransformation
            pix.setTransformationMode(mode)
        self.viewChanged.emit()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self.viewChanged.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.viewChanged.emit()

    # -------------------------------------------------------------- events
    def _tool(self):
        return self.canvas.tool if self.canvas.key is not None else None

    def wheelEvent(self, event):
        tool = self._tool()
        if tool and tool.wheel(event, self.mapToScene(event.position().toPoint())):
            return
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.zoom_by(1.25**steps)

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._pan_from = event.position()
            self.viewport().setCursor(Qt.ClosedHandCursor)
            return
        tool = self._tool()
        if tool:
            tool.press(event, self.mapToScene(event.position().toPoint()))

    def mouseMoveEvent(self, event):
        pos = self.mapToScene(event.position().toPoint())
        if self._pan_from is not None:
            delta = event.position() - self._pan_from
            self._pan_from = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(delta.y()))
            return
        tool = self._tool()
        if tool:
            tool.move(event, pos)
        self.cursorMoved.emit(pos)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton and self._pan_from is not None:
            self._pan_from = None
            self.canvas.update_cursor()
            return
        tool = self._tool()
        if tool:
            tool.release(event, self.mapToScene(event.position().toPoint()))

    def mouseDoubleClickEvent(self, event):
        tool = self._tool()
        if tool:
            tool.double_click(event, self.mapToScene(event.position().toPoint()))


class AnnotationCanvas(QObject):
    annotationsChanged = Signal(str)  # image key
    imageChanged = Signal(str)
    message = Signal(str)

    def __init__(self, config: dict, parent=None):
        super().__init__(parent)
        gui = config.get("gui", {})
        self.thickness = float(gui.get("contour_thickness", 2))
        self.max_handles = int(gui.get("max_vertex_handles", 500))
        self.scene = QGraphicsScene(self)
        self.view = AnnotationView(self)
        self.undo_stack = QUndoStack(self)
        self.session: Session | None = None
        self.key: str | None = None
        self.pixmap_item: QGraphicsPixmapItem | None = None
        self.thumbnail: QPixmap | None = None
        self.items: dict[int, AnnotationItem] = {}
        self.contours_visible = True
        self.tool = None

    # ------------------------------------------------------------- session
    def set_session(self, session: Session | None):
        self.session = session
        self.show_current_image()

    def show_current_image(self):
        if self.tool:
            self.tool.cancel()
        self.undo_stack.clear()
        for item in list(self.items.values()):
            self.scene.removeItem(item)
        self.items.clear()
        if self.pixmap_item is not None:
            self.scene.removeItem(self.pixmap_item)
            self.pixmap_item = None
        if self.session is None:
            self.key = None
            self.thumbnail = None
            return

        self.key = self.session.current_key
        pixmap = QPixmap.fromImage(numpy_to_qimage(self.session.image()))
        self.thumbnail = pixmap.scaled(
            512, 512, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.pixmap_item = self.scene.addPixmap(pixmap)
        self.pixmap_item.setZValue(-1e18)
        # A margin around the image so its borders can be annotated comfortably.
        rect = QRectF(pixmap.rect())
        m = 0.1 * max(rect.width(), rect.height())
        self.scene.setSceneRect(rect.adjusted(-m, -m, m, m))
        self.sync()
        self.view.fit()
        self.imageChanged.emit(self.key)

    def image_rect(self) -> QRectF:
        if self.pixmap_item is None:
            return QRectF()
        return QRectF(self.pixmap_item.pixmap().rect())

    def visible_image_rect(self) -> tuple[int, int, int, int]:
        """(x0, y0, x1, y1) of the image area currently visible in the view."""
        visible = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        r = visible.intersected(self.image_rect())
        x0, y0 = max(int(r.left()), 0), max(int(r.top()), 0)
        img = self.image_rect()
        x1 = min(int(np.ceil(r.right())), int(img.width()))
        y1 = min(int(np.ceil(r.bottom())), int(img.height()))
        return x0, y0, x1, y1

    # --------------------------------------------------------- annotations
    @property
    def annotations(self) -> list[Annotation]:
        if self.session is None or self.key is None:
            return []
        return self.session.annotations(self.key)

    def commit(self, new: list[Annotation], text: str):
        if self.session is None or self.key is None:
            return
        before = self.session.annotations(self.key)
        self.undo_stack.push(
            ReplaceAnnotationsCommand(self, self.key, before, list(new), text)
        )

    def _apply(self, key: str, annotations: list[Annotation]):
        self.session.set_annotations(key, annotations)
        if key == self.key:
            self.sync()
        self.annotationsChanged.emit(key)

    def add_shape(self, shape: Shape, source: str = MANUAL, text: str = "Add"):
        self.add_annotations([Annotation(shape, source)], text)

    def add_annotations(self, new: list[Annotation], text: str):
        if new:
            self.commit(self.annotations + list(new), text)

    def replace(self, changes: dict[int, Annotation], text: str):
        if changes:
            self.commit([changes.get(a.id, a) for a in self.annotations], text)

    def remove_ids(self, ids, text: str = "Delete"):
        ids = set(ids)
        if ids:
            self.commit([a for a in self.annotations if a.id not in ids], text)

    def sync(self):
        """Make the scene items match the session's annotations."""
        current = {a.id: a for a in self.annotations}
        for id_ in list(self.items):
            if id_ not in current:
                self.scene.removeItem(self.items.pop(id_))
        for id_, ann in current.items():
            item = self.items.get(id_)
            if item is None:
                item = AnnotationItem(ann, self.thickness, self.max_handles)
                self.items[id_] = item
                self.scene.addItem(item)
            elif item.annotation is not ann:
                item.set_annotation(ann)
            # Smaller objects on top, so a click inside nested shapes picks the inner one.
            item.setZValue(-area(ann.shape))
            item.setVisible(self.contours_visible)

    # ----------------------------------------------------------- selection
    def selected_items(self) -> list[AnnotationItem]:
        return [i for i in self.items.values() if i.isSelected()]

    def select_only(self, items):
        for item in self.items.values():
            item.setSelected(item in items)

    def clear_selection(self):
        self.select_only([])

    def select_all(self):
        self.select_only([i for i in self.items.values() if i.isVisible()])

    def _items_at(self, pos: QPointF):
        return self.scene.items(
            pos, Qt.IntersectsItemShape, Qt.DescendingOrder, self.view.transform()
        )

    def item_at(self, pos: QPointF) -> AnnotationItem | None:
        for item in self._items_at(pos):
            if isinstance(item, AnnotationItem) and item.isVisible():
                return item
        return None

    def handle_at(self, pos: QPointF) -> HandleItem | None:
        for item in self._items_at(pos):
            if isinstance(item, HandleItem) and item.isVisible():
                return item
        return None

    # ---------------------------------------------------------- operations
    def delete_selected(self):
        ids = [i.annotation.id for i in self.selected_items()]
        if ids:
            self.remove_ids(ids, f"Delete {len(ids)}")
            self.message.emit(f"{len(ids)} contour(s) deleted")

    def simplify_selected(self, tolerance: float):
        changes = {}
        for item in self.selected_items():
            poly = to_polygon(item.annotation.shape)
            simple = poly.simplified(tolerance)
            if len(simple.points) < len(poly.points) or not isinstance(
                item.annotation.shape, Polygon
            ):
                changes[item.annotation.id] = item.annotation.with_shape(simple, None)
        self.replace(changes, "Simplify")
        self.message.emit(f"{len(changes)} contour(s) simplified (tolerance {tolerance} px)")

    def convert_selected_to_polygon(self):
        changes = {
            i.annotation.id: i.annotation.with_shape(to_polygon(i.annotation.shape), None)
            for i in self.selected_items()
            if not isinstance(i.annotation.shape, Polygon)
        }
        self.replace(changes, "Convert to polygon")

    def set_contours_visible(self, visible: bool):
        self.contours_visible = visible
        for item in self.items.values():
            item.setVisible(visible)
            if not visible:
                item.setSelected(False)

    # --------------------------------------------------------------- tools
    def set_tool(self, tool):
        if self.tool is tool:
            return
        if self.tool:
            self.tool.deactivate()
        self.tool = tool
        tool.activate()
        self.update_cursor()

    def update_cursor(self):
        cursor = self.tool.cursor if self.tool else Qt.ArrowCursor
        self.view.viewport().setCursor(cursor)

    def scene_per_pixel(self) -> float:
        """Image pixels per screen pixel at the current zoom."""
        return 1.0 / max(self.view.zoom, 1e-9)
