"""QGraphicsItems that display annotations. They only *display* shapes; all
changes go through :class:`~multilabeller.gui_qt.canvas.AnnotationCanvas`."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsRectItem,
    QStyle,
    QStyleOptionGraphicsItem,
)

from ..core.annotations import Annotation, is_detector_source
from ..core.shapes import Polygon, Shape

COLOR_MANUAL = QColor(255, 40, 40)
COLOR_DETECTOR = QColor(255, 200, 0)
COLOR_SELECTED = QColor(0, 220, 255)
COLOR_PREVIEW = QColor(0, 255, 0)
FILL_SELECTED = QColor(0, 220, 255, 50)

HANDLE_SIZE = 8


def cosmetic_pen(color: QColor, width: float, style=Qt.SolidLine) -> QPen:
    pen = QPen(color, width, style)
    pen.setCosmetic(True)  # constant width on screen, whatever the zoom
    return pen


def points_to_polygon(points: np.ndarray) -> QPolygonF:
    return QPolygonF([QPointF(float(x), float(y)) for x, y in points])


def shape_path(shape: Shape, closed: bool = True) -> QPainterPath:
    path = QPainterPath()
    pts = shape.to_points() if not isinstance(shape, np.ndarray) else shape
    if len(pts) == 0:
        return path
    path.addPolygon(points_to_polygon(pts))
    if closed:
        path.closeSubpath()
    return path


class HandleItem(QGraphicsRectItem):
    """Square control point with a constant size on screen."""

    def __init__(self, parent: "AnnotationItem", index: int, pos: QPointF):
        h = HANDLE_SIZE / 2
        super().__init__(QRectF(-h, -h, 2 * h, 2 * h), parent)
        self.index = index
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setPen(cosmetic_pen(QColor(0, 0, 0), 1))
        self.setBrush(QBrush(QColor(255, 255, 255)))
        self.setPos(pos)
        self.setZValue(1)

    @property
    def owner(self) -> "AnnotationItem":
        return self.parentItem()


class AnnotationItem(QGraphicsPathItem):
    def __init__(self, annotation: Annotation, thickness: float, max_handles: int):
        super().__init__()
        self.thickness = thickness
        self.max_handles = max_handles
        self.annotation = annotation
        self.preview_shape: Shape | None = None
        self.handles: list[HandleItem] = []
        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.set_annotation(annotation)

    # ------------------------------------------------------------- content
    @property
    def shape_data(self) -> Shape:
        return self.preview_shape or self.annotation.shape

    def set_annotation(self, annotation: Annotation):
        self.annotation = annotation
        self.preview_shape = None
        self.setPos(0, 0)
        self._refresh()

    def set_preview(self, shape: Shape | None):
        """Show ``shape`` without committing it (while dragging)."""
        self.preview_shape = shape
        self._refresh()

    def _refresh(self):
        self.setPath(shape_path(self.shape_data))
        self._update_pen()
        self._update_handles()

    def _update_pen(self):
        if self.isSelected():
            color = COLOR_SELECTED
        elif is_detector_source(self.annotation.source):
            color = COLOR_DETECTOR
        else:
            color = COLOR_MANUAL
        self.setPen(cosmetic_pen(color, self.thickness))

    # ------------------------------------------------------------- handles
    def handles_allowed(self) -> bool:
        shape = self.shape_data
        return not isinstance(shape, Polygon) or len(shape.points) <= self.max_handles

    def _clear_handles(self):
        for h in self.handles:
            scene = h.scene()
            h.setParentItem(None)
            if scene is not None:
                scene.removeItem(h)
        self.handles = []

    def _update_handles(self):
        if not self.isSelected() or not self.handles_allowed():
            self._clear_handles()
            return
        pts = self.shape_data.handles()
        if len(pts) != len(self.handles):
            self._clear_handles()
            self.handles = [
                HandleItem(self, i, QPointF(*p)) for i, p in enumerate(pts)
            ]
        else:
            for h, p in zip(self.handles, pts):
                h.setPos(QPointF(*p))

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemSelectedHasChanged:
            self._update_pen()
            self._update_handles()
        return super().itemChange(change, value)

    # --------------------------------------------------------------- paint
    def paint(self, painter, option, widget=None):
        opt = QStyleOptionGraphicsItem(option)
        opt.state &= ~QStyle.State_Selected  # no dashed Qt selection box
        if self.isSelected():
            painter.fillPath(self.path(), FILL_SELECTED)
        super().paint(painter, opt, widget)
