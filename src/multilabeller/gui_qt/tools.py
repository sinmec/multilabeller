"""Interactive tools. Each tool turns mouse/keyboard input into shapes and hands
them to the canvas; they never touch the session directly."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainterPath
from PySide6.QtWidgets import QGraphicsPathItem, QGraphicsRectItem

from ..core.shapes import Circle, Ellipse, Polygon
from .items import COLOR_PREVIEW, COLOR_SELECTED, cosmetic_pen, points_to_polygon

CLOSE_DISTANCE_PX = 10  # click this close to the first vertex to close a polygon
FREEHAND_STEP_PX = 4  # point spacing while dragging in the polygon tool
EDGE_DISTANCE_PX = 10  # double-click this close to an edge to insert a vertex


def _xy(pos: QPointF):
    return (pos.x(), pos.y())


class Preview:
    """Temporary outline drawn while a shape is being created."""

    def __init__(self, canvas):
        self.canvas = canvas
        self.item = QGraphicsPathItem()
        self.item.setPen(cosmetic_pen(COLOR_PREVIEW, 1.5, Qt.DashLine))
        self.item.setZValue(1e9)
        canvas.scene.addItem(self.item)
        self.item.hide()

    def show(self, points, closed=True, vertices=()):
        path = QPainterPath()
        pts = np.asarray(points, dtype=float)
        if len(pts):
            path.addPolygon(points_to_polygon(pts))
            if closed and len(pts) > 2:
                path.closeSubpath()
        r = 3 * self.canvas.scene_per_pixel()
        for x, y in vertices:
            path.addEllipse(QPointF(x, y), r, r)
        self.item.setPath(path)
        self.item.show()

    def hide(self):
        self.item.hide()


class Tool:
    name = "tool"
    label = "Tool"
    cursor = Qt.CrossCursor
    help = ""

    def __init__(self, canvas):
        self.canvas = canvas

    def activate(self):
        pass

    def deactivate(self):
        self.cancel()

    # Return True when the event was used.
    def press(self, event, pos) -> bool:
        return False

    def move(self, event, pos) -> bool:
        return False

    def release(self, event, pos) -> bool:
        return False

    def double_click(self, event, pos) -> bool:
        return False

    def wheel(self, event, pos) -> bool:
        return False

    def commit(self) -> bool:  # Space
        return False

    def backspace(self) -> bool:
        return False

    def cancel(self) -> bool:  # Esc
        return False

    def px(self, n: float) -> float:
        """``n`` screen pixels in image pixels."""
        return n * self.canvas.scene_per_pixel()


def _wheel_steps(event) -> float:
    return event.angleDelta().y() / 120.0


# --------------------------------------------------------------------------
class PolygonTool(Tool):
    name = "polygon"
    label = "Contour (polygon / freehand)"
    help = (
        "Click to add vertices or drag to draw freehand. Space/Enter or a click on "
        "the first vertex closes it. Backspace removes the last vertex, Esc cancels."
    )

    def __init__(self, canvas):
        super().__init__(canvas)
        self.points: list[tuple[float, float]] = []
        self.dragging = False
        self.preview = Preview(canvas)
        self.cursor_pos = None

    def press(self, event, pos):
        if event.button() != Qt.LeftButton:
            return False
        p = _xy(pos)
        if len(self.points) >= 3 and math.dist(p, self.points[0]) <= self.px(CLOSE_DISTANCE_PX):
            self.finish()
            return True
        self.points.append(p)
        self.dragging = True
        self._update(p)
        return True

    def move(self, event, pos):
        p = _xy(pos)
        self.cursor_pos = p
        if self.dragging and event.buttons() & Qt.LeftButton and self.points:
            if math.dist(p, self.points[-1]) >= self.px(FREEHAND_STEP_PX):
                self.points.append(p)
        if self.points:
            self._update(p)
        return bool(self.points)

    def release(self, event, pos):
        self.dragging = False
        return False

    def _update(self, cursor):
        self.preview.show(self.points + [cursor], closed=False, vertices=self.points[:1])

    def finish(self):
        if len(self.points) < 3:
            self.canvas.message.emit("A contour needs at least 3 points")
            return
        self.canvas.add_shape(Polygon(self.points), text="Add contour")
        self.cancel()

    def commit(self):
        if not self.points:
            return False
        self.finish()
        return True

    def backspace(self):
        if not self.points:
            return False
        self.points.pop()
        if self.points:
            self._update(self.cursor_pos or self.points[-1])
        else:
            self.preview.hide()
        return True

    def cancel(self):
        had = bool(self.points)
        self.points = []
        self.dragging = False
        self.preview.hide()
        return had


# --------------------------------------------------------------------------
class CircleTool(Tool):
    name = "circle"
    label = "Circle (2 points)"
    help = "Click two opposite points of the circle (a diameter). Esc cancels."

    def __init__(self, canvas):
        super().__init__(canvas)
        self.p1 = None
        self.preview = Preview(canvas)

    def press(self, event, pos):
        if event.button() != Qt.LeftButton:
            return False
        if self.p1 is None:
            self.p1 = _xy(pos)
            return True
        circle = Circle.from_diameter(self.p1, _xy(pos))
        if circle.r >= 0.5:
            self.canvas.add_shape(circle, text="Add circle")
        self.cancel()
        return True

    def move(self, event, pos):
        if self.p1 is None:
            return False
        circle = Circle.from_diameter(self.p1, _xy(pos))
        self.preview.show(circle.to_points(), vertices=[self.p1, _xy(pos)])
        return True

    def cancel(self):
        had = self.p1 is not None
        self.p1 = None
        self.preview.hide()
        return had


# --------------------------------------------------------------------------
class WheelCircleTool(Tool):
    name = "wheel_circle"
    label = "Wheel circle"
    help = (
        "The circle follows the mouse; the wheel changes its radius (Shift = fine, "
        "Ctrl+wheel = zoom). Click or Space places it."
    )

    def __init__(self, canvas, radius: float = 10.0):
        super().__init__(canvas)
        self.radius = float(radius)
        self.pos = None
        self.preview = Preview(canvas)

    def _show(self):
        if self.pos is not None:
            c = Circle(self.pos[0], self.pos[1], self.radius)
            self.preview.show(c.to_points(), vertices=[self.pos])

    def move(self, event, pos):
        self.pos = _xy(pos)
        self._show()
        return True

    def wheel(self, event, pos):
        if event.modifiers() & Qt.ControlModifier:
            return False
        base = 1.02 if event.modifiers() & Qt.ShiftModifier else 1.1
        self.radius = max(0.5, self.radius * base ** _wheel_steps(event))
        self.pos = _xy(pos)
        self._show()
        self.canvas.message.emit(f"Radius: {self.radius:.1f} px")
        return True

    def press(self, event, pos):
        if event.button() != Qt.LeftButton:
            return False
        self.pos = _xy(pos)
        return self.commit()

    def commit(self):
        if self.pos is None:
            return False
        self.canvas.add_shape(Circle(self.pos[0], self.pos[1], self.radius), text="Add circle")
        return True

    def deactivate(self):
        self.pos = None
        self.preview.hide()

    def cancel(self):
        self.preview.hide()
        return False


# --------------------------------------------------------------------------
class EllipseTool(Tool):
    name = "ellipse"
    label = "Ellipse"
    help = (
        "Click both ends of one axis, then move the mouse (or use the wheel) to set "
        "the other axis; click or Space to finish. Esc cancels."
    )

    def __init__(self, canvas):
        super().__init__(canvas)
        self.p1 = None
        self.ellipse: Ellipse | None = None  # set after the second click
        self.preview = Preview(canvas)

    def press(self, event, pos):
        if event.button() != Qt.LeftButton:
            return False
        p = _xy(pos)
        if self.p1 is None:
            self.p1 = p
        elif self.ellipse is None:
            e = Ellipse.from_axis(self.p1, p)
            if e.a < 0.5:
                return True
            self.ellipse = e.with_b(e.distance_to_axis(p) or e.a)
            self._show()
        else:
            self.commit()
        return True

    def move(self, event, pos):
        p = _xy(pos)
        if self.p1 is None:
            return False
        if self.ellipse is None:
            e = Ellipse.from_axis(self.p1, p)
            self.preview.show(e.to_points(), vertices=[self.p1, p])
        else:
            self.ellipse = self.ellipse.with_b(self.ellipse.distance_to_axis(p))
            self._show()
        return True

    def wheel(self, event, pos):
        if self.ellipse is None or event.modifiers() & Qt.ControlModifier:
            return False
        step = self.px(1) * (0.25 if event.modifiers() & Qt.ShiftModifier else 2)
        self.ellipse = self.ellipse.with_b(self.ellipse.b + step * _wheel_steps(event))
        self._show()
        return True

    def _show(self):
        e = self.ellipse
        self.preview.show(e.to_points(), vertices=[tuple(p) for p in e.handles()])

    def commit(self):
        if self.ellipse is None:
            return False
        self.canvas.add_shape(self.ellipse, text="Add ellipse")
        self.cancel()
        return True

    def cancel(self):
        had = self.p1 is not None
        self.p1 = None
        self.ellipse = None
        self.preview.hide()
        return had


# --------------------------------------------------------------------------
class SelectTool(Tool):
    name = "select"
    label = "Select / edit"
    cursor = Qt.ArrowCursor
    help = (
        "Click selects (Shift/Ctrl adds), drag on empty space selects by area, drag "
        "a selected contour moves it. Drag the white handles to edit; double-click an "
        "edge adds a vertex; right-click a vertex removes it. Backspace/Delete removes "
        "the selected contours."
    )

    def __init__(self, canvas):
        super().__init__(canvas)
        self.mode = None
        self.start = None
        self.handle = None  # (item, index)
        self.rubber = QGraphicsRectItem()
        self.rubber.setPen(cosmetic_pen(COLOR_SELECTED, 1, Qt.DashLine))
        self.rubber.setZValue(1e9)
        canvas.scene.addItem(self.rubber)
        self.rubber.hide()

    def press(self, event, pos):
        additive = bool(event.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier))
        handle = self.canvas.handle_at(pos)

        if event.button() == Qt.RightButton:
            if handle and isinstance(handle.owner.annotation.shape, Polygon):
                ann = handle.owner.annotation
                shape = ann.shape.remove_vertex(handle.index)
                if shape is ann.shape:
                    self.canvas.message.emit("A contour needs at least 3 points")
                else:
                    self.canvas.replace({ann.id: ann.with_shape(shape)}, "Remove vertex")
                return True
            return False

        if event.button() != Qt.LeftButton:
            return False

        if handle and not additive:
            self.mode, self.handle = "handle", (handle.owner, handle.index)
            return True

        item = self.canvas.item_at(pos)
        if item is not None:
            if additive:
                item.setSelected(not item.isSelected())
                self.mode = None
                return True
            if not item.isSelected():
                self.canvas.select_only([item])
            self.mode, self.start = "move", pos
            return True

        if not additive:
            self.canvas.clear_selection()
        self.mode, self.start = "rubber", pos
        self.rubber.setRect(QRectF(pos, pos))
        self.rubber.show()
        return True

    def move(self, event, pos):
        if self.mode == "handle":
            item, index = self.handle
            item.set_preview(item.annotation.shape.move_handle(index, _xy(pos)))
        elif self.mode == "move":
            delta = pos - self.start
            for item in self.canvas.selected_items():
                item.setPos(delta)
        elif self.mode == "rubber":
            self.rubber.setRect(QRectF(self.start, pos).normalized())
        else:
            return False
        return True

    def release(self, event, pos):
        mode, self.mode = self.mode, None
        if mode == "handle":
            item, _ = self.handle
            self.handle = None
            if item.preview_shape is not None:
                ann = item.annotation
                self.canvas.replace({ann.id: ann.with_shape(item.preview_shape)}, "Edit vertex")
            return True
        if mode == "move":
            delta = pos - self.start
            items = self.canvas.selected_items()
            if math.hypot(delta.x(), delta.y()) < self.px(1):
                for item in items:
                    item.setPos(0, 0)
                return True
            self.canvas.replace(
                {
                    i.annotation.id: i.annotation.with_shape(
                        i.annotation.shape.translated(delta.x(), delta.y())
                    )
                    for i in items
                },
                f"Move {len(items)}",
            )
            return True
        if mode == "rubber":
            rect = self.rubber.rect()
            self.rubber.hide()
            if rect.width() > 0 or rect.height() > 0:
                for item in self.canvas.items.values():
                    if item.isVisible() and rect.intersects(item.sceneBoundingRect()):
                        if item.collidesWithPath(self._rect_path(rect), Qt.IntersectsItemShape):
                            item.setSelected(True)
            return True
        return False

    @staticmethod
    def _rect_path(rect):
        path = QPainterPath()
        path.addRect(rect)
        return path

    def double_click(self, event, pos):
        if event.button() != Qt.LeftButton:
            return False
        for item in self.canvas.selected_items():
            shape = item.annotation.shape
            if not isinstance(shape, Polygon) or not item.handles_allowed():
                continue
            _, dist = shape.nearest_edge(_xy(pos))
            if dist <= self.px(EDGE_DISTANCE_PX):
                self.canvas.replace(
                    {item.annotation.id: item.annotation.with_shape(shape.insert_vertex(_xy(pos)))},
                    "Insert vertex",
                )
                return True
        return False

    def cancel(self):
        if self.mode == "handle" and self.handle:
            self.handle[0].set_preview(None)
        elif self.mode == "move":
            for item in self.canvas.selected_items():
                item.setPos(0, 0)
        self.mode = None
        self.handle = None
        self.rubber.hide()
        if self.canvas.selected_items():
            self.canvas.clear_selection()
            return True
        return False

    def deactivate(self):
        self.mode = None
        self.rubber.hide()
