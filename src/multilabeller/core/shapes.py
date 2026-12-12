"""Annotation shapes, always expressed in IMAGE pixel coordinates.

Shapes are immutable: every edit returns a new shape. This keeps undo/redo
trivial (an undo step is just the previous list of shapes) and lets the GUI
share shape objects without defensive copies.

Every shape exposes the same small editing interface used by the GUI:

* ``to_points()``      -> (N, 2) float array, the closed outline
* ``handles()``        -> (K, 2) float array, editable control points
* ``move_handle(i, p)`` -> new shape with handle ``i`` moved to ``p``
* ``translated(dx, dy)`` -> new shape moved by (dx, dy)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Union

import cv2
import numpy as np

#: Angular resolution (degrees) used when circles/ellipses are converted to
#: contours. 1 degree matches the legacy Tk exporter (``cv2.ellipse2Poly``).
ARC_STEP_DEG = 1


def _as_points(points) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[1] == 1:  # OpenCV contour layout (N, 1, 2)
        arr = arr[:, 0, :]
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) points, got shape {arr.shape}")
    arr = np.array(arr, copy=True)
    arr.setflags(write=False)
    return arr


def _ellipse_points(cx, cy, a, b, angle_deg) -> np.ndarray:
    t = np.deg2rad(np.arange(0, 360, ARC_STEP_DEG))
    cos_t, sin_t = np.cos(t), np.sin(t)
    phi = math.radians(angle_deg)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    x = cx + a * cos_t * cos_p - b * sin_t * sin_p
    y = cy + a * cos_t * sin_p + b * sin_t * cos_p
    return np.stack([x, y], axis=1)


@dataclass(frozen=True, eq=False)
class Polygon:
    points: np.ndarray

    kind = "polygon"

    def __post_init__(self):
        object.__setattr__(self, "points", _as_points(self.points))

    def to_points(self) -> np.ndarray:
        return self.points

    def handles(self) -> np.ndarray:
        return self.points

    def move_handle(self, index: int, point) -> "Polygon":
        pts = np.array(self.points)
        pts[index] = point
        return Polygon(pts)

    def translated(self, dx: float, dy: float) -> "Polygon":
        return Polygon(self.points + (dx, dy))

    def remove_vertex(self, index: int) -> "Polygon":
        if len(self.points) <= 3:
            return self
        return Polygon(np.delete(self.points, index, axis=0))

    def nearest_edge(self, point) -> tuple[int, float]:
        """Return (index of the edge's first vertex, distance) of the closest edge."""
        p = np.asarray(point, dtype=np.float64)
        a = self.points
        b = np.roll(self.points, -1, axis=0)
        ab = b - a
        denom = np.maximum((ab**2).sum(axis=1), 1e-12)
        t = np.clip(((p - a) * ab).sum(axis=1) / denom, 0.0, 1.0)
        proj = a + ab * t[:, None]
        dist = np.sqrt(((proj - p) ** 2).sum(axis=1))
        i = int(np.argmin(dist))
        return i, float(dist[i])

    def insert_vertex(self, point) -> "Polygon":
        """Insert ``point`` on the closest edge."""
        i, _ = self.nearest_edge(point)
        return Polygon(np.insert(self.points, i + 1, point, axis=0))

    def simplified(self, tolerance: float) -> "Polygon":
        """Douglas-Peucker simplification; ``tolerance`` in image pixels."""
        if tolerance <= 0 or len(self.points) <= 3:
            return self
        approx = cv2.approxPolyDP(
            self.points.astype(np.float32).reshape(-1, 1, 2), tolerance, True
        )
        if len(approx) < 3:
            return self
        return Polygon(approx[:, 0, :])


@dataclass(frozen=True, eq=False)
class Circle:
    cx: float
    cy: float
    r: float

    kind = "circle"

    @classmethod
    def from_diameter(cls, p1, p2) -> "Circle":
        (x1, y1), (x2, y2) = p1, p2
        return cls((x1 + x2) / 2, (y1 + y2) / 2, math.hypot(x2 - x1, y2 - y1) / 2)

    def to_points(self) -> np.ndarray:
        return _ellipse_points(self.cx, self.cy, self.r, self.r, 0.0)

    def handles(self) -> np.ndarray:
        # 0: centre (moves the circle), 1: rim (changes the radius)
        return np.array([[self.cx, self.cy], [self.cx + self.r, self.cy]])

    def move_handle(self, index: int, point) -> "Circle":
        x, y = point
        if index == 0:
            return Circle(x, y, self.r)
        return Circle(self.cx, self.cy, max(math.hypot(x - self.cx, y - self.cy), 0.5))

    def translated(self, dx: float, dy: float) -> "Circle":
        return Circle(self.cx + dx, self.cy + dy, self.r)

    def with_radius(self, r: float) -> "Circle":
        return Circle(self.cx, self.cy, max(r, 0.5))


@dataclass(frozen=True, eq=False)
class Ellipse:
    cx: float
    cy: float
    a: float  # semi-axis along ``angle``
    b: float  # semi-axis perpendicular to ``angle``
    angle: float  # degrees, image coordinates (y pointing down)

    kind = "ellipse"

    @classmethod
    def from_axis(cls, p1, p2, b: float | None = None) -> "Ellipse":
        """Ellipse whose first axis goes from ``p1`` to ``p2``."""
        (x1, y1), (x2, y2) = p1, p2
        a = math.hypot(x2 - x1, y2 - y1) / 2
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        return cls((x1 + x2) / 2, (y1 + y2) / 2, a, a if b is None else b, angle)

    def axis_endpoints(self):
        phi = math.radians(self.angle)
        ux, uy = math.cos(phi), math.sin(phi)
        return (
            (self.cx - self.a * ux, self.cy - self.a * uy),
            (self.cx + self.a * ux, self.cy + self.a * uy),
        )

    def distance_to_axis(self, point) -> float:
        """Distance from ``point`` to the line of the first axis."""
        phi = math.radians(self.angle)
        nx, ny = -math.sin(phi), math.cos(phi)
        return abs((point[0] - self.cx) * nx + (point[1] - self.cy) * ny)

    def with_b(self, b: float) -> "Ellipse":
        return Ellipse(self.cx, self.cy, self.a, max(b, 0.5), self.angle)

    def to_points(self) -> np.ndarray:
        return _ellipse_points(self.cx, self.cy, self.a, self.b, self.angle)

    def handles(self) -> np.ndarray:
        # 0 and 1: ends of the first axis, 2: end of the second axis
        p1, p2 = self.axis_endpoints()
        phi = math.radians(self.angle)
        p3 = (self.cx - self.b * math.sin(phi), self.cy + self.b * math.cos(phi))
        return np.array([p1, p2, p3])

    def move_handle(self, index: int, point) -> "Ellipse":
        p1, p2 = self.axis_endpoints()
        if index == 0:
            return Ellipse.from_axis(point, p2, self.b)
        if index == 1:
            return Ellipse.from_axis(p1, point, self.b)
        return self.with_b(self.distance_to_axis(point))

    def translated(self, dx: float, dy: float) -> "Ellipse":
        return Ellipse(self.cx + dx, self.cy + dy, self.a, self.b, self.angle)


Shape = Union[Polygon, Circle, Ellipse]


def to_polygon(shape: Shape) -> Polygon:
    if isinstance(shape, Polygon):
        return shape
    return Polygon(shape.to_points())


def area(shape: Shape) -> float:
    if isinstance(shape, Circle):
        return math.pi * shape.r**2
    if isinstance(shape, Ellipse):
        return math.pi * shape.a * shape.b
    return abs(float(cv2.contourArea(shape.points.astype(np.float32))))


def to_contour(shape: Shape) -> np.ndarray:
    """Shape -> OpenCV contour (N, 1, 2) int32, the format stored in the .h5 files."""
    pts = np.rint(shape.to_points()).astype(np.int32)
    if len(pts) > 1:  # drop consecutive duplicates created by rounding
        keep = np.any(pts != np.roll(pts, 1, axis=0), axis=1)
        keep[0] = True
        pts = pts[keep]
    return pts.reshape(-1, 1, 2)


def from_contour(contour) -> Polygon:
    return Polygon(contour)
