import math

import numpy as np
import pytest

from multilabeller.core.shapes import (
    Circle,
    Ellipse,
    Polygon,
    area,
    from_contour,
    to_contour,
    to_polygon,
)


def test_contour_format_matches_h5_layout():
    cnt = to_contour(Circle(50, 40, 10))
    assert cnt.dtype == np.int32 and cnt.ndim == 3 and cnt.shape[1:] == (1, 2)
    r = np.hypot(cnt[:, 0, 0] - 50, cnt[:, 0, 1] - 40)
    assert np.all(np.abs(r - 10) <= 1)
    # no consecutive duplicates after rounding
    assert not np.any(np.all(cnt[1:] == cnt[:-1], axis=2))


def test_polygon_roundtrip_through_contour():
    pts = [[10, 10], [30, 10], [30, 25], [10, 25]]
    poly = Polygon(pts)
    assert np.array_equal(to_contour(poly)[:, 0, :], pts)
    assert np.array_equal(from_contour(to_contour(poly)).points, pts)


def test_shapes_are_immutable():
    poly = Polygon([[0, 0], [10, 0], [0, 10]])
    with pytest.raises(ValueError):
        poly.points[0, 0] = 5
    moved = poly.move_handle(0, (1, 1))
    assert poly.points[0].tolist() == [0, 0] and moved.points[0].tolist() == [1, 1]


def test_polygon_vertex_editing():
    square = Polygon([[0, 0], [10, 0], [10, 10], [0, 10]])
    i, dist = square.nearest_edge((5, -1))
    assert i == 0 and dist == pytest.approx(1)
    inserted = square.insert_vertex((5, 0))
    assert inserted.points.tolist()[1] == [5, 0]
    assert len(inserted.remove_vertex(1).points) == 4
    triangle = Polygon([[0, 0], [10, 0], [0, 10]])
    assert triangle.remove_vertex(0) is triangle  # never below 3 points


def test_simplify_keeps_shape():
    dense = to_polygon(Circle(100, 100, 50))
    simple = dense.simplified(1.0)
    assert len(simple.points) < len(dense.points) / 3
    assert area(simple) == pytest.approx(area(dense), rel=0.03)


def test_circle_handles():
    c = Circle.from_diameter((0, 0), (20, 0))
    assert (c.cx, c.cy, c.r) == (10, 0, 10)
    assert c.move_handle(1, (10, 15)).r == pytest.approx(15)
    assert c.move_handle(0, (3, 4)).r == 10


def test_ellipse_from_axis_and_handles():
    e = Ellipse.from_axis((0, 0), (20, 0), b=5)
    assert (e.cx, e.cy, e.a, e.b, e.angle) == (10, 0, 10, 5, 0)
    h = e.handles()
    assert np.allclose(h, [[0, 0], [20, 0], [10, 5]])
    assert e.move_handle(2, (3, -8)).b == pytest.approx(8)
    e2 = e.move_handle(1, (0, 20))  # rotate the axis to vertical
    assert e2.angle == pytest.approx(90) and e2.a == pytest.approx(10) and e2.b == 5
    assert area(e) == pytest.approx(math.pi * 50)
    pts = e.to_points()
    assert pts[:, 0].min() == pytest.approx(0) and pts[:, 1].max() == pytest.approx(5)


def test_translated():
    for s in (Polygon([[0, 0], [4, 0], [0, 4]]), Circle(1, 1, 2), Ellipse(1, 1, 3, 2, 30)):
        moved = s.translated(5, -2)
        assert np.allclose(moved.to_points(), s.to_points() + (5, -2))
