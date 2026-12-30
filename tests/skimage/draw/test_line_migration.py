"""``skimage`` line functions and `polygon_perimeter` keep their behavior, warn."""

import itertools

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import _skimage2 as ski2
from _skimage2._shared.testing import assert_stacklevel
from _skimage2.draw._draw import _line_2d, _line_2d as unsorted_line
from skimage.draw import line, line_aa, line_nd, polygon_perimeter
from skimage.util import PendingSkimage2Change

from ...dependency_checks import uses_matplotlib

# Every line, as ((r0, c0), (r1, c1)), between points on a 9 x 9 grid.
_coords = range(-4, 5)
_points = list(itertools.product(_coords, _coords))
LINES = list(itertools.product(_points, _points))


def test_cython_line_walks_in_given_order():
    # The tests below this one use `_line_2d`, under the name `unsorted_line`, to
    # define a walk from the first end to the second. Justify that name, with
    # pixels worked out by hand.
    # At column 2, the exact line is halfway between rows 0 and 1. The walk
    # chooses the row nearer the end it is walking to. If `_line_2d` sorted the
    # ends, both directions would give the same row.
    forward = list(zip(*_line_2d(0, 0, 1, 4)))
    assert forward == [(0, 0), (0, 1), (1, 2), (1, 3), (1, 4)]
    backward = list(zip(*_line_2d(1, 4, 0, 0)))
    assert backward == [(1, 4), (1, 3), (0, 2), (0, 1), (0, 0)]


def _point_set(args):
    """Convert rr, cc, [...] line output to sets of (r, c, ...) point tuples."""
    return set(zip(*args))


def test_line_walks_from_first_end():
    # v1 `line` gives the pixels of the original Cython 2-D Bresenham, walking
    # from the first end to the second.
    n_different = 0
    for start, stop in LINES:
        forward = unsorted_line(*start, *stop)
        assert_array_equal(line(*start, *stop), forward)
        backward = unsorted_line(*stop, *start)
        n_different += _point_set(forward) != _point_set(backward)
    # Check that these lines can tell the two directions apart.
    assert n_different > 0


def test_line_aa_unchanged():
    # Checks argument processing for skimage line_aa wrapper.
    for (r0, c0), (r1, c1) in LINES:
        got = line_aa(r0, c0, r1, c1)
        expected = ski2.draw.line_aa((r0, c0), (r1, c1))
        for g, e in zip(got, expected, strict=True):
            assert_array_equal(g, e)


def _edge_pixels(r, c, *, sort_ends):
    """Pixels of each polygon edge, from the (unsorted) Cython 2-D Bresenham."""
    points = list(zip(r, c))
    pixels = set()
    for start, stop in zip(points, points[1:] + points[:1]):
        if sort_ends:
            start, stop = sorted([start, stop])
        pixels |= _point_set(unsorted_line(*start, *stop))
    return pixels


@uses_matplotlib
def test_polygon_perimeter_edge_order():
    # v1 computes each edge from its first vertex; v2, by default, from
    # whichever end sorts first. These differ because edges that go exactly
    # half-way between two pixels will give different detected line pixels
    # depending on direction.
    rng = np.random.default_rng(0)
    n_different = 0
    # Random triangles.
    for r, c in rng.integers(0, 21, size=(200, 2, 3)):
        walked = _edge_pixels(r, c, sort_ends=False)
        in_order = _edge_pixels(r, c, sort_ends=True)
        # v1 behavior is edge calculation in given direction.
        assert _point_set(polygon_perimeter(r, c)) == walked
        # v2 sorts each edge line before calculating.
        assert _point_set(ski2.draw.polygon_perimeter(r, c)) == in_order
        n_different += walked != in_order
    # Check that these polygons can tell the given vs sort direction apart.
    assert n_different > 0


@uses_matplotlib
def test_polygon_perimeter_porting_example():
    # The example in the porting note, where the v2 default differs.
    r, c = [0, 3, 1], [0, 0, 4]
    old = polygon_perimeter(r, c)
    new = ski2.draw.polygon_perimeter(r, c, order_independent=False)
    assert_array_equal(old, new)
    # But the default (order_independent=True) does differ.
    assert _point_set(old) != _point_set(ski2.draw.polygon_perimeter(r, c))


@pytest.mark.parametrize(
    'func, args, new_name',
    [
        (line, (0, 0, 1, 4), 'line'),
        (line_aa, (0, 0, 1, 4), 'line_aa'),
        (line_nd, ((0, 0), (1, 4)), 'line'),
    ],
)
def test_migration_warning(func, args, new_name):
    regex = (
        rf"`skimage.draw.{func.__name__}` is deprecated in favor of\s+"
        rf"`skimage2.draw.{new_name}`"
    )
    with pytest.warns(PendingSkimage2Change, match=regex) as record:
        func(*args)
    assert_stacklevel(record)


@uses_matplotlib
def test_polygon_perimeter_migration_warning():
    with pytest.warns(
        PendingSkimage2Change, match='`skimage2.draw.polygon_perimeter`'
    ) as record:
        polygon_perimeter([0, 3, 1], [0, 0, 4])
    assert_stacklevel(record)
