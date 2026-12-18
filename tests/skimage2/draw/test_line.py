"""Tests for `line` and `line_aa` with the `start`, `stop` interface."""

import itertools
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from _skimage2.draw import line, line_aa
from _skimage2.draw._draw import _line_2d, _line_aa

METHODS = ('bresenham', 'dda')

# Every line, as ((r0, c0), (r1, c1)), between points on a 9 x 9 grid.
_coords = range(-4, 5)
_points = list(itertools.product(_coords, _coords))
LINES = list(itertools.product(_points, _points))
# The same, for an 11 x 11 grid with half-pixel spacing, for the 'dda' method.
_half_coords = [i / 2 for i in range(-5, 6)]
_half_points = list(itertools.product(_half_coords, _half_coords))
HALF_LINES = list(itertools.product(_half_points, _half_points))


def _point_list(coords):
    """Coordinate arrays as a list of pixel tuples, in order."""
    return list(zip(*(c.tolist() for c in coords)))


def _ref_bresenham(start, stop):
    """N-D Bresenham algorithm.

    Steps early on exact ties; walks from `start`.
    """
    start, stop = np.asarray(start), np.asarray(stop)
    delta = np.abs(stop - start)
    step = np.sign(stop - start)
    major = int(np.argmax(delta))
    n_steps = int(delta[major])
    error = 2 * delta - n_steps
    at = start.copy()
    out = []
    for _ in range(n_steps):
        out.append(tuple(at.tolist()))
        for axis in range(len(start)):
            if axis == major:
                continue
            if error[axis] >= 0:
                at[axis] += step[axis]
                error[axis] -= 2 * n_steps
            error[axis] += 2 * delta[axis]
        at[major] += step[major]
    out.append(tuple(stop.tolist()))
    return out


_HALF = Fraction(1, 2)


def _round_up_fraction(values):
    """Round each value to the nearest integer, with halves rounded up."""
    return tuple(int(np.floor(v + _HALF)) for v in values)


def _ref_dda(start, stop):
    """Sampled line, exact arithmetic, rounding halves up; walks from `start`."""
    start = [Fraction(v) for v in start]
    stop = [Fraction(v) for v in stop]
    deltas = [b - a for a, b in zip(start, stop)]
    n_steps = int(np.ceil(max(abs(d) for d in deltas)))
    out = [_round_up_fraction(start)]
    for k in range(1, n_steps + 1):  # Step along the line.
        p = Fraction(k, n_steps)  # Proportion of full line.
        samples = [s + delta * p for s, delta in zip(start, deltas)]
        out.append(_round_up_fraction(samples))
    return out


def _random_half_step_pairs(ndim, n, seed):
    """`n` pairs of `ndim`-D ends, as tuples, on a half-pixel grid in [-8, 8]."""
    rng = np.random.default_rng(seed)
    half_steps = np.arange(-16, 17) / 2  # -8, -7.5, ..., 8.
    ends = rng.choice(half_steps, (n, 2, ndim))
    return [(tuple(a), tuple(b)) for a, b in ends.tolist()]


def test_bresenham_2d_walk_matches_line_2d_and_ref():
    # Walking from `start`, the N-D Bresenham version of `line` matches
    # `_line_2d`, and the reference, pixel for pixel and in order.
    for (r0, c0), (r1, c1) in LINES:
        got = _point_list(line((r0, c0), (r1, c1), order_independent=False))
        assert got == _point_list(_line_2d(r0, c0, r1, c1))
        assert got == _ref_bresenham((r0, c0), (r1, c1))


@pytest.mark.parametrize('ndim', [1, 2, 3, 4, 5])
def test_bresenham_matches_ref_in_nd(ndim):
    rng = np.random.default_rng(ndim)
    for _ in range(200):
        start = rng.integers(-20, 21, ndim)
        stop = rng.integers(-20, 21, ndim)
        got = line(start, stop, order_independent=False)
        assert _point_list(got) == _ref_bresenham(start, stop)


def test_dda_exact_half_on_long_line():
    # From (0, 0) to (22, 15), the column at row 11 is 11 * 15 / 22 = 7.5, in
    # exact arithmetic, which rounds up to 8. `np.linspace` divides once to get
    # the step size, 15 / 22, then multiplies each step number by the step
    # size. 15 / 22 has no exact float value, so the stored step is slightly
    # too small, and 11 times it is 7.499999999999999, which would round to 7.
    # `line` with 'dda' multiplies first, (11 * 15) / 22, so it divides an
    # exact whole number once, and gets exactly 7.5, which does have an exact
    # float value.
    start = (0, 0)
    stop = (22, 15)
    # Major axis is rows.
    n_samples = stop[0] - start[0] + 1
    # Floating-point error in step size means value at position 11 is exactly
    # 7.5.
    pos = 11
    assert 7.4999 < np.linspace(start[1], stop[1], n_samples)[pos] < 7.5
    rr, cc = line(start, stop, method='dda')
    assert (rr[pos], cc[pos]) == (pos, 8)


def test_dda_walk_matches_ref():
    # Include long lines, where samples computed as `np.linspace` does can miss
    # an exact half, due to floating-point error (see
    # `test_dda_exact_half_on_long_line`).
    long_lines = [((0, 0), (d, m)) for d in range(-40, 41, 3) for m in range(-40, 41)]
    for a, b in LINES + HALF_LINES + long_lines + _random_half_step_pairs(3, 300, 0):
        got = _point_list(line(a, b, method='dda', order_independent=False))
        assert got == _ref_dda(a, b)


@pytest.mark.parametrize('order_independent', [True, False])
@pytest.mark.parametrize('ndim', [2, 3, 4])
def test_dda_no_gaps(ndim, order_independent):
    # Consecutive pixels are neighbors, also for ends that are not whole
    # numbers, on ascending and descending axes alike.
    pairs = HALF_LINES if ndim == 2 else _random_half_step_pairs(ndim, 2000, ndim)
    for a, b in pairs:
        coords = line(a, b, method='dda', order_independent=order_independent)
        # Distance along any one coordinate axis cannot be > 1.
        assert np.all(np.abs(np.diff(coords, axis=1)) <= 1), (a, b)


@pytest.mark.parametrize('method', METHODS)
def test_order_independent(method):
    pairs = LINES + (HALF_LINES if method == 'dda' else [])
    for a, b in pairs:
        forward = _point_list(line(a, b, method=method))
        backward = _point_list(line(b, a, method=method))
        # Same pixels, in reverse order.
        assert backward == forward[::-1]


@pytest.mark.parametrize('method', METHODS)
def test_order_independent_endpoint_false(method):
    for a, b in LINES:
        forward = _point_list(line(a, b, method=method, endpoint=False))
        backward = _point_list(line(b, a, method=method, endpoint=False))
        full = _point_list(line(a, b, method=method))
        # Each leaves out its own `stop`.
        assert forward == full[:-1]
        assert backward == full[::-1][:-1]


def test_dda_same_pixels_walking_either_way():
    # Rounding halves up picks the same pixel whichever way the walk goes. Use
    # ends that floats store exactly: for other ends, floating-point error can
    # differ between the two directions.
    for a, b in LINES + HALF_LINES:
        forward = _point_list(line(a, b, method='dda', order_independent=False))
        backward = _point_list(line(b, a, method='dda', order_independent=False))
        assert backward == forward[::-1]


def test_order_dependent_when_walking_from_start():
    # For Bresenham, the tie at column 2 is broken differently in the two
    # directions.
    a, b = (0, 0), (1, 4)
    forward = set(_point_list(line(a, b, order_independent=False)))
    backward = set(_point_list(line(b, a, order_independent=False)))
    assert forward != backward
    # With the default, both directions agree with the lexicographically
    # first end, here `a`.
    assert set(_point_list(line(b, a))) == forward


@pytest.mark.parametrize('method', METHODS)
def test_order_independent_false_matches_walk_when_start_comes_first(method):
    for a, b in LINES:
        if a <= b:
            assert _point_list(line(a, b, method=method)) == _point_list(
                line(a, b, method=method, order_independent=False)
            )


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('order_independent', [True, False])
# Odd and even shifts, to catch rounding halves to even, and a large shift, to
# check floating-point precision far from 0.
@pytest.mark.parametrize('shift', [(3, -5), (2, -4), (10**6, -(10**6))])
def test_translation_invariant(method, order_independent, shift):
    pairs = LINES + (HALF_LINES if method == 'dda' else [])
    kwargs = dict(method=method, order_independent=order_independent)
    for a, b in pairs:
        got = _point_list(line(np.add(a, shift), np.add(b, shift), **kwargs))
        moved = [
            tuple(np.add(p, shift).tolist()) for p in _point_list(line(a, b, **kwargs))
        ]
        assert got == moved


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('order_independent', [True, False])
def test_ends_length_and_connectivity(method, order_independent):
    for a, b in LINES:
        kwargs = dict(method=method, order_independent=order_independent)
        pixels = _point_list(line(a, b, **kwargs))
        assert pixels[0] == a
        assert pixels[-1] == b
        assert len(pixels) == max(abs(b[0] - a[0]), abs(b[1] - a[1])) + 1
        steps = np.abs(np.diff(np.array(pixels), axis=0))
        assert np.all(steps <= 1)
        open_point_list = _point_list(line(a, b, endpoint=False, **kwargs))
        assert open_point_list == pixels[:-1]


@pytest.mark.parametrize('method', METHODS)
def test_single_pixel(method):
    coords = line((1, 1, 1), (1, 1, 1), method=method)
    assert _point_list(coords) == [(1, 1, 1)]
    coords = line((1, 1, 1), (1, 1, 1), method=method, endpoint=False)
    assert len(coords) == 3
    assert all(len(c) == 0 for c in coords)


@pytest.mark.parametrize('method', METHODS)
def test_returns_tuple_of_intp_arrays(method):
    coords = line((0, 0, 0), (2, 4, 1), method=method)
    assert isinstance(coords, tuple)
    assert len(coords) == 3
    assert all(c.dtype == np.intp for c in coords)


def test_dda_float_ends():
    # Fixed values, as a check that does not depend on `_ref_dda`. Halves round
    # up, so the last coordinate of 2.5 becomes 3.
    coords = line([2, 1, 1], [5, 5, 2.5], method='dda')
    assert_array_equal(coords[0], [2, 3, 4, 4, 5])
    assert_array_equal(coords[1], [1, 2, 3, 4, 5])
    assert_array_equal(coords[2], [1, 1, 2, 2, 3])


@pytest.mark.parametrize('order_independent', [True, False])
def test_dda_ends_are_rounded_start_and_stop(order_independent):
    # Most tenths are not exact as floats, so a calculated end can fall just
    # below a half, and round the wrong way.
    rng = np.random.default_rng(0)
    tenth_steps = np.arange(-80, 81) / 10
    for start, stop in rng.choice(tenth_steps, (1000, 2, 2)):
        coords = np.array(
            line(start, stop, method='dda', order_independent=order_independent)
        )
        assert_array_equal(coords[:, 0], np.floor(start + 0.5))
        assert_array_equal(coords[:, -1], np.floor(stop + 0.5))


def test_bresenham_accepts_whole_floats_and_any_int_dtype():
    assert _point_list(line((0.0, 0.0), (1.0, 4.0))) == _point_list(
        line((0, 0), (1, 4))
    )
    assert _point_list(line(np.array([0, 0], np.int32), np.array([1, 4], np.int8))) == (
        _point_list(line((0, 0), (1, 4)))
    )


def test_bresenham_rejects_fractions():
    with pytest.raises(ValueError, match="method='dda'"):
        line((0, 0.5), (3, 4))


@pytest.mark.parametrize(
    'start, stop, kwargs, err, match',
    [
        ((0, 0), (1, 1), dict(method='wu'), ValueError, '`method` must be one of'),
        ((0, 0), (1, 1, 1), {}, ValueError, 'same number of coordinates'),
        ((), (), {}, ValueError, 'at least one coordinate'),
        ([[0, 0]], [[1, 1]], {}, ValueError, '1-D sequence'),
        ((0, np.inf), (1, 1), dict(method='dda'), ValueError, 'finite'),
        ((0, np.nan), (1, 1), {}, ValueError, 'finite'),
        (('a', 'b'), (1, 1), {}, TypeError, 'integers or floats'),
        ((True, False), (1, 1), {}, TypeError, 'integers or floats'),
    ],
)
def test_line_errors(start, stop, kwargs, err, match):
    with pytest.raises(err, match=match):
        line(start, stop, **kwargs)


def test_line_aa_matches_four_value_form():
    for (r0, c0), (r1, c1) in LINES:
        got = line_aa((r0, c0), (r1, c1))
        expected = _line_aa(r0, c0, r1, c1)
        for g, e in zip(got, expected):
            assert_array_equal(g, e)


def test_line_aa_errors():
    with pytest.raises(ValueError, match='two coordinates'):
        line_aa((0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match='whole numbers'):
        line_aa((0, 0.5), (1, 1))
