import numpy as np
import pytest
from numpy.testing import assert_almost_equal, assert_equal

from _skimage2 import data, transform, feature
from _skimage2._shared.testing import run_in_parallel
from _skimage2.draw import circle_perimeter, ellipse_perimeter, line


@run_in_parallel()
def test_hough_line():
    # Generate a test image
    img = np.zeros((100, 150), dtype=int)
    rr, cc = line(60, 130, 80, 10)
    img[rr, cc] = 1

    out, angles, d = transform.hough_line(img)

    y, x = np.where(out == out.max())
    dist = d[y[0]]
    theta = angles[x[0]]

    assert_almost_equal(dist, 80.0, 1)
    assert_almost_equal(theta, 1.41, 1)


def test_hough_line_angles():
    img = np.zeros((10, 10))
    img[0, 0] = 1

    out, angles, d = transform.hough_line(img, np.linspace(0, 360, 10))

    assert_equal(len(angles), 10)


def test_hough_line_bad_input():
    img = np.zeros(100)
    img[10] = 1

    # Expected error, img must be 2D
    with pytest.raises(ValueError):
        transform.hough_line(img, np.linspace(0, 360, 10))


def test_probabilistic_hough():
    # Generate a test image
    img = np.zeros((100, 100), dtype=int)
    for i in range(25, 75):
        img[100 - i, i] = 100
        img[i, i] = 100

    _check_seeded_probabilistic_hough_lines(
        seed=1964,
        n_batches=50,
        expected=[[(25, 25), (74, 74)], [(25, 75), (74, 26)]],
        img=img,
        threshold=10,
        line_gap=1,
        line_length=10,
    )

    # Execute with default theta (Smoke test).
    transform.probabilistic_hough_line(img, line_length=10, line_gap=3)


def test_probabilistic_hough_seed():
    # Load image that is likely to give a randomly varying number of lines
    image = data.checkerboard()
    edges = feature.canny(image, sigma=2, low_threshold=1, high_threshold=25)
    # Use constant seed to ensure a deterministic output
    lines = transform.probabilistic_hough_line(
        edges, threshold=50, line_length=50, line_gap=5, rng=41537233
    )
    # This is a regression test.  It does not assert
    # the answer is correct, only that it was the result we got
    # when running the test on a known version of the code.
    assert len(lines) == 28


def test_probabilistic_hough_bad_input():
    img = np.zeros(100)
    img[10] = 1

    # Expected error, img must be 2D
    with pytest.raises(ValueError):
        transform.probabilistic_hough_line(img)


def _sort_probabilistic_hough_lines(lines):
    """Sort each line by x, y, sort lines by contents.

    This outputs lines as a list in a predictable order, given line contents.
    """
    sorted_lines = []
    for ln in lines:
        sorted_lines.append(sorted(ln, key=lambda x: (x[0], x[1])))
    return sorted(sorted_lines)


def _sorted_probabilistic_hough_line(*args, **kwargs):
    """Call `probabilistic_hough_line`, then return its sorted output."""
    return _sort_probabilistic_hough_lines(
        transform.probabilistic_hough_line(*args, **kwargs)
    )


def _check_seeded_probabilistic_hough_lines(
    *, seed, n_batches, expected, img, **kwargs
):
    r"""Check that seeded random lines are equivalent to those in `expected`

    Create multiple (`n_batches`), but predictable, batches of random lines and
    check that each matches the lines in `expected`.

    Parameters
    ----------
    seed : int
        Initial seed for to generate seed RNG
    n_batches : int
        Number of calls to `_sorted_probabilistic_hough_line` (and therefore
        `probablistic_hough_line`), to generate a new set of lines.
    expected : list
        Expected (and sorted) lines from each call to
        `_sorted_probabilistic_hough_line`.
    img : array
        Image as input to `_sorted_probabilistic_hough_line` (and therefore
        `probablistic_hough_line`),
    \*\*kwargs : dict
        Keyword arguments passed to `_sorted_probabilistic_hough_line`
        (and therefore `probablistic_hough_line`),
    """
    # Seed because of occasional errors from shorter lines. These happen
    # because of the random order of point selection that sometimes leads
    # to identification of part-lines (where the identified line is close to,
    # but not exactly matching the real line).
    seed_gen = np.random.default_rng(seed)  # RNG for generating seeds.
    for rng_seed in seed_gen.integers(np.iinfo(np.int64).max, size=n_batches):
        # Start new RNG at (randomly generated) seed.
        # Enforce shorter gap
        assert _sorted_probabilistic_hough_line(img, rng=rng_seed, **kwargs) == expected


def test_probabilistic_hough_examples():
    # Single line in Left-Right (x)
    img = np.zeros((40, 40))
    L = 20  # Line length.
    img[5, 10 : (10 + L)] = 1
    x_line = [(10, 5), (9 + L, 5)]
    y_line = [(5, 10), (5, 9 + L)]
    lines = _sorted_probabilistic_hough_line(img, line_length=L - 1)
    assert lines == [x_line]
    # Line length too short.  Note line length is pixel distance between end
    # points - line from [0, 0] through [0, 3] is length 3.
    assert _sorted_probabilistic_hough_line(img, line_length=L) == []

    # Single line in Up-Down (y)
    lines = _sorted_probabilistic_hough_line(img.T, line_length=L - 1)
    assert lines == [y_line]

    # Two lines (x, y)
    both = img + img.T
    lines = _sorted_probabilistic_hough_line(both, line_length=L - 1)
    assert lines == [y_line, x_line]

    # Add two (left to right, right-to-left) diagonal lines.
    more = both.copy()
    offset = 15
    n = 20  # Lateral (LR, UD, Chebyshev) length of diagonal line.
    back_off = offset + n - 1
    for i in range(n):
        oi = offset + i
        more[oi, oi] = 1
        more[back_off - i, oi] = 1
    diags = [
        [(offset, offset), (back_off, back_off)],
        [(offset, back_off), (back_off, offset)],
    ]
    _check_seeded_probabilistic_hough_lines(
        seed=1964,
        n_batches=10,
        expected=[y_line, x_line] + diags,
        img=more,
        line_gap=2,
        line_length=L - 1,
    )

    # Filter by length of diagonals.  Get only the diagonals back.
    len_diag = int(np.floor(np.sqrt(2 * (n - 1) ** 2)))
    assert (
        _sorted_probabilistic_hough_line(more, line_gap=2, line_length=len_diag)
        == diags
    )

    # Check gap behaves as expected.
    assert _sorted_probabilistic_hough_line(img, line_gap=0, line_length=L - 1) == [
        x_line
    ]

    gappy = img.copy()
    gappy[5, 12] = 0
    assert _sorted_probabilistic_hough_line(gappy, line_gap=0, line_length=L - 1) == []
    assert _sorted_probabilistic_hough_line(gappy, line_gap=1, line_length=L - 1) == [
        x_line
    ]

    gappy[5, 13:15] = 0
    assert _sorted_probabilistic_hough_line(gappy, line_gap=2, line_length=L - 1) == []
    assert _sorted_probabilistic_hough_line(gappy, line_gap=3, line_length=L - 1) == [
        x_line
    ]


@pytest.mark.parametrize('n_lines', range(2, 21, 4))
def test_probabilistic_hough_recall_precision(n_lines):
    # From J. Matas, C. Galamhos and J. Kittler, "Progressive probabilistic
    # Hough transform", authors copy at
    # <https://cmp.felk.cvut.cz/~matas/papers/matas-bmvc98.pdf> as of
    # 2026-05-26 - quote:
    #
    # """
    # A hundred images containing a fixed number of randomly positioned lines
    # were synthetically generated, the only source of noise being in the
    # digitisation of the lines themselves. Figure 4 shows a typical image used
    # in the experiment, the image resolution was 256 both horizontally and
    # vertically, the lines were hundred pixels long. The number of lines
    # varied between 2 and 20
    # """
    rng = np.random.default_rng(1939)
    shape = (256, 256)
    line_length = 100
    lines = _gen_lines(shape, n_lines, line_length, margins=1, rng=rng)
    precision, recall = precision_recall(lines, shape, line_length // 2, rng)
    assert precision >= 0.75
    assert recall >= 0.75


def test_probabilistic_hough_scores():
    # Test a specific shape, line_length, n_lines with many iterations.
    shape = (256, 256)
    line_length = 100
    n_lines = 20
    rng = np.random.default_rng(1966)
    lines = _gen_lines(shape, n_lines, line_length, margins=1, rng=rng)
    n_iters = 1000
    results = np.zeros((n_iters, 2))
    for i in range(n_iters):
        results[i, :] = precision_recall(lines, shape, line_length // 2, rng=rng)
    precision, recall = np.mean(results, axis=0)
    assert precision >= 0.92
    assert recall >= 0.75


def precision_recall(lines, shape, threshold, rng=None):
    """Calculate precision and recall of `probabilistic_hough_line` for given lines."""
    out_img = write_lines(lines, shape)
    out_lines = transform.probabilistic_hough_line(
        out_img, threshold=threshold, line_gap=2, line_length=50, rng=rng
    )
    detected_img = write_lines(out_lines, shape)
    out_tf, detected_tf = [img.astype(bool) for img in (out_img, detected_img)]
    tp = np.sum(detected_tf & out_tf)
    fp = np.sum(detected_tf & ~out_tf)
    denom = tp + fp  # Can be 0
    precision = tp / denom if denom else 0.0
    recall = tp / np.sum(out_img)
    return precision, recall


def test_gen_lines():
    sq_size = 256
    shape = (sq_size, sq_size)
    line_length = 20
    n_lines = 100
    margins = 1
    # lines, start_end, xy
    lines = _gen_lines(shape, n_lines, line_length, margins=margins)
    within = (lines >= margins) & (lines <= (sq_size - margins))
    within_per_line = np.all(within, axis=(1, 2))
    # Rounding may push rare points beyond margins.
    assert np.sum(within_per_line) >= (n_lines - 2)
    line_vecs = lines[:, 1, :] - lines[:, 0, :]  # Gives lines, x-y distances.
    lengths = np.sqrt(np.sum(line_vecs**2, axis=1))
    assert np.all(np.abs(lengths - line_length) < 0.75)


def rand_pts(size, lims, rng):
    return np.stack(
        (rng.integers(*lims[0], size=size), rng.integers(*lims[1], size=size)), axis=1
    )


def _raw_rand_lines(size, lims, line_length, rng):
    # Output is array (line, start_end, ij)
    start_points = rand_pts(size, lims, rng)
    raw_end_points = rand_pts(size, lims, rng)
    vecs = raw_end_points - start_points
    vlengths = np.sqrt(np.sum(vecs**2, axis=1))[:, None]
    uvecs = vecs / np.where(vlengths, vlengths, 1e-16)
    end_points = np.round(start_points + uvecs * line_length)
    return np.stack((start_points, end_points), axis=1)


def good_rand_lines(size, shape, margins, line_length, rng):
    # Output is array (line, start_end, ij)
    out = np.zeros((0, 2, 2))
    lims = _get_lims(shape, margins)
    st_lims, end_lims = lims.T
    n_iters = size * 100
    for i in range(n_iters):
        raw_lines = _raw_rand_lines(size, lims, line_length, rng)
        within = np.all(
            (raw_lines >= st_lims[None, None, :])
            & (raw_lines <= end_lims[None, None, :]),
            axis=(1, 2),
        )
        out = np.concatenate((out, raw_lines[within]), axis=0)
        if len(out) >= size:
            break
    else:
        raise ValueError('Too many iterations finding lines')
    return out[:size]


def _get_lims(shape, margins):
    margins = np.array(margins)
    if margins.shape == ():
        margins = np.ones(len(shape)) * margins
    return np.stack((margins, shape - margins), axis=1)


def _gen_lines(shape, n_lines, line_length, margins=0, rng=None):
    rng = np.random.default_rng(rng)
    ij_lines = good_rand_lines(n_lines, shape, margins, line_length, rng)
    # Input is lines, start_end, i_j; convert to lines, start_end, x_y
    # for compatibility ph output.
    return np.flip(ij_lines, 2)


def write_lines(lines, img):
    if isinstance(img, (list, tuple)):  # Shape specifier.
        img = np.zeros(img)
    for start, end in np.round(lines).astype(int):
        # Reverse xy to give ij
        i_coords, j_coords = line(start[1], start[0], end[1], end[0])
        img[i_coords, j_coords] = 1
    return img


def test_hough_line_peaks():
    img = np.zeros((100, 150), dtype=int)
    rr, cc = line(60, 130, 80, 10)
    img[rr, cc] = 1

    out, angles, d = transform.hough_line(img)

    out, theta, dist = transform.hough_line_peaks(out, angles, d)

    assert_equal(len(dist), 1)
    assert_almost_equal(dist[0], 81.0, 1)
    assert_almost_equal(theta[0], 1.41, 1)


def test_hough_line_peaks_ordered():
    # Regression test per PR #1421
    testim = np.zeros((256, 64), dtype=bool)

    testim[50:100, 20] = True
    testim[20:225, 25] = True
    testim[15:35, 50] = True
    testim[1:-1, 58] = True

    hough_space, angles, dists = transform.hough_line(testim)

    hspace, _, _ = transform.hough_line_peaks(hough_space, angles, dists)
    assert hspace[0] > hspace[1]


def test_hough_line_peaks_single_line():
    # Regression test for gh-6187, gh-4129

    # create an empty test image
    img = np.zeros((100, 100), dtype=bool)
    # draw a horizontal line into our test image
    img[30, :] = 1

    hough_space, angles, dist = transform.hough_line(img)

    best_h_space, best_angles, best_dist = transform.hough_line_peaks(
        hough_space, angles, dist
    )
    assert len(best_angles) == 1
    assert len(best_dist) == 1
    expected_angle = -np.pi / 2
    expected_dist = -30
    assert abs(best_angles[0] - expected_angle) < 0.01
    assert abs(best_dist[0] - expected_dist) < 0.01


def test_hough_line_peaks_dist():
    img = np.zeros((100, 100), dtype=bool)
    img[:, 30] = True
    img[:, 40] = True
    hspace, angles, dists = transform.hough_line(img)
    assert (
        len(transform.hough_line_peaks(hspace, angles, dists, min_distance=5)[0]) == 2
    )
    assert (
        len(transform.hough_line_peaks(hspace, angles, dists, min_distance=15)[0]) == 1
    )


def test_hough_line_peaks_angle():
    check_hough_line_peaks_angle()


def check_hough_line_peaks_angle():
    img = np.zeros((100, 100), dtype=bool)
    img[:, 0] = True
    img[0, :] = True

    hspace, angles, dists = transform.hough_line(img)
    assert len(transform.hough_line_peaks(hspace, angles, dists, min_angle=45)[0]) == 2
    assert len(transform.hough_line_peaks(hspace, angles, dists, min_angle=90)[0]) == 1

    theta = np.linspace(0, np.pi, 100)
    hspace, angles, dists = transform.hough_line(img, theta)
    assert len(transform.hough_line_peaks(hspace, angles, dists, min_angle=45)[0]) == 2
    assert len(transform.hough_line_peaks(hspace, angles, dists, min_angle=90)[0]) == 1

    theta = np.linspace(np.pi / 3, 4.0 / 3 * np.pi, 100)
    hspace, angles, dists = transform.hough_line(img, theta)
    assert len(transform.hough_line_peaks(hspace, angles, dists, min_angle=45)[0]) == 2
    assert len(transform.hough_line_peaks(hspace, angles, dists, min_angle=90)[0]) == 1


def test_hough_line_peaks_num():
    img = np.zeros((100, 100), dtype=bool)
    img[:, 30] = True
    img[:, 40] = True
    hspace, angles, dists = transform.hough_line(img)
    assert (
        len(
            transform.hough_line_peaks(
                hspace, angles, dists, min_distance=0, min_angle=0, num_peaks=1
            )[0]
        )
        == 1
    )


def test_hough_line_peaks_zero_input():
    # Test to make sure empty input doesn't cause a failure
    img = np.zeros((100, 100), dtype='uint8')
    theta = np.linspace(0, np.pi, 100)
    hspace, angles, dists = transform.hough_line(img, theta)
    h, a, d = transform.hough_line_peaks(hspace, angles, dists)
    assert_equal(a, np.array([]))


def test_hough_line_peaks_single_angle():
    # Regression test for gh-4814
    # This code snippet used to raise an IndexError
    rng = np.random.RandomState(3663933399)
    img = rng.random((100, 100))
    tested_angles = np.array([np.pi / 2])
    h, theta, d = transform.hough_line(img, theta=tested_angles)
    accum, angles, dists = transform.hough_line_peaks(h, theta, d, threshold=2)


@run_in_parallel()
def test_hough_circle():
    # Prepare picture
    img = np.zeros((120, 100), dtype=int)
    radius = 20
    x_0, y_0 = (99, 50)
    y, x = circle_perimeter(y_0, x_0, radius)
    img[x, y] = 1

    out1 = transform.hough_circle(img, radius)
    out2 = transform.hough_circle(img, [radius])
    assert_equal(out1, out2)
    out = transform.hough_circle(img, np.array([radius], dtype=np.intp))
    assert_equal(out, out1)
    x, y = np.where(out[0] == out[0].max())
    assert_equal(x[0], x_0)
    assert_equal(y[0], y_0)


def test_hough_circle_extended():
    # Prepare picture
    # The circle center is outside the image
    img = np.zeros((100, 100), dtype=int)
    radius = 20
    x_0, y_0 = (-5, 50)
    y, x = circle_perimeter(y_0, x_0, radius)
    img[x[np.where(x > 0)], y[np.where(x > 0)]] = 1

    out = transform.hough_circle(
        img, np.array([radius], dtype=np.intp), full_output=True
    )

    x, y = np.where(out[0] == out[0].max())
    # Offset for x_0, y_0
    assert_equal(x[0], x_0 + radius)
    assert_equal(y[0], y_0 + radius)


def test_hough_circle_peaks():
    x_0, y_0, rad_0 = (99, 50, 20)
    img = np.zeros((120, 100), dtype=int)
    y, x = circle_perimeter(y_0, x_0, rad_0)
    img[x, y] = 1

    x_1, y_1, rad_1 = (49, 60, 30)
    y, x = circle_perimeter(y_1, x_1, rad_1)
    img[x, y] = 1

    radii = [rad_0, rad_1]
    hspaces = transform.hough_circle(img, radii)
    out = transform.hough_circle_peaks(
        hspaces,
        radii,
        min_xdistance=1,
        min_ydistance=1,
        threshold=None,
        num_peaks=np.inf,
        total_num_peaks=np.inf,
    )
    s = np.argsort(out[3])  # sort by radii
    assert_equal(out[1][s], np.array([y_0, y_1]))
    assert_equal(out[2][s], np.array([x_0, x_1]))
    assert_equal(out[3][s], np.array([rad_0, rad_1]))


def test_hough_circle_peaks_total_peak():
    img = np.zeros((120, 100), dtype=int)

    x_0, y_0, rad_0 = (99, 50, 20)
    y, x = circle_perimeter(y_0, x_0, rad_0)
    img[x, y] = 1

    x_1, y_1, rad_1 = (49, 60, 30)
    y, x = circle_perimeter(y_1, x_1, rad_1)
    img[x, y] = 1

    radii = [rad_0, rad_1]
    hspaces = transform.hough_circle(img, radii)
    out = transform.hough_circle_peaks(
        hspaces,
        radii,
        min_xdistance=1,
        min_ydistance=1,
        threshold=None,
        num_peaks=np.inf,
        total_num_peaks=1,
    )
    assert_equal(
        out[1][0],
        np.array(
            [
                y_1,
            ]
        ),
    )
    assert_equal(
        out[2][0],
        np.array(
            [
                x_1,
            ]
        ),
    )
    assert_equal(
        out[3][0],
        np.array(
            [
                rad_1,
            ]
        ),
    )


def test_hough_circle_peaks_min_distance():
    x_0, y_0, rad_0 = (50, 50, 20)
    img = np.zeros((120, 100), dtype=int)
    y, x = circle_perimeter(y_0, x_0, rad_0)
    img[x, y] = 1

    x_1, y_1, rad_1 = (60, 60, 30)
    y, x = circle_perimeter(y_1, x_1, rad_1)
    # Add noise and create an imperfect circle to lower the peak in Hough space
    y[::2] += 1
    x[::2] += 1
    img[x, y] = 1

    x_2, y_2, rad_2 = (70, 70, 20)
    y, x = circle_perimeter(y_2, x_2, rad_2)
    # Add noise and create an imperfect circle to lower the peak in Hough space
    y[::2] += 1
    x[::2] += 1
    img[x, y] = 1

    radii = [rad_0, rad_1, rad_2]
    hspaces = transform.hough_circle(img, radii)
    out = transform.hough_circle_peaks(
        hspaces,
        radii,
        min_xdistance=15,
        min_ydistance=15,
        threshold=None,
        num_peaks=np.inf,
        total_num_peaks=np.inf,
        normalize=True,
    )

    # The second circle is too close to the first one
    # and has a weaker peak in Hough space due to imperfectness.
    # Therefore it got removed.
    assert_equal(out[1], np.array([y_0, y_2]))
    assert_equal(out[2], np.array([x_0, x_2]))
    assert_equal(out[3], np.array([rad_0, rad_2]))


def test_hough_circle_peaks_total_peak_and_min_distance():
    img = np.zeros((120, 120), dtype=int)
    cx = cy = [40, 50, 60, 70, 80]
    radii = range(20, 30, 2)
    for i in range(len(cx)):
        y, x = circle_perimeter(cy[i], cx[i], radii[i])
        img[x, y] = 1

    hspaces = transform.hough_circle(img, radii)
    out = transform.hough_circle_peaks(
        hspaces,
        radii,
        min_xdistance=15,
        min_ydistance=15,
        threshold=None,
        num_peaks=np.inf,
        total_num_peaks=2,
        normalize=True,
    )

    # 2nd (4th) circle is removed as it is close to 1st (3rd) oneself.
    # 5th is removed as total_num_peaks = 2
    assert_equal(out[1], np.array(cy[:4:2]))
    assert_equal(out[2], np.array(cx[:4:2]))
    assert_equal(out[3], np.array(radii[:4:2]))


def test_hough_circle_peaks_normalize():
    x_0, y_0, rad_0 = (50, 50, 20)
    img = np.zeros((120, 100), dtype=int)
    y, x = circle_perimeter(y_0, x_0, rad_0)
    img[x, y] = 1

    x_1, y_1, rad_1 = (60, 60, 30)
    y, x = circle_perimeter(y_1, x_1, rad_1)
    img[x, y] = 1

    radii = [rad_0, rad_1]
    hspaces = transform.hough_circle(img, radii)
    out = transform.hough_circle_peaks(
        hspaces,
        radii,
        min_xdistance=15,
        min_ydistance=15,
        threshold=None,
        num_peaks=np.inf,
        total_num_peaks=np.inf,
        normalize=False,
    )

    # Two perfect circles are close but the second one is bigger.
    # Therefore, it is picked due to its high peak.
    assert_equal(out[1], np.array([y_1]))
    assert_equal(out[2], np.array([x_1]))
    assert_equal(out[3], np.array([rad_1]))


def test_hough_ellipse_zero_angle():
    img = np.zeros((25, 25), dtype=int)
    rx = 6
    ry = 8
    x0 = 12
    y0 = 15
    angle = 0
    rr, cc = ellipse_perimeter(y0, x0, ry, rx)
    img[rr, cc] = 1
    result = transform.hough_ellipse(img, threshold=9)
    best = result[-1]
    assert_equal(best[1], y0)
    assert_equal(best[2], x0)
    assert_almost_equal(best[3], ry, decimal=1)
    assert_almost_equal(best[4], rx, decimal=1)
    assert_equal(best[5], angle)
    # Check if I re-draw the ellipse, points are the same!
    # ie check API compatibility between hough_ellipse and ellipse_perimeter
    rr2, cc2 = ellipse_perimeter(
        y0, x0, int(best[3]), int(best[4]), orientation=best[5]
    )
    assert_equal(rr, rr2)
    assert_equal(cc, cc2)


def test_hough_ellipse_non_zero_posangle1():
    # ry > rx, angle in [0:pi/2]
    img = np.zeros((30, 24), dtype=int)
    rx = 6
    ry = 12
    x0 = 10
    y0 = 15
    angle = np.pi / 1.35
    rr, cc = ellipse_perimeter(y0, x0, ry, rx, orientation=angle)
    img[rr, cc] = 1
    result = transform.hough_ellipse(img, threshold=15, accuracy=3)
    result.sort(order='accumulator')
    best = result[-1]
    assert_almost_equal(best[1] / 100.0, y0 / 100.0, decimal=1)
    assert_almost_equal(best[2] / 100.0, x0 / 100.0, decimal=1)
    assert_almost_equal(best[3] / 10.0, ry / 10.0, decimal=1)
    assert_almost_equal(best[4] / 100.0, rx / 100.0, decimal=1)
    assert_almost_equal(best[5], angle, decimal=1)
    # Check if I re-draw the ellipse, points are the same!
    # ie check API compatibility between hough_ellipse and ellipse_perimeter
    rr2, cc2 = ellipse_perimeter(
        y0, x0, int(best[3]), int(best[4]), orientation=best[5]
    )
    assert_equal(rr, rr2)
    assert_equal(cc, cc2)


def test_hough_ellipse_non_zero_posangle2():
    # ry < rx, angle in [0:pi/2]
    img = np.zeros((30, 24), dtype=int)
    rx = 12
    ry = 6
    x0 = 10
    y0 = 15
    angle = np.pi / 1.35
    rr, cc = ellipse_perimeter(y0, x0, ry, rx, orientation=angle)
    img[rr, cc] = 1
    result = transform.hough_ellipse(img, threshold=15, accuracy=3)
    result.sort(order='accumulator')
    best = result[-1]
    assert_almost_equal(best[1] / 100.0, y0 / 100.0, decimal=1)
    assert_almost_equal(best[2] / 100.0, x0 / 100.0, decimal=1)
    assert_almost_equal(best[3] / 10.0, ry / 10.0, decimal=1)
    assert_almost_equal(best[4] / 100.0, rx / 100.0, decimal=1)
    assert_almost_equal(best[5], angle, decimal=1)
    # Check if I re-draw the ellipse, points are the same!
    # ie check API compatibility between hough_ellipse and ellipse_perimeter
    rr2, cc2 = ellipse_perimeter(
        y0, x0, int(best[3]), int(best[4]), orientation=best[5]
    )
    assert_equal(rr, rr2)
    assert_equal(cc, cc2)


def test_hough_ellipse_non_zero_posangle3():
    # ry < rx, angle in [pi/2:pi]
    img = np.zeros((30, 24), dtype=int)
    rx = 12
    ry = 6
    x0 = 10
    y0 = 15
    angle = np.pi / 1.35 + np.pi / 2.0
    rr, cc = ellipse_perimeter(y0, x0, ry, rx, orientation=angle)
    img[rr, cc] = 1
    result = transform.hough_ellipse(img, threshold=15, accuracy=3)
    result.sort(order='accumulator')
    best = result[-1]
    # Check if I re-draw the ellipse, points are the same!
    # ie check API compatibility between hough_ellipse and ellipse_perimeter
    rr2, cc2 = ellipse_perimeter(
        y0, x0, int(best[3]), int(best[4]), orientation=best[5]
    )
    assert_equal(rr, rr2)
    assert_equal(cc, cc2)


def test_hough_ellipse_non_zero_posangle4():
    # ry < rx, angle in [pi:3pi/4]
    img = np.zeros((30, 24), dtype=int)
    rx = 12
    ry = 6
    x0 = 10
    y0 = 15
    angle = np.pi / 1.35 + np.pi
    rr, cc = ellipse_perimeter(y0, x0, ry, rx, orientation=angle)
    img[rr, cc] = 1
    result = transform.hough_ellipse(img, threshold=15, accuracy=3)
    result.sort(order='accumulator')
    best = result[-1]
    # Check if I re-draw the ellipse, points are the same!
    # ie check API compatibility between hough_ellipse and ellipse_perimeter
    rr2, cc2 = ellipse_perimeter(
        y0, x0, int(best[3]), int(best[4]), orientation=best[5]
    )
    assert_equal(rr, rr2)
    assert_equal(cc, cc2)


def test_hough_ellipse_non_zero_negangle1():
    # ry > rx, angle in [0:-pi/2]
    img = np.zeros((30, 24), dtype=int)
    rx = 6
    ry = 12
    x0 = 10
    y0 = 15
    angle = -np.pi / 1.35
    rr, cc = ellipse_perimeter(y0, x0, ry, rx, orientation=angle)
    img[rr, cc] = 1
    result = transform.hough_ellipse(img, threshold=15, accuracy=3)
    result.sort(order='accumulator')
    best = result[-1]
    # Check if I re-draw the ellipse, points are the same!
    # ie check API compatibility between hough_ellipse and ellipse_perimeter
    rr2, cc2 = ellipse_perimeter(
        y0, x0, int(best[3]), int(best[4]), orientation=best[5]
    )
    assert_equal(rr, rr2)
    assert_equal(cc, cc2)


def test_hough_ellipse_non_zero_negangle2():
    # ry < rx, angle in [0:-pi/2]
    img = np.zeros((30, 24), dtype=int)
    rx = 12
    ry = 6
    x0 = 10
    y0 = 15
    angle = -np.pi / 1.35
    rr, cc = ellipse_perimeter(y0, x0, ry, rx, orientation=angle)
    img[rr, cc] = 1
    result = transform.hough_ellipse(img, threshold=15, accuracy=3)
    result.sort(order='accumulator')
    best = result[-1]
    # Check if I re-draw the ellipse, points are the same!
    # ie check API compatibility between hough_ellipse and ellipse_perimeter
    rr2, cc2 = ellipse_perimeter(
        y0, x0, int(best[3]), int(best[4]), orientation=best[5]
    )
    assert_equal(rr, rr2)
    assert_equal(cc, cc2)


def test_hough_ellipse_non_zero_negangle3():
    # ry < rx, angle in [-pi/2:-pi]
    img = np.zeros((30, 24), dtype=int)
    rx = 12
    ry = 6
    x0 = 10
    y0 = 15
    angle = -np.pi / 1.35 - np.pi / 2.0
    rr, cc = ellipse_perimeter(y0, x0, ry, rx, orientation=angle)
    img[rr, cc] = 1
    result = transform.hough_ellipse(img, threshold=15, accuracy=3)
    result.sort(order='accumulator')
    best = result[-1]
    # Check if I re-draw the ellipse, points are the same!
    # ie check API compatibility between hough_ellipse and ellipse_perimeter
    rr2, cc2 = ellipse_perimeter(
        y0, x0, int(best[3]), int(best[4]), orientation=best[5]
    )
    assert_equal(rr, rr2)
    assert_equal(cc, cc2)


def test_hough_ellipse_non_zero_negangle4():
    # ry < rx, angle in [-pi:-3pi/4]
    img = np.zeros((30, 24), dtype=int)
    rx = 12
    ry = 6
    x0 = 10
    y0 = 15
    angle = -np.pi / 1.35 - np.pi
    rr, cc = ellipse_perimeter(y0, x0, ry, rx, orientation=angle)
    img[rr, cc] = 1
    result = transform.hough_ellipse(img, threshold=15, accuracy=3)
    result.sort(order='accumulator')
    best = result[-1]
    # Check if I re-draw the ellipse, points are the same!
    # ie check API compatibility between hough_ellipse and ellipse_perimeter
    rr2, cc2 = ellipse_perimeter(
        y0, x0, int(best[3]), int(best[4]), orientation=best[5]
    )
    assert_equal(rr, rr2)
    assert_equal(cc, cc2)


def test_hough_ellipse_all_black_img():
    assert transform.hough_ellipse(np.zeros((100, 100))).shape == (0, 6)


def test_hough_ellipse_min_size():
    # Regression test for gh-7632: min_size bounds major axis length (2*a),
    # not center-to-point distance d <= a.
    img = np.zeros((30, 24), dtype=int)
    rx = 6
    ry = 12
    x0 = 10
    y0 = 15
    angle = np.pi / 1.35
    rr, cc = ellipse_perimeter(y0, x0, ry, rx, orientation=angle)
    img[rr, cc] = 1

    for min_size in (11, 12, 20):
        result = transform.hough_ellipse(
            img, threshold=15, accuracy=3, min_size=min_size
        )
        assert len(result) > 0
        result.sort(order='accumulator')
        best = result[-1]
        rr2, cc2 = ellipse_perimeter(
            y0, x0, int(best[3]), int(best[4]), orientation=best[5]
        )
        assert_equal(rr, rr2)
        assert_equal(cc, cc2)

    assert transform.hough_ellipse(
        img, threshold=15, accuracy=3, min_size=26
    ).shape == (0,)


def test_hough_ellipse_distance_bounds_and_collinear():
    # Points outside the circle of radius a around the candidate center must not
    # vote (they imply b > a).
    img = np.zeros((45, 45), dtype=int)
    img[15, 5] = 1
    img[15, 25] = 1  # a = 10, center = (15, 15)
    img[29, 12:19] = 1  # d >= 14 > a; collinear among themselves
    assert transform.hough_ellipse(img, threshold=4, accuracy=2, max_size=20).shape == (
        0,
    )

    # Degenerate diagonal lines must not raise or report b = 0 ellipses.
    diag = np.zeros((30, 30), dtype=int)
    idx = np.arange(2, 22)
    diag[idx, idx] = 1
    assert transform.hough_ellipse(diag, threshold=4, accuracy=3).shape == (0,)

    # Circles (b == a, so d == a) remain detectable when min_size < diameter.
    circ = np.zeros((40, 40), dtype=int)
    rr, cc = circle_perimeter(20, 20, 8)
    circ[rr, cc] = 1
    result = transform.hough_ellipse(circ, threshold=10, accuracy=2, min_size=10)
    assert len(result) > 0
    result.sort(order='accumulator')
    best = result[-1]
    assert_almost_equal(best['yc'], 20.0, decimal=0)
    assert_almost_equal(best['xc'], 20.0, decimal=0)
