from _skimage2.transform.hough_transform import (
    hough_circle as hough_circle,
    hough_circle_peaks as hough_circle_peaks,
    hough_ellipse as hough_ellipse,
    hough_line as hough_line,
    label_distant_points as label_distant_points,
    probabilistic_hough_line as probabilistic_hough_line,
)  # noqa: F401

__all__ = [
    'hough_circle',
    'hough_circle_peaks',
    'hough_ellipse',
    'hough_line',
    'hough_line_peaks',
    'label_distant_points',
    'probabilistic_hough_line',
]

import numpy as np

import _skimage2 as ski2

from skimage._doctest_adapters import adapt_doctests


# Kept here, rather than imported, so that its example uses the v1 `line`.
def hough_line_peaks(
    hspace,
    angles,
    dists,
    min_distance=9,
    min_angle=10,
    threshold=None,
    num_peaks=np.inf,
):
    """Return peaks in a straight line Hough transform.

    Identifies most prominent lines separated by a certain angle and distance
    in a Hough transform. Non-maximum suppression with different sizes is
    applied separately in the first (distances) and second (angles) dimension
    of the Hough space to identify peaks.

    Parameters
    ----------
    hspace : ndarray, shape (M, N)
        Hough space returned by the `hough_line` function.
    angles : array, shape (N,)
        Angles returned by the `hough_line` function. Assumed to be continuous.
        (`angles[-1] - angles[0] == PI`).
    dists : array, shape (M,)
        Distances returned by the `hough_line` function.
    min_distance : int, optional
        Minimum distance separating lines (maximum filter size for first
        dimension of hough space).
    min_angle : int, optional
        Minimum angle separating lines (maximum filter size for second
        dimension of hough space).
    threshold : float, optional
        Minimum intensity of peaks. Default is `0.5 * max(hspace)`.
    num_peaks : int, optional
        Maximum number of peaks. When the number of peaks exceeds `num_peaks`,
        return `num_peaks` coordinates based on peak intensity.

    Returns
    -------
    accum, angles, dists : tuple of array
        Peak values in Hough space, angles and distances.

    Examples
    --------
    >>> from skimage.transform import hough_line, hough_line_peaks
    >>> from skimage.draw import line
    >>> img = np.zeros((15, 15), dtype=bool)
    >>> rr, cc = line(0, 0, 14, 14)
    >>> img[rr, cc] = 1
    >>> rr, cc = line(0, 14, 14, 0)
    >>> img[cc, rr] = 1
    >>> hspace, angles, dists = hough_line(img)
    >>> hspace, angles, dists = hough_line_peaks(hspace, angles, dists)
    >>> len(angles)
    2

    """
    return ski2.transform.hough_line_peaks(
        hspace,
        angles,
        dists,
        min_distance=min_distance,
        min_angle=min_angle,
        threshold=threshold,
        num_peaks=num_peaks,
    )


adapt_doctests(globals())
