from _skimage2.draw.draw import (
    bezier_curve as bezier_curve,
    circle_perimeter as circle_perimeter,
    circle_perimeter_aa as circle_perimeter_aa,
    disk as disk,
    ellipse as ellipse,
    ellipse_perimeter as ellipse_perimeter,
    polygon as polygon,
    rectangle as rectangle,
    rectangle_perimeter as rectangle_perimeter,
)  # noqa: F401

__all__ = [
    'bezier_curve',
    'circle_perimeter',
    'circle_perimeter_aa',
    'disk',
    'ellipse',
    'ellipse_perimeter',
    'line',
    'line_aa',
    'polygon',
    'polygon_perimeter',
    'rectangle',
    'rectangle_perimeter',
    'set_color',
]

import _skimage2 as ski2

from skimage._doctest_adapters import adapt_doctests
from skimage._migration import ski2_migration_decorator


@ski2_migration_decorator(
    """\
    ``%(qname_old)s`` is deprecated in favor of ``%(qname_new)s``, which has
    a new signature and new behavior:

    * Give the two ends as coordinate sequences, `start` and `stop`, instead
      of the four values ``r0, c0, r1, c1``.
    * The line works in any number of dimensions, and has a `method`
      parameter: ``'bresenham'`` (the default, as here) or ``'dda'``.
    * By default (``order_independent=True``), the pixels chosen no longer
      depend on which end you give first. Where the exact line passes halfway
      between two pixels, this can choose a different pixel from
      ``%(qname_old)s``, which always walks from ``(r0, c0)``.

    To keep the old (``skimage``, v1.x) behavior, pass
    ``order_independent=False``:

    >>> import numpy as np
    >>> import skimage as ski1
    >>> import skimage2 as ski2
    >>>
    >>> r0, c0, r1, c1 = 1, 4, 0, 0
    >>> rr1, cc1 = ski1.draw.line(r0, c0, r1, c1)
    >>> rr2, cc2 = ski2.draw.line((r0, c0), (r1, c1), order_independent=False)
    >>> assert np.array_equal(rr1, rr2) and np.array_equal(cc1, cc2)
    """,
    qname_old='skimage.draw.line',
)
def line(r0, c0, r1, c1):
    """Generate line pixel coordinates.

    Parameters
    ----------
    r0, c0 : int
        Starting position (row, column).
    r1, c1 : int
        End position (row, column).

    Returns
    -------
    rr, cc : ndarray of shape (N,) and dtype int
        Indices of pixels that belong to the line.
        May be used to directly index into an array, e.g.
        ``img[rr, cc] = 1``.

    Notes
    -----
    Anti-aliased line generator is available with `line_aa`.

    Examples
    --------
    >>> from skimage.draw import line
    >>> img = np.zeros((10, 10), dtype=np.uint8)
    >>> rr, cc = line(1, 1, 8, 8)
    >>> img[rr, cc] = 1
    >>> img
    array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
           [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
           [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
           [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
           [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=uint8)
    """
    return ski2.draw.line((r0, c0), (r1, c1), order_independent=False)


@ski2_migration_decorator(
    """\
    ``%(qname_old)s`` is deprecated in favor of ``%(qname_new)s``, which has
    a new signature: give the two ends as (row, column) coordinate sequences,
    `start` and `stop`, instead of the four values ``r0, c0, r1, c1``. The
    pixels and intensity values returned are unchanged.

    To keep the old (``skimage``, v1.x) behavior, use:

    >>> import numpy as np
    >>> import skimage as ski1
    >>> import skimage2 as ski2
    >>>
    >>> r0, c0, r1, c1 = 1, 4, 0, 0
    >>> rr1, cc1, val1 = ski1.draw.line_aa(r0, c0, r1, c1)
    >>> rr2, cc2, val2 = ski2.draw.line_aa((r0, c0), (r1, c1))
    >>> assert np.array_equal(rr1, rr2) and np.array_equal(cc1, cc2)
    >>> assert np.array_equal(val1, val2)
    """,
    qname_old='skimage.draw.line_aa',
)
def line_aa(r0, c0, r1, c1):
    """Generate anti-aliased line pixel coordinates.

    Parameters
    ----------
    r0, c0 : int
        Starting position (row, column).
    r1, c1 : int
        End position (row, column).

    Returns
    -------
    rr, cc : ndarray of shape (N,) and dtype int
        Indices of pixels (`rr`, `cc`) where ``img[rr, cc] == val``.
    val : ndarray of shape (N,) and dtype float
        Intensity values (`val`) where ``img[rr, cc] == val``.

    References
    ----------
    .. [1] A Rasterizing Algorithm for Drawing Curves, A. Zingl, 2012
           http://members.chello.at/easyfilter/Bresenham.pdf

    Examples
    --------
    >>> from skimage.draw import line_aa
    >>> img = np.zeros((10, 10), dtype=np.uint8)
    >>> rr, cc, val = line_aa(1, 1, 8, 8)
    >>> img[rr, cc] = val * 255
    >>> img
    array([[  0,   0,   0,   0,   0,   0,   0,   0,   0,   0],
           [  0, 255,  74,   0,   0,   0,   0,   0,   0,   0],
           [  0,  74, 255,  74,   0,   0,   0,   0,   0,   0],
           [  0,   0,  74, 255,  74,   0,   0,   0,   0,   0],
           [  0,   0,   0,  74, 255,  74,   0,   0,   0,   0],
           [  0,   0,   0,   0,  74, 255,  74,   0,   0,   0],
           [  0,   0,   0,   0,   0,  74, 255,  74,   0,   0],
           [  0,   0,   0,   0,   0,   0,  74, 255,  74,   0],
           [  0,   0,   0,   0,   0,   0,   0,  74, 255,   0],
           [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0]], dtype=uint8)
    """
    return ski2.draw.line_aa((r0, c0), (r1, c1))


# The example calls are skipped, because they need matplotlib, and the migration
# doctests also run without it. `test_line_migration.py` tests the claim.
@ski2_migration_decorator(
    """\
    ``%(qname_old)s`` is deprecated in favor of ``%(qname_new)s``, which has
    new behavior.

    By default (``order_independent=True``), the pixels chosen for an edge no
    longer depend on which of its two vertices comes first. Where the exact
    edge passes halfway between two pixels, this can choose a different pixel
    from ``%(qname_old)s``, which always walks from one vertex to the next.

    To keep the old (``skimage``, v1.x) behavior, pass
    ``order_independent=False``:

    >>> import numpy as np
    >>> import skimage as ski1
    >>> import skimage2 as ski2
    >>>
    >>> r, c = [0, 3, 1], [0, 0, 4]
    >>> res1 = ski1.draw.polygon_perimeter(r, c)  # doctest: +SKIP
    >>> res2 = ski2.draw.polygon_perimeter(
    ...     r, c, order_independent=False
    ... )  # doctest: +SKIP
    >>> assert np.array_equal(res1, res2)  # doctest: +SKIP
    """,
    qname_old='skimage.draw.polygon_perimeter',
)
def polygon_perimeter(r, c, shape=None, clip=False):
    """Generate polygon perimeter coordinates.

    Parameters
    ----------
    r : ndarray of shape (N,)
        Row coordinates of vertices of polygon.
    c : ndarray of shape (N,)
        Column coordinates of vertices of polygon.
    shape : tuple, optional
        Image shape which is used to determine maximum extents of output pixel
        coordinates. This is useful for polygons that exceed the image size.
        If None, the full extents of the polygon is used.  Must be at least
        length 2. Only the first two values are used to determine the extent of
        the input image.
    clip : bool, optional
        Whether to clip the polygon to the provided shape.  If this is set
        to True, the drawn figure will always be a closed polygon with all
        edges visible.

    Returns
    -------
    rr, cc : ndarray of int
        Pixel coordinates of polygon.
        May be used to directly index into an array, e.g.
        ``img[rr, cc] = 1``.

    Examples
    --------
    >>> from skimage.draw import polygon_perimeter
    >>> img = np.zeros((10, 10), dtype=np.uint8)
    >>> rr, cc = polygon_perimeter([5, -1, 5, 10],
    ...                            [-1, 5, 11, 5],
    ...                            shape=img.shape, clip=True)
    >>> img[rr, cc] = 1
    >>> img
    array([[0, 0, 0, 0, 1, 1, 1, 0, 0, 0],
           [0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
           [0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
           [0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
           [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
           [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
           [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
           [0, 1, 1, 0, 0, 0, 0, 0, 0, 1],
           [0, 0, 0, 1, 0, 0, 0, 1, 1, 0],
           [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]], dtype=uint8)

    """
    return ski2.draw.polygon_perimeter(
        r, c, shape=shape, clip=clip, order_independent=False
    )


# Kept here, rather than imported, so that its example uses the v1 `line`.
def set_color(image, coords, color, alpha=1):
    """Set pixel color in the image at the given coordinates.

    Note that this function modifies the color of the image in-place.
    Coordinates that exceed the shape of the image will be ignored.

    Parameters
    ----------
    image : ndarray of shape (M, N, C)
        Image
    coords : tuple of (ndarray of shape (K,), ...)
        Row and column coordinates of pixels to be colored.
    color : ndarray of shape (C,)
        Color to be assigned to coordinates in the image.
    alpha : np.number or ndarray of dtype np.number and shape (K,)
        Alpha values used to blend color with image.  0 is transparent,
        1 is opaque.

    Examples
    --------
    >>> from skimage.draw import line, set_color
    >>> img = np.zeros((10, 10), dtype=np.uint8)
    >>> rr, cc = line(1, 1, 20, 20)
    >>> set_color(img, (rr, cc), 1)
    >>> img
    array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
           [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
           [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
           [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
           [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]], dtype=uint8)

    """
    return ski2.draw.set_color(image, coords, color, alpha=alpha)


adapt_doctests(globals())
