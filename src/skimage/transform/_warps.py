from _skimage2.transform._warps import (
    downscale_local_mean as downscale_local_mean,
    rescale as rescale,
    resize as resize,
    resize_local_mean as resize_local_mean,
    swirl as swirl,
    warp as warp,
    warp_coords as warp_coords,
    warp_polar as warp_polar,
)  # noqa: F401

import numpy as np

import _skimage2 as ski2

from skimage._doctest_adapters import adapt_doctests
from skimage._migration import ski2_migration_decorator

# We need the shim versions of these classes.
from ._geometric import SimilarityTransform, AffineTransform, ProjectiveTransform

from _skimage2.transform._warps import (  # noqa: F401
    _linear_polar_mapping,
    _log_polar_mapping,
    _stackcopy,
)

HOMOGRAPHY_TRANSFORMS = (SimilarityTransform, AffineTransform, ProjectiveTransform)

__all__ = [
    'HOMOGRAPHY_TRANSFORMS',
    'downscale_local_mean',
    'rescale',
    'resize',
    'resize_local_mean',
    'rotate',
    'swirl',
    'warp',
    'warp_coords',
    'warp_polar',
]


@ski2_migration_decorator(
    """\
    ``%(qname_old)s`` is deprecated in favor of
    ``%(qname_new)s`` with new behavior:

    * In ``skimage2``, specify the `angle` in radians, not degrees.
    * `angle` must be a float, unless it is exactly 0; an integer input type
      raises a ``TypeError``.
    * There is a warning if `angle` is a whole number, or if its absolute
      value is greater than ``2 * np.pi``, because these suggest you may have
      incorrectly specified the angle in degrees.

    To keep the old (``skimage``, v1.x) behavior after switching to
    ``skimage2``, convert the angle from degrees to radians::

        skimage.transform.rotate(image, angle_in_degrees, ...)

    Becomes ::

        skimage2.transform.rotate(image, np.deg2rad(angle_in_degrees), ...)

    Other parameters can be left unchanged.
    """,
    qname_old='skimage.transform.rotate',
)
def rotate(
    image,
    angle,
    resize=False,
    center=None,
    order=None,
    mode='constant',
    cval=0,
    clip=True,
    preserve_range=False,
):
    """Rotate image by a certain angle around its center.

    Parameters
    ----------
    image : ndarray
        Input image.
    angle : float
        Rotation angle in degrees in counter-clockwise direction.
    resize : bool, optional
        Determine whether the shape of the output image will be automatically
        calculated, so the complete rotated image exactly fits. Default is
        False.
    center : tuple of (float, float), optional
        The rotation center. If ``center=None``, the image is rotated around
        its center, i.e. ``center=(cols / 2 - 0.5, rows / 2 - 0.5)``.  Please
        note that this parameter is (cols, rows), contrary to normal skimage
        ordering.

    Returns
    -------
    rotated : ndarray
        Rotated version of the input.

    Other parameters
    ----------------
    order : int, optional
        The order of the spline interpolation, default is 0 if
        image.dtype is bool and 1 otherwise. The order has to be in
        the range 0-5. See `skimage.transform.warp` for detail.
    mode : {'constant', 'edge', 'symmetric', 'reflect', 'wrap'}, optional
        Points outside the boundaries of the input are filled according
        to the given mode.  Modes match the behaviour of `numpy.pad`.
    cval : float, optional
        Used in conjunction with mode 'constant', the value outside
        the image boundaries.
    clip : bool, optional
        Whether to clip the output to the range of values of the input image.
        This is enabled by default, since higher order interpolation may
        produce values outside the given input range.
    preserve_range : bool, optional
        Whether to keep the original range of values. Otherwise, the input
        image is converted according to the conventions of `img_as_float`.
        Also see
        https://scikit-image.org/docs/dev/user_guide/data_types.html

    Notes
    -----
    Modes 'reflect' and 'symmetric' are similar, but differ in whether the edge
    pixels are duplicated during the reflection.  As an example, if an array
    has values [0, 1, 2] and was padded to the right by four values using
    symmetric, the result would be [0, 1, 2, 2, 1, 0, 0], while for reflect it
    would be [0, 1, 2, 1, 0, 1, 2].

    Examples
    --------
    >>> from skimage import data
    >>> from skimage.transform import rotate
    >>> image = data.camera()
    >>> rotate(image, 2).shape
    (512, 512)
    >>> rotate(image, 2, resize=True).shape
    (530, 530)
    >>> rotate(image, 90, resize=True).shape
    (512, 512)

    """
    # Give angles of a full turn or more as the same rotation in (-360, 360),
    # so the angle in radians is not greater than 2π, which would otherwise
    # warn in skimage2.
    if abs(angle) >= 360:
        angle = np.fmod(angle, 360)
    return ski2.transform.rotate(
        image,
        np.deg2rad(angle),
        resize=resize,
        center=center,
        order=order,
        mode=mode,
        cval=cval,
        clip=clip,
        preserve_range=preserve_range,
    )


adapt_doctests(globals())
