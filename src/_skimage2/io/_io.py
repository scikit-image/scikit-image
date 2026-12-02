from pathlib import Path

import numpy as np
import imageio.v3 as iio

from .._shared._warnings import warn_external
from ..exposure import is_low_contrast
from ..color.colorconv import rgb2gray, rgba2rgb
from ..util import img_as_uint
from .collection import ImageCollection
from .util import file_or_url_context

__all__ = [
    'imread',
    'imsave',
    'imread_collection',
]


def imread(fname, *, as_gray=False):
    """Load an image from file.

    Parameters
    ----------
    fname : str or pathlib.Path
        Image file name, e.g. ``test.jpg`` or URL.
    as_gray : bool, optional
        If True, convert color images to gray-scale (64-bit floats).
        Images that are already in gray-scale format are not converted.

    Returns
    -------
    img_array : ndarray
        The different color bands/channels are stored in the
        third dimension, such that a gray-image is MxN, an
        RGB-image MxNx3 and an RGBA-image MxNx4.

    See Also
    --------
    skimage.io.imread_collection
    skimage.io.ImageCollection

    Notes
    -----
    This function wraps :func:`imageio.v3.imread`. Use the wrapped function
    directly if you need to pass additional parameters.
    """
    if isinstance(fname, Path):
        fname = str(fname.resolve())

    with file_or_url_context(fname) as fname:
        img = np.asarray(iio.imread(fname))
        if not img.flags['WRITEABLE']:
            img = img.copy()

    if not hasattr(img, 'ndim'):
        return img

    if img.ndim > 2:
        if img.shape[-1] not in (3, 4) and img.shape[-3] in (3, 4):
            img = np.swapaxes(img, -1, -3)
            img = np.swapaxes(img, -2, -3)

        if as_gray:
            if img.shape[2] == 4:
                img = rgba2rgb(img)
            img = rgb2gray(img)

    return img


def imread_collection(load_pattern, conserve_memory=True):
    """
    Load a collection of images.

    Parameters
    ----------
    load_pattern : str or list
        Pattern string or list of strings to load. The filename path can be
        absolute or relative. See :class:`ImageCollection` for more.
    conserve_memory : bool, optional
        If True, never keep more than one in memory at a specific
        time.  Otherwise, images will be cached once they are loaded.

    Returns
    -------
    ic : :class:`~.ImageCollection`
        Collection of images.

    See Also
    --------
    skimage.io.ImageCollection
        The class, wrapped by this function.

    Notes
    -----
    This function wraps :class:`skimage2.io.ImageCollection` and
    :func:`imageio.v3.imread`. Use the wrapped objects directly if you need to
    control additional parameters.
    """
    return ImageCollection(
        load_pattern, conserve_memory=conserve_memory, load_func=iio.imread
    )


def imsave(fname, arr, *, check_contrast=True):
    """Save an image to file.

    Parameters
    ----------
    fname : str or pathlib.Path
        Target filename.
    arr : ndarray of shape (M, N[, C]), with C=3 or C=4
        Image data.
    check_contrast : bool, optional
        Check for low contrast and print warning (default: True).

    Notes
    -----
    This function wraps :func:`imageio.v3.imwrite`. Use the wrapped function
    directly if you need to pass additional parameters.

    If the format given by `fname` is a PNG and `arr` is of floating dtype, the
    `arr` is implicitly converted to an unsigned integer and a warning is given.
    """
    file_path = Path(fname).resolve()
    suffix = file_path.suffix.lower()

    if np.issubdtype(arr.dtype, np.floating) and suffix == ".png":
        warn_external(
            "Can't save floating array to PNG, converting to unsigned integer"
        )
        arr = img_as_uint(arr)

    if arr.dtype == bool:
        warn_external(
            f'{fname} is a boolean image: setting True to 255 and False to 0. '
            'To silence this warning, please convert the image using '
            'img_as_ubyte.',
        )
        arr = arr.astype('uint8') * 255
    if check_contrast and is_low_contrast(arr):
        warn_external(f'{fname} is a low contrast image')

    iio.imwrite(fname, arr)
