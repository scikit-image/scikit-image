"""

Testing utilities.

"""

import os
from tempfile import NamedTemporaryFile

from numpy import testing

from _skimage2._shared.testing import (
    SKIP_RE as SKIP_RE,
    arch32 as arch32,
    assert_greater as assert_greater,
    assert_less as assert_less,
    assert_stacklevel as assert_stacklevel,
    doctest_skip_parser as doctest_skip_parser,
    fetch as fetch,
    fixture as fixture,
    parametrize as parametrize,
    raises as raises,
    run_in_parallel as run_in_parallel,
    skipif as skipif,
    xfail as xfail,
)  # noqa: F401

__all__ = [
    'SKIP_RE',
    'arch32',
    'assert_greater',
    'assert_less',
    'assert_stacklevel',
    'color_check',
    'doctest_skip_parser',
    'fetch',
    'fixture',
    'mono_check',
    'parametrize',
    'raises',
    'roundtrip',
    'run_in_parallel',
    'skipif',
    'xfail',
]

from skimage._doctest_adapters import adapt_doctests
from skimage import data, io
from skimage.util import img_as_ubyte, img_as_float, img_as_int, img_as_uint


adapt_doctests(globals())


def roundtrip(image, plugin, suffix):
    """Save and read an image using a specified plugin"""
    if '.' not in suffix:
        suffix = '.' + suffix
    with NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
        fname = temp_file.name
    io.imsave(fname, image, plugin=plugin)
    new = io.imread(fname, plugin=plugin)
    try:
        os.remove(fname)
    except Exception:
        pass
    return new


def mono_check(plugin, fmt='png'):
    """Check the roundtrip behavior for images that support most types.

    All major input types should be handled.
    """
    img = img_as_ubyte(data.moon())
    r1 = roundtrip(img, plugin, fmt)
    testing.assert_allclose(img, r1)

    img2 = img > 128
    r2 = roundtrip(img2, plugin, fmt)
    testing.assert_allclose(img2, r2.astype(bool))

    img3 = img_as_float(img)
    r3 = roundtrip(img3, plugin, fmt)
    if r3.dtype.kind == 'f':
        testing.assert_allclose(img3, r3)
    else:
        testing.assert_allclose(r3, img_as_uint(img))

    img4 = img_as_int(img)
    if fmt.lower() in (('tif', 'tiff')):
        img4 -= 100
        r4 = roundtrip(img4, plugin, fmt)
        testing.assert_allclose(r4, img4)
    else:
        r4 = roundtrip(img4, plugin, fmt)
        testing.assert_allclose(r4, img_as_uint(img4))

    img5 = img_as_uint(img)
    r5 = roundtrip(img5, plugin, fmt)
    testing.assert_allclose(r5, img5)


def color_check(plugin, fmt='png'):
    """Check roundtrip behavior for color images.

    All major input types should be handled as ubytes and read
    back correctly.
    """
    img = img_as_ubyte(data.chelsea())
    r1 = roundtrip(img, plugin, fmt)
    testing.assert_allclose(img, r1)

    img2 = img > 128
    r2 = roundtrip(img2, plugin, fmt)
    testing.assert_allclose(img2, r2.astype(bool))

    img3 = img_as_float(img)
    r3 = roundtrip(img3, plugin, fmt)
    testing.assert_allclose(r3, img)

    img4 = img_as_int(img)
    if fmt.lower() in (('tif', 'tiff')):
        img4 -= 100
        r4 = roundtrip(img4, plugin, fmt)
        testing.assert_allclose(r4, img4)
    else:
        r4 = roundtrip(img4, plugin, fmt)
        testing.assert_allclose(r4, img_as_ubyte(img4))

    img5 = img_as_uint(img)
    r5 = roundtrip(img5, plugin, fmt)
    testing.assert_allclose(r5, img)
