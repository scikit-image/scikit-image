import os
import pathlib
import tempfile

import imageio.v3 as iio
import pytest
import numpy as np
from numpy.testing import assert_equal, assert_array_equal

from _skimage2 import io
from _skimage2._shared.testing import fetch
from _skimage2._shared._dependency_checks import is_wasm
from _skimage2.data import data_dir
from _skimage2.util import img_as_float


one_by_one_jpeg = (
    b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01'
    b'\x00\x01\x00\x00\xff\xdb\x00C\x00\x03\x02\x02\x02\x02'
    b'\x02\x03\x02\x02\x02\x03\x03\x03\x03\x04\x06\x04\x04'
    b'\x04\x04\x04\x08\x06\x06\x05\x06\t\x08\n\n\t\x08\t\t'
    b'\n\x0c\x0f\x0c\n\x0b\x0e\x0b\t\t\r\x11\r\x0e\x0f\x10'
    b'\x10\x11\x10\n\x0c\x12\x13\x12\x10\x13\x0f\x10\x10'
    b'\x10\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11'
    b'\x00\xff\xc4\x00\x14\x00\x01\x00\x00\x00\x00\x00\x00'
    b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\t\xff\xc4\x00'
    b'\x14\x10\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
    b'\x00\x00\x00\x00\x00\x00\xff\xda\x00\x08\x01\x01\x00'
    b'\x00?\x00*\x9f\xff\xd9'
)


# stack ------------------------------------------------------------------------


def test_stack_basic():
    x = np.arange(12).reshape(3, 4)
    io.push(x)

    assert_array_equal(io.pop(), x)


def test_stack_non_array():
    with pytest.raises(ValueError):
        io.push([[1, 2, 3]])


# imread ------------------------------------------------------------------------


def test_imread_file_url():
    # tweak data path so that file URI works on both unix and windows.
    data_path = str(fetch('data/camera.png'))
    data_path = data_path.replace(os.path.sep, '/')
    image_url = f'file:///{data_path}'
    image = io.imread(image_url)
    assert image.shape == (512, 512)


@pytest.mark.skipif(is_wasm, reason="no access to pytest-localserver")
def test_imread_http_url(httpserver):
    # httpserver is a fixture provided by pytest-localserver
    # https://bitbucket.org/pytest-dev/pytest-localserver/
    httpserver.serve_content(one_by_one_jpeg)
    # it will serve anything you provide to it on its url.
    # we add a /test.jpg so that we can identify the content
    # by extension
    image = io.imread(httpserver.url + '/test.jpg' + '?' + 's' * 266)
    assert image.shape == (1, 1)


def test_imread_multipage_tiff():
    """Tests reading from Path object (issue gh-5545)."""
    # read via fetch
    fname = fetch('data/multipage.tif')
    expected = io.imread(fname)

    # read by passing in a pathlib.Path object
    path = pathlib.Path(fname)
    img = io.imread(path)

    assert img.shape == (2, 15, 10)
    assert_array_equal(expected, img)


def test_imread_multipage_rgb_tif():
    # Adapted from `tests/skimage/io/test_pil.py::test_imread_multipage_rgb_tif`
    img = io.imread(fetch('data/multipage_rgb.tif'))
    assert img.shape == (2, 10, 10, 3), img.shape


def test_imread_palette_gray():
    # Adapted from `tests/skimage/io/test_pil.py::test_imread_palette`
    path = fetch('data/palette_gray.png')

    img_mode_P = io.imread(path)
    assert img_mode_P.shape == (10, 10, 3)
    channel_diff = np.diff(img_mode_P, axis=-1)
    assert_equal(channel_diff, 0)

    # Reproduce old skimage-behavior
    img_mode_L = iio.imread(path, plugin="pillow", mode="L")
    assert img_mode_L.shape == (10, 10)

    assert_array_equal(img_mode_L, img_mode_P[:, :, 0])


def test_imread_palette_color():
    # Adapted from `tests/skimage/io/test_pil.py::test_imread_palette`
    img = io.imread(fetch('data/palette_color.png'))
    assert img.ndim == 3


def _named_tempfile_func(error_class):
    """Create a mock function for NamedTemporaryFile that always raises.

    Parameters
    ----------
    error_class : exception class
        The error that should be raised when asking for a NamedTemporaryFile.

    Returns
    -------
    named_temp_file : callable
        A function that always raises the desired error.

    Notes
    -----
    Although this function has general utility for raising errors, it is
    expected to be used to raise errors that ``tempfile.NamedTemporaryFile``
    from the Python standard library could raise. As of this writing, these
    are ``FileNotFoundError``, ``FileExistsError``, ``PermissionError``, and
    ``BaseException``. See
    `this comment <https://github.com/scikit-image/scikit-image/issues/3785#issuecomment-486598307>`__
    for more information.
    """

    def named_temp_file(*args, **kwargs):
        raise error_class()

    return named_temp_file


@pytest.mark.parametrize(
    'error_class', [FileNotFoundError, FileExistsError, PermissionError, BaseException]
)
def test_failed_temporary_file(monkeypatch, error_class):
    fetch('data/camera.png')
    # tweak data path so that file URI works on both unix and windows.
    data_path = data_dir.lstrip(os.path.sep)
    data_path = data_path.replace(os.path.sep, '/')
    image_url = f'file:///{data_path}/camera.png'
    with monkeypatch.context():
        monkeypatch.setattr(
            tempfile, 'NamedTemporaryFile', _named_tempfile_func(error_class)
        )
        with pytest.raises(error_class):
            io.imread(image_url)


def test_imread_as_gray():
    # Adapted from `tests/skimage/io/test_pil.py::test_imread_as_gray`
    img = io.imread(fetch('data/color.png'), as_gray=True)
    assert img.ndim == 2
    assert img.dtype == np.float64
    img = io.imread(fetch('data/camera.png'), as_gray=True)
    # check that conversion does not happen for a gray image
    assert np.dtype(img.dtype).char in np.typecodes['AllInteger']


# imread_collection ------------------------------------------------------------


@pytest.mark.parametrize("conserve_memory", [True, False])
def test_imread_collection(conserve_memory):
    pattern = data_dir + "*.png"
    io.imread_collection(pattern, conserve_memory=conserve_memory)


# imsave ------------------------------------------------------------------------


def test_imsave_tiff(tmp_path):
    path = tmp_path / "test.tif"
    array = np.array([0, 1], dtype=float)
    io.imsave(path, array)


# roundtrip imread/imsave ------------------------------------------------------


def test_roundtrip_float_png(tmp_path):
    # Adapted from `tests/skimage/io/test_pil.py::test_png_round_trip`
    image_path = tmp_path / "image.png"
    I = np.eye(3, dtype=np.float64)
    with pytest.warns(UserWarning, match=r".*to PNG, converting to unsigned integer"):
        io.imsave(image_path, I)
    Ip = img_as_float(io.imread(image_path))
    assert np.sum(np.abs(Ip - I)) < 1e-3


def test_roundtrip_separate_channels(tmp_path):
    # Adapted from `tests/skimage/io/test_pil.py::test_imread_separate_channels`

    # Test that imread returns RGB(A) values contiguously even when they are
    # stored in separate planes.
    rng = np.random.default_rng(819070535)
    image = rng.random((3, 16, 8))
    file_path = tmp_path / "image.tif"
    io.imsave(file_path, image)
    result = io.imread(file_path)
    assert result.shape == (16, 8, 3), result.shape

