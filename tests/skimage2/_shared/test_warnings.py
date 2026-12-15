import os

import numpy as np
import pytest

import skimage as ski
from _skimage2._shared._warnings import expected_warnings, warn_external
from skimage.util import PendingSkimage2Change


@pytest.fixture(scope='function')
def setup():
    # Remove any environment variable if it exists
    old_strictness = os.environ.pop('SKIMAGE_TEST_STRICT_WARNINGS', None)
    yield
    # Add the user's desired strictness
    if old_strictness is not None:
        os.environ['SKIMAGE_TEST_STRICT_WARNINGS'] = old_strictness


def test_strict_warnigns_default(setup):
    # By default we should fail on missing expected warnings
    with pytest.raises(ValueError):
        with expected_warnings(['some warnings']):
            pass


@pytest.mark.parametrize('strictness', ['1', 'true', 'True', 'TRUE'])
def test_strict_warning_true(setup, strictness):
    os.environ['SKIMAGE_TEST_STRICT_WARNINGS'] = strictness
    with pytest.raises(ValueError):
        with expected_warnings(['some warnings']):
            pass


@pytest.mark.parametrize('strictness', ['0', 'false', 'False', 'FALSE'])
def test_strict_warning_false(setup, strictness):
    # If the user doesn't wish to be strict about warnings
    # the following shouldn't raise any error
    os.environ['SKIMAGE_TEST_STRICT_WARNINGS'] = strictness
    with expected_warnings(['some warnings']):
        pass


def test_warn_external_skips_package_frames():
    # `gaussian` calls `warn_external` from inside the package, but the warning
    # should point to the call to `gaussian`, in this file.
    with pytest.warns(PendingSkimage2Change) as record:
        ski.filters.gaussian(np.zeros((3, 3)))
    assert len(record) == 1
    assert record[0].filename == __file__


def test_warn_external_distinguishes_callers():
    def make_caller(filename):
        # Make a function that appears to come from the file `filename`.
        source = "def caller(): warn_external('message', category=UserWarning)"
        namespace = {'warn_external': warn_external}
        exec(compile(source, filename, 'exec'), namespace)
        return namespace['caller']

    first = make_caller('first.py')
    second = make_caller('second.py')

    # Call `first` before and after `second` to show that the warning location
    # continues to follow the (apparent) filename location of the warning.
    with pytest.warns(UserWarning) as record:
        first()
        second()
        first()
    assert [w.filename for w in record] == ['first.py', 'second.py', 'first.py']
