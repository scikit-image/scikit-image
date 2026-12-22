import pytest

from itertools import combinations

import math

import numpy as np
import scipy as sp
from scipy import ndimage as ndi
import skimage as ski

# make visible internals
import skimage.registration._affine as _affine

max_error = 10


def seeded(solver):
    """Seed the Studholme solver so its random search directions are reproducible."""
    if solver == "studholme":
        return _affine.StudholmeAffineSolverConfig(rng=0)
    return solver


solvers = [
    "studholme",
    "lucas-kanade",
    "ecc",
]

models = [
    "translation",
    "affine",
    "euclidean",
]


# define the datasets used for the tests
@pytest.fixture
def data_2d_grayscale():
    return ski.data.camera()[::8, ::8]


@pytest.fixture
def data_2d_rgb():
    return ski.data.astronaut()[::8, ::8]


@pytest.fixture
def data_3d():
    return ski.data.cells3d()[:, 1, ::8, ::8]


def create_matrix(shape, model):
    """Create a homogeneous test matrix.

    Parameters
    ----------
    shape : tuple
        Shape of the reference image.
    model : {"translation", "euclidean", "affine"}
        Model of the affine deformation.

    Returns
    -------
    transform : ndarray
        Affine transformation matrix.
    """
    rng = np.random.default_rng(42)
    ndim = len(shape)
    # center the transformations
    T = np.eye(ndim + 1, dtype=np.float64)
    T[:ndim, -1] = -np.array(shape) / 2
    matrix = np.eye(ndim + 1, dtype=np.float64)
    # translation
    matrix[:ndim, -1] += rng.uniform(-2, 2, size=(ndim))
    if model == "euclidean" or model == "affine":
        # Rotations for each planes
        for a in combinations(range(ndim), 2):
            R = np.eye(ndim + 1, dtype=np.float64)
            r = rng.uniform(-np.pi / 10, np.pi / 10)
            c, s = math.cos(r), math.sin(r)
            R[a[0], a[0]] = c
            R[a[1], a[0]] = -s
            R[a[0], a[1]] = s
            R[a[1], a[1]] = c
            matrix = matrix @ R

    if model == "affine":
        # Shear for each plane
        for a in combinations(range(ndim), 2):
            r = rng.uniform(-0.01, 0.01)
            S = np.eye(ndim + 1)
            S[a[0], a[1]] = r
            matrix = S @ matrix
        # zoom
        Z = np.eye(ndim + 1)
        for k in range(ndim):
            Z[k, k] = r = rng.uniform(0.9, 1.1)
        matrix = Z @ matrix

    return np.linalg.inv(T) @ matrix @ T


def test_tre():
    tre = ski.registration.target_registration_error([10, 10], np.eye(3))
    np.testing.assert_allclose(np.zeros((10, 10)), tre, 1e-3)
    tre = ski.registration.target_registration_error(
        [10, 10], np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]])
    )
    np.testing.assert_allclose(np.ones((10, 10)), tre, 1e-3)


def test_shuffle():
    from skimage.registration._affine import (
        _shuffle_axes_and_unpack_weights_if_necessary,
    )

    data = _shuffle_axes_and_unpack_weights_if_necessary(np.zeros((10, 10)), None)
    assert len(data) == 2
    assert data[0].shape == (1, 10, 10)
    assert data[1].shape == (1, 10, 10)

    data = _shuffle_axes_and_unpack_weights_if_necessary(np.zeros((1, 10, 10)), 0)
    assert len(data) == 2
    assert data[0].shape == (1, 10, 10)
    assert data[1].shape == (1, 10, 10)

    data = _shuffle_axes_and_unpack_weights_if_necessary(
        (np.zeros((1, 10, 10)), np.zeros((1, 10, 10))), 0
    )
    assert len(data) == 2
    assert data[0].shape == (1, 10, 10)
    assert data[1].shape == (1, 10, 10)


def test_gaussian_pyramid():
    shape = (1, 32, 32)
    image = np.zeros(shape)
    g = ski.registration.GaussianPyramid(min_size=8)
    assert g.max_layers(shape) == 2  # size 16, 8
    p = g.generate(image, channel_axis=0)
    assert len(p) == 2  # image and weights
    assert len(p[0]) == 3  # 3 scales 8, 16, 32
    # test the shape of the elements of the pyramid
    for k in range(len(p[0])):
        n = int(shape[1] / np.pow(2.0, len(p[0]) - k - 1))
        assert p[0][k].shape == (1, n, n)
        assert p[1][k].shape == (1, n, n)


def test_no_pyramid():
    from skimage.registration._affine import _NullPyramid

    shape = (32, 32)
    image = np.zeros(shape)
    n = _NullPyramid()
    assert n.max_layers(shape) == 1
    p = n.generate(image, channel_axis=None)
    assert len(p) == 2
    assert len(p[0]) == 1


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("model", models)
def test_manual_solver_configuration(solver, model):
    solver_class, _ = _affine.SOLVER_REGISTRY[solver]
    model_class = _affine.TRANSFORM_REGISTRY[model]
    # test passing an extra configuration parameter
    s = solver_class(model_class, order=5)
    assert s._model_class == model_class


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("model", models)
def test_matrix_to_parameters(ndim, solver, model):
    shape = (512, 512) if ndim == 2 else (512, 512, 512)
    matrix0 = create_matrix(shape, model)
    assert matrix0.shape == (len(shape) + 1, len(shape) + 1)
    solver_class, _ = _affine.SOLVER_REGISTRY[solver]
    model_class = _affine.TRANSFORM_REGISTRY[model]
    s = solver_class(model_class)
    assert s._model_class == model_class
    params = s._matrix_to_parameter_vector(
        matrix0,
    )
    matrix1 = s._parameter_vector_to_matrix(params, ndim)
    assert matrix1.shape == (len(shape) + 1, len(shape) + 1)
    max_abs_error = np.max(np.abs(matrix0 - matrix1))
    assert max_abs_error < 0.001


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_register_affine_dtype(data_2d_grayscale, solver, dtype):
    reference = data_2d_grayscale
    forward = create_matrix(reference.shape, "translation")
    moving = ndi.affine_transform(reference, forward)
    tfm = ski.registration.estimate_affine(
        reference.astype(dtype),
        moving.astype(dtype),
        solver_config=seeded(solver),
        transform_type="translation",
    )
    assert tfm.params.shape == (3, 3)
    tre = ski.registration.target_registration_error(
        reference.shape, tfm.params @ forward
    )
    assert (
        tre.max() < max_error
    ), f"TRE ({tre.max():.2f}) is more than {max_error} pixels."


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("model", models)
def test_register_affine_model(data_2d_grayscale, solver, model, request):
    if solver == "studholme" and model == "affine":
        request.applymarker(
            pytest.mark.xfail(
                reason="Studholme's random Powell directions often miss affine "
                "transforms: TRE ranges from 0.2 to 30 px depending on the seed."
            )
        )
    reference = data_2d_grayscale
    forward = create_matrix(reference.shape, model)
    moving = ndi.affine_transform(reference, forward)
    tfm = ski.registration.estimate_affine(
        reference, moving, transform_type=model, solver_config=seeded(solver)
    )
    assert tfm.params.shape == (3, 3)
    tre = ski.registration.target_registration_error(
        reference.shape, tfm.params @ forward
    )
    tre_max = tre.max()
    assert tre_max < max_error, f"TRE ({tre_max:.2f}) is more than {max_error} pixels."


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("model", models)
def test_register_affine_init(data_2d_grayscale, solver, model):
    reference = data_2d_grayscale
    forward = create_matrix(reference.shape, model)
    backward = np.linalg.inv(forward)
    moving = ndi.affine_transform(reference, forward)

    tfm = ski.registration.estimate_affine(
        reference,
        moving,
        solver_config=seeded(solver),
        transform_type=model,
        matrix=backward,
    )
    assert tfm.params.shape == (3, 3)
    tre = ski.registration.target_registration_error(
        reference.shape, tfm.params @ forward
    )
    tre_max = tre.max()
    assert tre_max < max_error, f"TRE ({tre_max:.2f}) is more than {max_error} pixels."


@pytest.mark.parametrize("solver", solvers)
def test_register_affine_multichannel(data_2d_rgb, solver):
    reference = data_2d_rgb
    model = "translation"
    shape = [reference.shape[0], reference.shape[1]]
    # forward = create_matrix(shape, model)
    forward = np.array([[1, 0, 4], [0, 1, 0], [0, 0, 1]])
    moving = np.empty_like(reference)
    for ch in range(reference.shape[-1]):
        ndi.affine_transform(reference[..., ch], forward, output=moving[..., ch])
    tfm = ski.registration.estimate_affine(
        reference,
        moving,
        solver_config=seeded(solver),
        transform_type=model,
        channel_axis=2,
    )
    tre = ski.registration.target_registration_error(shape, tfm.params @ forward)
    tre_max = tre.max()
    assert (
        tre_max < max_error
    ), f"TRE ({tre.max():.2f}) is more than {max_error} pixels."


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("model", models)
def test_generators(ndim, model):
    generators = _affine.TRANSFORM_REGISTRY[model].generators(ndim)
    xi = np.random.default_rng(0).normal(0, 0.3, len(generators))
    matrix = sp.linalg.expm(np.tensordot(xi, generators, 1))
    linear = matrix[:ndim, :ndim]
    assert np.allclose(matrix[ndim], np.eye(ndim + 1)[ndim])
    if model == "translation":
        assert np.allclose(linear, np.eye(ndim))
    if model == "euclidean":
        assert np.allclose(linear.T @ linear, np.eye(ndim))
        assert np.isclose(np.linalg.det(linear), 1)
    assert (
        len(generators)
        == {
            "translation": ndim,
            "euclidean": ndim * (ndim + 1) // 2,
            "affine": ndim * (ndim + 1),
        }[model]
    )


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("model", models)
def test_3d(data_3d, solver, model, request):
    if solver == "ecc" and model == "euclidean":
        request.applymarker(
            pytest.mark.xfail(reason="ECC has no 3D Euclidean Jacobian.")
        )
    if solver == "studholme" and model != "translation":
        pytest.xfail("Studholme's Euler angles fail in 3D (and take up to a minute).")
    reference = data_3d
    forward = create_matrix(reference.shape, model)
    moving = ndi.affine_transform(reference, forward)
    tfm = ski.registration.estimate_affine(
        reference, moving, transform_type=model, solver_config=seeded(solver)
    )
    tre = ski.registration.target_registration_error(
        reference.shape, tfm.params @ forward
    )
    tre_max = tre.max()
    assert (
        tre_max < max_error
    ), f"TRE ({tre.max():.2f}) is more than {max_error} pixels."


@pytest.mark.parametrize("solver", solvers)
def test_register_weight(data_2d_grayscale, solver):
    model = "translation"
    reference = data_2d_grayscale
    weight_reference = reference > 16
    forward = create_matrix(reference.shape, model)
    moving = ndi.affine_transform(reference, forward)
    weight_moving = moving > 16
    tfm = ski.registration.estimate_affine(
        (reference, weight_reference),
        (moving, weight_moving),
        transform_type=model,
        solver_config=seeded(solver),
    )
    assert tfm.params.shape == (3, 3)
    tre = ski.registration.target_registration_error(
        reference.shape, tfm.params @ forward
    )
    tre_max = tre.max()
    assert tre_max < max_error, f"TRE ({tre_max:.2f}) is more than {max_error} pixels."


def test_warp_weights_stay_in_unit_interval():
    weights = np.zeros((1, 32, 32))
    weights[:, 8:24, 8:24] = 1
    matrix = np.eye(3)
    matrix[:2, 2] = [0.5, -0.25]
    warped = _affine._warp_weights(weights, matrix)
    assert warped.min() >= 0
    assert warped.max() <= 1


@pytest.mark.parametrize("model", models)
def test_center_and_normalize(model):
    shape = [128, 128]
    solver = ski.registration.StudholmeAffineSolver(model)
    mat_a = create_matrix(shape, model)
    mat_b = solver._center_and_normalize(mat_a, [1, *shape])
    mat_c = solver._invert_center_and_normalize(mat_b, [1, *shape])
    assert np.abs(mat_a - mat_c).max() < 1e-6


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("model", models)
def test_no_motion(data_2d_grayscale, solver, model):
    reference = data_2d_grayscale
    tfm = ski.registration.estimate_affine(
        reference, reference, transform_type=model, solver_config=seeded(solver)
    )
    tre = ski.registration.target_registration_error(reference.shape, tfm.params)
    tre_max = tre.max()
    assert tre_max < max_error, f"TRE ({tre_max:.2f}) is more than {max_error} pixels."
