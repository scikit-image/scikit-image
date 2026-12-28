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
    assert g.first_scale(shape) == p[0][0].shape[1] / shape[1]
    # test the shape of the elements of the pyramid
    for k in range(len(p[0])):
        n = int(shape[1] / np.pow(2.0, len(p[0]) - k - 1))
        assert p[0][k].shape == (1, n, n)
        assert p[1][k].shape == (1, n, n)


def test_gaussian_pyramid_small_image():
    # An image smaller than min_size is not downscaled
    shape = (1, 20, 20)
    g = ski.registration.GaussianPyramid(min_size=32)
    assert g.max_layers(shape) == 0
    assert g.first_scale(shape) == 1
    p = g.generate(np.zeros(shape), channel_axis=0)
    assert [x.shape for x in p[0]] == [shape]


def test_initial_matrix_through_pyramid(data_2d_grayscale):
    # Without iterations, the initial matrix comes back unchanged
    matrix = create_matrix(data_2d_grayscale.shape, "affine")
    config = _affine.LucasKanadeAffineSolverConfig(max_iter=0)
    tfm = ski.registration.estimate_affine(
        data_2d_grayscale, data_2d_grayscale, matrix=matrix, solver_config=config
    )
    np.testing.assert_allclose(tfm.params, matrix)


@pytest.mark.parametrize(
    "as_input", [ski.registration.AffineMotion, lambda m: m.astype(int)]
)
def test_initial_matrix_types(data_2d_grayscale, as_input):
    # The initial matrix can be an AffineMotion or an integer array
    matrix = np.array([[1.0, 0, 3], [0, 1, -2], [0, 0, 1]])
    config = _affine.LucasKanadeAffineSolverConfig(max_iter=0)
    tfm = ski.registration.estimate_affine(
        data_2d_grayscale,
        data_2d_grayscale,
        matrix=as_input(matrix),
        solver_config=config,
    )
    np.testing.assert_allclose(tfm.params, matrix)


def test_studholme_cost_uses_order():
    image = np.random.default_rng(0).random((1, 16, 16))
    pair = (image, np.ones_like(image))
    generators = ski.registration.TranslationMotion.generators(2)
    costs = [
        ski.registration.StudholmeAffineSolver(
            ski.registration.TranslationMotion, order=order
        ).cost(np.array([0.5, 0.5]), pair, pair, np.eye(3), generators)
        for order in (0, 3)
    ]
    assert costs[0] != costs[1]


def run_studholme_trials(monkeypatch, outcomes, min_trial, max_trial):
    """Run the Studholme solver with a fake minimize returning `outcomes`.

    Each outcome is ``(x, fun, success)``, or ``None`` to raise a ValueError.
    Returns the number of calls and the translation of the estimate.
    """
    calls = []

    def minimize(fun, x0, **kwargs):
        calls.append(x0)
        outcome = outcomes[len(calls) - 1]
        if outcome is None:
            raise ValueError
        x, fval, success = outcome
        return sp.optimize.OptimizeResult(x=np.array(x), fun=fval, success=success)

    monkeypatch.setattr(_affine, "minimize", minimize)
    image = np.random.default_rng(0).random((16, 16))
    solver = ski.registration.StudholmeAffineSolver(
        ski.registration.TranslationMotion, min_trial=min_trial, max_trial=max_trial
    )
    motion = solver.estimate_affine(image, image)
    return len(calls), motion.params[:2, 2]


def test_studholme_failed_trials_do_not_count(monkeypatch):
    # Stop after min_trial successful trials, not after min_trial trials
    outcomes = [([0, 0], 0, False)] * 3 + [([0, 0], 0, True)] * 2
    n_calls, _ = run_studholme_trials(monkeypatch, outcomes, 2, 10)
    assert n_calls == 5


def test_studholme_keeps_best_after_error(monkeypatch):
    # A trial that raises does not discard the best parameters found before
    outcomes = [([0.5, 0.25], -10, True), None, ([0, 0], -5, True)]
    n_calls, translation = run_studholme_trials(monkeypatch, outcomes, 2, 10)
    assert n_calls == 3
    # Translations are in units of the half-size, 8 pixels
    np.testing.assert_allclose(translation, [4, 2])


def test_studholme_raises_without_overlap():
    image = np.random.default_rng(0).random((32, 32))
    matrix = np.eye(3)
    matrix[:2, 2] = 100
    with pytest.raises(ValueError, match="overlap"):
        ski.registration.estimate_affine(
            image,
            image,
            solver_config=seeded("studholme"),
            matrix=matrix,
            pyramid=None,
        )


@pytest.mark.parametrize(
    "kwargs", [{"motion_type": "rigid"}, {"solver_config": "powell"}]
)
def test_invalid_names(kwargs):
    image = np.zeros((32, 32))
    with pytest.raises(ValueError, match="Invalid"):
        ski.registration.estimate_affine(image, image, **kwargs)


def test_stop_when_corners_move_less_than_tol(data_2d_grayscale, monkeypatch):
    # Bouguet's test: stop at the first update moving no image corner by tol pixels
    reference = data_2d_grayscale.astype(float)
    moving = ndi.affine_transform(reference, create_matrix(reference.shape, "affine"))
    corners = np.array([[0, 0, 1], [0, 63, 1], [63, 0, 1], [63, 63, 1]]).T
    solver = ski.registration.LucasKanadeAffineSolver(
        ski.registration.AffineMotion, tol=0.01
    )
    moves = []
    update = solver._update

    def recording_update(ref, mov, matrix, *args):
        new_matrix = update(ref, mov, matrix, *args)
        moves.append(
            np.linalg.norm(((new_matrix - matrix) @ corners)[:2], axis=0).max()
        )
        return new_matrix

    monkeypatch.setattr(solver, "_update", recording_update)
    solver.estimate_affine(reference, moving)
    assert moves[-1] < 0.01
    assert min(moves[:-1]) >= 0.01


def test_no_pyramid():
    from skimage.registration._affine import _NullPyramid

    shape = (32, 32)
    image = np.zeros(shape)
    n = _NullPyramid()
    assert n.max_layers(shape) == 0
    p = n.generate(image, channel_axis=None)
    assert len(p) == 2
    assert len(p[0]) == 1


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("model", models)
def test_manual_solver_configuration(solver, model):
    solver_class, _ = _affine.SOLVER_REGISTRY[solver]
    model_class = _affine.MOTION_REGISTRY[model]
    # test passing an extra configuration parameter
    s = solver_class(model_class, order=5)
    assert s._model_class == model_class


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
        motion_type="translation",
    )
    assert tfm.params.shape == (3, 3)
    tre = ski.registration.target_registration_error(
        reference.shape, tfm.params @ forward
    )
    assert (
        tre.max() < max_error
    ), f"TRE ({tre.max():.2f}) is more than {max_error} pixels."


@pytest.mark.parametrize("solver", ["lucas-kanade", "ecc"])
def test_integer_dtype_without_pyramid(data_2d_grayscale, solver):
    # Integer images register as float ones, also without the pyramid's conversion.
    # Not Studholme: rescaling the intensities moves its estimate by ~0.1 pixel.
    reference = data_2d_grayscale
    moving = ndi.affine_transform(
        reference, create_matrix(reference.shape, "translation")
    )
    matrices = [
        ski.registration.estimate_affine(
            reference.astype(dtype),
            moving.astype(dtype),
            solver_config=solver,
            motion_type="translation",
            pyramid=None,
        ).params
        for dtype in (np.uint8, np.float64)
    ]
    np.testing.assert_allclose(*matrices, atol=1e-3)


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("model", models)
def test_register_affine_model(data_2d_grayscale, solver, model):
    reference = data_2d_grayscale
    forward = create_matrix(reference.shape, model)
    moving = ndi.affine_transform(reference, forward)
    tfm = ski.registration.estimate_affine(
        reference, moving, motion_type=model, solver_config=seeded(solver)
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
        motion_type=model,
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
        motion_type=model,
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
    generators = _affine.MOTION_REGISTRY[model].generators(ndim)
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
def test_3d(data_3d, solver, model):
    if solver == "studholme" and model != "translation":
        pytest.xfail(
            "Studholme in 3D depends on the seed (euclidean: 3 of 4 seeds pass) "
            "and is slow (affine: 2.5 min)."
        )
    reference = data_3d
    forward = create_matrix(reference.shape, model)
    moving = ndi.affine_transform(reference, forward)
    tfm = ski.registration.estimate_affine(
        reference, moving, motion_type=model, solver_config=seeded(solver)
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
        motion_type=model,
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


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("model", models)
def test_no_motion(data_2d_grayscale, solver, model):
    reference = data_2d_grayscale
    tfm = ski.registration.estimate_affine(
        reference, reference, motion_type=model, solver_config=seeded(solver)
    )
    tre = ski.registration.target_registration_error(reference.shape, tfm.params)
    tre_max = tre.max()
    assert tre_max < max_error, f"TRE ({tre_max:.2f}) is more than {max_error} pixels."
