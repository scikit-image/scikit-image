"""Affine registration."""

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from functools import partial
from itertools import combinations, combinations_with_replacement, product
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy import stats

from ..metrics import normalized_mutual_information
from ..transform import pyramid_gaussian
from ..util import img_as_float

from enum import StrEnum


def _unit_matrix(ndim, i, j):
    """Homogeneous matrix with a single 1 at row i, column j."""
    matrix = np.zeros((ndim + 1, ndim + 1))
    matrix[i, j] = 1
    return matrix


class AffineMotion:
    """Affine motion, as a homogeneous matrix.

    The matrix maps output (reference) coordinates to input (moving image)
    coordinates, in (plane,) row, column order, as in
    :func:`scipy.ndimage.affine_transform`.

    Parameters
    ----------
    matrix : ndarray of shape (D + 1, D + 1)
        Homogeneous matrix, D being the number of spatial dimensions.

    Attributes
    ----------
    params : ndarray of shape (D + 1, D + 1)
        Homogeneous matrix.
    """

    def __init__(self, matrix):
        self.params = matrix

    @staticmethod
    def generators(ndim):
        """Return the generators of the motion, as homogeneous matrices.

        The translations along each axis, then one generator per entry of the
        linear part, row by row. A small motion is
        ``scipy.linalg.expm(np.tensordot(xi, generators, 1))``.

        Parameters
        ----------
        ndim : int
            Image dimensionality.

        Returns
        -------
        generators : ndarray of shape (ndim * (ndim + 1), ndim + 1, ndim + 1)
            One generator per degree of freedom.
        """
        entries = [(i, ndim) for i in range(ndim)] + list(
            product(range(ndim), repeat=2)
        )
        return np.array([_unit_matrix(ndim, i, j) for i, j in entries])


class EuclideanMotion(AffineMotion):
    """Euclidean (rigid) motion: a rotation and a translation.

    The matrix maps output (reference) coordinates to input (moving image)
    coordinates, in (plane,) row, column order, as in
    :func:`scipy.ndimage.affine_transform`.

    Parameters
    ----------
    matrix : ndarray of shape (D + 1, D + 1)
        Homogeneous matrix, D being the number of spatial dimensions.

    Attributes
    ----------
    params : ndarray of shape (D + 1, D + 1)
        Homogeneous matrix.
    """

    @staticmethod
    def generators(ndim):
        """Return the generators of the motion, as homogeneous matrices.

        The translations along each axis, then one rotation per plane (i, j),
        i < j, turning axis i towards axis j.

        Parameters
        ----------
        ndim : int
            Image dimensionality.

        Returns
        -------
        generators : ndarray of shape (ndim * (ndim + 1) // 2, ndim + 1, ndim + 1)
            One generator per degree of freedom.
        """
        translations = [_unit_matrix(ndim, i, ndim) for i in range(ndim)]
        rotations = [
            _unit_matrix(ndim, j, i) - _unit_matrix(ndim, i, j)
            for i, j in combinations(range(ndim), 2)
        ]
        return np.array(translations + rotations)


class TranslationMotion(AffineMotion):
    """Translation motion.

    The matrix maps output (reference) coordinates to input (moving image)
    coordinates, in (plane,) row, column order, as in
    :func:`scipy.ndimage.affine_transform`.

    Parameters
    ----------
    matrix : ndarray of shape (D + 1, D + 1)
        Homogeneous matrix, D being the number of spatial dimensions.

    Attributes
    ----------
    params : ndarray of shape (D + 1, D + 1)
        Homogeneous matrix.
    """

    @staticmethod
    def generators(ndim):
        """Return the generators of the motion, as homogeneous matrices.

        The translations along each axis.

        Parameters
        ----------
        ndim : int
            Image dimensionality.

        Returns
        -------
        generators : ndarray of shape (ndim, ndim + 1, ndim + 1)
            One generator per degree of freedom.
        """
        return np.array([_unit_matrix(ndim, i, ndim) for i in range(ndim)])


def target_registration_error(shape, matrix):
    """Compute the displacement of each pixel by a homogeneous matrix.

    With ``matrix = estimate @ truth``, where ``truth`` warps the reference
    into the moving image and ``estimate`` registers it back, this is the
    target registration error, zero everywhere for a perfect estimate.

    Parameters
    ----------
    shape : tuple of int
        Shape of the image, ([P,] M, N).
    matrix : ndarray of shape (D + 1, D + 1)
        Homogeneous matrix, with D = ``len(shape)``.

    Returns
    -------
    error : ndarray of shape `shape`
        Norm of the displacement ``matrix @ x - x`` at each pixel ``x``, in
        pixels.

    Examples
    --------
    >>> import numpy as np
    >>> import skimage as ski
    >>> matrix = np.eye(3)
    >>> matrix[:2, 2] = [3, 4]
    >>> ski.registration.target_registration_error((2, 2), matrix)
    array([[5., 5.],
           [5., 5.]])
    """
    # create a regular set of points on the grid
    slc = [slice(0, n) for n in shape]
    N = np.prod(shape)
    points = np.stack([*[x.ravel() for x in np.mgrid[slc]], np.ones(N)])
    # compute the displacement
    delta = matrix @ points - points
    error = np.linalg.norm(delta[: len(shape)], axis=0).reshape(shape)
    return error


def _shuffle_axes_and_unpack_weights_if_necessary(image, channel_axis):
    """Shuffle channel axis and return a tuple of image and weights.

    Parameters
    ----------
    image : ndarray or tuple of ndarray
        The input image or a tuple of the input image and weights.
    channel_axis : int, optional
        The index of the channel axis.

    Returns
    -------
    new_image : tuple of ndarray
        A 2-tuple of the image and weights.
    """

    # create a tuple and broadcast shapes if needed
    if isinstance(image, (list, tuple)):
        new_image = np.broadcast_arrays(*image)
    else:
        new_image = (image, np.ones(image.shape))

    # add or move channel axis to first axis
    if channel_axis is None:
        new_image = [np.expand_dims(x, 0) for x in new_image]
    elif channel_axis != 0:
        new_image = [np.moveaxis(x, channel_axis, 0) for x in new_image]

    return new_image


def _warp_weights(weights, matrix):
    """Warp each channel of the weights with linear interpolation.

    Cubic splines overshoot at mask edges and give negative weights;
    linear interpolation keeps the weights in [0, 1].
    """
    return np.stack([ndi.affine_transform(w, matrix, order=1) for w in weights])


def _channel_mean(image, weights):
    """Weighted mean of each channel, broadcastable to the image."""
    axes = tuple(range(1, image.ndim))
    return (image * weights).sum(axes, keepdims=True) / weights.sum(axes, keepdims=True)


def _correlation(ref, mov_warp, weights):
    """Weighted correlation coefficient, with the means of each channel removed."""
    ref_c = ref - _channel_mean(ref, weights)
    mov_c = mov_warp - _channel_mean(mov_warp, weights)
    return (ref_c * mov_c * weights).sum() / np.sqrt(
        (ref_c * ref_c * weights).sum() * (mov_c * mov_c * weights).sum()
    )


class _AffineSolver(ABC):
    """
    Abstract base class for affine registration solvers.
    """

    def __init__(self, model_class, order=3):
        """Initialize the solver with a model and an interpolation order.

        Parameters
        ----------
        model_class : AffineMotion
            The affine transform class.
        order : int
            The interpolation order used in :func:`scipy.ndimage.affine_transform`.

        """
        self._model_class = model_class
        self._order = order

    def _scale_matrix(self, matrix, scale):
        """
        Scale the homogeneous matrix.

        Parameters
        ----------
        matrix : ndarray
            Homogeneous matrix.
        scale : float
            Scaling factor.

        Returns
        -------
        scaled_matrix : ndarray
            Scaled homogeneous matrix as a ndarray.

        Notes
        -----
        This is useful for passing from one pyramid level to the next.
        """
        ndim = matrix.shape[0] - 1
        scaled_matrix = matrix.copy()
        scaled_matrix[:ndim, -1] *= scale
        return scaled_matrix

    @abstractmethod
    def estimate_affine(
        self, reference_image, moving_image, *, channel_axis=None, matrix=None
    ):
        """Estimate the affine motion at a single scale.

        Parameters
        ----------
        reference_image : ndarray or tuple of ndarray
            Reference image of shape ([P,] M, N), with an extra channel axis if
            `channel_axis` is not None, or a tuple (image, weights) whose
            weights are broadcastable to the image.
        moving_image : ndarray or tuple of ndarray
            Moving image, or a tuple (image, weights), as `reference_image`.
        channel_axis : int or None, optional
            Index of the channel axis, or ``None`` if the images have none.
        matrix : AffineMotion or ndarray of shape (D + 1, D + 1), optional
            Initial homogeneous matrix. The identity by default.

        Returns
        -------
        motion : AffineMotion
            The estimated motion.
        """


class StudholmeAffineSolver(_AffineSolver):
    """Affine registration by derivative-free minimization of a cost function.

    By default, the cost is minus the normalized mutual information [1]_
    (:func:`skimage.metrics.normalized_mutual_information`), which can also
    register images of different modalities. Powell's method is restarted with
    random search directions.

    Parameters
    ----------
    model_class : type
        Motion class: `AffineMotion`, `EuclideanMotion` or
        `TranslationMotion`.
    order : int, optional
        Order of the spline interpolation. Default is 3.
    cost_function : callable, optional
        Cost function to minimize, called as
        ``cost_function(reference, warped_moving, weights)``.
    max_iter : int, optional
        Maximum number of iterations of the minimizer. Default is 100.
    max_trial : int, optional
        Maximum number of trials with random search directions. Default is 10.
    min_trial : int, optional
        Number of successful trials after which to stop. Default is 3.
    options : dict, optional
        Options of Powell's method in :func:`scipy.optimize.minimize`. By
        default ``{"maxfev": 10000, "disp": False, "xtol": 1e-6, "ftol": 1e-4}``;
        ``"maxiter"`` is set from `max_iter`.
    rng : {`numpy.random.Generator`, int}, optional
        Pseudo-random number generator.
        By default, a PCG64 generator is used (see :func:`numpy.random.default_rng`).
        If `rng` is an int, it is used to seed the generator.

        The PRNG draws the random search directions.

    References
    ----------
    .. [1] C. Studholme, D. L. G. Hill and D. J. Hawkes, "An overlap invariant
           entropy measure of 3D medical image alignment", Pattern
           Recognition, vol. 32, no. 1, pp. 71-86, 1999.
           :DOI:`10.1016/S0031-3203(98)00091-0`
    """

    def __init__(
        self,
        model_class,
        order=3,
        cost_function=lambda im0, im1, w: (
            -normalized_mutual_information(im0, im1, bins=32, weights=w)
        ),
        max_iter=100,
        max_trial=10,
        min_trial=3,
        options=None,
        rng=None,
    ):
        super().__init__(model_class=model_class, order=order)
        self._rng = np.random.default_rng(rng)
        self._cost_function = cost_function
        self.max_trial = max_trial
        self.min_trial = min_trial
        if options is None:
            options = {
                "maxfev": 10000,
                "disp": False,
                "xtol": 1e-6,
                "ftol": 1e-4,
            }
        self.options = options.copy()
        self.options["maxiter"] = max_iter

    def cost(self, parameters, reference_image, moving_image, matrix, generators):
        """Compute the cost function for the given image pair and parameters.

        Parameters
        ----------
        parameters : ndarray of shape (K,)
            Parameters of the increment, one per generator.
        reference_image : tuple of ndarray
            The reference image and its weights, with the channel axis first.
        moving_image : tuple of ndarray
            The moving image and its weights, with the channel axis first.
        matrix : ndarray of shape (D + 1, D + 1)
            Homogeneous matrix composed with the increment.
        generators : ndarray of shape (K, D + 1, D + 1)
            Generators of the increment
            ``scipy.linalg.expm(np.tensordot(parameters, generators, 1))``.

        Returns
        -------
        cost : float
            The value of the cost function.

        Raises
        ------
        ValueError
            If the mean weight of the overlap is below 0.1, or if the cost
            function returns NaN.
        """
        matrix = matrix @ expm(np.tensordot(parameters, generators, 1))

        # Transform each channel of the image and weights
        moving_image_warp = [
            np.stack(
                [
                    ndi.affine_transform(plane, matrix, order=self._order)
                    for plane in moving_image[0]
                ]
            ),
            _warp_weights(moving_image[1], matrix),
        ]

        # Compute weight as the product of the two weights
        weight = reference_image[1] * moving_image_warp[1]

        if weight.mean() < 0.1:
            raise ValueError(
                "Mean weight below 0.1: images may have insufficient overlap."
            )

        # Compute the cost
        f = self._cost_function(reference_image[0], moving_image_warp[0], weight)

        if np.isnan(f):
            raise ValueError("Cost function returned NaN.")
        return f

    def estimate_affine(
        self, reference_image, moving_image, *, channel_axis=None, matrix=None
    ):
        """Estimate the affine motion at a single scale.

        Parameters
        ----------
        reference_image : ndarray or tuple of ndarray
            Reference image of shape ([P,] M, N), with an extra channel axis if
            `channel_axis` is not None, or a tuple (image, weights) whose
            weights are broadcastable to the image.
        moving_image : ndarray or tuple of ndarray
            Moving image, or a tuple (image, weights), as `reference_image`.
        channel_axis : int or None, optional
            Index of the channel axis, or ``None`` if the images have none.
        matrix : AffineMotion or ndarray of shape (D + 1, D + 1), optional
            Initial homogeneous matrix. The identity by default.

        Returns
        -------
        motion : AffineMotion
            The estimated motion.

        Raises
        ------
        ValueError
            If the mean weight of the overlap is below 0.1 at the initial
            matrix, or if the cost function returns NaN there. Trials that
            raise these errors are skipped.
        """

        ref, mov = [
            _shuffle_axes_and_unpack_weights_if_necessary(image, channel_axis)
            for image in [reference_image, moving_image]
        ]

        ndim = ref[0].ndim - 1

        if matrix is None:
            matrix = np.eye(ndim + 1, dtype=np.float64)

        if isinstance(matrix, AffineMotion):
            matrix = matrix.params

        # Increments around the image center, with the translations in units of
        # the half-size, so that all parameters have comparable scales
        center = np.array(ref[0].shape[1:], dtype=np.float64) / 2
        centering = np.eye(ndim + 1)
        centering[:ndim, -1] = center
        generators = self._model_class.generators(ndim)
        generators[:, :ndim, -1] *= center
        generators = centering @ generators @ np.linalg.inv(centering)
        parameters = np.zeros(len(generators))

        f = partial(
            self.cost,
            reference_image=ref,
            moving_image=mov,
            matrix=matrix,
            generators=generators,
        )

        options = self.options.copy()
        fvalmin = f(parameters)
        x = parameters
        successes = 0
        for _ in range(self.max_trial):
            options["direc"] = 0.25 * stats.ortho_group.rvs(
                dim=len(parameters), random_state=self._rng
            )
            try:
                # Minimize the cost function from the best parameters so far
                result = minimize(
                    f,
                    x0=x,
                    # jac=True,
                    method="Powell",
                    options=options,
                )
            except (ValueError, np.linalg.LinAlgError, RuntimeWarning):
                continue

            if result.success:
                # If cost less than minimum cost, update
                if result.fun < fvalmin:
                    fvalmin, x = result.fun, result.x

                # stop after a few successful runs
                successes += 1
                if successes == self.min_trial:
                    break

        matrix = AffineMotion(matrix @ expm(np.tensordot(x, generators, 1)))
        return matrix


class LucasKanadeAffineSolver(_AffineSolver):
    """Affine registration minimizing the sum of squared differences.

    The sum of squared differences between the reference and the warped
    moving image is minimized by Gauss-Newton, linearized with the gradient
    of the reference, as in [1]_: each step is a small motion of the
    reference towards the warped image, and the matrix is composed with the
    inverse of that motion, written with :func:`scipy.linalg.expm`. This is
    the inverse compositional algorithm of [2]_. The Hessian is recomputed at
    each iteration, since the weights of the overlap change with the warp.

    Parameters
    ----------
    model_class : type
        Motion class: `AffineMotion`, `EuclideanMotion` or
        `TranslationMotion`.
    order : int, optional
        Order of the spline interpolation. Default is 3.
    max_iter : int, optional
        Maximum number of iterations. Default is 200.
    tol : float, optional
        Stop when an update moves no corner of the image by `tol` pixels or
        more. Default is 0.01.

    References
    ----------
    .. [1] J.-Y. Bouguet, "Pyramidal implementation of the affine Lucas Kanade
           feature tracker: description of the algorithm", Intel Corporation,
           Microprocessor Research Labs.
           http://robots.stanford.edu/cs223b04/algo_affine_tracking.pdf
    .. [2] S. Baker and I. Matthews, "Lucas-Kanade 20 years on: a unifying
           framework", International Journal of Computer Vision, vol. 56,
           no. 3, pp. 221-255, 2004. :DOI:`10.1023/B:VISI.0000011205.11775.fd`
    """

    def __init__(self, model_class, order=3, max_iter=200, tol=0.01):
        super().__init__(model_class=model_class, order=order)
        self._max_iter = max_iter
        self._tol = tol

    def estimate_affine(
        self, reference_image, moving_image, *, channel_axis=None, matrix=None
    ):
        """Estimate the affine motion at a single scale.

        Parameters
        ----------
        reference_image : ndarray or tuple of ndarray
            Reference image of shape ([P,] M, N), with an extra channel axis if
            `channel_axis` is not None, or a tuple (image, weights) whose
            weights are broadcastable to the image.
        moving_image : ndarray or tuple of ndarray
            Moving image, or a tuple (image, weights), as `reference_image`.
        channel_axis : int or None, optional
            Index of the channel axis, or ``None`` if the images have none.
        matrix : AffineMotion or ndarray of shape (D + 1, D + 1), optional
            Initial homogeneous matrix. The identity by default.

        Returns
        -------
        motion : AffineMotion
            The estimated motion.

        Warns
        -----
        UserWarning
            If the linear system of a step is singular. The iterations then
            stop.
        """
        ref, mov = [
            _shuffle_axes_and_unpack_weights_if_necessary(image, channel_axis)
            for image in [reference_image, moving_image]
        ]

        ndim = ref[0].ndim - 1

        # Initialize with the identity
        if matrix is None:
            matrix = np.eye(ndim + 1, dtype=np.float64)

        if isinstance(matrix, AffineMotion):
            matrix = matrix.params

        # Compute the ij grids along each non channel axis
        grid = np.meshgrid(
            *[np.arange(n, dtype=np.float32) for n in ref[0].shape[1:]],
            indexing="ij",
        )

        # Compute the 1st derivative of the image in each non channel axis
        grad = [
            np.gradient(ref[0].astype(np.float32), axis=k) for k in range(1, ndim + 1)
        ]

        # Steepest-descent images (eq. (27)), with I_r, I_c the derivatives along
        # rows and columns: [I_r, I_c, r I_r, c I_r, r I_c, c I_c] in 2D
        elems = [*grad, *[x * dx for dx, x in product(grad, grid)]]

        # Initialize G matrix of eq. (32)
        g_mat = np.zeros([len(elems)] * 2)

        # Model reduction (eq. (70)): the generators of the transform written in
        # the basis of `elems`, translations then the linear part row by row
        generators = self._model_class.generators(ndim)
        h_mat = np.stack(
            [
                np.concatenate([g[:ndim, -1], g[:ndim, :ndim].ravel()])
                for g in generators
            ],
            axis=1,
        )

        # Corners of the image, for Bouguet's convergence test
        corners = np.array(
            [[*c, 1] for c in product(*[(0, n - 1) for n in ref[0].shape[1:]])]
        ).T

        for _ in range(self._max_iter):
            mov_warp, weights = self._warp(ref, mov, matrix)

            # Update G matrix of eq. (32)
            for i, j in combinations_with_replacement(range(len(elems)), 2):
                g_mat[i, j] = g_mat[j, i] = (elems[i] * elems[j] * weights).sum()

            try:
                r = self._step(ref, mov_warp, weights, elems, g_mat, h_mat)
            except np.linalg.LinAlgError:
                warnings.warn("Failed to invert linear system (np.linalg.solve).")
                break

            new_matrix = self._update(
                ref, mov, matrix, np.tensordot(r, generators, 1), mov_warp, weights
            )
            if new_matrix is None:
                break
            moves = np.linalg.norm(((new_matrix - matrix) @ corners)[:ndim], axis=0)
            matrix = new_matrix

            if moves.max() < self._tol:
                break

        return AffineMotion(matrix)

    def _warp(self, ref, mov, matrix):
        """Warp each channel of the moving image, and the weights of the pair."""
        mov_warp = np.stack(
            [ndi.affine_transform(plane, matrix, order=self._order) for plane in mov[0]]
        )
        return mov_warp, ref[1] * _warp_weights(mov[1], matrix)

    def _step(self, ref, mov_warp, weights, elems, g_mat, h_mat):
        """Gauss-Newton step on the sum of squared differences."""
        # Compute the error (eq. (26))
        error_image = ref[0] - mov_warp

        # Compute b from eq. (33)
        b = np.array([[(e * error_image * weights).sum()] for e in elems])

        # Solve the system
        return np.linalg.solve(h_mat.T @ g_mat @ h_mat, h_mat.T @ b).ravel()

    def _update(self, ref, mov, matrix, increment, mov_warp, weights):
        """Compose the matrix with the exponential of the increment.

        Returns ``None`` to stop the iterations.
        """
        return matrix @ expm(increment)


class ECCAffineSolver(LucasKanadeAffineSolver):
    """Affine registration maximizing the enhanced correlation coefficient.

    Maximizes the correlation coefficient between the reference and the
    warped moving image [1]_, which is invariant to changes of brightness and
    contrast. It is the inverse compositional ECC algorithm (Section 3.3 of
    [1]_): the Lucas-Kanade solver with the step of eq. (19) of [1]_ (Lemma 1
    when that step is not defined) and a backtracking line search on the
    correlation coefficient. The iterations also stop when no step along the
    update increases the correlation coefficient.

    Parameters
    ----------
    model_class : type
        Motion class: `AffineMotion`, `EuclideanMotion` or
        `TranslationMotion`.
    order : int, optional
        Order of the spline interpolation. Default is 3.
    max_iter : int, optional
        Maximum number of iterations. Default is 200.
    tol : float, optional
        Stop when an update moves no corner of the image by `tol` pixels or
        more. Default is 0.01.

    Notes
    -----
    Multichannel images are stacked into one vector, with the mean of each
    channel removed: one correlation coefficient and one contrast change for
    all channels.

    References
    ----------
    .. [1] G. D. Evangelidis and E. Z. Psarakis, "Parametric image alignment
           using enhanced correlation coefficient maximization", IEEE
           Transactions on Pattern Analysis and Machine Intelligence, vol. 30,
           no. 10, pp. 1858-1865, 2008. :DOI:`10.1109/TPAMI.2008.113`
    """

    def _step(self, ref, mov_warp, weights, elems, g_mat, h_mat):
        """Step maximizing the linearized correlation coefficient.

        Eq. (19) of [1] with the roles of the reference and the warped image
        exchanged (§3.3), since the Jacobian is that of the reference:
        ``r = H^-1 (u_r - s u_w)``, where ``H``, ``u_r`` and ``u_w`` are the
        weighted products of the zero-mean Jacobian with itself and with the
        zero-mean reference and warped images, and ``s`` the contrast factor
        of eq. (19), or of Lemma 1 (eqs. (20-21)) when its denominator is not
        positive. Plain Lucas-Kanade is ``s = 1`` without the means.
        """
        axes = tuple(range(1, mov_warp.ndim))
        means = np.array([_channel_mean(e, weights).ravel() for e in elems])
        hessian = h_mat.T @ (g_mat - (means * weights.sum(axes)) @ means.T) @ h_mat
        ref_c = ref[0] - _channel_mean(ref[0], weights)
        mov_c = mov_warp - _channel_mean(mov_warp, weights)
        u_r = h_mat.T @ np.array([(e * ref_c * weights).sum() for e in elems])
        u_w = h_mat.T @ np.array([(e * mov_c * weights).sum() for e in elems])
        h_r, h_w = np.linalg.solve(hessian, np.stack([u_r, u_w], axis=1)).T
        ref_norm2 = (ref_c * ref_c * weights).sum()
        product = (ref_c * mov_c * weights).sum()
        den = product - u_w @ h_r
        if den > 0:
            scale = (ref_norm2 - u_r @ h_r) / den
        else:
            scale = max(np.sqrt((u_r @ h_r) / (u_w @ h_w)), -den / (u_w @ h_w))
        return h_r - scale * h_w

    def _update(self, ref, mov, matrix, increment, mov_warp, weights):
        """Backtracking: halve the step until the correlation increases.

        A trial must keep at least half of the current overlap: the correlation
        of a few pixels is meaningless. Returns ``None`` when no step does.
        """
        correlation = _correlation(ref[0], mov_warp, weights)
        step = 1.0
        while step > 1e-3:
            trial = matrix @ expm(step * increment)
            trial_warp, trial_weights = self._warp(ref, mov, trial)
            if (
                trial_weights.sum() > weights.sum() / 2
                and _correlation(ref[0], trial_warp, trial_weights) > correlation
            ):
                return trial
            step /= 2
        return None


class GaussianPyramid:
    """Gaussian pyramid for coarse-to-fine registration.

    Parameters
    ----------
    downscale : float, optional
        Downscaling factor between successive levels. Default is 2.
    min_size : int, optional
        Minimum size, in pixels, of the coarsest level along each spatial axis.
        Default is 32.

    Attributes
    ----------
    downscale : float
        Downscaling factor between successive levels.
    """

    def __init__(self, downscale=2.0, min_size=32):
        self._min_size = min_size
        self.downscale = downscale

    def max_layers(self, shape):
        """Compute the number of downscaled levels for an image shape.

        Parameters
        ----------
        shape : tuple of int
            Image shape, with the channel axis first.

        Returns
        -------
        n : int
            Number of levels coarser than the full-resolution image.
        """
        n = int(
            math.floor(
                math.log(np.min(shape[1:]), self.downscale)
                - math.log(self._min_size, self.downscale)
            )
        )
        return max(n, 0)

    def first_scale(self, shape):
        """Return the scale of the coarsest level relative to the full image.

        Parameters
        ----------
        shape : tuple of int
            Image shape, with the channel axis first.

        Returns
        -------
        scale : float
            Size of the coarsest level divided by the size of the image.
        """
        scale = math.pow(self.downscale, -self.max_layers(shape))
        return scale

    def generate(self, image, channel_axis=0):
        """Generate the pyramids of an image and its weights.

        Parameters
        ----------
        image : ndarray or tuple of ndarray
            Image, or a tuple (image, weights) whose weights are broadcastable
            to the image. Without weights, the weights are ones.
        channel_axis : int or None, optional
            Index of the channel axis, or ``None`` if the image has none.
            Default is 0.

        Returns
        -------
        pyramids : list of two lists of ndarray
            Pyramids of the image and of the weights, each from the coarsest
            level to the full image, with the channel axis first.
        """

        image = _shuffle_axes_and_unpack_weights_if_necessary(image, channel_axis)

        # Compute the shape of the image without channel
        shape = image[0].shape
        pyramids = [
            list(
                reversed(
                    list(
                        pyramid_gaussian(
                            x,
                            max_layer=self.max_layers(shape),
                            downscale=self.downscale,
                            preserve_range=True,
                            channel_axis=0,
                        )
                    )
                )
            )
            for x in image
        ]

        return pyramids


class _NullPyramid:
    """A non pyramidal scheme used to handle no pyramid use"""

    def __init__(self):
        """Initialize the Null pyramid"""
        self.downscale = 1

    def max_layers(self, shape):
        """
        Compute the maximum number of layers for an image shape.

        Parameters
        ----------
        shape :

        Returns
        -------
        n : int
            number of layers
        """
        return 0

    def first_scale(self, shape):
        """Return the smallest scale factor (1)

        Parameters
        ----------
        shape : tuple
            The image shape.

        Returns
        -------
        scale : float
            The smallest scaling factor.
        """
        return 1

    def generate(self, image, channel_axis=0):
        """Generate a Null pyramid for the input image and weights.

        Parameters
        ----------
        image : ndarray or tuple[ndarray]
            Original image or tuple with image and weights.
        channel_axis : int
            Index of the axes corresponding to the channel.

        Returns
        -------
        pyramids : list[list[ndarray]]
            The pyramids as a 2-tuple of list of images from the lower resolution to
            the full image with the channels in the first axis for both the image
            and the weights.

        Notes
        -----
        If the input image is a ndarray, weights will be initialized to ones.
        """
        image = _shuffle_axes_and_unpack_weights_if_necessary(image, channel_axis)
        return ([image[0]], [image[1]])


class AffineMotionType(StrEnum):
    """Type of motion estimated by `estimate_affine`."""

    AFFINE = "affine"
    EUCLIDEAN = "euclidean"
    TRANSLATION = "translation"


MOTION_REGISTRY = {
    AffineMotionType.AFFINE: AffineMotion,
    AffineMotionType.EUCLIDEAN: EuclideanMotion,
    AffineMotionType.TRANSLATION: TranslationMotion,
}


class AffineSolverType(StrEnum):
    """Solver used by `estimate_affine`."""

    STUDHOLME = "studholme"
    LUCASKANADE = "lucas-kanade"
    ECC = "ecc"


@dataclass
class AffineSolverConfig(ABC):
    """Base configuration for affine solvers."""

    type: AffineSolverType

    def solver_kwargs(self) -> dict:
        """Return the fields of the configuration, except `type`, as a dictionary."""
        base_fields = {f.name for f in fields(AffineSolverConfig)}
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in base_fields
        }


@dataclass
class StudholmeAffineSolverConfig(AffineSolverConfig):
    """Configuration of `StudholmeAffineSolver` for `estimate_affine`.

    Parameters
    ----------
    type : AffineSolverType, optional
        Solver type; keep the default.
    order : int, optional
        Order of the spline interpolation. Default is 3.
    rng : {`numpy.random.Generator`, int}, optional
        Pseudo-random number generator.
        By default, a PCG64 generator is used (see :func:`numpy.random.default_rng`).
        If `rng` is an int, it is used to seed the generator.

        The PRNG draws the random search directions.
    """

    type: AffineSolverType = AffineSolverType.STUDHOLME
    order: int = 3
    rng: np.random.Generator | int | None = None


@dataclass
class LucasKanadeAffineSolverConfig(AffineSolverConfig):
    """Configuration of `LucasKanadeAffineSolver` for `estimate_affine`.

    Parameters
    ----------
    type : AffineSolverType, optional
        Solver type; keep the default.
    order : int, optional
        Order of the spline interpolation. Default is 3.
    max_iter : int, optional
        Maximum number of iterations. Default is 200.
    tol : float, optional
        Stop when an update moves no corner of the image by `tol` pixels or
        more. Default is 0.01.
    """

    type: AffineSolverType = AffineSolverType.LUCASKANADE
    order: int = 3
    max_iter: int = 200
    tol: float = 0.01


@dataclass
class ECCAffineSolverConfig(AffineSolverConfig):
    """Configuration of `ECCAffineSolver` for `estimate_affine`.

    Parameters
    ----------
    type : AffineSolverType, optional
        Solver type; keep the default.
    order : int, optional
        Order of the spline interpolation. Default is 3.
    max_iter : int, optional
        Maximum number of iterations. Default is 200.
    tol : float, optional
        Stop when an update moves no corner of the image by `tol` pixels or
        more. Default is 0.01.
    """

    type: AffineSolverType = AffineSolverType.ECC
    order: int = 3
    max_iter: int = 200
    tol: float = 0.01


SOLVER_REGISTRY = {
    AffineSolverType.STUDHOLME: (StudholmeAffineSolver, StudholmeAffineSolverConfig),
    AffineSolverType.LUCASKANADE: (
        LucasKanadeAffineSolver,
        LucasKanadeAffineSolverConfig,
    ),
    AffineSolverType.ECC: (ECCAffineSolver, ECCAffineSolverConfig),
}

_GAUSSIAN_PYRAMID = object()


def estimate_affine(
    reference_image,
    moving_image,
    *,
    channel_axis=None,
    motion_type="affine",
    solver_config="lucas-kanade",
    pyramid=_GAUSSIAN_PYRAMID,
    matrix=None,
):
    """Estimate the affine motion registering a moving image to a reference.

    Parameters
    ----------
    reference_image : ndarray or tuple of ndarray
        Reference image of shape ([P,] M, N), with an extra channel axis if
        `channel_axis` is not None, or a tuple (image, weights) whose weights
        are broadcastable to the image. Pixels of zero weight are ignored.
    moving_image : ndarray or tuple of ndarray
        Moving image, or a tuple (image, weights), as `reference_image`.
    channel_axis : int or None, optional
        Index of the channel axis, or ``None`` if the images have none.
    motion_type : {"affine", "euclidean", "translation"} or AffineMotionType, optional
        Type of motion to estimate. Default is ``"affine"``.
    solver_config : {"lucas-kanade", "ecc", "studholme"} or AffineSolverConfig, optional
        Solver, by name with its default settings, or as a configuration such
        as ``ECCAffineSolverConfig(max_iter=100)``. Default is
        ``"lucas-kanade"``.
    pyramid : GaussianPyramid or None, optional
        Pyramid for coarse-to-fine estimation. Default is
        ``GaussianPyramid()``, downscaling by 2 down to a size of 32 pixels.
        If ``None``, the images are registered at full resolution only.
    matrix : AffineMotion or ndarray of shape (D + 1, D + 1), optional
        Initial homogeneous matrix, at full resolution, D being the number of
        spatial dimensions. The identity by default.

    Returns
    -------
    motion : AffineMotion
        The estimated motion. Its matrix ``motion.params`` maps reference
        coordinates to moving image coordinates, so
        ``scipy.ndimage.affine_transform(moving_image, motion.params)``
        registers the moving image onto the reference.

    Raises
    ------
    ValueError
        If `motion_type` or `solver_config` is not valid. With the Studholme
        solver, also if the mean weight of the overlap is below 0.1 at the
        initial matrix, or if the cost function returns NaN there.

    Notes
    -----
    Coordinates are in (plane,) row, column order, as in NumPy indexing and
    :func:`scipy.ndimage.affine_transform`, not in the (x, y) order of
    :mod:`skimage.transform`.

    Examples
    --------
    >>> import numpy as np
    >>> import scipy as sp
    >>> import skimage as ski
    >>> reference = ski.data.camera()[::4, ::4].astype(float)
    >>> matrix = np.array([[1, 0, 2.5], [0, 1, -1.5], [0, 0, 1]])
    >>> moving = sp.ndimage.affine_transform(reference, matrix)
    >>> motion = ski.registration.estimate_affine(
    ...     reference, moving, motion_type="translation"
    ... )
    >>> np.round(motion.params[:2, 2], 1)
    array([-2.5,  1.5])
    """

    # Configure the transform type
    if motion_type not in MOTION_REGISTRY:
        raise ValueError(
            f"Invalid motion_type '{motion_type}'. "
            f"Must be one of {[e.value for e in AffineMotionType]}."
        )
    model_class = MOTION_REGISTRY[motion_type]

    # Configure the solver using the class and the configuration
    if isinstance(solver_config, AffineSolverConfig):
        solver_class, _ = SOLVER_REGISTRY[solver_config.type]
        solver = solver_class(model_class, **solver_config.solver_kwargs())
    else:
        if solver_config not in SOLVER_REGISTRY:
            raise ValueError(
                f"Invalid solver '{solver_config}'. "
                f"Must be one of {[e.value for e in AffineSolverType]}."
            )
        solver_class, config_class = SOLVER_REGISTRY[solver_config]
        solver = solver_class(model_class, **config_class().solver_kwargs())

    # Create pairs of image and weights
    ref, mov = [
        _shuffle_axes_and_unpack_weights_if_necessary(image, channel_axis)
        for image in [reference_image, moving_image]
    ]
    ref, mov = [(img_as_float(image), weights) for image, weights in (ref, mov)]

    # if pyramid is None, we don't use a pyramidal approach
    if pyramid is _GAUSSIAN_PYRAMID:
        pyramid = GaussianPyramid(2, 32)
    elif pyramid is None:
        pyramid = _NullPyramid()

    # Build the pyramids
    ref_pyramid = pyramid.generate(ref, channel_axis=0)
    mov_pyramid = pyramid.generate(mov, channel_axis=0)

    pyramids = list(
        zip(zip(*ref_pyramid, strict=True), zip(*mov_pyramid, strict=True), strict=True)
    )

    # Rescale the initial matrix if any to the coarsest level
    if matrix is not None:
        if isinstance(matrix, AffineMotion):
            matrix = matrix.params
        matrix = np.asarray(matrix, dtype=np.float64)
        matrix = solver._scale_matrix(matrix, pyramid.first_scale(ref[0].shape))

    # Estimate at the coarsest-level
    matrix = solver.estimate_affine(
        pyramids[0][0],
        pyramids[0][1],
        matrix=matrix,
        channel_axis=0,
    ).params

    # Refine with the next levels
    for ref_scale, mov_scale in pyramids[1:]:
        matrix = solver._scale_matrix(matrix, pyramid.downscale)
        matrix = solver.estimate_affine(
            ref_scale,
            mov_scale,
            matrix=matrix,
            channel_axis=0,
        ).params

    return AffineMotion(matrix)
