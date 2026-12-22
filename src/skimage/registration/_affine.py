"""Affine registration"""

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
import skimage as ski

from enum import StrEnum


def _unit_matrix(ndim, i, j):
    """Homogeneous matrix with a single 1 at row i, column j."""
    matrix = np.zeros((ndim + 1, ndim + 1))
    matrix[i, j] = 1
    return matrix


class AffineTransform:
    """Affine transform"""

    def __init__(self, matrix):
        self.params = matrix

    @staticmethod
    def generators(ndim):
        """Generators of the transforms, as homogeneous matrices.

        The translations along each axis, then one generator per entry of the
        linear part, row by row. A small transform is
        ``expm(np.tensordot(xi, generators, 1))``.

        Parameters
        ----------
        ndim : int
            Image dimensionality.

        Returns
        -------
        generators : ndarray of shape (ndim * (ndim + 1), ndim + 1, ndim + 1)
        """
        entries = [(i, ndim) for i in range(ndim)] + list(
            product(range(ndim), repeat=2)
        )
        return np.array([_unit_matrix(ndim, i, j) for i, j in entries])

    @staticmethod
    def parameter_vector_to_matrix(parameters, ndim):
        """Transform a vector of parameters into an affine matrix.

        Parameters
        ----------
        parameters : ndarray
            Vector of parameters (see *Notes*).
        ndim : int
            Image dimensionality.

        Returns
        -------
        matrix : ndarray
            Homogeneous matrix.

        Notes
        -----
        The parameters are the top of the homogeneous matrix minus identity.
        """
        # Test if the parameter is actually a homogeneous matrix already
        if parameters.shape == (ndim + 1, ndim + 1):
            return parameters

        matrix = np.eye(ndim + 1, dtype=parameters.dtype)
        matrix[:ndim, -1] = parameters[:ndim].ravel()
        matrix[:ndim, :ndim] = parameters[ndim:].reshape(ndim, ndim) + np.eye(ndim)
        return matrix

    @staticmethod
    def matrix_to_parameter_vector(matrix):
        """
        Transform a vector of parameters into an affine matrix.

        Parameters
        ----------
        matrix : ndarray
            Homogeneous matrix.

        Returns
        -------
        parameters : ndarray
            Vector of parameters (see *Notes*).

        """
        ndim = matrix.shape[0] - 1
        parameters = np.zeros(ndim * (ndim + 1))
        parameters[:ndim] = matrix[:ndim, -1].ravel()
        parameters[ndim:] = (matrix[:ndim, :ndim] - np.eye(ndim)).ravel()
        return parameters

    @staticmethod
    def scale(matrix, scale):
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


class EuclideanTransform(AffineTransform):
    """Euclidean transform"""

    @staticmethod
    def generators(ndim):
        """Generators of the transforms, as homogeneous matrices.

        The translations along each axis, then one rotation per plane (i, j),
        i < j, turning axis i towards axis j.

        Parameters
        ----------
        ndim : int
            Image dimensionality.

        Returns
        -------
        generators : ndarray of shape (ndim * (ndim + 1) // 2, ndim + 1, ndim + 1)
        """
        translations = [_unit_matrix(ndim, i, ndim) for i in range(ndim)]
        rotations = [
            _unit_matrix(ndim, j, i) - _unit_matrix(ndim, i, j)
            for i, j in combinations(range(ndim), 2)
        ]
        return np.array(translations + rotations)

    @staticmethod
    def parameter_vector_to_matrix(parameters, ndim):
        """Transform a vector of parameters into an affine matrix.

        Parameters
        ----------
        parameters : ndarray
            Vector of parameters (see *Notes*).
        ndim : int
            Image dimensionality.

        Returns
        -------
        matrix : ndarray
            Homogeneous matrix.

        Notes
        -----
        The parameters are [dy,dx,theta] in 2D or [dz,dy,dx,alpha,beta,gamma] in 3D,
        """
        # Test if the parameter is actually a homogeneous matrix already
        if parameters.shape == (ndim + 1, ndim + 1):
            return parameters

        matrix = np.eye(ndim + 1, dtype=parameters.dtype)
        # Rotations for each planes
        for k, a in enumerate(combinations(range(ndim), 2)):
            c, s = math.cos(parameters[ndim + k]), math.sin(parameters[ndim + k])
            rot = np.eye(ndim + 1)
            rot[a[0], a[0]] = c
            rot[a[0], a[1]] = -s
            rot[a[1], a[0]] = s
            rot[a[1], a[1]] = c
            matrix = matrix @ rot  # tait-byran
        # Translation along each axis
        trans = np.eye(ndim + 1)
        trans[:ndim, -1] = parameters[:ndim].ravel()
        matrix = matrix @ trans
        return matrix

    @staticmethod
    def matrix_to_parameter_vector(matrix):
        """
        Transform a vector of parameters into an affine matrix.

        Parameters
        ----------
        matrix : ndarray
            Homogeneous matrix.

        Returns
        -------
        parameters : ndarray
            Vector of parameters (see *Notes*).

        """
        ndim = matrix.shape[0] - 1
        parameters = np.zeros(ndim + len(list(combinations(range(ndim), 2))))
        # Rotations
        if ndim == 2:
            parameters[ndim] = np.arctan2(matrix[1, 0], matrix[0, 0])
        elif ndim == 3:
            beta = -np.arcsin(-matrix[2, 0])
            alpha = np.arctan2(matrix[1, 0], matrix[0, 0])
            gamma = np.arctan2(matrix[2, 1], matrix[2, 2])
            parameters[3:] = np.array([alpha, beta, gamma])
        else:
            raise NotImplementedError(
                "Euclidean motion model implemented only in 2D/3D"
            )
        # Translation along each axis
        parameters[:ndim] = (
            np.linalg.inv(matrix[:-1, :-1]) @ matrix[:ndim, -1]
        ).ravel()
        return parameters

    @staticmethod
    def jacobian(parameters, ndim):
        return np.eye(ndim)


class TranslationTransform(AffineTransform):
    """Translation transform"""

    @staticmethod
    def generators(ndim):
        """Generators of the transforms, as homogeneous matrices.

        The translations along each axis.

        Parameters
        ----------
        ndim : int
            Image dimensionality.

        Returns
        -------
        generators : ndarray of shape (ndim, ndim + 1, ndim + 1)
        """
        return np.array([_unit_matrix(ndim, i, ndim) for i in range(ndim)])

    @staticmethod
    def parameter_vector_to_matrix(parameters, ndim):
        """Transform a vector of parameters into an affine matrix.

        Parameters
        ----------
        parameters : ndarray
            Vector of parameters (see *Notes*).
        ndim : int
            Image dimensionality.

        Returns
        -------
        matrix : ndarray
            Homogeneous matrix.

        Notes
        -----
        The parameters are [dy,dx] in 2D or [dz,dy,dx] in 3D
        """
        # Test if the parameter is actually a homogeneous matrix already
        if parameters.shape == (ndim + 1, ndim + 1):
            return parameters
        matrix = np.eye(ndim + 1)
        matrix[:ndim, -1] = parameters.ravel()
        return matrix

    @staticmethod
    def matrix_to_parameter_vector(matrix):
        """Transform a vector of parameters into an affine matrix.

        Parameters
        ----------
        matrix : ndarray
            Homogeneous matrix.

        Returns
        -------
        parameters : ndarray
            Vector of parameters (see *Notes*).

        """
        ndim = matrix.shape[0] - 1
        return matrix[:ndim, -1].ravel()

    @staticmethod
    def jacobian(parameters, ndim):
        return np.eye(ndim)


def target_registration_error(shape, matrix):
    """Compute the displacement norm of the transform at each pixel.

    Parameters
    ----------
    shape : tuple of (int, ...)
        Shape of the array.
    matrix : ndarray
        Homogeneous matrix.

    Returns
    -------
    error : ndarray
        Norm of the displacement given by the transform.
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


class _AffineSolver(ABC):
    """
    Abstract base class for affine registration solvers.
    """

    def __init__(self, model_class, order=3):
        """Initialize the solver with a model and an interpolation order.

        Parameters
        ----------
        model_class : AffineTransform
            The affine transform class.
        order : int
            The interpolation order used in :func:`scipy.ndimage.affine_tranform`.

        """
        self._model_class = model_class
        self._order = order

    def _parameter_vector_to_matrix(self, parameters, ndim):
        """
        Transform a vector of parameters into an affine matrix.

        Parameters
        ----------
        parameters : ndarray
            Vector of parameters (see *Notes*).
        ndim : int
            Image dimensionality.

        Returns
        -------
        matrix : ndarray
            Homogeneous matrix.

        Raises
        ------
        NotImplementedError
            For unsupported motion models.

        Notes
        -----
        The parameters are:
        - translation : [dy,dx] in 2D or [dz,dy,dx] in 3D,
        - euclidean : [dy,dx,theta] in 2D or [dz,dy,dx,alpha,beta,gamma] in 3D,
        - affine: the top of the homogeneous matrix minus identity.

        The concrete implementation might want to specialize this method.
        """
        # return self._model_class.parameter_vector_to_matrix(parameters, ndim)
        # Test if the parameter is actually a homogeneous matrix already
        if parameters.shape == (ndim + 1, ndim + 1):
            return parameters

        if self._model_class == TranslationTransform:
            matrix = np.eye(ndim + 1)
            matrix[:ndim, -1] = parameters.ravel()
        elif self._model_class == EuclideanTransform:
            matrix = np.eye(ndim + 1)
            # Rotations for each planes
            for k, a in enumerate(combinations(range(ndim), 2)):
                c, s = math.cos(parameters[ndim + k]), math.sin(parameters[ndim + k])
                rot = np.eye(ndim + 1)
                rot[a[0], a[0]] = c
                rot[a[0], a[1]] = -s
                rot[a[1], a[0]] = s
                rot[a[1], a[1]] = c
                matrix = matrix @ rot  # tait-byran
            # Translation along each axis
            trans = np.eye(ndim + 1)
            trans[:ndim, -1] = parameters[:ndim].ravel()
            matrix = matrix @ trans
        elif self._model_class == AffineTransform:
            matrix = np.eye(ndim + 1, dtype=parameters.dtype)
            matrix[:ndim, -1] = parameters[:ndim].ravel()
            matrix[:ndim, :ndim] = parameters[ndim:].reshape(ndim, ndim) + np.eye(ndim)
        else:
            raise NotImplementedError(f"Model {self._model_class} is not supported")
        return matrix

    def _matrix_to_parameter_vector(self, matrix):
        """
        Transform a vector of parameters into an affine matrix.

        Parameters
        ----------
        matrix : ndarray
            Homogeneous matrix.

        Returns
        -------
        parameters : ndarray
            Vector of parameters (see *Notes*).

        Raises
        ------
        NotImplementedError
            For unsupported motion models.

        Notes
        -----
        The parameters are:
        - translation : [dy,dx] in 2D or [dz,dy,dx] in 3D,
        - euclidean : [dy,dx,angle] in 2D or [dz,dy,dx,yaw,pitch,roll] in 3D,
        - affine: the top of the homogeneous matrix minus identity.
        """
        # return self._model_class.matrix_to_parameter_vector(matrix)
        ndim = matrix.shape[0] - 1

        if self._model_class == TranslationTransform:
            parameters = matrix[:ndim, -1].ravel()
        elif self._model_class == EuclideanTransform:
            parameters = np.zeros(ndim + len(list(combinations(range(ndim), 2))))
            # Rotations
            if ndim == 2:
                parameters[ndim] = np.arctan2(matrix[1, 0], matrix[0, 0])
            elif ndim == 3:
                beta = -np.arcsin(-matrix[2, 0])
                alpha = np.arctan2(matrix[1, 0], matrix[0, 0])
                gamma = np.arctan2(matrix[2, 1], matrix[2, 2])
                parameters[3:] = np.array([alpha, beta, gamma])
            else:
                raise NotImplementedError(
                    "Euclidean motion model implemented only in 2D/3D"
                )
            # Translation along each axis
            parameters[:ndim] = (
                np.linalg.inv(matrix[:-1, :-1]) @ matrix[:ndim, -1]
            ).ravel()
        elif self._model_class == AffineTransform:
            parameters = np.zeros(ndim * (ndim + 1))
            parameters[:ndim] = matrix[:ndim, -1].ravel()
            parameters[ndim:] = (matrix[:ndim, :ndim] - np.eye(ndim)).ravel()
        else:
            raise NotImplementedError(f"Model {self._model_class} is not supported")
        return parameters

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
        """
        Estimate the parameters of an affine transform

        Parameters
        ----------
        reference : ndarray of shape (P, M, N) or tuple[ndarray of shape (P, M, N), ndarray of shape (P, M, N)]
            Reference image and weights.
        moving : ndarray of shape (P, M, N) or tuple[ndarray of shape (P, M, N), ndarray of shape (P, M, N)]
            Moving image and weights
        channel_axis : int
            Index of the channel axis
        matrix : ski.transform.Transform or ndarray
            Initial homogeneous transformation matrix.

        Returns
        -------
        tfm : AffineTransform
            The estimated transform.
        """


class StudholmeAffineSolver(_AffineSolver):
    """
    Affine registration solver minimizing the cost function using a derivative free minimizer.

    A typical cost function is the Normalised Mutual Information as proposed in [1].

    References
    ----------
    .. [1] C. Studholme, D. L. G. Hill, and D. J. Hawkes, 'An overlap invariant entropy measure of 3D medical
           image alignment', Pattern Recognition, vol. 32, no. 1, pp. 71-86, Jan. 1999,

    """

    def __init__(
        self,
        model_class,
        order=3,
        cost_function=lambda im0, im1, w: (
            -normalized_mutual_information(im0, im1, bins=32, weights=w)
        ),
        minimizer="Powell",
        max_iter=100,
        max_trial=10,
        min_trial=3,
        options=None,
        rng=None,
    ):
        """
        Initialize the solver

        Parameters
        ----------
        model : ski.transform.Transform
            Subclass of ski.transform.Transform.
        order : int
            Order of the sline interpolation.
        cost_function : Callable
            Cost function to minimize.
        minimizer : str
            Name of the minimizer.
        max_iter : int
            Maximum number of iterations used by the minimizer.
        max_trial : int
            Maximum number of trials with random directions.
        min_trial : int
            Minimum number of trials with random directions.
        options : dict
            Dictionnary of options passed to :func:`scipy.minimize`.
        rng : {numpy.random.Generator, int}, optional
            Pseudo-random number generator for the random search directions.
            By default, a PCG64 generator is used (see :func:`numpy.random.default_rng`).
            If `rng` is an int, it is used to seed the generator.
        """
        super().__init__(model_class=model_class, order=order)
        self._rng = np.random.default_rng(rng)
        self._cost_function = cost_function
        self.minimizer_str = minimizer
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

    def _center_and_normalize(self, matrix, shape):
        """
        Center and normalize the matrix.

        Parameters
        ----------
        matrix : ndarray
            The homogenenous matrix.
        shape : tuple
            The shape of the image (including channels).

        Returns
        -------
        matrix : ndarray
            The homogenenous matrix centered and scaled.
        """
        ndim = len(shape) - 1
        if matrix.shape[0] != ndim + 1 or matrix.shape[1] != ndim + 1:
            raise ValueError(
                f"Shape of matrix {matrix.shape} and shape {shape} do not match."
            )
        center = np.array(shape[1:], dtype=np.float64) / 2
        T = np.eye(ndim + 1)
        T[:ndim, -1] = center
        new_matrix = np.linalg.inv(T) @ matrix @ T
        new_matrix[:ndim, -1] /= center

        # Ensure the matrix is homogeneous
        new_matrix[-1, :] = 0
        new_matrix[-1, -1] = 1
        return new_matrix

    def _invert_center_and_normalize(self, matrix, shape):
        """Decenter and denormalize the matrix.

        Parameters
        ----------
        matrix : ndarray
            The homogenenous matrix.
        shape : tuple
            The shape of the image (including channels).

        Returns
        -------
        matrix : ndarray
            The homogenenous matrix decentered and denormalized.
        """
        ndim = len(shape) - 1
        center = np.array(shape[1:], dtype=np.float64) / 2
        T = np.eye(ndim + 1)
        T[:ndim, -1] = center
        new_matrix = matrix.copy().astype(np.float64)
        new_matrix[:ndim, -1] *= center
        new_matrix = T @ new_matrix @ np.linalg.inv(T)

        # Ensure the matrix is homogeneous
        new_matrix[-1, :] = 0
        new_matrix[-1, -1] = 1
        return new_matrix

    def cost(self, parameters, reference_image, moving_image):
        """Compute the cost function for the given image pair and parameters.

        Parameters
        ----------
        reference_image : tuple of ndarray
            The reference image and weights as a tuple.
        moving_image : tuple of ndarray
            The moving image and weights to register.
        parameters : ndarray
            Vector of parameters.

        Returns
        -------
        cost : float
            The value of the cost function.
        """
        ndim = reference_image[0].ndim - 1

        # Normalize the parameers
        matrix = self._parameter_vector_to_matrix(parameters, ndim)
        matrix = self._invert_center_and_normalize(matrix, reference_image[0].shape)

        # Transform each channel of the image and weights
        moving_image_warp = [
            np.stack(
                [ndi.affine_transform(plane, matrix) for plane in moving_image[0]]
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
        """Estimate the parameters of an affine transform.

        Parameters
        ----------
        reference : ndarray of shape (P, M, N) or tuple[ndarray of shape (P, M, N), ndarray of shape (P, M, N)]
            Reference image and weights.
        moving : ndarray of shape (P, M, N) or tuple[ndarray of shape (P, M, N), ndarray of shape (P, M, N)]
            Moving image and weights.
        channel_axis : int
            Index of the channel axis.
        matrix : ski.transform.Transform or ndarray
            Initial homogeneous transformation matrix.

        Returns
        -------
        tfm : AffineTransform
            The estimated transform.
        """

        ref, mov = [
            _shuffle_axes_and_unpack_weights_if_necessary(image, channel_axis)
            for image in [reference_image, moving_image]
        ]

        ndim = ref[0].ndim - 1

        if matrix is None:
            matrix = np.eye(ndim + 1, dtype=np.float64)

        if isinstance(matrix, AffineTransform):
            matrix = matrix.params

        matrix = self._center_and_normalize(matrix, ref[0].shape)
        parameters = self._matrix_to_parameter_vector(matrix)

        f = partial(
            self.cost,
            reference_image=ref,
            moving_image=mov,
        )

        options = self.options.copy()
        fvalmin = f(parameters)
        x = parameters
        x0 = x
        for trial in range(self.max_trial):
            options["direc"] = 0.25 * stats.ortho_group.rvs(
                dim=len(parameters), random_state=self._rng
            )
            try:
                # Minimize the cost function
                result = minimize(
                    f,
                    x0=x0,
                    # jac=True,
                    method=self.minimizer_str,
                    options=options,
                )

                # If cost less than minimum cost, update
                if result.fun < fvalmin and result.success:
                    fvalmin, x = result.fun, result.x

                # stop after a few successful run
                if trial >= self.min_trial - 1 and fvalmin != np.inf:
                    break

            except (ValueError, np.linalg.LinAlgError, RuntimeWarning):
                x = parameters

            x0 = x  # np.random.normal(x, 0.001)

        matrix = self._parameter_vector_to_matrix(x, ndim)
        matrix = self._invert_center_and_normalize(matrix, ref[0].shape)

        matrix = AffineTransform(matrix)
        return matrix


class LucasKanadeAffineSolver(_AffineSolver):
    """Lucas and Kanade affine solver.

    This implementation follows [1]. It is a compositional version of the
    Lucas-Kanade approach [2].

    Reference
    ---------
    .. [1] J.-Y. Bouguet, 'Pyramidal Implementation of the Affine Lucas Kanade Feature Tracker', 1999
           http://robots.stanford.edu/cs223b04/algo_affine_tracking.pdf
       [2] S. Baker and I. Matthews, 'Lucas-Kanade 20 Years On: A Unifying Framework',
           International Journal of Computer Vision, vol. 56, no. 3, pp. 221-55, Feb. 2004,
           doi: 10.1023/B:VISI.0000011205.11775.fd.

    """

    def __init__(self, model_class, order=3, max_iter=200, tol=1e-6):
        """Initialize the solver.

        Parameters
        ----------
        model_class : ski.transform.Transform
            Sub class of ski.transform.Transform
        order : int
            Order of the spline interpolation.
        max_iter : int
            Maximum number of iterations.
        tol : float
            Tolerance of the norm of the update vector.
        """
        super().__init__(model_class=model_class, order=order)
        self._max_iter = max_iter
        self._tol = tol

    def estimate_affine(
        self, reference_image, moving_image, *, channel_axis=None, matrix=None
    ):
        """Estimate the parameters of an affine transform.

        Parameters
        ----------
        reference : ndarray of shape (P, M, N) or tuple[ndarray of shape (P, M, N), ndarray of shape (P, M, N)]
            Reference image and weights.
        moving : ndarray of shape (P, M, N) or tuple[ndarray of shape (P, M, N), ndarray of shape (P, M, N)]
            Moving image and weights.
        channel_axis : int
            Index of the channel axis.
        matrix : ski.transform.Transform or ndarray
            Initial homogeneous transformation matrix.
        """
        ref, mov = [
            _shuffle_axes_and_unpack_weights_if_necessary(image, channel_axis)
            for image in [reference_image, moving_image]
        ]

        ndim = ref[0].ndim - 1

        # Initialize with the identity
        if matrix is None:
            matrix = np.eye(ndim + 1, dtype=np.float64)

        if isinstance(matrix, AffineTransform):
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

        # Vector of gradients eg: [Iy Ix yIy xIy yIy yIx] (see eq. (27))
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

        for _ in range(self._max_iter):
            # Warp each channel of the image
            mov_warp = np.stack(
                [ndi.affine_transform(plane, matrix) for plane in mov[0]]
            )

            # Warp each channel of the weights
            mov_weights_warp = _warp_weights(mov[1], matrix)

            # Update the weights
            weights = ref[1] * mov_weights_warp

            # Update G matrix of eq. (32)
            for i, j in combinations_with_replacement(range(len(elems)), 2):
                g_mat[i, j] = g_mat[j, i] = (elems[i] * elems[j] * weights).sum()

            # Compute the error (eq. (26))
            error_image = ref[0] - mov_warp

            # Compute b from eq. (33)
            b = np.array([[(e * error_image * weights).sum()] for e in elems])

            try:
                # Solve the system
                r = np.linalg.solve(h_mat.T @ g_mat @ h_mat, h_mat.T @ b)

                # update the matrix, composing with the exponential of the step
                matrix = matrix @ expm(np.tensordot(r.ravel(), generators, 1))

                if np.linalg.norm(r) < self._tol:
                    break

            except np.linalg.LinAlgError:
                warnings.warn("Failed to invert linear system (np.linalg.solve).")
                break

        return AffineTransform(matrix)


class ECCNewAffineSolver(_AffineSolver):
    """ECC affine solver based ont the Lucas and Kanade solver (work in progress).

    Reference
    ---------
    .. [1] J.-Y. Bouguet, Pyramidal Implementation of the Affine Lucas Kanade Feature Tracker.
           http://robots.stanford.edu/cs223b04/algo_affine_tracking.pdf
    """

    def __init__(self, model_class, order=3, max_iter=200, tol=1e-6):
        """Initialize the solver.

        Parameters
        ----------
        model_class : ski.transform.Transform
            Sub class of ski.transform.Transform
        order : int
            Order of the spline interpolation.
        max_iter : int
            Maximum number of iterations.
        tol : float
            Tolerance of the norm of the update vector.
        """
        super().__init__(model_class=model_class, order=order)
        self._max_iter = max_iter
        self._tol = tol

    def estimate_affine(
        self, reference_image, moving_image, *, channel_axis=None, matrix=None
    ):
        """Estimate the parameters of an affine transform.

        Parameters
        ----------
        reference : ndarray of shape (P, M, N) or tuple[ndarray of shape (P, M, N), ndarray of shape (P, M, N)]
            Reference image and weights.
        moving : ndarray of shape (P, M, N) or tuple[ndarray of shape (P, M, N), ndarray of shape (P, M, N)]
            Moving image and weights.
        channel_axis : int
            Index of the channel axis.
        matrix : ski.transform.Transform or ndarray
            Initial homogeneous transformation matrix.
        """
        ref, mov = [
            _shuffle_axes_and_unpack_weights_if_necessary(image, channel_axis)
            for image in [reference_image, moving_image]
        ]

        ndim = ref[0].ndim - 1

        # Initialize with the identity
        if matrix is None:
            matrix = np.eye(ndim + 1, dtype=np.float64)

        if isinstance(matrix, AffineTransform):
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

        # Vector of gradients eg: [Iy Ix yIy xIy yIy yIx] (see eq. (27))
        elems = [*grad, *[x * dx for dx, x in product(grad, grid)]]

        # Initialize G matrix of eq. (32)
        g_mat = np.zeros([len(elems)] * 2)

        # Model reduction
        if self._model_class == TranslationTransform:
            # Assumes the parameters are tz,ty,tx
            h_mat = np.eye(g_mat.shape[0], ndim, dtype=np.float64)
        elif self._model_class == EuclideanTransform:
            if ndim == 2:
                # Assumes the parameters are tz,ty,tx,rz,ry,rx
                h_mat = np.array(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0],
                        [0.0, 0.0, -1.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 0.0, 0.0],
                    ],
                )
            else:
                raise NotImplementedError(
                    "Eulidean motion model implemented only in 2D"
                )
        elif self._model_class == AffineTransform:
            h_mat = np.eye(ndim * (ndim + 1), dtype=matrix.dtype)
        else:
            raise NotImplementedError(f"Unsupported motion model {self._model_class}")

        for _ in range(self._max_iter):
            # Warp each channel of the image
            mov_warp = np.stack(
                [ndi.affine_transform(plane, matrix) for plane in mov[0]]
            )

            # Warp each channel of the weights
            mov_weights_warp = _warp_weights(mov[1], matrix)

            # Update the weights
            weights = ref[1] * mov_weights_warp

            # Update G matrix of eq. (32)
            for i, j in combinations_with_replacement(range(len(elems)), 2):
                g_mat[i, j] = g_mat[j, i] = (elems[i] * elems[j] * weights).sum()

            # Compute the error (eq. (26))
            # compute lambda (eq. (16))
            error_image = ref[0] - mov_warp
            # GG = h_mat.T @ g_mat @ h_mat
            # PG = GG @ np.linalg.inv(GG.T @ GG) @ GG.T
            # iwbar = mov_warp - mov_warp.mean()
            # irbar = ref[0] - ref[0].mean()
            # irhat = irbar / np.linalg.norm(irbar)
            # iwbar2 = np.square(irbar).sum()
            # iwPgiw = iw * PG * iw
            # lam =

            # Compute b from eq. (33)
            b = np.array([[(e * error_image * weights).sum()] for e in elems])

            try:
                # Solve the system
                r = np.linalg.solve(h_mat.T @ g_mat @ h_mat, h_mat.T @ b)

                # update the matrix
                matrix = matrix @ self._parameter_vector_to_matrix(r.ravel(), ndim)

                if np.linalg.norm(r) < self._tol:
                    break

            except np.linalg.LinAlgError:
                warnings.warn("Failed to invert linear system (np.linalg.solve).")
                break

        return AffineTransform(matrix)


class ECCAffineSolver(_AffineSolver):
    """Enhanced Correlation Coefficent affine solver.

    Reference
    ---------
    .. [1] G. D. Evangelidis and E. Z. Psarakis, "Parametric Image Alignment Using
           Enhanced Correlation Coefficient Maximization," in IEEE Transactions on
           Pattern Analysis and Machine Intelligence, vol. 30, no. 10, pp. 1858-1865,
           Oct. 2008, doi: 10.1109/TPAMI.2008.113.
    """

    def __init__(self, model_class, order=3, max_iter=200, tol=1e-6):
        """Initialize the solver.

        Parameters
        ----------
        model_class : ski.transform.Transform
            Sub class of ski.transform.Transform
        order : int
            Order of the spline interpolation.
        max_iter : int
            Maximum number of iterations.
        tol : float
            Tolerance of the norm of the update vector.
        """
        super().__init__(model_class=model_class, order=order)
        self._max_iter = max_iter
        self._tol = tol

    def _compute_jacobian(
        self,
        grad,
        xy_grid,
        warp_matrix,
    ):
        """Compute the Jacobian of the warp wrt the parameters.

        TODO remove refrences to x,y,z?

        Parameters
        ----------
        grad : ndarray
            Gradient of the image to be warped.
        xy_grid : tuple of ndarray
            Meshgrid of the coordinates.
        warp_matrix : ndarray
            Current warping matrix.

        Returns
        -------
        jac : ndarray
            Jacobian of the warp wrt the parameters.
        """

        if np.shape(grad)[0] == 2:
            if self._model_class == TranslationTransform:
                return grad
            elif self._model_class == AffineTransform:
                grad_iw_x, grad_iw_y = grad
                x_grid, y_grid = xy_grid
                return np.stack(
                    [
                        grad_iw_x * x_grid,
                        grad_iw_y * x_grid,
                        grad_iw_x * y_grid,
                        grad_iw_y * y_grid,
                        grad_iw_x,
                        grad_iw_y,
                    ]
                )
            elif self._model_class == EuclideanTransform:
                grad_iw_x, grad_iw_y = grad
                x_grid, y_grid = xy_grid

                h0 = warp_matrix[0, 0]
                h1 = warp_matrix[0, 1]

                hat_x = -(x_grid * h1) - (y_grid * h0)
                hat_y = (x_grid * h0) - (y_grid * h1)

                return np.stack(
                    [grad_iw_x * hat_x + grad_iw_y * hat_y, grad_iw_x, grad_iw_y]
                )
        else:
            if self._model_class == TranslationTransform:
                return grad
            elif self._model_class == AffineTransform:
                grad_iw_x, grad_iw_y, grad_iw_z = grad
                x_grid, y_grid, z_grid = xy_grid

                return np.stack(
                    [
                        grad_iw_x * x_grid,
                        grad_iw_y * x_grid,
                        grad_iw_z * x_grid,
                        grad_iw_x * y_grid,
                        grad_iw_y * y_grid,
                        grad_iw_z * y_grid,
                        grad_iw_x * z_grid,
                        grad_iw_y * z_grid,
                        grad_iw_z * z_grid,
                        grad_iw_x,
                        grad_iw_y,
                        grad_iw_z,
                    ]
                )

    def _update_warping_matrix(self, map_matrix, update):
        """
        Update the warping matrix with the update vector.

        TODO use parameter_vector_to_matrix instead?

        Parameters
        ----------
        map_matrix : ndarray
            Current warping matrix.
        update : ndarray
            Update vector.
        motion_type : {'affine', 'euclidean', 'translation'}
            Motion model 'affine', 'euclidean' or 'translation'.

        Returns
        -------
        map_matrix : ndarray
            Updated warping matrix.
        """

        if np.shape(map_matrix)[0] == 3:
            if self._model_class == TranslationTransform:
                map_matrix[0, 2] += update[0]
                map_matrix[1, 2] += update[1]
            elif self._model_class == AffineTransform:
                map_matrix[0, 0] += update[0]
                map_matrix[1, 0] += update[1]
                map_matrix[0, 1] += update[2]
                map_matrix[1, 1] += update[3]
                map_matrix[0, 2] += update[4]
                map_matrix[1, 2] += update[5]
            elif self._model_class == EuclideanTransform:
                new_theta = update[0]
                new_theta += np.arcsin(map_matrix[1, 0])

                map_matrix[0, 2] += update[1]
                map_matrix[1, 2] += update[2]
                map_matrix[0, 0] = np.cos(new_theta)
                map_matrix[1, 1] = map_matrix[0, 0]
                map_matrix[1, 0] = np.sin(new_theta)
                map_matrix[0, 1] = -map_matrix[1, 0]
        else:
            if self._model_class == TranslationTransform:
                map_matrix[0, 3] += update[0]
                map_matrix[1, 3] += update[1]
                map_matrix[2, 3] += update[2]
            elif self._model_class == AffineTransform:
                map_matrix[0, 0] += update[0]
                map_matrix[1, 0] += update[1]
                map_matrix[2, 0] += update[2]
                map_matrix[0, 1] += update[3]
                map_matrix[1, 1] += update[4]
                map_matrix[2, 1] += update[5]
                map_matrix[0, 2] += update[6]
                map_matrix[1, 2] += update[7]
                map_matrix[2, 2] += update[8]
                map_matrix[0, 3] += update[9]
                map_matrix[1, 3] += update[10]
                map_matrix[2, 3] += update[11]
        return map_matrix

    def _project_onto_jacobian(self, jac, mat):
        """
        In the orignal code the matrix is stored as a 2D [K*H,W] array, and the code is looping through K, splitting the matrix into K submatrices.Then the sub-matrix and the `mat` of size HxW are flattened into vectors.
        From there, a dot product is applied to the vectors.
        This is equivalent to multiplying the two matrices together element-by-element, then summing the result.
        Here we have it stored as a 3d array [K,H,W] `jac`, so we take advantage of broadcasting to not need to loop through K.
        """
        axis_summation = tuple(np.arange(1, len(np.shape(jac))))
        return np.sum(
            np.multiply(jac, mat), axis=axis_summation
        )  # axis=(1, 2)) if 2D, axis=(1, 2, 3)) if 3D

    def _compute_hessian(self, jac):
        """
        the line below is equivalent to:
        hessian = np.empty((np.shape(jac)[0], np.shape(jac)[0]))
        for i in range(np.shape(jac)[0]):
            hessian[i,:] = np.sum(np.multiply(jac[i,:,:], jac), axis=(1,2))
            for j in range(i+1, np.shape(jac)[0]):
                hessian[i,j] = np.sum(np.multiply(jac[i,:,:], jac[j,:,:]))
                hessian[j,i] = hessian[i,j]
        """
        axis_summation = tuple(np.arange(1, len(np.shape(jac))))
        hessian = np.tensordot(
            jac, jac, axes=((axis_summation, axis_summation))
        )  # axes=([1, 2], [1, 2])) if 2D
        # axes=([1, 2, 3], [1, 2, 3]) if 3D
        return hessian

    def estimate_affine(
        self,
        reference_image,
        moving_image,
        *,
        channel_axis,
        matrix,
    ):
        """
        Estimate affine motion between two images using the Enhanced Correlation Coefficient

        Parameters
        ----------
        reference_image : ndarray
            The first image of the sequence.
        moving_image : ndarray
            The second image of the sequence.
        weights : ndarray
            Weights as an array with the same shape as reference_image.
        channel_axis : int
            Index of the channel axis.
        matrix : ndarray
            Initial homogeneous transformation matrix.
        model : {'affine', 'euclidean', 'translation'}
            Motion model 'affine', 'translation' or (2D only) 'euclidean'.
        max_iter : int
            Maximum number of inner iterations.
        tol : float
            Tolerance of the norm of the update vector.

        Returns
        -------
        matrix : ndarray
            The estimated homogeneous transformation matrix.

        Raises
        ------
        ValueError
            For numerical errors.

        Reference
        ---------
        .. [1] G. D. Evangelidis and E. Z. Psarakis, "Parametric Image Alignment Using
            Enhanced Correlation Coefficient Maximization," in IEEE Transactions on
            Pattern Analysis and Machine Intelligence, vol. 30, no. 10, pp. 1858-1865,
            Oct. 2008, doi: 10.1109/TPAMI.2008.113.

        TODO: Use weights and channels?
        """

        ref, mov = [
            _shuffle_axes_and_unpack_weights_if_necessary(image, channel_axis)
            for image in [reference_image, moving_image]
        ]

        # The solver does not take into account multiple channels for now
        # Using the luminance (max across channels)
        reference_gray = np.max(ref[0], 0)
        moving_gray = np.max(mov[0], 0)

        if matrix is None:
            if len(reference_gray.shape) == 2:
                matrix = np.eye(3)
            else:
                matrix = np.eye(4)

        mesh = np.meshgrid(
            *[np.arange(x, dtype=np.float32) for x in reference_gray.shape],
            indexing="ij",
        )

        grad = np.gradient(moving_gray)
        rho = -1
        last_rho = -self._tol

        for _ in range(self._max_iter):
            if np.abs(rho - last_rho) < self._tol:
                break

            ir_meancorr, iw_warped_meancorr, valid = self._center_on_overlap(
                reference_gray, moving_gray, matrix
            )
            ir_norm = np.linalg.norm(ir_meancorr)
            iw_norm = np.linalg.norm(iw_warped_meancorr)

            grad_iw_warped = np.array(
                [ndi.affine_transform(g, matrix, order=self._order) for g in grad]
            )

            jacobian = self._compute_jacobian(grad_iw_warped, mesh, matrix) * valid

            hessian = self._compute_hessian(jacobian)
            try:
                hessian_inv = np.linalg.inv(hessian)
            except np.linalg.LinAlgError:
                warnings.warn("Failed to invert linear system (np.linalg.solve).")
                break

            correlation = np.vdot(ir_meancorr, iw_warped_meancorr)
            last_rho = rho
            rho = correlation / (ir_norm * iw_norm)

            if np.isnan(rho):
                raise ValueError("NaN encoutered.")

            iw_projection = self._project_onto_jacobian(jacobian, iw_warped_meancorr)
            ir_projection = self._project_onto_jacobian(jacobian, ir_meancorr)

            iw_hessian_projection = np.matmul(hessian_inv, iw_projection)

            num = (iw_norm**2) - np.dot(iw_projection, iw_hessian_projection)
            den = correlation - np.dot(ir_projection, iw_hessian_projection)
            if den > 0:
                _lambda = num / den
            else:
                # Lemma 1 (eqs. 20-21): the smallest lambda that increases the
                # linearized correlation and keeps it non-negative
                ir_hessian_projection = np.matmul(hessian_inv, ir_projection)
                ir_p_ir = np.dot(ir_projection, ir_hessian_projection)
                lambda1 = np.sqrt(
                    np.dot(iw_projection, iw_hessian_projection) / ir_p_ir
                )
                lambda2 = (
                    np.dot(ir_projection, iw_hessian_projection) - correlation
                ) / ir_p_ir
                _lambda = max(lambda1, lambda2)

            error = _lambda * ir_meancorr - iw_warped_meancorr
            error_projection = self._project_onto_jacobian(jacobian, error)
            delta_p = np.matmul(hessian_inv, error_projection)

            # Backtracking: halve the step until the correlation increases
            step = 1.0
            while step > 1e-3:
                trial = self._update_warping_matrix(matrix.copy(), step * delta_p)
                ir_trial, iw_trial, _ = self._center_on_overlap(
                    reference_gray, moving_gray, trial
                )
                if np.vdot(ir_trial, iw_trial) > rho * np.linalg.norm(
                    ir_trial
                ) * np.linalg.norm(iw_trial):
                    break
                step /= 2
            else:
                break
            matrix = trial

        return AffineTransform(matrix)

    def _center_on_overlap(self, reference, moving, matrix):
        """Zero-mean reference and warped moving image on their overlap.

        Returns the two images, set to zero outside the pixels warped from inside
        the moving image, and the mask of those pixels.
        """
        warped = ndi.affine_transform(moving, matrix, order=self._order)
        valid = ndi.affine_transform(np.ones_like(moving), matrix, order=1) > 0.999
        if not valid.any():
            return np.zeros_like(reference), np.zeros_like(warped), valid
        reference = np.where(valid, reference - reference[valid].mean(), 0)
        warped = np.where(valid, warped - warped[valid].mean(), 0)
        return reference, warped, valid


class GaussianPyramid:
    """Gaussian pyramid"""

    def __init__(self, downscale=2.0, min_size=32):
        """Initialize the Gaussian pyramid

        Parameters
        ----------
        downscale : float
            Downsampling factor between successive scales.
        min_size : int
            Minimum size of the image in the pyramid.
        """
        self._min_size = min_size
        self.downscale = downscale

    def max_layers(self, shape):
        """
        Compute the maximum of layers given the shape of the image

        Parameters
        ----------
        shape : tuple
            The image shape (including channel in axes 0).

        Returns
        -------
        n : int
            Number of layers.
        """
        return int(
            math.floor(
                math.log(np.min(shape[1:]), self.downscale)
                - math.log(self._min_size, self.downscale)
            )
        )

    def first_scale(self, shape):
        """
        Return the smallest scale factor

        Parameters
        ----------
        shape : tuple
            The image shape (including channel in axes 0).

        Returns
        -------
        scale : float
            The smallest scaling factor.
        """
        scale = math.pow(self.downscale, -self.max_layers(shape) - 1)
        return scale

    def generate(self, image, channel_axis=0):
        """Generate a Gaussian pyramid for the input image and weights.

        Parameters
        ----------
        image : ndarray or tuple[ndarray]
            Original image or tuple with image and weights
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
        If the inpt image is a ndarray, weights will be initialized to ones.
        """

        image = _shuffle_axes_and_unpack_weights_if_necessary(image, channel_axis)

        # Compute the shape of the image without channel
        shape = image[0].shape
        pyramids = [
            list(
                reversed(
                    list(
                        ski.transform.pyramid_gaussian(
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
        Compute the maximum of layers given the shape of the image

        Parameters
        ----------
        shape :

        Returns
        -------
        n : int
            number of layers
        """
        return 1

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
            Original image or tuple with image and weights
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
        If the inpt image is a ndarray, weights will be initialized to ones.
        """
        image = _shuffle_axes_and_unpack_weights_if_necessary(image, channel_axis)
        return ([image[0]], [image[1]])


class AffineTransformType(StrEnum):
    AFFINE = "affine"
    EUCLIDEAN = "euclidean"
    TRANSLATION = "translation"


TRANSFORM_REGISTRY = {
    AffineTransformType.AFFINE: AffineTransform,
    AffineTransformType.EUCLIDEAN: EuclideanTransform,
    AffineTransformType.TRANSLATION: TranslationTransform,
}


class AffineSolverType(StrEnum):
    STUDHOLME = "studholme"
    LUCASKANADE = "lucas-kanade"
    ECC = "ecc"


@dataclass
class AffineSolverConfig(ABC):
    """Base configuration for affine solvers."""

    type: AffineSolverType

    def solver_kwargs(self) -> dict:
        """Return the fields of the configuration class as a dictionary"""
        base_fields = {f.name for f in fields(AffineSolverConfig)}
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in base_fields
        }


@dataclass
class StudholmeAffineSolverConfig(AffineSolverConfig):
    """Configuration for affine Studholme solver."""

    type: AffineSolverType = AffineSolverType.STUDHOLME
    order: int = 3
    rng: np.random.Generator | int | None = None


@dataclass
class LucasKanadeAffineSolverConfig(AffineSolverConfig):
    """Configuration for affine Lucas and Kanade solver."""

    type: AffineSolverType = AffineSolverType.LUCASKANADE
    order: int = 3
    max_iter: int = 200
    tol: float = 1e-6


@dataclass
class ECCAffineSolverConfig(AffineSolverConfig):
    """Configuration for affine ECC solver."""

    type: AffineSolverType = AffineSolverType.ECC
    order: int = 3
    max_iter: int = 200
    tol: float = 1e-6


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
    transform_type="affine",
    solver_config="lucas-kanade",
    pyramid=_GAUSSIAN_PYRAMID,
    matrix=None,
):
    """
    Estimate the affine transform registering the moving image to the reference image.

    Parameters
    ----------
    reference_image : ndarray of shape (C, P, M, N) or tuple[ndarray of shape (C, P, M, N), ndarray of shape (C, P, M, N)]
        The reference image or reference image and weight tuple.
    moving_image : ndarray of shape (C, P, M, N) or tuple[ndarray of shape (C, P, M, N), ndarray of shape (C, P, M, N)]
        The moving image to register or moving image and weight tuple.
    transform_type: AffineTransformType | str
        The type of affine transform as an enum or a string "affine", "euclidean" or "translation"
    solver_config: AffineSolverConfig | str
        The configuration of the solver or its name as a string "studholme", "lucas-kanade", "ecc"
    pyramid : Pyramid or None
        A pyramid generator. If ``None``, no pyramid is used. By default, a Gaussian pyramid with 2 levels and a sigma of 32 is used.
    matrix : ndarray or ski.transform.Transform
        The initial transform.

    Returns
    -------
    transform : ski.transform.AffineTransform
        The estimated affine transform

    Note
    ----
    The affine transform matrix is compatible with the convention of :func:`scipy.ndimage.affine_transform`
    and uses for example the row, columns order in 2D.
    """

    # Configure the transform type
    if transform_type not in TRANSFORM_REGISTRY:
        raise ValueError(
            f"Invalid transform_type '{transform_type}'. "
            f"Must be one of {[e.value for e in AffineTransformType]}."
        )
    model_class = TRANSFORM_REGISTRY[transform_type]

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
        matrix = AffineTransform(matrix).params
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

    return AffineTransform(matrix)
