from _skimage2.measure._moments import (
    centroid as centroid,
    inertia_tensor as inertia_tensor,
    inertia_tensor_eigenvalues as inertia_tensor_eigenvalues,
    moments as moments,
    moments_central as moments_central,
    moments_coords as moments_coords,
    moments_coords_central as moments_coords_central,
    moments_hu as moments_hu,
    moments_normalized as moments_normalized,
)  # noqa: F401

__all__ = [
    'centroid',
    'inertia_tensor',
    'inertia_tensor_eigenvalues',
    'moments',
    'moments_central',
    'moments_coords',
    'moments_coords_central',
    'moments_hu',
    'moments_normalized',
]

from skimage._migration import ski2_migration_decorator
from skimage._doctest_adapters import adapt_doctests


@ski2_migration_decorator(
    """\
%(qname_old)s is deprecated. Use ``skimage2.measure.inertia_tensor_eigenvalues`` instead.
""",
    qname_old='skimage.measure.inertia_tensor_eigvals',
)
def inertia_tensor_eigvals(image, mu=None, T=None, *, spacing=None):
    return inertia_tensor_eigenvalues(image, mu, T, spacing=spacing)


adapt_doctests(globals())
