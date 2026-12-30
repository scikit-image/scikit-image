"""Generate coordinates of shapes, curves, and text.

Use this subpackage to generate coordinates for basic geometric
shapes such as ellipses or Bézier curves, or to create masks
from polygons.
"""

from _skimage2 import draw as _impl

# `_skimage2.draw` resolves its own attributes lazily; forward to it.
__getattr__ = _impl.__getattr__
__dir__ = _impl.__dir__
__all__ = _impl.__all__
