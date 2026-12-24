"""Utilities for generating coordinates of different shapes and curves.

Use the tools in this submodule to generate coordinates for basic geometric
shapes such as ellipses or Bézier curves. Additional tools allow the creation
of masks from polygons.
"""

from _skimage2 import draw as _impl

# `_skimage2.draw` resolves its own attributes lazily; forward to it.
__getattr__ = _impl.__getattr__
__dir__ = _impl.__dir__
__all__ = _impl.__all__
