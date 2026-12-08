"""Utilities for generating coordinates of different shapes and curves.

Use the tools in this submodule to generate coordinates for basic geometric
shapes such as ellipses or Bézier curves. Additional tools allow the creation
of masks from polygons.
"""

import lazy_loader as _lazy

__getattr__, __dir__, __all__ = _lazy.attach_stub(__name__, __file__)
