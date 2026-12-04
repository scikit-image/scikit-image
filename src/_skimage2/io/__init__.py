"""Reading and saving of images and videos."""

import lazy_loader as _lazy

__getattr__, __dir__, _ = _lazy.attach_stub(__name__, __file__)

__all__ = [
    "concatenate_images",
    "imread",
    "imread_collection",
    "imread_collection_wrapper",
    "imsave",
    "load_sift",
    "load_surf",
    "pop",
    "push",
    "ImageCollection",
    "MultiImage",
]
