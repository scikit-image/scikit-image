"""
================
RGB to grayscale
================

This example converts an image with RGB channels into an image with a single
grayscale channel.

The value of each grayscale pixel is calculated as the weighted sum of the
corresponding red, green and blue pixels as::

        Y′ = 0.2125 R′ + 0.7154 G′ + 0.0721 B′

The weights come from the Rec. 709 primaries, which sRGB also uses. The eye is
most sensitive to green and least sensitive to blue, so the green weight is the
largest [1]_.

Most images, including this one, are stored as sRGB. sRGB values are
gamma-encoded: they are a nonlinear function of light intensity. The primes
(R′, G′, B′) mark gamma-encoded values. The weighted sum of gamma-encoded
values is luma (Y′). Luma is the usual grayscale conversion in image
processing, and `skimage.color.rgb2gray` returns it.

The same weighted sum of *linear* values is CIE luminance (Y), a measure of
light intensity. Luminance is not luma. `skimage.color.rgb2xyz` decodes the
sRGB gamma before it applies the weights, so its Y channel is luminance.
Luminance is darker than luma in the mid-tones: sRGB mid-gray (0.5, 0.5, 0.5)
has a luma of 0.5 and a luminance of 0.21.

References
----------
.. [1] Charles Poynton, "Frequently Asked Questions about Color".
       https://web.archive.org/web/20240109183817/https://poynton.ca/PDFs/ColorFAQ.pdf

"""

import matplotlib.pyplot as plt

from skimage import data
from skimage.color import rgb2gray, rgb2xyz

original = data.astronaut()
luma = rgb2gray(original)
luminance = rgb2xyz(original)[..., 1]

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
ax = axes.ravel()

ax[0].imshow(original)
ax[0].set_title("Original")
ax[1].imshow(luma, cmap=plt.cm.gray, vmin=0, vmax=1)
ax[1].set_title("Luma (rgb2gray)")
ax[2].imshow(luminance, cmap=plt.cm.gray, vmin=0, vmax=1)
ax[2].set_title("Luminance (rgb2xyz Y)")

for a in ax:
    a.set_axis_off()

fig.tight_layout()
plt.show()
