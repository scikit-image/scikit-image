"""
=====================================
RGB to grayscale: luma and luminance
=====================================

There are two common ways to convert an RGB image to grayscale:

- `skimage.color.rgb2gray` computes *luma* (Y′).
- The Y channel of `skimage.color.rgb2xyz` is *luminance* (Y).

Both are a weighted sum of the red, green, and blue channels, with the same
weights. They differ in the values that the weights apply to. To understand
the difference, you must first know how image files encode light.

Linear light and gamma encoding
===============================

The *intensity* of light is a physical quantity: the power that a surface
emits or receives. Intensity values are *linear*: twice the value means twice
the light.

Most image files do not store intensity. They store *gamma-encoded* values:
intensity raised to a power of about 1/2.2. Gamma encoding started with the
cathode ray tube (CRT) display, and sRGB was designed to match it. The light
output of a CRT is its input voltage raised to a power of about 2.5. Video
cameras applied the inverse power to each signal, so the CRT itself decoded
the signal. Video systems computed the gray signal from the encoded R′, G′,
and B′ signals, because this was simple. That weighted sum is luma.

A modern display can decode any encoding. Gamma encoding remains in use
because it makes efficient use of bits, and because existing files,
software, and hardware expect it. Vision responds to ratios of intensity: it
detects a difference between two intensities when their ratio is more than
1.01 [1]_. Gamma-encoded values are spaced almost evenly in perceived
lightness, so each step between codes is equally visible.

Consider a contrast range of 100:1, with intensities from 1 to 100. Near
black, the intensities 1.00 and 1.01 must have different codes. With linear
coding, the step of 0.01 must stay the same up to white. This needs about
9900 codes, or 14 bits. With gamma encoding, each step is 1% larger than the
step before it. This needs only about 460 codes, or 9 bits [1]_. Eight bits
with gamma encoding are sufficient for typical displays. Formats with more
bits, such as 16-bit integer or floating point, often store linear values.
For example, film production and rendering store linear floating-point
values in OpenEXR files.

To *decode* gamma-encoded values is to apply the inverse function, which
gives linear values again. Physical calculations, such as the simulation of
light or the computation of luminance, need linear values. Calculations that
relate to perception, such as image compression, usually use gamma-encoded
values [1]_.

The sRGB standard
=================

sRGB is the standard color space for computer displays, the web, and most
digital cameras [3]_. It specifies three things:

- the primaries: the exact colors of the red, green, and blue channels,
- the white point: D65, which approximates daylight, and
- the transfer function: the gamma encoding.

The sRGB primaries and white point are the same as those of Rec. 709, the
standard for high-definition television. The sRGB transfer function is a
power function with exponent 2.4 and a short linear segment near black. In
total, it is close to a pure power function with exponent 2.2. To decode an
sRGB value V in the range [0, 1] to a linear value::

    V_linear = V / 12.92                       if V <= 0.04045
    V_linear = ((V + 0.055) / 1.055) ** 2.4    otherwise

In the plot below, the left panel shows the sRGB decoding curve. The sRGB
value 0.5 decodes to the linear value 0.21. Mid-gray in an sRGB file thus
has approximately one fifth of the intensity of white.

The right panel shows two ramps of 16 gray steps. In the top ramp, the steps
are equal in sRGB value. In the bottom ramp, the steps are equal in linear
intensity. The top ramp looks approximately even. The bottom ramp has large
steps in the dark tones and almost no visible steps in the bright tones.
"""

import matplotlib.pyplot as plt
import numpy as np

from skimage import data
from skimage.color import rgb2gray, rgb2xyz


def srgb_decode(v):
    """Convert sRGB values to linear values."""
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def srgb_encode(v):
    """Convert linear values to sRGB values."""
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


encoded = np.linspace(0, 1, 256)

fig, (ax_curve, ax_ramp) = plt.subplots(1, 2, figsize=(10, 4))

ax_curve.plot(encoded, srgb_decode(encoded), label="sRGB decoding")
ax_curve.plot(encoded, encoded, ":", color="gray", label="linear (no encoding)")
ax_curve.plot([0.5, 0.5, 0], [0, srgb_decode(0.5), srgb_decode(0.5)], "--", color="C1")
ax_curve.set_xlabel("sRGB value (stored in the file)")
ax_curve.set_ylabel("linear value (light intensity)")
ax_curve.set_aspect("equal")
ax_curve.legend()

steps = np.linspace(0, 1, 16)
ramps = np.stack([steps, srgb_encode(steps)])
ax_ramp.imshow(ramps, cmap="gray", vmin=0, vmax=1, aspect="auto")
ax_ramp.set_yticks([0, 1], ["equal sRGB\nsteps", "equal linear\nsteps"])
ax_ramp.set_xticks([])

fig.tight_layout()

######################################################################
# Luma and luminance
# ==================
#
# *Luminance* (Y) is a measure of light intensity, as defined by the
# Commission Internationale de l'Éclairage (CIE). It weights each wavelength
# by the sensitivity of the eye. The eye is most sensitive to green and least
# sensitive to blue. For linear R, G, and B values with the sRGB primaries,
# luminance is [2]_::
#
#     Y = 0.2125 R + 0.7154 G + 0.0721 B
#
# *Luma* (Y′) applies the same weights to the gamma-encoded values R′, G′,
# and B′. The prime symbol marks a gamma-encoded quantity::
#
#     Y′ = 0.2125 R′ + 0.7154 G′ + 0.0721 B′
#
# Luma is not luminance, but the two terms are often confused [2]_. Luma is
# the usual grayscale conversion in image processing and video. It is fast,
# and it is approximately even in perceived lightness, like its input.
# `skimage.color.rgb2gray` computes luma: it applies the weights to the input
# values directly. `skimage.color.rgb2xyz` decodes the sRGB input first, so
# its Y channel is luminance.
#
# Luminance is a linear quantity. A display expects gamma-encoded values, so
# a luminance image that you show directly has mid-tones that are too dark.
# To compare luminance with luma, encode the luminance with the sRGB transfer
# function first. For gray pixels, luma and encoded luminance are equal. For
# colored pixels, luma is darker than encoded luminance. The difference is
# largest for saturated colors, such as the orange suit and the red stripes of
# the flag.

original = data.astronaut()
luma = rgb2gray(original)
luminance = rgb2xyz(original)[..., 1]

fig, axes = plt.subplots(2, 2, figsize=(8, 8))
ax = axes.ravel()

ax[0].imshow(original)
ax[0].set_title("Original (sRGB)")
ax[1].imshow(luma, cmap="gray", vmin=0, vmax=1)
ax[1].set_title("Luma (rgb2gray)")
ax[2].imshow(luminance, cmap="gray", vmin=0, vmax=1)
ax[2].set_title("Luminance, shown directly")
ax[3].imshow(srgb_encode(luminance), cmap="gray", vmin=0, vmax=1)
ax[3].set_title("Luminance, sRGB-encoded")

for a in ax:
    a.set_axis_off()

fig.tight_layout()
plt.show()

######################################################################
# Which one to use
# ================
#
# For most image analysis, such as thresholding, segmentation, and edge or
# feature detection, luma is a good choice. Equal steps in luma are almost
# equally visible at all gray levels.
#
# Use linear values, such as luminance, when the calculation models physical
# light. Examples are the measurement of intensity, and the blurring,
# resizing, blending, and deconvolution of images. Light adds linearly, but
# gamma-encoded values do not. For example, blur a sharp edge between black
# and white. In sRGB values, the midpoint of the edge is 0.5, which is an
# intensity of only 0.21. The midpoint of a real out-of-focus edge has an
# intensity of 0.5, which is about 0.74 in sRGB. Thus, blur in sRGB values
# makes the edge too dark.
#
# References
# ==========
#
# .. [1] Charles Poynton, "Frequently Asked Questions about Gamma", 1998.
#        https://web.archive.org/web/20251115100123/https://poynton.ca/PDFs/GammaFAQ.pdf
# .. [2] Charles Poynton, "Frequently Asked Questions about Color", 1997.
#        https://web.archive.org/web/20240109183817/https://poynton.ca/PDFs/ColorFAQ.pdf
# .. [3] IEC 61966-2-1:1999, Multimedia systems and equipment - Colour
#        measurement and management - Part 2-1: Default RGB colour space -
#        sRGB.
