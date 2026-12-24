"""Accuracy of ``hessian_matrix`` against exact Hessians.

``hessian_matrix(..., use_gaussian_derivatives=True)`` correlates each axis
once with a sampled Gaussian derivative (see ``_gaussian_derivative_kernel``).
The tests here compare its output with three references whose smoothed
Hessian is known exactly.

Background: images as sums of sinusoids
---------------------------------------

Any image can be written as a sum of sinusoids of different frequencies; this
is the Fourier decomposition of the image. We measure the frequency ω of a
sinusoid in radians per pixel, so the sinusoid ``cos(ω x)`` repeats every
``2π / ω`` pixels. The fastest sinusoid that pixels can accurately represent
(and then only as a cosine) goes +1, −1, +1, … and so repeats every 2 pixels:
its frequency, ``ω = π``, is the Nyquist frequency.

Sinusoids are useful here because smoothing and differentiating do not change
the shape of a sinusoid, only its size:

* Smoothing ``cos(ω x)`` with a Gaussian of standard deviation σ gives
  ``exp(−σ² ω² / 2) cos(ω x)``. Slow sinusoids (small ω) pass almost unchanged,
  and fast sinusoids have reduced amplitude.
* Differentiating ``cos(ω x)`` twice gives ``−ω² cos(ω x)``.

So the smoothed second derivative of ``cos(ω x)`` is the same sinusoid
multiplied by ``−ω² exp(−σ² ω² / 2)``. That multiplier is the *frequency
response* of the ideal filter at ω. In 2D, the sinusoid ``cos(ω_r r + ω_c c)``
has smoothed Hessian element ``H_ij`` equal to the sinusoid times
``−ω_i ω_j exp(−σ² (ω_r² + ω_c²) / 2)`` [3]. The filter is linear, so for an
image that is a sum of sinusoids, the output is the sum of the filtered
sinusoids. The frequency response therefore describes the filter completely.

The three references
--------------------
1. Sums of Gaussian blobs, fitted to photographs (``camera``, ``coins`` and
   greyscale ``astronaut``). Smoothing a Gaussian blob gives another Gaussian
   blob, so the smoothed Hessian of such a sum has a closed form at every
   pixel and every σ [1] (``tests/gaussian_sum.py``, used through the
   ``gaussian_sum_images`` fixture). The blob amplitudes are chosen to fit each
   photograph, by separable ridge least squares [2]. Two measures compare the
   filter with this reference: the largest error of any element, relative to
   the peak (`max_relative_error`), and the relative RMS error of the whole
   matrix, split into a common gain and the rest (`gain_and_shape_error`).

2. The frequency response. One bright pixel in a dark frame (an *impulse*)
   contains every frequency in equal amounts. The filter's output for an
   impulse is its own kernel, and the FFT of that output is the filter's
   frequency response at every frequency the frame holds
   (`frequency_error`). The test compares it with the exact response above.
   The Gaussian sums have little content near the Nyquist frequency, so this
   test covers the frequencies they miss.

3. The band-limited version of a photograph [4]. Many continuous images pass
   through the same pixels. Among them, take the one made only of sinusoids up
   to the Nyquist frequency. To fix the edges, mirror the image at each edge,
   as ``mode='reflect'`` does. The mirrored image repeats every two image
   widths, so it is exactly a finite sum of sinusoids, which the FFT finds.
   Smoothing and differentiating each sinusoid is then exact (multiply it by
   its frequency response), and adding the sinusoids back gives the exact
   smoothed Hessian of that continuous image (`reflect_band_limited_hessian`).
   The filter with ``mode='reflect'`` sees the same mirrored image, so this
   reference scores every pixel, the border included.

See https://scikit-image.org/skimage-workbooks/on-gaussian-sum-images.

References
----------
.. [1] H. Mobahi, "Closed Form for Some Gaussian Convolutions,"
    arXiv:1602.05610 [math.CA], 2016.
.. [2] D. W. Fausett and C. T. Fulton, "Large Least Squares Problems Involving
    Kronecker Products," SIAM J. Matrix Anal. Appl., 15(1):219–227, 1994.
    https://doi.org/10.1137/S0895479891222106
.. [3] T. Lindeberg, "Feature Detection with Automatic Scale Selection,"
    Int. J. Comput. Vis., 30(2):79–116, 1998, §3.
    https://doi.org/10.1023/A:1008045108935
.. [4] I. Rey Otero and M. Delbracio, "Computing an Exact Gaussian
    Scale-Space," Image Processing On Line, 6:8–26, 2016.
    https://doi.org/10.5201/ipol.2016.117
"""

import numpy as np
import pytest

from _skimage2.feature import hessian_matrix

from ... import gaussian_sum


def hessian(image, sigma, mode='nearest'):
    """The installed Gaussian-derivative Hessian, ``[Hrr, Hrc, Hcc]``."""
    return hessian_matrix(image, sigma=sigma, mode=mode, use_gaussian_derivatives=True)


# --- Distance to a gold standard ------------------------------------------


def _interior(sigma):
    """Pixels an 8-sigma kernel reaches without crossing the frame.

    Outside these pixels the border rule supplies values that differ from the
    Gaussian sum's.
    """
    reach = int(8 * sigma + 0.5) + 1
    return (slice(reach, -reach),) * 2


def max_relative_error(got, truth, sigma, whole_frame=False):
    """Largest error of any element, over the peak of ``truth``.

    The error is over the interior (`_interior`), or over every pixel with
    ``whole_frame=True``.
    """
    inner = (slice(None),) * 2 if whole_frame else _interior(sigma)
    peak = max(np.abs(t[inner]).max() for t in truth)
    return max(np.abs(g[inner] - t[inner]).max() for g, t in zip(got, truth)) / peak


FROBENIUS_WEIGHTS = (1, 2, 1)  # Hrr, Hrc, Hcc: Hrc is in the matrix twice


def gain_and_shape_error(got, truth, sigma):
    """Relative RMS error of the whole Hessian, split into gain and shape.

    The *gain* error says how much ``got`` is too large or too small overall,
    by one factor for every element and pixel. The *shape* error is the rest:
    the part of the error that no single factor explains. A gain error changes
    every eigenvalue by the same factor, so it leaves the eigenvectors and the
    ratios of the eigenvalues alone.

    In detail, sum over the pixels inside the frame with the Frobenius inner
    product

        <A, B> = Σ_x (A_rr B_rr + 2 A_rc B_rc + A_cc B_cc),

    in which ``A_rc`` counts twice because it is in the matrix twice. At one
    pixel ``‖H‖²`` is ``λ₁² + λ₂²``, so the measure does not change when the
    image axes rotate. ``g = <got, truth> / ‖truth‖²`` is the factor that best
    scales ``truth`` onto ``got``. The residual ``got − g truth`` is orthogonal
    to ``truth``, so the relative error ``E = ‖got − truth‖ / ‖truth‖``
    splits as ``E² = (g − 1)² + S²``, with ``S = ‖got − g truth‖ / ‖truth‖``.

    Returns ``(g − 1, S)``.
    """
    inner = _interior(sigma)

    def frobenius(A, B):
        return sum(
            w * np.sum(a[inner] * b[inner]) for w, a, b in zip(FROBENIUS_WEIGHTS, A, B)
        )

    norm2 = frobenius(truth, truth)
    gain = frobenius(got, truth) / norm2
    rest = [g - gain * t for g, t in zip(got, truth)]
    return gain - 1, np.sqrt(frobenius(rest, rest) / norm2)


def frequency_error(sigma, band, size=257):
    """Largest error of the filter's frequency response, for ``|ω| ≤ band × π``.

    1. Put an impulse (a single 1) on the center pixel of an odd-sized frame
       of zeros, and filter it with ``mode='constant'``. The output is the
       filter's kernel; 257 pixels hold an 8-sigma kernel at sigma 4.
    2. Take the FFT of each output. ``ifftshift`` first moves the center pixel
       to index 0, where ``fft2`` puts the origin. Each kernel is symmetric
       about its center, so its FFT is real, apart from rounding.
    3. Compare with the exact response ``−ω_i ω_j exp(−σ² |ω|² / 2)`` at the
       same frequencies, keeping only frequencies with ``|ω| ≤ band × π``.
       ``band`` is a fraction of the Nyquist frequency.

    The error is divided by the peak of the exact ``Hrr`` response, so it is
    relative to the largest response, not to the response at each frequency.
    """
    impulse = np.zeros((size, size))
    impulse[size // 2, size // 2] = 1
    measured = [
        np.real(np.fft.fft2(np.fft.ifftshift(element)))
        for element in hessian(impulse, sigma, mode='constant')
    ]
    omega = 2 * np.pi * np.fft.fftfreq(size)
    wr, wc = np.meshgrid(omega, omega, indexing='ij')
    damp = np.exp(-(sigma**2) * (wr**2 + wc**2) / 2)
    exact = [-(wr**2) * damp, -wr * wc * damp, -(wc**2) * damp]
    peak = np.abs(exact[0]).max()
    worst = np.max([np.abs(m - e) for m, e in zip(measured, exact)], axis=0)
    in_band = np.hypot(wr, wc) <= band * np.pi
    return worst[in_band].max() / peak


def _reflect_operator(n, sigma, order):
    """Matrix from ``n`` pixels to the smoothed derivative of ``order``.

    For each pixel, the matrix gives the smoothed derivative of the
    band-limited image that ``mode='reflect'`` implies:

    1. Mirror the pixels ``f_0 … f_{n−1}`` at each end, as ``mode='reflect'``
       does: ``f_{n−1}, …, f_0`` follows ``f_{n−1}``. The result repeats every
       ``2n`` pixels, and pixel ``q`` appears at positions ``q`` and
       ``2n − 1 − q`` in each period.
    2. A signal that repeats every ``2n`` pixels is exactly a sum of ``2n``
       sinusoids, at the frequencies that ``np.fft.fftfreq(2n)`` gives (times
       2π). Smoothing by σ and differentiating ``order`` times multiplies the
       sinusoid at ω by ``(iω)^order exp(−σ² ω² / 2)``. The factor ``i``
       records the shift that differentiating gives a sinusoid: the derivative
       of a cosine is a sine.
    3. The inverse FFT of those multipliers is the smoothed derivative
       kernel, wrapped around the period. Each output pixel adds the kernel's
       contributions from both copies of each input pixel.

    At the Nyquist frequency there is a single sinusoid, which goes +1, −1, +1, …
    at the pixels. We take it to be ``cos(π t)``, the choice that is
    symmetric and real, so only the real part of the multiplier applies there.
    """
    period = 2 * n
    omega = 2 * np.pi * np.fft.fftfreq(period)
    response = (1j * omega) ** order * np.exp(-(sigma**2) * omega**2 / 2)
    response[n] = response[n].real  # The Nyquist sinusoid is cos(π t).
    kernel = np.real(np.fft.ifft(response))
    p = np.arange(n)  # Output pixel (rows) and input pixel (columns).
    # Input pixel q sits at q, and at 2n − 1 − q in the mirrored copy.
    return (
        kernel[(p[:, None] - p[None, :]) % period]
        + kernel[(p[:, None] + p[None, :] + 1) % period]
    )


def reflect_band_limited_hessian(image, sigma):
    """``[Hrr, Hrc, Hcc]`` of the band-limited ``reflect`` interpolant, smoothed by ``sigma``."""
    rows, cols = image.shape
    return [
        _reflect_operator(rows, sigma, a) @ image @ _reflect_operator(cols, sigma, b).T
        for a, b in ((2, 0), (1, 1), (0, 2))
    ]


# --- Tests ----------------------------------------------------------------


def test_gain_and_shape_error_metric():
    """The metric is zero for a match, all gain for a scaling, and weights Hrc twice."""
    rng = np.random.default_rng(0)
    truth = [rng.normal(size=(64, 64)) for _ in range(3)]

    gain_error, shape_error = gain_and_shape_error(truth, truth, 1.0)
    assert gain_error == pytest.approx(0.0)
    assert shape_error == pytest.approx(0.0)

    gain_error, shape_error = gain_and_shape_error(
        [1.01 * h for h in truth], truth, 1.0
    )
    assert gain_error == pytest.approx(0.01)
    assert shape_error == pytest.approx(0.0, abs=1e-12)

    # got is orthogonal to truth, so g = 0. got is all Hrc, which counts
    # twice, so S = √2, not 1.
    zeros = np.zeros((64, 64))
    truth = [np.ones((64, 64)), zeros, zeros]
    got = [zeros, np.ones((64, 64)), zeros]
    gain_error, shape_error = gain_and_shape_error(got, truth, 1.0)
    assert gain_error == pytest.approx(-1.0)
    assert shape_error == pytest.approx(np.sqrt(2.0))


@pytest.mark.parametrize('name', ['camera', 'coins', 'astronaut'])
@pytest.mark.parametrize(
    ('sigma', 'floor'),
    [
        pytest.param(1.0, 1e-3, id='sigma 1'),
        pytest.param(2.0, 2e-12, id='sigma 2'),
        pytest.param(4.0, 2e-12, id='sigma 4'),
    ],
)
def test_matches_mobahi_rbf_photographs(gaussian_sum_images, name, sigma, floor):
    """Largest element error against a smoothed Mobahi RBF sum.

    At sigma 1 the measured error is about ``3e-4``. At sigma 2 and above it is
    rounding, below ``1e-12``.
    """
    levels, image = gaussian_sum_images[name]
    truth = gaussian_sum.hessian(levels, image.shape, sigma)
    assert max_relative_error(hessian(image, sigma), truth, sigma) < floor


@pytest.mark.parametrize('name', ['camera', 'coins', 'astronaut'])
@pytest.mark.parametrize(
    ('sigma', 'gain_floor', 'shape_floor'),
    [
        pytest.param(1.0, 2e-4, 5e-4, id='sigma 1'),
        pytest.param(2.0, 2e-12, 2e-12, id='sigma 2'),
        pytest.param(4.0, 2e-12, 2e-12, id='sigma 4'),
    ],
)
def test_rms_matches_mobahi_rbf_photographs(
    gaussian_sum_images, name, sigma, gain_floor, shape_floor
):
    """Whole-Hessian RMS error against a smoothed Mobahi RBF sum, by part.

    A gain error leaves the eigenvalue ratios alone, so the gain and shape
    parts of `gain_and_shape_error` fail for different reasons, and each has
    its own floor. At sigma 1 the measured parts are about ``7e-5`` (gain) and
    ``2e-4`` (shape) on all three photographs. At sigma 2 and above both are
    rounding, below ``1e-12``.
    """
    levels, image = gaussian_sum_images[name]
    truth = gaussian_sum.hessian(levels, image.shape, sigma)
    gain_error, shape_error = gain_and_shape_error(hessian(image, sigma), truth, sigma)
    assert abs(gain_error) < gain_floor
    assert shape_error < shape_floor


@pytest.mark.parametrize(
    ('sigma', 'band', 'floor'),
    [
        pytest.param(1.0, 0.5, 1e-3, id='sigma 1, half of Nyquist'),
        pytest.param(1.0, 1.0, 0.1, id='sigma 1, up to Nyquist'),
        pytest.param(2.0, 1.0, 1e-6, id='sigma 2, up to Nyquist'),
        pytest.param(4.0, 1.0, 2e-12, id='sigma 4, up to Nyquist'),
    ],
)
def test_matches_lindeberg_frequency_response(sigma, band, floor):
    """Frequency response within ``floor`` of the exact one, for ``|ω| ≤ band·π``.

    Sampling the continuous kernel misrepresents frequencies near Nyquist, so
    the error grows toward Nyquist. At sigma 1 the test runs twice: up to half
    of Nyquist, where the measured error is about ``4e-4``, and up to Nyquist,
    where it is about ``9.4e-2``. The full band covers the content of a
    photograph that the Gaussian-sum images lack.

    The filter is linear, so its error on any image is the response error at
    each frequency, weighted by how much of that frequency the image holds.
    The RMS error on an image is therefore at most the largest response error
    times the RMS of the image (Parseval's theorem), and the full-band case
    bounds the sigma 1 error on real images, in RMS. At sigma 2 and 4 the test
    runs to Nyquist, with errors of about ``1e-7`` and ``1e-12``. At sigma 4
    the exact response near Nyquist is numerically zero, so there the test
    bounds spurious response, not relative accuracy.
    """
    assert frequency_error(sigma, band) < floor


def test_reflect_band_limited_hessian_of_a_gaussian():
    """The ``reflect`` reference is exact for a Gaussian far from the border.

    A Gaussian of standard deviation ``s``, smoothed by σ, is a Gaussian of
    variance ``v = s² + σ²``, scaled by ``s² / v``, and its Hessian has a
    closed form. The Gaussian here is almost zero at the border, so mirroring
    does not change it, and it has almost no content at the Nyquist
    frequency. The measured error is about ``3e-15``.
    """
    x = np.arange(96) - 47.3
    r, c = x[:, None], x[None, :]
    s = 4.0
    image = np.exp(-(r**2 + c**2) / (2 * s**2))
    for sigma in (1.0, 2.0):
        v = s**2 + sigma**2
        smoothed = (s**2 / v) * np.exp(-(r**2 + c**2) / (2 * v))
        exact = [
            (r**2 / v**2 - 1 / v) * smoothed,
            r * c / v**2 * smoothed,
            (c**2 / v**2 - 1 / v) * smoothed,
        ]
        got = reflect_band_limited_hessian(image, sigma)
        assert max_relative_error(got, exact, sigma, whole_frame=True) < 1e-13


@pytest.mark.parametrize('name', ['camera', 'coins', 'astronaut'])
@pytest.mark.parametrize(
    ('sigma', 'floor'),
    [
        pytest.param(1.0, 3e-2, id='sigma 1'),
        pytest.param(2.0, 2e-8, id='sigma 2'),
        pytest.param(4.0, 2e-12, id='sigma 4'),
    ],
)
def test_matches_band_limited_reflect_photographs(photographs, name, sigma, floor):
    """Largest element error against the band-limited ``reflect`` reference.

    The error is over every pixel, the border included. The measured errors
    are about ``1.4e-2`` to ``2.0e-2`` at sigma 1, ``5e-9`` to ``8e-9`` at
    sigma 2, and ``8e-13`` at sigma 4. At sigma 1 the error is larger than
    against the Gaussian sums, because a photograph has content near Nyquist
    that the sums lack; the frequency-response test bounds that content.
    """
    image = photographs[name]
    truth = reflect_band_limited_hessian(image, sigma)
    got = hessian(image, sigma, mode='reflect')
    assert max_relative_error(got, truth, sigma, whole_frame=True) < floor
