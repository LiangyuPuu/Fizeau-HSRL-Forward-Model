"""
Fizeau-interferometer spectral response model for atmospheric lidar.

Author
------
Liangyu Pu

Date
----
21 March 2026

Location
--------
Hefei, Anhui Province, China
"""

import numpy as np
from scipy.signal import fftconvolve
from TentiS6 import Srb


# Cache for normalized laser–Fizeau spectra
_LASER_SPECTRUM_CACHE = {}


# Fixed Fizeau-cavity parameters used by both the channel mapping and Airy
# transmission profile.
_CAVITY_SPACING = 12.5e-3        # m
_SPEED_OF_LIGHT = 299_792_458.0  # m s^-1
_LASER_WAVELENGTH = 354.7e-9     # m
_OPTICAL_FREQUENCY_GHZ = (
    _SPEED_OF_LIGHT / _LASER_WAVELENGTH / 1e9
)
_FIZEAU_FSR_GHZ = (
    _SPEED_OF_LIGHT / (2.0 * _CAVITY_SPACING) / 1e9
)


def gaussian_airy_convolution(
    x,
    g_fwhm,
    airy_fwhm,
    divergence_half_angle=0.0,
    angular_samples=64,
):
   
    x = np.asarray(x, dtype=float)

    if x.ndim != 1 or x.size < 2:
        raise ValueError("x must be a one-dimensional grid with at least two points.")

    if not np.all(np.isfinite(x)):
        raise ValueError("x contains non-finite values.")

    frequency_steps = np.diff(x)
    frequency_step = frequency_steps[0]

    if frequency_step <= 0.0 or not np.allclose(
        frequency_steps, frequency_step, rtol=1e-9, atol=1e-12
    ):
        raise ValueError("x must be a strictly increasing, uniform grid.")

    if not np.isfinite(g_fwhm) or g_fwhm <= 0.0:
        raise ValueError("g_fwhm must be positive.")

    if (
        not np.isfinite(airy_fwhm)
        or airy_fwhm <= 0.0
        or airy_fwhm >= _FIZEAU_FSR_GHZ
    ):
        raise ValueError(
            "airy_fwhm must be positive and smaller than the Fizeau free "
            "spectral range."
        )

    divergence_half_angle = float(divergence_half_angle)

    if (
        not np.isfinite(divergence_half_angle)
        or divergence_half_angle < 0.0
        or divergence_half_angle >= 0.5 * np.pi
    ):
        raise ValueError(
            "divergence_half_angle must be finite and in [0, pi/2) radians."
        )

    if not isinstance(angular_samples, (int, np.integer)) or angular_samples < 1:
        raise ValueError("angular_samples must be a positive integer.")

    gaussian_sigma = g_fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    gaussian = np.exp(-0.5 * (x / gaussian_sigma) ** 2)

    airy_coefficient = 1.0 / np.sin(
        np.pi * airy_fwhm / (2.0 * _FIZEAU_FSR_GHZ)
    ) ** 2
    if divergence_half_angle == 0.0:
        airy = 1.0 / (
            1.0
            + airy_coefficient
            * np.sin(np.pi * x / _FIZEAU_FSR_GHZ) ** 2
        )
    else:
        # Uniformly filled circular angular cone.  Integrating uniformly in
        # u = 1-cos(theta) is equivalent to the solid-angle weight
        # sin(theta)dtheta/(1-cos(theta_max)).
        nodes, weights = np.polynomial.legendre.leggauss(angular_samples)
        u_max = 1.0 - np.cos(divergence_half_angle)
        u = 0.5 * u_max * (nodes + 1.0)
        angular_weights = 0.5 * weights
        cos_theta = 1.0 - u

        # Exact angular phase relative to the on-axis resonance.  This keeps
        # the optical carrier term, which is essential for angular broadening.
        phase = (
            np.pi
            * (
                (_OPTICAL_FREQUENCY_GHZ + x[:, None])
                * cos_theta[None, :]
                - _OPTICAL_FREQUENCY_GHZ
            )
            / _FIZEAU_FSR_GHZ
        )
        directional_airy = 1.0 / (
            1.0 + airy_coefficient * np.sin(phase) ** 2
        )
        airy = directional_airy @ angular_weights
    airy = np.where(np.abs(x) <= _FIZEAU_FSR_GHZ / 2.0, airy, 0.0)

    gaussian = _normalize_spectrum(gaussian, frequency_step)
    airy = _normalize_spectrum(airy, frequency_step)

    convolved = fftconvolve(gaussian, airy, mode="same") * frequency_step
    return _normalize_spectrum(convolved, frequency_step)


def _normalize_spectrum(spectrum, frequency_step):
    """Normalize a non-negative spectrum to unit area."""
    spectrum = np.asarray(spectrum, dtype=float)
    spectrum = np.clip(spectrum, 0.0, None)

    area = np.trapz(spectrum, dx=frequency_step)

    if not np.isfinite(area) or area <= 0.0:
        raise ValueError("The spectral area must be positive and finite.")

    return spectrum / area


def _cumulative_trapezoid(spectrum, frequency_step):
    """Calculate the cumulative integral on a uniform frequency grid."""
    cumulative = np.empty_like(spectrum, dtype=float)
    cumulative[0] = 0.0
    cumulative[1:] = np.cumsum(
        0.5
        * (spectrum[:-1] + spectrum[1:])
        * frequency_step
    )

    return cumulative


def equation_mie(
    channel,
    alpha,
    height,
    amplitude,
    background,
    rb_weight,
    mie_weight,
    frequency_shift,
    temperature,
    g_fwhm,
    airy_fwhm,
    divergence_half_angle=0.0,
    frequency_step=0.0001,
    frequency_limit=20.0,
    channel_center=15.9,
    channel_pitch=1.0,
    active_width=0.8,
):
    """
    Calculate the normalized signal detected by each PMT channel.

    Parameters
    ----------
    channel : array-like
        PMT channel indices.
    alpha : float
        Wedge angle of the Fizeau interferometer in radians.
    height : float
        Atmospheric altitude in the unit required by ``Srb``.
    amplitude : float
        Overall fitted signal amplitude.
    background : float
        Additive background level.
    rb_weight : float
        Relative Rayleigh-Brillouin signal weight.
    mie_weight : float
        Relative Mie signal weight.
    frequency_shift : float
        Spectral frequency shift in GHz.
    temperature : float
        Atmospheric temperature in K.
    g_fwhm : float
        Gaussian FWHM of the laser–Fizeau response in GHz.
    airy_fwhm : float
        Airy FWHM of the Fizeau response in GHz.
    divergence_half_angle : float, optional
        Half-angle of a uniformly filled circular illumination cone in
        radians. The default is 0 (collimated plane-wave illumination).
    frequency_step : float, optional
        Frequency-grid interval in GHz. The default is 0.001 GHz.
    frequency_limit : float, optional
        Half-width of the frequency grid in GHz.
    channel_center : float, optional
        PMT position corresponding to zero frequency shift.
    channel_pitch : float, optional
        Center-to-center spacing of adjacent PMT channels in mm.
    active_width : float, optional
        Photosensitive width of each PMT channel in mm.

    Returns
    -------
    numpy.ndarray
        Modeled signal for each PMT channel.
    """
    channel = np.asarray(channel, dtype=float)

    if channel.ndim != 1:
        raise ValueError("channel must be a one-dimensional array.")

    if channel.size == 0:
        return np.array([], dtype=float)

    if not np.all(np.isfinite(channel)):
        raise ValueError("channel contains non-finite values.")

    if frequency_step <= 0.0:
        raise ValueError("frequency_step must be positive.")

    if frequency_limit <= 0.0:
        raise ValueError("frequency_limit must be positive.")

    if (
        not np.isfinite(g_fwhm)
        or not np.isfinite(airy_fwhm)
        or g_fwhm <= 0.0
        or airy_fwhm <= 0.0
        or airy_fwhm >= _FIZEAU_FSR_GHZ
    ):
        raise ValueError(
            "g_fwhm must be positive; airy_fwhm must be positive and "
            "smaller than the Fizeau free spectral range."
        )

    if channel_pitch <= 0.0 or active_width <= 0.0:
        raise ValueError(
            "channel_pitch and active_width must be positive."
        )

    divergence_half_angle = float(divergence_half_angle)

    if (
        not np.isfinite(divergence_half_angle)
        or divergence_half_angle < 0.0
        or divergence_half_angle >= 0.5 * np.pi
    ):
        raise ValueError(
            "divergence_half_angle must be finite and in [0, pi/2) radians."
        )

    if active_width > channel_pitch:
        raise ValueError(
            "active_width should not exceed channel_pitch."
        )

    alpha = float(alpha)
    rb_weight = max(float(rb_weight), 0.0)
    mie_weight = max(float(mie_weight), 0.0)

    total_weight = rb_weight + mie_weight

    if total_weight <= 1e-15:
        return np.full(channel.shape, float(background))

    rb_fraction = rb_weight / total_weight
    mie_fraction = mie_weight / total_weight

    # Optical parameters
    wavelength = 354.7e-9          # m

    optical_frequency = _SPEED_OF_LIGHT / wavelength

    # Local frequency-position sensitivity in GHz mm^-1
    frequency_per_mm = (
        alpha
        * optical_frequency
        / _CAVITY_SPACING
        * 1e-3
        / 1e9
    )

    # Physical positions of the left and right edges of each channel
    channel_left_position = (
        channel - channel_center
    ) * channel_pitch

    channel_right_position = (
        channel_left_position + active_width
    )

    channel_left_frequency = (
        channel_left_position * frequency_per_mm
    )

    channel_right_frequency = (
        channel_right_position * frequency_per_mm
    )

    frequency_lower = np.minimum(
        channel_left_frequency,
        channel_right_frequency,
    )

    frequency_upper = np.maximum(
        channel_left_frequency,
        channel_right_frequency,
    )

    # Uniform frequency grid
    number_of_intervals = int(
        np.ceil(2.0 * frequency_limit / frequency_step)
    )

    if number_of_intervals % 2 != 0:
        number_of_intervals += 1

    frequency_grid = np.linspace(
        -frequency_limit,
        frequency_limit,
        number_of_intervals + 1,
    )

    actual_frequency_step = (
        frequency_grid[1] - frequency_grid[0]
    )

    # Laser–Fizeau response
    cache_key = (
        round(float(g_fwhm), 12),
        round(float(airy_fwhm), 12),
        round(divergence_half_angle, 12),
        round(float(frequency_limit), 8),
        round(float(actual_frequency_step), 12),
    )

    laser_spectrum = _LASER_SPECTRUM_CACHE.get(cache_key)

    if laser_spectrum is None:
        laser_spectrum = gaussian_airy_convolution(
            frequency_grid,
            g_fwhm,
            airy_fwhm,
            divergence_half_angle=divergence_half_angle,
        )

        laser_spectrum = _normalize_spectrum(
            laser_spectrum,
            actual_frequency_step,
        )

        _LASER_SPECTRUM_CACHE[cache_key] = laser_spectrum

    # Rayleigh-Brillouin spectrum
    rb_spectrum = Srb(
        frequency_grid * 1e9,
        height,
        temperature,
    )

    rb_spectrum = _normalize_spectrum(
        rb_spectrum,
        actual_frequency_step,
    )

    # Convolution of the RB spectrum and instrumental response
    rb_convolved = fftconvolve(
        rb_spectrum,
        laser_spectrum,
        mode="same",
    ) * actual_frequency_step

    rb_convolved = _normalize_spectrum(
        rb_convolved,
        actual_frequency_step,
    )

    # Narrowband Mie spectrum is approximated by a delta function
    mie_convolved = laser_spectrum

    combined_spectrum = (
        rb_fraction * rb_convolved
        + mie_fraction * mie_convolved
    )

    # This normalization mainly compensates for finite-grid truncation
    combined_spectrum = _normalize_spectrum(
        combined_spectrum,
        actual_frequency_step,
    )

    cumulative_spectrum = _cumulative_trapezoid(
        combined_spectrum,
        actual_frequency_step,
    )

    total_spectral_area = cumulative_spectrum[-1]

    # For h(v - Δv), the channel integration limits become f - Δv
    shifted_lower = frequency_lower - frequency_shift
    shifted_upper = frequency_upper - frequency_shift

    cumulative_lower = np.interp(
        shifted_lower,
        frequency_grid,
        cumulative_spectrum,
        left=0.0,
        right=total_spectral_area,
    )

    cumulative_upper = np.interp(
        shifted_upper,
        frequency_grid,
        cumulative_spectrum,
        left=0.0,
        right=total_spectral_area,
    )

    channel_signal = cumulative_upper - cumulative_lower
    channel_signal = np.clip(channel_signal, 0.0, None)

    maximum_signal = np.max(channel_signal)

    if not np.isfinite(maximum_signal) or maximum_signal <= 1e-15:
        normalized_signal = np.zeros_like(channel_signal)
    else:
        normalized_signal = channel_signal / maximum_signal

    return amplitude * normalized_signal + background

# ============================================================
# Test program
# ============================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # PMT channels
    test_channel = np.arange(32)

    # Test parameters
    test_alpha = 2.89e-6             # rad
    test_height = 10_000.0           # m
    test_amplitude = 1.0
    test_background = 0.0
    test_rb_weight = 0.8
    test_mie_weight = 0.2
    test_temperature = 230.0         # K
    test_g_fwhm = 0.67               # GHz
    test_airy_fwhm = 2.0            # GHz

    # Radial wind speed and corresponding Doppler frequency shift
    test_radial_wind = 20.0          # m s^-1
    test_wavelength = 354.7e-9       # m

    test_frequency_shift = (
        2.0 * test_radial_wind / test_wavelength
    ) / 1e9                          # GHz

    # Zero-wind channel signal
    signal_zero_wind = equation_mie(
        channel=test_channel,
        alpha=test_alpha,
        height=test_height,
        amplitude=test_amplitude,
        background=test_background,
        rb_weight=test_rb_weight,
        mie_weight=test_mie_weight,
        frequency_shift=0.0,
        temperature=test_temperature,
        g_fwhm=test_g_fwhm,
        airy_fwhm=test_airy_fwhm,
    )

    # Wind-shifted channel signal
    signal_with_wind = equation_mie(
        channel=test_channel,
        alpha=test_alpha,
        height=test_height,
        amplitude=test_amplitude,
        background=test_background,
        rb_weight=test_rb_weight,
        mie_weight=test_mie_weight,
        frequency_shift=test_frequency_shift,
        temperature=test_temperature,
        g_fwhm=test_g_fwhm,
        airy_fwhm=test_airy_fwhm,
    )

    # Plot zero-wind and wind-shifted signals
    plt.figure(figsize=(8, 5))

    plt.plot(
        test_channel,
        signal_zero_wind,
        marker="o",
        label="Zero radial wind",
    )

    plt.plot(
        test_channel,
        signal_with_wind,
        marker="s",
        label=(
            f"Radial wind = {test_radial_wind:.1f} m s$^{{-1}}$"
        ),
    )

    plt.xlabel("PMT channel")
    plt.ylabel("Normalized signal")
    plt.title("Wind-Induced Shift of the PMT Channel Signal")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


    # Print test parameters
    print("Test completed successfully.")
    print(f"Altitude:              {test_height / 1000:.2f} km")
    print(f"Temperature:           {test_temperature:.2f} K")
    print(f"Wedge angle:           {test_alpha:.3e} rad")
    print(f"Gaussian FWHM:         {test_g_fwhm:.3f} GHz")
    print(f"Airy FWHM:             {test_airy_fwhm:.3f} GHz")
    print(f"RB weight:             {test_rb_weight:.3f}")
    print(f"Mie weight:            {test_mie_weight:.3f}")
    print(f"Radial wind speed:     {test_radial_wind:.2f} m/s")
    print(f"Doppler frequency shift: {test_frequency_shift:.6f} GHz")
