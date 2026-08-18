import math
import numpy as np
import standard_atmosphere as std


def Srb(v, z, t):
    K = 1.381e-23       # Boltzmann constant, J K^-1
    M = 4.81e-26        # Mean molecular mass of air, kg
    N = 1.846e-5        # Dynamic shear viscosity of air, Pa s
    wl = 354.7          # Laser wavelength, nm
    wl_0 = wl * 1e-9    # Laser wavelength, m
    k_0 = 4 * math.pi / wl_0

    c = std.std_atmosphere(z)
    p = c.pressure() / 100

    v_0_t = math.sqrt(K * t / M)
    y_z_t = p / (math.sqrt(2) * k_0 * v_0_t * N)
    x_v_t = 2 * math.pi * v / (math.sqrt(2) * k_0 * v_0_t)

    A_z_t = (
        0.18526 * (math.e ** (-1.31255 * y_z_t))
        + 0.07103 * (math.e ** (-18.26117 * y_z_t))
        + 0.74421
    )

    R_z_t = (
        0.70813
        - 0.16366 * (y_z_t ** 2)
        + 0.19132 * (y_z_t ** 3)
        - 0.07217 * (y_z_t ** 4)
    )

    B_z_t = (
        0.07845 * (math.e ** (-4.88663 * y_z_t))
        + 0.80400 * (math.e ** (-0.15003 * y_z_t))
        - 0.45142
    )

    X_b_z_t = 0.80893 - 0.30208 * (0.10898 ** y_z_t)

    Srb = (
        (
            A_z_t
            * (math.e ** (-(x_v_t ** 2) / (2 * (R_z_t ** 2))))
        )
        / (math.sqrt(2 * math.pi) * R_z_t)
        + (
            (1 - A_z_t)
            * (
                math.e
                ** (
                    -((x_v_t - X_b_z_t) ** 2)
                    / (2 * (B_z_t ** 2))
                )
            )
        )
        / (math.sqrt(8 * math.pi) * B_z_t)
        + (
            (1 - A_z_t)
            * (
                math.e
                ** (
                    -((x_v_t + X_b_z_t) ** 2)
                    / (2 * (B_z_t ** 2))
                )
            )
        )
        / (math.sqrt(8 * math.pi) * B_z_t)
    )

    return Srb


def Srb_P(v, t, p):
    K = 1.381e-23       # Boltzmann constant, J K^-1
    M = 4.81e-26        # Mean molecular mass of air, kg
    N = 1.846e-5        # Dynamic shear viscosity of air, Pa s
    wl = 354.7          # Laser wavelength, nm
    wl_0 = wl * 1e-9    # Laser wavelength, m
    k_0 = 4 * math.pi / wl_0

    v_0_t = math.sqrt(K * t / M)
    y_z_t = p / (math.sqrt(2) * k_0 * v_0_t * N)
    x_v_t = 2 * math.pi * v / (math.sqrt(2) * k_0 * v_0_t)

    A_z_t = (
        0.18526 * (math.e ** (-1.31255 * y_z_t))
        + 0.07103 * (math.e ** (-18.26117 * y_z_t))
        + 0.74421
    )

    R_z_t = (
        0.70813
        - 0.16366 * (y_z_t ** 2)
        + 0.19132 * (y_z_t ** 3)
        - 0.07217 * (y_z_t ** 4)
    )

    B_z_t = (
        0.07845 * (math.e ** (-4.88663 * y_z_t))
        + 0.80400 * (math.e ** (-0.15003 * y_z_t))
        - 0.45142
    )

    X_b_z_t = 0.80893 - 0.30208 * (0.10898 ** y_z_t)

    Srb = (
        (
            A_z_t
            * (math.e ** (-(x_v_t ** 2) / (2 * (R_z_t ** 2))))
        )
        / (math.sqrt(2 * math.pi) * R_z_t)
        + (
            (1 - A_z_t)
            * (
                math.e
                ** (
                    -((x_v_t - X_b_z_t) ** 2)
                    / (2 * (B_z_t ** 2))
                )
            )
        )
        / (math.sqrt(8 * math.pi) * B_z_t)
        + (
            (1 - A_z_t)
            * (
                math.e
                ** (
                    -((x_v_t + X_b_z_t) ** 2)
                    / (2 * (B_z_t ** 2))
                )
            )
        )
        / (math.sqrt(8 * math.pi) * B_z_t)
    )

    return Srb

# ============================================================
# Test program
# ============================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # --------------------------------------------------------
    # Test parameters
    # --------------------------------------------------------
    test_height = 10_000.0       # Altitude, m
    test_temperature = 230.0     # Temperature, K
    test_pressure = 265.0        # Pressure, hPa
    radial_wind_speed = 20.0     # Radial wind speed, m s^-1
    wavelength = 354.7e-9        # Laser wavelength, m

    # Frequency-offset grid
    frequency_ghz = np.linspace(-6.0, 6.0, 4001)
    frequency_hz = frequency_ghz * 1e9

    # Doppler shift for monostatic backscatter
    doppler_shift_hz = (
        2.0 * radial_wind_speed / wavelength
    )

    doppler_shift_ghz = doppler_shift_hz / 1e9

    # The atmospheric spectrum is shifted by evaluating the
    # zero-wind spectrum at v - Doppler shift.
    spectrum_height = Srb(
        frequency_hz - doppler_shift_hz,
        test_height,
        test_temperature,
    )

    spectrum_pressure = Srb_P(
        frequency_hz - doppler_shift_hz,
        test_temperature,
        test_pressure,
    )

    # Area normalization
    spectrum_height = spectrum_height / np.trapz(
        spectrum_height,
        frequency_ghz,
    )

    spectrum_pressure = spectrum_pressure / np.trapz(
        spectrum_pressure,
        frequency_ghz,
    )

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------
    plt.figure(figsize=(7.5, 5.0))

    plt.plot(
        frequency_ghz,
        spectrum_height,
        linewidth=1.8,
        label=(
            f"Altitude model: {test_height / 1000:.1f} km, "
            f"{test_temperature:.0f} K"
        ),
    )

    plt.plot(
        frequency_ghz,
        spectrum_pressure,
        linewidth=1.8,
        linestyle="--",
        label=(
            f"Pressure model: {test_pressure:.1f} hPa, "
            f"{test_temperature:.0f} K"
        ),
    )

    plt.axvline(
        doppler_shift_ghz,
        linewidth=1.0,
        linestyle=":",
        label=(
            f"Doppler shift: {doppler_shift_ghz:.3f} GHz "
            f"({radial_wind_speed:.1f} m s$^{{-1}}$)"
        ),
    )

    plt.xlabel("Frequency offset (GHz)")
    plt.ylabel("Normalized spectral intensity")
    plt.title("Rayleigh–Brillouin Spectrum")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # Print test information
    # --------------------------------------------------------
    atmosphere = std.std_atmosphere(test_height)
    pressure_from_height = atmosphere.pressure() / 100.0

    print(f"Altitude:              {test_height / 1000:.2f} km")
    print(f"Temperature:           {test_temperature:.2f} K")
    print(f"Pressure input:        {test_pressure:.2f} hPa")
    print(f"Pressure from altitude:{pressure_from_height:.2f} hPa")
    print(f"Radial wind speed:     {radial_wind_speed:.2f} m/s")
    print(f"Doppler shift:         {doppler_shift_ghz:.6f} GHz")