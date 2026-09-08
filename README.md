# Code Description

This directory contains three Python modules used to model the
atmospheric Rayleigh--Brillouin (RB) spectrum and the spectral response
of a multichannel Fizeau-interferometer-based high-spectral-resolution
lidar (HSRL).

## 1. `Forward_mode.py`

This module implements the forward model of the multichannel Fizeau
lidar receiver.

Its main function, `equation_mie()`, calculates the normalized signal
detected by each PMT channel for a specified atmospheric and
instrumental state. The model includes:

-   mapping between PMT channel position and optical frequency using the
    Fizeau wedge angle;
-   Gaussian laser spectral broadening;
-   Airy transmission of the Fizeau interferometer;
-   convolution of the laser spectrum with the Fizeau response;
-   atmospheric Rayleigh--Brillouin spectral broadening;
-   narrowband Mie scattering;
-   Doppler frequency shift associated with radial wind;
-   integration of the resulting spectrum over the active width of each
    PMT channel; and
-   signal amplitude and background contributions.

The module also contains `gaussian_airy_convolution()`, which calculates
the convolution of a Gaussian laser spectrum and the Airy transmission
function of the Fizeau interferometer. Both `gaussian_airy_convolution()`
and `equation_mie()` accept `divergence_half_angle` in radians. For a
uniformly filled circular illumination cone, the Airy response is averaged
with the solid-angle weight before convolution with the Gaussian laser
spectrum. The default value is zero, preserving the plane-wave model.

For example, use a 0.88 mrad half-angle as follows:

```python
signal = equation_mie(
    # existing arguments ...
    divergence_half_angle=0.88e-3,
)
```

### Main dependency

`Forward_mode.py` imports the `Srb()` function from `TentiS6.py` to
calculate the atmospheric Rayleigh--Brillouin spectrum.

------------------------------------------------------------------------

## 2. `TentiS6.py`

This module calculates the atmospheric Rayleigh--Brillouin scattering
spectrum used by the forward model.

Two main functions are provided:

-   `Srb(v, z, t)`: calculates the RB spectrum as a function of
    frequency offset `v`, altitude `z`, and atmospheric temperature `t`.
    Atmospheric pressure is obtained from the standard-atmosphere
    module.
-   `Srb_P(v, t, p)`: calculates the RB spectrum directly from frequency
    offset, temperature, and pressure.

The implementation uses an analytical representation of the RB spectral
line shape based on temperature- and pressure-dependent parameters. The
laser wavelength is set to 354.7 nm.

The module also contains a test program for comparing spectra calculated
using altitude-derived pressure and directly specified pressure.

### Main dependency

`TentiS6.py` imports `standard_atmosphere` to obtain atmospheric
pressure as a function of altitude.

------------------------------------------------------------------------

## 3. `standard_atmosphere.py`

This module provides atmospheric parameters based on the **1976 Standard
Atmosphere**.

The `std_atmosphere` class takes geometric altitude in meters as input
and provides:

-   temperature;
-   pressure;
-   density;
-   speed of sound;
-   dynamic pressure;
-   dynamic viscosity;
-   kinematic viscosity;
-   Reynolds number; and
-   Mach number.

In the present lidar model, the most important quantity provided by this
module is atmospheric pressure, which is used by `TentiS6.py` when
calculating the altitude-dependent Rayleigh--Brillouin spectrum.

The implemented standard-atmosphere model covers altitudes up to
approximately 84.85 km.

------------------------------------------------------------------------

## Relationship between the three modules

The calculation chain is

`standard_atmosphere` → `TentiS6` → `Forward_mode`

Specifically:

1.  `standard_atmosphere` provides atmospheric pressure at a specified
    altitude.
2.  `TentiS6` uses pressure and temperature to calculate the
    Rayleigh--Brillouin spectrum.
3.  `Forward_mode` convolves the atmospheric spectrum with the laser and
    Fizeau interferometer spectral response, adds the Mie contribution
    and Doppler shift, and calculates the signal recorded by each PMT
    channel.

## Requirements

The scripts require Python 3 and the following packages:

-   NumPy
-   SciPy
-   Matplotlib (only required for the included test/plotting programs)
