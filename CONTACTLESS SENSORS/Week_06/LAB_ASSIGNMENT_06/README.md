# Lab Project 06 – Talbot Carpet Simulation Using Fresnel Propagation

**Author:** NIKUL PRAJAPATI · TH Deggendorf<br>
**Course:** Special Topics of Contactless Sensor Systems<br>
**Project:** Lab Project 06

## Introduction and objective

This project simulates the Fresnel propagation of a periodic binary line grating and visualizes its intensity as a Talbot carpet. The project objective is to replace an example aperture with a regular grating, calculate propagated intensity, and examine the significance of the Talbot distance.

The grating is invariant along the direction of its lines, so a one-dimensional model along the perpendicular direction is sufficient for this simulation.

## Physical principle

In the Fresnel approximation, each transverse spatial-frequency component accumulates a propagation-dependent phase. The notebook applies the transfer function

`H(fx, z) = exp(-i π λ z fx²)`

to the Fourier transform of the complex input field, then uses the inverse Fourier transform to obtain the propagated field. Intensity is calculated as `abs(U)²`.

A periodic grating reproduces its transverse intensity pattern at the Talbot distance

`zT = 2 d² / λ`.

For `d = 3.2 µm` and `λ = 64 pm`, this gives `zT = 2(3.2 × 10⁻⁶ m)² / (64 × 10⁻¹² m) = 0.32 m = 32 cm`. At half this distance, the intensity pattern is shifted by half a grating period.

## Simulation parameters

| Quantity | Value |
|---|---:|
| Wavelength | 64 pm |
| Transverse sampling interval | 0.2 µm |
| Transverse samples | 1024 |
| Grating period | 3.2 µm |
| Samples per period | 16 |
| Duty cycle | 50% (8 transparent and 8 opaque samples) |
| Propagation range | 0–0.64 m |
| Propagation positions | 401 |
| Theoretical Talbot distance | 0.32 m (32 cm) |

## Implementation

The notebook builds the binary grating using integer sample indices, then propagates its complex-valued field with NumPy FFT operations and the paraxial Fresnel transfer function. Matplotlib produces the input-grating plot, the Talbot carpet, and intensity profiles at zero, half, one, and two Talbot distances. Numerical assertions check the period and duty cycle, mean-intensity conservation, and the full- and half-distance recurrences.

The numerical approach is based on the Fresnel propagation example provided during the course. The original course notebook and other course materials are not included.

## Results

The notebook calculates a Talbot distance of **32 cm** and shows the intensity pattern recurring at 32 cm and 64 cm. The 16 cm profile matches the input intensity shifted by half a period. On the executed grid, the maximum mean-intensity deviation is `2.22 × 10⁻¹⁶`; the maximum intensity differences for the 32 cm recurrence and shifted 16 cm recurrence are `1.49 × 10⁻²⁹` and `3.40 × 10⁻³⁰`, respectively. These are numerical simulation results, not experimental measurements.

## Figures

### Input grating

![Binary input grating](figures/input_grating.png)

### Talbot carpet

![Relative intensity versus transverse position and propagation distance](figures/talbot_carpet.png)

### Intensity profiles

![Profiles at zero, half, one, and two Talbot distances](figures/intensity_profiles.png)

## Libraries and running the notebook

The notebook uses NumPy and Matplotlib. Jupyter is included to launch the notebook outside VS Code.

```bash
python -m pip install -r requirements.txt
jupyter notebook Talbot_Carpet.ipynb
```

In VS Code, open this folder, select a Python environment with the listed dependencies, and run all cells in `Talbot_Carpet.ipynb`. The notebook writes the three PNG files into `figures/`; run it from this project directory.

## Conclusion

The simulation demonstrates periodic self-imaging of a grating under Fresnel propagation. The Talbot-distance formula predicts where the input intensity pattern returns; for the parameters used here, this distance is 32 cm.

## References and acknowledgement

- Goodman, Joseph W. *Introduction to Fourier Optics*, 4th ed., W. H. Freeman, 2017.
- Fresnel propagation example provided during the Special Topics of Contactless Sensor Systems course; acknowledged as the basis for the propagation approach. The original notebook is not redistributed.
- NumPy documentation: <https://numpy.org/doc/>
- Matplotlib documentation: <https://matplotlib.org/stable/>
