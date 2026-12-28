# PI-TOF

Damage localisation in a carbon fibre plate with guided waves. The method uses the travel times of the waves scattered
at the damage (time of flight, TOF), adds the amplitude-based map of
[RAPID-W](https://github.com/abbassi95/RAPID-W), and searches the damage position with a particle filter.

![Animation in five steps: a wave leaves one transducer and is scattered at the damage, the echoes of 36 paths are added to a map, the RAPID-W map is added, 4000 particles gather around the damage, and the estimate lies 2.5 cm from the true position](assets/animations/pi_tof_hero.gif)

*Damage D15 of the Open Guided Waves plate at 40 kHz, chosen because its error is close to the median of the 28 cases.
The signals, maps and particles are computed from measurements. The wave on the plate is calculated, and its scattered
part is exaggerated. [Video in full resolution](assets/videos/pi_tof_hero.mp4)*

This is research code and work in progress. It has not been peer reviewed.

## Overview

A sparse network of transducers sends ultrasonic waves through a plate and records them. Damage scatters a small part
of each wave. The arrival time of this echo depends on the position of the damage, so many actuator-sensor paths
together can locate it. The repository contains

- the localisation method: echo signal, TOF map, fusion with RAPID-W and particle filter,
- wave velocity models for the anisotropic plate: constant, Mindlin plate theory, a Bayesian fit and a physics-informed
  neural network (PINN),
- a calibrated probability map of the damage position,
- a held-out evaluation with ablations and tests at other frequencies,
- a report layer that writes a short inspection report and checks its numbers.

## Results

Localisation error on the 28 damage positions of OGW dataset 1 at 40 kHz. The settings of the final method were chosen
without the tested damage (leave one damage out).

| Final method, held out | Value |
|---|---|
| Mean error | 3.7 cm (90 % interval 2.8 to 4.7 cm) |
| Median error | 2.6 cm |
| Within 3 cm | 17 of 28 |
| Largest error | 13.1 cm (D4) |

![Comparison of eight variants: errors of all 28 damages, mean with interval, median, number within 3 cm and p value](assets/figures/png/fig08_benchmark.png)

*Every dot is one damage. The table on the right gives the way the settings were chosen for each row.*

| Method | Settings | Mean (90 % interval) | Median | Within 3 cm | p |
|---|---|---|---|---|---|
| RAPID-W, fixed baseline | published settings | 10.4 cm (7.4 to 13.7) | 6.6 cm | 12 | 0.002 |
| RAPID-W, closest baseline | published settings | 9.5 cm (6.7 to 12.5) | 8.2 cm | 12 | 0.002 |
| TOF, thesis method | thesis settings | 5.9 cm (4.6 to 7.4) | 5.0 cm | 8 | 0.010 |
| TOF score map | leave one damage out | 5.9 cm (4.2 to 7.8) | 3.7 cm | 13 | 0.026 |
| Particle filter, TOF | edge weight chosen on all 28 | 4.2 cm (3.5 to 4.9) | 3.8 cm | 7 | 0.44 |
| Fused map | leave one damage out | 3.7 cm (2.7 to 4.9) | 2.2 cm | 18 | 0.98 |
| **Particle filter, fused** | leave one damage out | 3.7 cm (2.8 to 4.7) | 2.6 cm | 17 | |
| Same, weight fixed at 0.2 | same weight for all 28 | 3.4 cm (2.6 to 4.4) | 2.5 cm | 18 | 1.00 |

The intervals are 90 % bootstrap intervals of the mean, and p is a two-sided sign-flip permutation test of the paired
difference to the final method. The last row is not held out: 0.2 was selected on the same 28 damages. The two rows
differ only for D20, whose own fold selects a weight of 0.4 and a time width of 10 µs; its error is then 9.2 cm instead
of 0.5 cm.

The fused filter is better than RAPID-W and the TOF method of the thesis. It has no advantage over the maximum of the
fused map, and its lower mean against the TOF-only filter is not significant (90 % interval of the difference -1.3 to
+0.5 cm).

## Experimental setup

![Plate from above with 12 transducers, 36 paths and 28 damage positions, excitation signal and ply layup](assets/figures/png/fig01_setup.png)

*Drawn to scale. T1 to T6 send, T7 to T12 receive.*

The measurements are from the Open Guided Waves (OGW) platform. The CFRP plate measures 500 x 500 x 2 mm. Damage is
simulated by a mass attached to the surface at one of 28 positions, which form seven groups of four. There are 60
measurements without damage. The excitation is a 5-cycle burst with a Hann window.

## Method

![Processing chain from the measured signals to the estimate, with one example map for each step](assets/figures/png/fig02_pipeline.png)

1. Echo signal: the closest of the 60 healthy measurements is subtracted from the test signal. The matched-filter
   envelope of the difference, divided by the noise level of the healthy measurements, gives $z_p(t)$ for path $p$.
2. TOF score: a scatterer at $\mathbf x$ would produce an echo at the time $\tau_p(\mathbf x)$. The echo signals
   at these times, smoothed with the time width $\sigma$, are added over the 36 paths:

```math
\tau_p(\mathbf x)=t_0+\frac{\lVert\mathbf x-\mathbf a_p\rVert+\lVert\mathbf x-\mathbf s_p\rVert}{v},
\qquad
S(\mathbf x)=\sum_{p=1}^{36}\Bigl[\log\bigl(1+\tilde z_p(\tau_p)\bigr)-h_p(\tau_p)\Bigr]\,
\mathbb 1\bigl[\tau_p\ge t_{\min,p}\bigr].
```

Here $\mathbf a_p$ and $\mathbf s_p$ are actuator and sensor, $h_p$ is the mean of the same quantity over the
healthy measurements, and times before the direct wave are not used. The velocity is $v$ = 1166 m/s.
3. Fusion: both maps are standardised over the plate and added, $F=(1-a)\,S+a\,R$, where $R$ is the RAPID-W map.
4. Particle filter: 4000 positions follow the fused score while $\sigma$ shrinks from 60 to 10 µs in five stages.
   The estimate is the median of the final particles.

![Measured signals of one path, their difference, the envelope and the echo signal with the predicted arrival time](assets/figures/png/fig03_signal_processing.png)

### Wave velocity

The velocity of the A0 wave depends on the direction, from about 1160 to 1290 m/s in the fitted plate model. Four models
were compared on the direct waves: a constant velocity (M0), Mindlin plate theory with the ply data (M1), a Bayesian fit
of its stiffness (M2) and a PINN (M3).

![Group velocity against direction for four models, their errors on held-out arrival times and the resulting localisation errors](assets/figures/png/fig04_velocity.png)

M2 and M3 halve the error of held-out arrival times against M0 when random pairs or one transducer are left out, but not
when all long diagonals are left out. They do not improve the localisation: the mean error rises from 3.4 cm to 4.9 and
4.8 cm (with $a$ = 0.2 for all damages). The final method therefore uses M0.

### Localisation

![Bands of single paths, the sum over all paths, the RAPID-W map and the fused map for damage D15](assets/figures/png/fig05_reconstruction.png)

All paths run from one side of the plate to the other, so their bands cross at small angles. The TOF map is sharp in
$x$ and vague in $y$. RAPID-W contributes information along the paths.

[![Video still: the bands of the first paths add up to a map, next to the echo signal of the current path](assets/thumbnails/tof_reconstruction.png)](assets/videos/tof_reconstruction.mp4)

*Video: how 36 echo signals build the TOF map. Click to open.*

### Particle filter

![Particles after each of the five stages with the score map of the stage, the size of the cloud and its distance from the true position](assets/figures/png/fig06_particle_filter.png)

In every stage the particles are weighted with the score, resampled and moved by four Metropolis steps. For D15 the
cloud shrinks from 20 to 2.3 cm, but the error falls only in the first stage. Over the 28 damages the final size is
between 1.6 and 8.4 cm.

[![Video still: particles on the fused score, next to the size of the cloud and the error](assets/thumbnails/particle_filter.png)](assets/videos/particle_filter.mp4)

*Video: weights, resampling and moves of the 4000 particles. Click to open. The [gallery](docs/gallery.md) contains four
more, about the wave field, the fusion, the uncertainty and all damages.*

### Fusion

![TOF map, fused map and RAPID-W map, and the error of the fused map against the RAPID-W share](assets/figures/png/fig07_fusion.png)

The share $a$ = 0.2 was selected in 27 of 28 folds. No single share suits every damage: 0.2 is within 1 cm of the best
share for 19 of the 28.

## All damages

![Fused score, final particles, estimate and true position for all 28 damages](assets/figures/png/fig09_gallery.png)

Six damages have an error above 5 cm. The largest are D4 (13.1 cm), D17 (10.9 cm) and D20 (9.2 cm). In all three the
estimate lies close to the left edge of the plate.

## Uncertainty

The fused map becomes a probability map $p(\mathbf x)\propto\exp(F(\mathbf x)/T)$. The temperature $T$ is fitted to the
true positions of the other 27 damages.

![Probability maps with 50 and 90 % regions for three damages, reliability curve, region size against error](assets/figures/png/fig10_uncertainty.png)

The 90 % regions contain 24 of 28 true positions and the 50 % regions 15. With 28 damages, 22 to 28 and 10 to 18 are
expected by chance for exact levels. A circle as large as the 90 % region has a mean radius of 5.9 cm. The size of a
region does not tell how large the error is. The final particle cloud alone is overconfident and is not used as an
uncertainty.

## Ablations and other frequencies

![Change of the error of each damage for eight variants of the filter](assets/figures/png/fig11_ablation.png)

<details>
<summary>Table of the ablations</summary>

One change at a time against the fused filter with $a$ = 0.2 for all damages (mean 3.4 cm).

| Change | Mean | Difference (90 % interval) in cm | Better / worse | p |
|---|---|---|---|---|
| No RAPID-W | 5.7 cm | +2.3 (+1.0 to +3.8) | 4 / 18 | 0.001 |
| RAPID-W only | 8.8 cm | +5.4 (+3.0 to +8.0) | 11 / 16 | 0.001 |
| Fixed RAPID-W baseline | 3.6 cm | +0.1 (-0.3 to +0.6) | 2 / 4 | 0.72 |
| No healthy reference | 3.5 cm | +0.1 (-0.1 to +0.3) | 0 / 1 | 0.67 |
| Velocity M2, Bayesian | 4.9 cm | +1.4 (+0.2 to +2.8) | 9 / 9 | 0.087 |
| Velocity M3, PINN | 4.8 cm | +1.4 (+0.3 to +2.6) | 9 / 11 | 0.073 |
| 3 stages instead of 5 | 4.2 cm | +0.7 (+0.2 to +1.3) | 5 / 16 | 0.032 |
| 1000 particles | 3.4 cm | -0.1 (-0.1 to 0.0) | 1 / 0 | 0.058 |

Better and worse count changes above 0.5 cm. The p values are not corrected for the eight comparisons.

</details>

![Error, fitted velocity and velocity sensitivity at 40 to 120 kHz](assets/figures/png/fig12_frequency.png)

With all settings kept from 40 kHz, the mean error of the fused filter is 6.6, 13.9, 12.2 and 25.6 cm at 60, 80, 100 and
120 kHz. Above 60 kHz the velocity fit on the direct waves fails, and at 120 kHz it follows the S0 mode. The method is
only validated at 40 kHz.

## Report layer

![Computed facts, retrieved passages, the report of a language model with one wrong sentence marked, and the result of the checks](assets/figures/png/fig13_report_layer.png)

A local language model (qwen2.5:14b) writes a short report from computed facts and retrieved passages of the
documentation. A checker compares the numbers, citations and warnings with the facts. After repair, 24 of 28 reports
contain only supported numbers. The checker does not test the meaning of a sentence; the figure shows a wrong statement
that it does not find.

## Installation

Python 3.9 or newer.

```powershell
git clone https://github.com/abbassi95/pi-tof.git
cd pi-tof
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[viz,dev]"
```

This also installs [RAPID-W](https://github.com/abbassi95/RAPID-W), which provides the data loader, the transducer
geometry and the second map. On Linux and macOS use `.venv/bin/python`.

## Quick start

These commands need no measurements. They draw the figures that only use the stored results, and run the tests.

```powershell
.venv\Scripts\python -m visualization.render_all --only fig08_benchmark fig11_ablation fig12_frequency
```

```powershell
.venv\Scripts\python -m pytest
```

## Reproducing the results

The measurements are not part of this repository. Prepare the arrays of OGW dataset 1 as described in the
[data notes of RAPID-W](https://github.com/abbassi95/RAPID-W/blob/main/docs/DATA.md) and set `RAPIDW_DATA_DIR` to their
folder. [docs/reproducibility.md](docs/reproducibility.md) lists the commands of all phases. After that, all figures and
animations can be rendered:

```powershell
.venv\Scripts\python -m visualization.render_all --all
```

`--preview` gives a fast version in low resolution, `--figures` and `--animations` one of the two parts.

## Repository structure

```text
experiments/      phase0 to phase9 and frequencies: scripts, reports (PHASEn.md) and stored results
visualization/    style, data access, figures/, animations/ and render_all.py
assets/           rendered figures (PNG, PDF, SVG), GIFs, videos and thumbnails
tests/            numerical checks, README numbers, figures and animations
docs/             gallery, reproduction, development history, consistency and visualization reports
```

More material: [gallery of all figures and animations](docs/gallery.md),
[development history with the findings of each phase](docs/development.md),
[check of the numbers](docs/scientific_consistency.md).

## Limitations

- One plate, one type of simulated damage (added mass) and 28 positions in seven groups. The neighbouring positions of a
  group are 1.0 to 2.2 cm apart, so leaving one damage out does not test a new region of the plate.
- One damage at a time. Several damages, real delaminations and changing temperature were not tested.
- The method was developed on the same 28 damages. Leaving one damage out covers the fusion setting and the temperature,
  not the choice of the method itself.
- The network has actuators on one side and sensors on the other, which leaves the position along the paths uncertain.
- Large errors occur near the left edge, and no measure without labels was found that predicts them.
- Only 40 kHz is validated.
- RAPID-W/Q, which reaches lower errors than RAPID-W in its own repository, is not part of the comparison.

## Open work

- A velocity estimate that works above 60 kHz without labels.
- A test on a second plate or a second network geometry with all settings frozen.
- Direction-dependent velocities for the scattered wave instead of the direct wave.

## References

1. A. Abbassi, N. Römgens, A. Dörpinghaus, L. Lomazzi, T. Grießmann, R. Rolfes: A weighted correction of RAPID for precise
   damage localization in composites using guided waves and principal component analysis. EWSHM 2024, Potsdam.
   <https://doi.org/10.58286/29828>
2. J. Moll et al.: Open Guided Waves: online platform for ultrasonic guided wave measurements. Structural Health
   Monitoring 18(5-6), 2019.
3. A. Abbassi: doctoral thesis, 2025 (TOF localisation with a constant velocity).

## Citation

There is no paper about this repository yet. [CITATION.cff](CITATION.cff) contains the metadata of the software and of
the RAPID-W paper. Please also cite the data (reference 2).

## License

The code is released under the [MIT License](LICENSE). The measurement data are not covered by it.
