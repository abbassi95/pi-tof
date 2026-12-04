# Phase 2: direction-dependent velocity models

A0 at 40 kHz, OGW 1 healthy data. Each of the 66 transducer pairs gives one arrival time (Phase 1 peak
estimate, median over the 60 baselines) and one ray direction. The models predict the arrival time as
t = t0 + d / v(φ), where φ is the ray direction. Run with

```powershell
$env:PYTHONPATH = "src;experiments/phase2"
python experiments/phase2/phase2_velocity.py
python experiments/phase2/plot_phase2.py
```

This needs `experiments/phase1/results/arrival_times.npz` from Phase 1. The full run takes about
45 minutes on a laptop CPU (numpy only). Results are in `results/summary.json`.

## Models

| Model | Velocity v(φ) | Fitted parameters |
|---|---|---|
| M0 | constant | t0, v |
| M1 | Mindlin plate theory from the ply data, both orientations of the ±45° plies | t0 |
| M2 | Mindlin plate theory with fitted bending stiffness | 4 stiffness factors, t0 |
| M3 | M2 plus a neural network that corrects the wavenumber k(ψ) by up to ±15 % (PINN) | as M2, plus 65 weights |

For each wave-front direction ψ the laminate is treated as a Mindlin plate with the bending stiffness
D(ψ) and the transverse shear stiffness S(ψ). The energy travels at the skew angle
-atan(d ln k / dψ) from ψ, and the ray direction φ of a pair is matched to the energy direction. The
group speed along the ray is v_r sqrt(1 + (d ln k / dψ)^2).

M2 scales the bending stiffness with four factors: all D_ij, D11, D12 + 2 D66, and D16 and D26
together. The factors have a log-normal prior around the laminate values (SD 0.3), and the D16 factor a
normal prior around 0 (SD 1.5). The posterior is approximated by a Gaussian at the maximum (Laplace).

All models use the same likelihood: a Gaussian for the inliers plus a uniform component over 400 µs
for the outliers. Phase 1 showed that 10-30 % of the pairs are shifted by 60-135 µs where the edge
reflection overlaps the direct wave; the uniform component takes them up instead of pulling the fit.

The M3 loss is this data term plus λ N times the mean squared residual of the Mindlin dispersion
equation at 180 collocation directions, which include the directions that no pair covers. λ was chosen
from {0.1, 1, 10, 100} by 11-fold cross-validation over pairs (5.94, 5.80, 5.60 and 6.11 µs), giving
λ = 10. M3 starts from the M2 solution and is trained with Adam.

## Results

![Phase 2 velocity](results/phase2_velocity.png)

### Fitted velocity

M2 gives 1328 m/s along the fibres (0°) and 1204 m/s across them (90°), 90 % band 1275-1372 and
1178-1230 m/s. The fitted factors are 0.58 for all D_ij (the plate is softer in bending than the ply
data give), 1.34 for D11, 1.56 for D12 + 2 D66 and -1.9 for D16 and D26 (mirrored ±45° directions, as
in Phase 1, with about twice the laminate value). The largest skew angle between wave front and energy
is 15°. Mindlin theory with the ply data (M1) is too fast at all angles, by 30-100 m/s.

M3 changes the wavenumber by at most 3.5 %. Where pairs exist it stays close to M2. In the gap at
130-170°, where no pair exists, it gives about 1290 m/s against 1350 m/s for M2, and it lies outside the
M2 band in 26 % of all directions. Its curve has a sharp step near 120°, probably from the mapping of
wave-front to energy direction rather than from the data.

### Cross-validation

Median absolute error of the held-out arrival times (µs):

| Model | 11-fold over pairs | one transducer held out | diagonals held out (12 pairs) |
|---|---|---|---|
| M0 isotropic | 11.4 | 10.9 | 32.3 |
| M1, ±45° as in the layup | 20.1 | 20.7 | 39.3 |
| M1, ±45° mirrored | 14.2 | 14.3 | 30.2 |
| M2 | 5.7 | 5.8 | 27.7 |
| M3 PINN | 5.6 | 6.0 | 32.9 |

90 % bootstrap intervals of the difference M3 - M2, resampling pairs: -2.0 to 1.3 µs (11-fold),
-1.0 to 1.7 µs (one transducer held out), -13 to 11 µs (diagonals). M2 and M3 cannot be told apart on
held-out pairs. Both halve the error of the isotropic model; this difference is outside the bootstrap
interval (1.6 to 9.7 µs for M0 - M2 in the 11-fold case).

On the pairs with errors below 30 µs, M2 is slightly better (4.0 against 4.4 µs); M3 has slightly fewer
errors above 30 µs (12 against 13 of 66).

When the diagonals are held out, all models fail. Six of the 12 diagonal pairs are off by more than
30 µs in every model. These are the long diagonals (50-60 cm) that already arrived late in Phase 1, so
the cause is more likely in the arrival times (overlap with reflections, weak packets) than in the
velocity curve. The test therefore cannot show whether the physics term helps M3 in directions without
data, and neither model can be trusted there.

### Uncertainty

The 90 % predictive intervals are too narrow. They contain 56-61 % of the held-out arrival times for M2
and M3, and 8 % (M2) and 25 % (M3) of the held-out diagonals. M3 currently gives no band for v(φ);
an ensemble would be needed. Calibration is part of Phase 6.

## Decision

M2 and M3 both go into Phase 4. The choice between them is made on the localisation error of the
21 damage cases, which is the quantity that matters for the method. M0 is kept as the reference of the
thesis method.

## Open points

- The step in the M3 curve near 120° should be removed (smoother mapping from ψ to φ) before M3 is used
  for the TOF map.
- The long diagonal pairs need a check of their arrival times (window, reflection overlap) before they
  can test the extrapolation of any model.
- The directions 1-47° and 133-179° have no measurement. The TOF map in Phase 4 will use paths in these
  directions; the difference between M2 and M3 there should be visible in the localisation results.
