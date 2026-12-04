# Phase 1: arrival times of the direct waves

OGW 1 (23 °C), healthy data only: 60 baselines, all 66 transducer pairs, raw signals at 10 MHz,
12 excitation frequencies. Run with

```powershell
$env:PYTHONPATH = "src;experiments/phase1"
python experiments/phase1/phase1_arrival_times.py --data-dir D:\path\to\arrays
python experiments/phase1/plot_phase1.py
```

Results are in `results/summary.json` and `results/arrival_times.npz` (arrival times per method,
frequency, pair and baseline).

## Method

For every frequency the 66 mean envelopes of the matched-filter output are stacked along lines
t = t0 + d / v (slant stack). The slowest strong maximum of the stack is taken as the A0 line. For each
pair and baseline, the arrival time is then searched in a window around that line (±12 % in velocity,
at least 0.6 packet lengths) with three estimators:

- peak: maximum of the envelope of the matched-filter output;
- onset: leading edge of that envelope at 30 % of the peak, corrected by the same quantity of the
  excitation;
- phase: group delay -dφ/dω at the centre frequency, from the phase of the cross-spectrum between the
  windowed packet and the excitation.

The arrival times are then fitted with t = t0 + d / v(θ), with outliers above 3 scaled MAD rejected,
for three velocity shapes: isotropic, laminate thin-plate theory, and laminate theory with the ±45°
directions mirrored. The laminate shape is (D(θ) / D(90°))^(1/4), computed from the ply stiffness in
thesis Table 5.1 and the layup [45/0/-45/90/-45/0/45/90]s. Only the scale v90 and the offset t0 are
fitted; the shape over angle is not.

## Results

![Phase 1 velocity](results/phase1_velocity.png)

### The laminate is direction dependent in bending, not in plane

From the ply data, the in-plane stiffness is the same in all directions (A11 = A22), but the bending
stiffness is not: D11 = 40.5, D22 = 27.6, D16 = D26 = 1.8 N m. The A0 mode depends on D, so thin-plate
theory predicts an A0 velocity about 10 % higher along the 0° fibres (plate x axis) than across them.
The S0 mode depends on A and should not depend on direction.

### A0 at 40 kHz

| Velocity shape | Median abs. residual (inliers) | Outliers of 66 | v(0°) | v(90°) |
|---|---|---|---|---|
| isotropic | 6.8 µs | 13 | 1179 m/s | 1179 m/s |
| laminate | 4.6 µs | 18 | 1312 m/s | 1192 m/s |
| laminate, ±45° mirrored | 2.3 µs | 21 | 1339 m/s | 1217 m/s |

Peak estimate, median over the 60 baselines. The random spread over baselines is 0.08 µs.

- Along the rows (0°, 30 pairs from 8 to 40 cm) the isotropic model leaves residuals that depend on
  the distance, from +5 µs at 8 cm to -20 µs at 32 cm. The laminate model with the mirrored ±45°
  directions removes this trend (residuals below 3 µs at 8, 24 and 32 cm and 5-7 µs at 16 cm),
  although its shape is not fitted. The
  mirrored version fits better than the unmirrored one, so the ±45° directions of the layup are
  probably mirrored relative to the x axis used in the code.
- Six pairs along the rows give arrival times 65-85 µs too late: T1-T6, T3-T6, T4-T6, T7-T9, T7-T10 and
  T7-T12. All of them involve T6 or T7. Along the rows the edge reflection arrives 0.4-2 cm of path
  after the direct wave, so the two overlap. In these pairs the peak estimate locks onto a later part
  of the overlapping packet.
- The longest diagonal pairs (48-54° and 118-132°, 50-60 cm) arrive later than thin-plate theory
  predicts. The 70-110° pairs fit both models.
- No pair covers the directions 1-47° and 133-179°.

The onset estimate is less affected by late overlap (7 outliers) but does not separate the models
(4.8 µs isotropic, 5.0 µs laminate). The phase estimate behaves like the peak estimate.

### S0 at 200-260 kHz

At 200-260 kHz the stack finds S0 (about 5000-5500 m/s) instead of A0. These arrival times are very
clean: with the onset estimate at 240 kHz, an isotropic model leaves 0.35 µs median residual and no
outlier, against 1.3 µs for the laminate shape. This agrees with A11 = A22: S0 does not depend on
direction in this layup.

### 60-180 kHz

Between 60 and 180 kHz the slant stack does not find a clear A0 line (stack maxima between 900 and
2900 m/s, offsets at the edge of the search range). A0 and S0 overlap in time there and A0 is weaker.
These frequencies need windows from a dispersion model and are not used yet.

## Correction of an earlier statement

Before Phase 0 I wrote that at 40 kHz any anisotropy is hidden below the picking error. That came from
a picker that took the global maximum and from angles folded onto 0-90°. With the window from the slant
stack and signed angles, the direction dependence of A0 at 40 kHz is clear, about 10 %, and agrees with
laminate theory.

## Consequences for Phase 2

1. A0 at 40 kHz is the main case. Thin-plate theory already gives the right shape over most angles.
   M1 (laminate theory, not fitted) and M2 (fitted D_ij) should start from the mirrored orientation and
   test both.
2. The arrival-time model needs an outlier component: about 10-30 % of the pairs are affected by
   overlap with edge reflections. A plain Gaussian likelihood would be pulled by them.
3. Thin-plate theory overestimates the absolute A0 velocity (it gives 1700-1900 m/s instead of about
   1200 m/s), and the long diagonals deviate from it. Mindlin plate theory and the difference between
   the direction of the wave front and of the energy flow are the next physics steps, and the place
   where a PINN residual could be tested against them.
4. S0 at 200-260 kHz is an alternative channel for the TOF map: isotropic, with arrival times to about
   0.4 µs and a wavelength of 2-2.5 cm, similar to A0 at 40 kHz. Whether the bonded mass scatters S0
   enough is checked in Phase 3.
5. The random error over baselines (0.003-0.1 µs) is negligible. The uncertainty of the arrival times
   is systematic and has to be estimated from the model residuals, not from the repeat measurements.
