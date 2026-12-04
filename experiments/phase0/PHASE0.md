# Phase 0: diagnosis of RAPID-W and of the thesis TOF method

OGW 1 (23 °C), 40 kHz, all 28 damage positions, damage coordinates from thesis Table 5.2.
Run with

```powershell
$env:PYTHONPATH = "src"
python experiments/phase0/phase0_diagnosis.py --data-dir D:\path\to\arrays
python experiments/phase0/plot_phase0.py
```

All numbers below are in `results/summary.json`. No damage label is used by any method; the labels are
only used to compute the errors.

## Methods compared

- RAPID-W with β = 1.009, c = 1, Pearson SDC, for each of the 60 baselines.
- TOF, thesis time base: the thesis method (Eq. 6.4-6.16): residual = damaged minus baseline,
  zero-centred with a moving window, convolved with the 5-cycle excitation, TOF at the maximum of the
  convolution, ellipse band |d_APS - v TOF| ≤ ψ with v = 1220.6 m/s and ψ = 2 cm, bands summed over the 36
  paths. Time is counted as in the thesis code, from the first sample of the cropped array.
- TOF, corrected time base: the same, but the TOF is the time of the packet centre minus the centre
  of the excitation (62.5 µs at 40 kHz), i.e. the travel time. The thesis convention instead subtracts
  the crop offset (30.4 µs), so every thesis TOF is about 32 µs too long, which is about 3.9 cm of path
  length at 1221 m/s. That the excitation starts at t = 0 in the raw signals was checked on the direct
  waves of the healthy data (offset 0.4 µs).

## Results

Mean over 28 damages and 60 baselines (same baseline for all methods):

| Method | Mean error | Median error | Mean x error | Mean y error | Range of the mean over baselines |
|---|---|---|---|---|---|
| RAPID-W | 10.27 cm | 9.06 cm | 2.34 cm | 9.19 cm | 8.86 to 12.22 cm |
| TOF, thesis time base | 9.49 cm | 6.71 cm | 3.14 cm | 8.45 cm | 7.87 to 10.74 cm |
| TOF, corrected time base | 5.63 cm | 4.24 cm | 2.15 cm | 4.85 cm | 4.25 to 6.54 cm |
| x from RAPID-W, y from TOF (corrected) | 6.03 cm | 4.12 cm | 2.34 cm | 4.85 cm | 4.99 to 7.30 cm |
| x from TOF, y from RAPID-W | 10.10 cm | 8.00 cm | 2.15 cm | 9.19 cm | 8.78 to 11.34 cm |

![Phase 0 errors](results/phase0_errors.png)

### Reproduction of the thesis

The thesis reports 10.19 cm (Table 6.1, saved per damage in
`tof_distance.npy`). The reimplementation gives 7.87 cm with baseline 10, the baseline used in the
thesis code, and a median of 9.55 cm over the 60 baselines. The per-damage pattern agrees: small errors
for D1-D12 and D25-D28, large errors for D13-D20. The remaining difference comes from details that the
thesis code changed between versions (downsampling by 29 instead of 20, length of the analysed window,
damage coordinates, choice of the excitation variants).

### RAPID-W errs mainly in y

The y error is four times the x error (9.19 against 2.34 cm). It is
largest at the upper edge (D1-D4: 20.8 cm) and for D21-D24 (13.0 cm). At the lower edge (D25-D28)
RAPID-W is nearly exact (0.9 cm).

### RAPID-W is either right or far off

Per damage, the median RAPID-W error is 0-3 cm for 12 of the 28
damages and 15-34 cm for 9 of them. The TOF errors are more even: 2-11 cm for most damages, with D17
(22 cm) as the main outlier. In 48 % of the cases RAPID-W is better than TOF.

### The axis split does not help

Taking x from RAPID-W and y from TOF (6.03 cm) is worse than TOF alone
(5.63 cm), because TOF is also slightly better in x on average. RAPID-W is better in x for D1-D8 and
D21-D28 and much worse for D17-D20. Which method is better therefore depends on the position, not on
the axis.

### There is room for a fusion

Choosing the better of the two methods per case would give 3.55 cm,
and the better of the two per coordinate 3.05 cm. The plain mean of both estimates gives 6.52 cm. A
fusion has to decide, from the maps alone, when RAPID-W can be trusted.

### The TOF method depends on the velocity

With baseline 10 and the corrected time base, v = 1221 m/s
gives 5.87 cm and v = 1160 m/s (the direct-wave fit from the earlier check) gives 7.66 cm. A 5 %
change in velocity changes the mean error by 1.8 cm.

### The damage echo is weak and many TOF picks are wrong

- The residual energy (damaged minus baseline) is a median of 2.5 dB above the residual between two
  healthy baselines of the same measurement block, 3.4 dB for paths that pass within 5 cm of excess path
  length of the damage and 1.6 dB for the others.
- Only 16 % of the far paths exceed the 95th percentile of the healthy residual.
- Compared with the expected echo time (isotropic, 1160 m/s), 27 % of the picked TOFs lie within 20 µs
  and 63 % within 50 µs. 10 % are more than 50 µs early, which points to changes of the direct wave being
  picked instead of the echo.

## Consequences for the plan

1. The gate of Phase 0 is passed, with a correction. TOF is better than RAPID-W in y overall and in
   most groups, so time of flight is worth developing. But the fusion cannot be a split by axis; it has
   to weight the methods by position, as planned in Phase 5 (product of the maps and trust matrices).
   A plausible rule to test: TOF finds the region, RAPID-W refines the position inside it when the two
   maps agree.
2. The corrected time base is the largest single improvement found so far (9.49 to 5.63 cm). It needs
   no new model and should be the TOF reference from now on, instead of the thesis convention.
3. Velocity matters (Phases 1 and 2). The 1.8 cm difference between 1160 and 1221 m/s is larger than any
   effect of anisotropy expected at 40 kHz on this layup.
4. Picking a single maximum per path is fragile (27 % within 20 µs). The Gaussian kernel over the whole
   envelope and the normalisation by the healthy residual (Phases 3 and 4) address exactly this.
5. All differences must be reported over the 60 baselines. A single baseline can move the mean by up to
   3.4 cm (RAPID-W) or 2.3 cm (TOF).

## Files

- `phase0_diagnosis.py`: all computations; writes `results/summary.json` and the `.npz` files.
- `plot_phase0.py`: the figure above.
- `results/same_baseline_predictions.npz`: predicted positions of every method for all 60 baselines.
- `results/tof_results.npz`, `results/echo_strength.npz`, `results/rapid_predictions.npz`: intermediate
  results (TOF per path, expected TOF, echo strength in dB, RAPID/RAPID-W for 7 values of β).
