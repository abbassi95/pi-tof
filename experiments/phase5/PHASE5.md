# Phase 5: particle filter on the TOF score

OGW 1, 40 kHz, 28 damage positions, 36 paths. Run with

```powershell
$env:RAPIDW_DATA_DIR = "D:\path\to\arrays"
$env:PYTHONPATH = "experiments/phase5"
python experiments/phase5/healthy_z.py
python experiments/phase5/diagnosis.py
python experiments/phase5/run_pf.py --ref mean
python experiments/phase5/run_pf.py --ref mean --free-velocity
python experiments/phase5/run_pf.py --bumps keep
python experiments/phase5/plot_phase5.py
```

It needs the Phase 3 results (`echo_snr_obs.npz`, velocity models of the refit) and the Phase 4 module.
Each `run_pf.py` call writes `results/pf_<ref>_w<edge weight>_<fixed|free>.json`.

## What limits the localisation

The Phase 4 map has a mean error of 5.9 cm. Before building a new search, `diagnosis.py` checks which of
two causes limits it: the velocity, or the choice of the echo in z(t). For every path the three highest
local maxima of z after the direct wave (z >= 2) are taken as candidate echo times. A point on the grid
is scored by how many paths have a candidate near its predicted echo time (Gaussian tolerance 15 us).
The damage positions are used only to build two oracle cases. Mean errors with M0:

| Case | Mean error | Median error |
|---|---|---|
| all candidates, M0 velocity | 17.7 cm | 16.7 cm |
| best velocity scale per damage (oracle) | 7.6 cm | 4.9 cm |
| correct candidate per path (oracle) | 1.8 cm | 1.5 cm |
| both | 1.2 cm | 1.1 cm |

Only 19 % of the paths have a candidate within 20 us of the true echo time. With the right peak on every
path the localisation would be very good even with the isotropic velocity, so the choice of the echo, not
the velocity, is the main limit. M2 and M3 give the same picture (oracle peaks 3.5 and 2.8 cm). Picking
peaks is therefore avoided: the filter scores the whole trace z(t) at the predicted times.

## Method

Healthy reference. `healthy_z.py` computes z(t) for each of the 60 healthy baselines with the same
OBS rule and a leave-one-out noise floor (the other 59 baselines). The damaged z it computes agrees with
the Phase 3 file to 1.8e-6.

Score. For a hypothesis (position x, optionally a velocity curve) the score is the sum over the 36
paths of log(1 + z~) at the predicted arrival times, where z~ is z smoothed in time with a Gaussian of
width sigma. The predicted times are the direct scatter A -> x -> S and the 8 single reflections at the
plate edges (image sources), the latter weighted by w_edge. The healthy reference is either subtracted
(mean of the 60 healthy traces at the same path and time, "mean") or used as a z-score ("zscore").

Filter. 4000 particles start uniformly on the plate. The time width sigma is reduced in five stages
(60, 40, 25, 15 and 10 us). In each stage the inverse temperature is raised until the effective sample
size drops to N/2 (found by bisection), the particles are resampled and then moved by 4 Metropolis
steps. The estimate is the median of the final cloud, and its spread is the square root of the trace of
the covariance.

Velocity. By default the isotropic M0 fit of the Phase 3 refit is used (1166 m/s, t0 = -7.4 us). With
`--free-velocity` every particle also carries a velocity curve v(phi) = v0 exp(c0) (1 + c1 cos 2phi +
c2 sin 2phi + c3 cos 4phi + c4 sin 4phi) with prior SDs 0.04, 0.03, 0.03, 0.02 and 0.02.

## Results

| Healthy reference | Velocity | Mean | Median | Within 3 cm | Corr(spread, error) |
|---|---|---|---|---|---|
| mean | fixed | 4.17 cm | 3.80 cm | 7 | 0.06 |
| mean | free | 4.00 cm | 3.19 cm | 14 | 0.67 |
| z-score | fixed | 4.62 cm | 3.81 cm | 7 | 0.36 |
| z-score | free | 4.74 cm | 4.04 cm | 8 | 0.14 |
| none | free | 4.09 cm | 3.37 cm | 13 | 0.60 |

All rows use w_edge = 0.25. This weight was chosen after a first run without edge reflections
(mean 7.0 cm against 4.2 cm), so the rows are slightly optimistic. The filter with the healthy mean and
the fixed velocity is the Phase 5 result: 4.2 cm against 5.9 cm for the Phase 4 map and the thesis
method.

![Phase 5 results](results/phase5_results.png)

### Free velocity

With a free velocity curve the filter settles on velocities about 6 % above the M0 fit (median scale
1.065). This is not a property of the plate. At the true damage positions, the score prefers a scale of
about 1.075 when the echo window starts at the direct wave, 1.02 when it starts 50 us later, and 0.90
when it starts 100 us later, while the echo peaks themselves agree with a scale of 1.00
(`results/phase5_velocity_bias.png`). The preferred velocity comes from the leftover of the direct wave
at the start of the window and from the window boundary. The free velocity is therefore not used, and
its lower median error is not counted as a gain.

### Bump score

A score that only rewards hitting a separate local maximum of z (`bumps.py`, weight = prominence of the
bump) removes the velocity bias but localises badly: 13.9 cm (median 9.1 cm) when the direct-wave bump
is kept and 16.4 cm when it is weakened. The useful part of z(t) is mostly the raised level right after
the direct wave on paths that pass close to the damage, the principle of RAPID, and not separate echo
peaks.

![Bump scores](results/phase5_bump_maps.png)

## Consequences for Phase 6

1. The filter uses the fixed M0 velocity and the healthy mean as reference.
2. Since the position information of the TOF score sits right after the direct wave, as for RAPID-W,
   the two methods measure related things in different ways. Phase 6 combines them.
3. The spread of the cloud with the fixed velocity does not predict the error (correlation 0.06).

## Files

- `common.py`: loading of z, candidate peaks, consistency score, grid search.
- `diagnosis.py`: the oracle diagnosis above (`results/diagnosis.json`).
- `healthy_z.py`: healthy z traces (`results/healthy_z_obs.npz`, not in the repository).
- `particle_filter.py`: score, tempering, moves.
- `bumps.py`: bump detection and the bump score.
- `run_pf.py`: runs the filter on all damages for one setting.
- `plot_phase5.py`: `phase5_how_it_works.png`, `phase5_results.png`, `phase5_velocity_bias.png`,
  `phase5_bump_maps.png`.
