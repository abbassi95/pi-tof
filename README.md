# pi-tof

Damage localisation with guided waves in composite plates, from the time of flight (TOF) of the waves
scattered at the damage. The velocity of the A0 wave depends on the propagation direction; it is
modelled with Mindlin plate theory, fitted to the arrival times of the direct waves, and compared with
a physics-informed neural network (PINN). The TOF map will be combined with RAPID-W and given an
uncertainty, and a report layer will describe the result in text.

This is work in progress. The experiments are in `experiments/`, one folder per phase, each with a
report (`PHASEn.md`).

| Phase | Content | Status |
|---|---|---|
| 0 | Diagnosis of RAPID-W and of the TOF method of the thesis | done |
| 1 | Arrival times of the direct waves | done |
| 2 | Direction-dependent velocity models (isotropic, Mindlin, Bayesian Mindlin fit, PINN) | done |
| 3 | Features of the waves scattered at the damage | planned |
| 4 | Probabilistic TOF map | planned |
| 5 | Fusion with RAPID-W | planned |
| 6 | Uncertainty and calibration | planned |
| 7 | Evaluation on all damage cases | planned |
| 8 | Report layer (retrieval and language model) | planned |

## Data

Open Guided Waves (OGW) dataset 1 (Open Source), CFRP plate with 12 transducers, healthy baselines and 28 damage
positions. The code expects the arrays prepared by RAPID-W; pass the folder with `--data-dir` or set
`RAPIDW_DATA_DIR`.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e .
```

This installs [RAPID-W](https://github.com/abbassi95/RAPID-W), which is used for data loading, the
transducer geometry and as the baseline method. For a local copy of RAPID-W, install it first with
`pip install -e ..\RAPID-W`.

## Related work

- A. Abbassi, RAPID-W: weighted correction of the RAPID algorithm, EWSHM 2024.
- A. Abbassi, doctoral thesis, 2025 (TOF localisation with a constant velocity).

## License

MIT, see `LICENSE`.
