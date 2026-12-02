# gs-06-dynamic-fc-and-state-fingerprinting

## Executive Summary

This benchmark evaluates the trade-off between **functional connectivity (FC) stability/fingerprinting** and **arousal state sensitivity** across four preprocessing regimes (`No_GSR`, `Mean_GSR`, `Lag_Adjusted_GSR`, and `Arousal_Preserving_Reg`) over an `S = 8` simulated subject cohort (`N = 40` parcels, `T = 240` time points per run across two runs with varying arousal amplitudes `0.70` and `0.95`) in Julia (`src/dynamic_fc_fingerprinting.jl`) and Python (`scripts/run_gs06_fingerprinting.py`).

`Arousal_Preserving_Reg` retains the highest arousal state variance (`arousal_state_r2 = 0.1565`, exceeding `No_GSR` at `0.1154`, `Mean_GSR` at `0.0142`, and `Lag_Adjusted_GSR` at `0.0141`) while keeping vascular leakage low (`vasc_leakage_r2 = 0.0190` vs. `0.1275` for `No_GSR` and `0.0157` for `Lag_Adjusted_GSR`). All methods reach `1.0000` fingerprinting accuracy in this synthetic setup, with Run 1–Run 2 FC stability peaking under `Mean_GSR` (`r = 0.9664`) and `Lag_Adjusted_GSR` (`r = 0.9602`), followed by `Arousal_Preserving_Reg` (`r = 0.9578`).

## Method & Verification

- **Julia multi-subject cohort & FC engine (`src/dynamic_fc_fingerprinting.jl`)**: Models subject-specific trait connectivity, state-modulated arousal across two runs, and lag-shifted vascular waves (`-1.8 s` to `+1.8 s`); computes Run 1–Run 2 fingerprinting accuracy, FC stability (`r`), arousal state `R2`, and vascular leakage `R2`.
- **Python runner & figure (`scripts/run_gs06_fingerprinting.py`)**: Writes `results/dynamic_fc_fingerprinting.csv` and renders `figures/gs06_tradeoff_summary.png`.
- **Verification gate (`tests/verify_gs06.py`)**: Checks that `Arousal_Preserving_Reg` beats `Mean_GSR` and `Lag_Adjusted_GSR` on arousal state `R2` while reducing vascular leakage below `No_GSR`.

## Summary Metrics

| Method | Fingerprint Acc | Run1-Run2 FC ($r$) | Arousal State ($R^2$) | Vascular Leakage ($R^2$) |
| :--- | :---: | :---: | :---: | :---: |
| `No_GSR` | 1.0000 | 0.9491 | 0.1154 | 0.1275 |
| `Mean_GSR` | 1.0000 | 0.9664 | 0.0142 | 0.0240 |
| `Lag_Adjusted_GSR` | 1.0000 | 0.9602 | 0.0141 | 0.0157 |
| `Arousal_Preserving_Reg` | 1.0000 | 0.9578 | 0.1565 | 0.0190 |

## Reproducibility

```bash
python3 scripts/run_gs06_fingerprinting.py
python3 tests/verify_gs06.py
```

![gs-06 Trade-Off Summary](figures/gs06_tradeoff_summary.png)
