# 2. Field sizes (stage C)

Driver: `GPU=0 bash analysis/2_field_sizes/run.sh` (steps `subset mrf_gsf rule energy evaluator`). Needs `<scan>_fu_top75` from
`1_models`.

## C. Size protocol

**In the reply.** Fig. 1d–f and Methods "sRF models": RF centre (sparse noise at 100% contrast), preferred grating in a disk of the
MEI's size, size tuning at 100% and at the MEI's contrast, the slope rule (sRF_high, sRF_low), the suppression index SI and the two
groups (858 with a size-tuning peak, 471 without, 1 undefined), sizes of the MEI and the MEI + surround composites.

**Scripts.**

| Script | What |
|---|---|
| `run_mrf_gsf.sh` | the size protocol for one dataset, on a fresh copy of it (`<dataset>_mrf_gsf`); runs the seven scripts below |
| `sizes.py` (CPU) | equal-area diameters of MEI and composites; the dataset's MEI contrast |
| `rf_mapping.py` (GPU) | sparse-noise maps at 100% and at the MEI's contrast, Gaussian fit, MRF |
| `set_mei_centre.py` (CPU) | optional (`RF_CENTRE=mei`); not used by the reply's sets |
| `preferred_grating.py` (GPU) | preferred orientation, spatial frequency and phase |
| `size_tuning.py` (GPU) | size-tuning curves at both contrasts |
| `fit_size_tuning.py` (CPU) | DoG / RoG fits |
| `size_comparison.py` (CPU) | MEI and surround sizes against MRF and summation field |
| `summation_rule.py` (CPU) | `summation_rule.json`: slope rule (sRF_high, sRF_low) and SI per neuron |
| `energy_sizes.py` (CPU) | `energy_sizes.json`: 95%-energy, z-score and energy-hull sizes of MEI and composites |

Library: `src/fu2026_letter_reply/common/{rf,size_tuning,fits,hybrid,energy}.py`.

**Driver.** Per scan: `<scan>_fu_top75` → subset `_n150_slope` (seed 0) → `RF_CENTRE=sparse MEI_GRATING=scaled GRATING_WINDOW=mei
ST_PHASE=fixed run_mrf_gsf.sh mouse <scan>_fu_top75_n150_slope` → `summation_rule.py` → `energy_sizes.py` → the copy scored on the
evaluator, `<dataset>_seedsib`. The same protocol is called by `3_in_vivo` (closed-loop target neurons) and `6_macaque`.

**Outputs.** `results/mouse/<scan>_fu_top75_n150_slope[_mrf_gsf[_seedsib]]/`: records, `mei_contrast.json`, `size_tuning_fits.json`,
`size_comparison.json`, `summation_rule.json`, `energy_sizes.json`.

**Verified.** Re-run on all nine main sets: `size_tuning_fits.json` and `size_comparison.json` identical; `summation_rule.json` and
`energy_sizes.json` identical in every value (the current code writes a few more fields than the baseline files have:
`slope_step`, `*_hull85`). `subset_dataset.py --fresh` + `sizes.py` on 26865-5-17: identical. GPU scripts: not re-run.

**Note.** `summation_rule.json` also holds the fields of three other rules (fitted peak, 95% point, a hybrid of both). The reply uses
the slope rule only; the blanking and surround-alone scripts of `4_surround_controls` store results for all of them.
