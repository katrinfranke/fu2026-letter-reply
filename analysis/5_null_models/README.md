# 5. Null models and simulated neurons (stages L, M)

Driver: `GPU=0 bash analysis/5_null_models/run.sh [L] [M]`; `bash analysis/5_null_models/run.sh summaries` runs only the CPU
summaries over existing results. Everything is on scan 26865-5-17 (geometry, images, trial split).

## L. Null models A / B

**In the reply.** Fig. 1g and Methods "Null models": models trained on simulated neurons without a facilitatory surround (Model A:
Gabor filter; Model B: with divisive normalisation). Fu et al.'s surrounds facilitate them, surrounds re-optimised beyond sRF_low do
not; calibration of the slope rule (0.1%/deg); a stronger Model B as a robustness check.

**Scripts.**

| Script | What |
|---|---|
| `null_train.py` (GPU) | simulated responses and training of a null twin (and its held-out sibling, `--out-suffix sib`) |
| `null_pipeline.py` (GPU) | Fu et al.'s pipeline on the twin: stages `validate`, `protocol` |
| `null_reopt_slope.py` (GPU) | re-optimisation beyond sRF_low, facilitation and suppression (`--objective min`) |
| `null_calibrate_b.py`, `null_strongb_summary.py` | the stronger Model B (gauss_norm_x2): choice of its strength, summary |
| `null_threshold_sweep.py`, `null_vs_fu_slope.py` (CPU) | calibration of the slope rule |
| `../4_surround_controls/distance_profile.py` (GPU) | blanking profiles of the null models (`--no-fu --null ...`) |

Library: `src/fu2026_letter_reply/mouse/{ground_truth,null}.py`.

**Inputs.** Scan 26865-5-17 (Zenodo), trained null twins `models/null_fu/26865-5-17/<tag>[_sib]` (not public; the default is to load
them, training is a step of the driver), stage G's distance profiles and `surround_outside_gsf.json`.

**Outputs.** `results/mouse/null_reopt_slope[_sup].json`, `null_strongb_{choice,summary}.json`,
`distance_profile_null_slope_sib.json`, and the calibration files `null_calibrate_b.json`, `null_threshold_sweep.json`,
`null_vs_fu_slope.json`, `distance_profile_null_all[_sib].json`, `distance_profile_null_strongb_sib.json`.

**Verified.** `null_strongb_choice.json`, `null_strongb_summary.json`, `null_threshold_sweep.json`, `null_vs_fu_slope.json`: re-run,
byte-identical. GPU scripts: not re-run; the ground truth of one null model loads.

**Note.** `null_threshold_sweep.py` reads `null_size_fits.json`, and the calibration profiles read the dataset
`26865-5-17_fu_n150_mrf_gsf` (geometry only); no stage here builds either (read from the baseline).

## M. Simulated neurons with a patchy surround

**In the reply.** Fig. 1k and Methods "Simulated neurons with a patchy surround": simulated neurons that do have a facilitatory
surround of orientation patches (Model C″) or an orthogonal ring (Model C). Size tuning absorbs the surround into the summation
field, so little facilitation is left beyond sRF_low; the example neuron (646).

**Scripts.** `null_gt_surrounds.py` (optimised surrounds on the simulated neurons; gain choice), `null_gt_panel.py` (MRF, summation
fields and facilitation per model), `null_gt_mrf_scaled.py` (dot size scaled to the in vivo MRF), `null_gt_threshold.py`,
`null_gt_examples.py` (`--neuron 646 --tag _n646`), `null_gt_beyond3s.py` (facilitation beyond 3σ), `sim_neuron_wide_tuning.py`
(size tuning of the example neuron; CPU possible), `null_calibrate_c.py` (the scan of gains behind the choice of the ring's strength;
prints only, not part of the driver). All GPU unless stated.

**Inputs.** `models/null_fu/26865-5-17/{gauss,gauss_fac5}/ground_truth.npz` (filters, pool, ring),
`results/null_fu/26865-5-17/gauss_fac5/{null_pipeline.json,images.npz}`, `results/mouse/invivo_dots/26865-5-17.npz` (dot grid).

**Outputs.** `results/mouse/null_gt_panel.json`, `null_gt_beyond3s.{json,npz}`, `null_gt_examples_n646.{json,npz}`,
`sim_neuron_wide_tuning_n646.json`, `null_gt_threshold.json`, `null_gt_surrounds{,_patches,_ownmei}.json`.

**Verified.** `sim_neuron_wide_tuning.py` re-run on CPU: same amplitude and grating, curve equal within 2 × 10⁻⁷ (relative). The
rest: GPU, not re-run.
