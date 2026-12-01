# 6. Macaque model (stages O–T)

Driver: `GPU=0 bash analysis/6_macaque/run.sh [O] [P] [Q] [R] [S] [T]` (default: all), with the environment `.venv-macaque`.
`EXTRACT=1` adds the lab-only database step of T. `bash analysis/6_macaque/run.sh checks` re-runs the CPU steps against the baseline
(about 40 min; needs `FU26_BASELINE`). It writes all steps into one folder, so later steps read the earlier steps' re-computed files
instead of the baseline's: the floor-set records it re-creates lack the size tuning of stage P (GPU), which changes the grating
columns of `reopt_specificity_macaque_floor.json`, and `supp_candidates_search.json` picks up the CPU re-scoring. Run alone against
the baseline, both scripts reproduce the stored files (below).

The model is Fu et al.'s model of macaque V1 (their Fig. 4; `third_party/fu_v1_twin`, weights included). Two sets of neurons are
used: the slope set `fu2026_v1_slope_mrf_gsf` and the floor set `fu2026_v1_floor_mrf_gsf` (preferred gratings restricted to at least
one cycle per MEI window), selected with `MACAQUE_DS` / `MACAQUE_TAG` (`src/fu2026_letter_reply/macaque/sets.py`). The outputs of
these stages are read by the release exporter (`release/export_macaque.py`); Fig. 1j, Fig. S1 and the macaque numbers read the data
release only.

## O. Front end

**In the reply.** Methods "Macaque model": the 252 well-predicted neurons of the model, run through the published pipeline (dot-map
RF, preferred grating, size tuning, MEI, mask, facilitatory and suppressive surrounds).

**Scripts.** `run_published.py` (GPU; `CHUNK=i/k` splits it over workers; it has no `--help`), `make_records.py` (CPU).

**Inputs.** The model (`third_party/fu_v1_twin`), `third_party/center-surround`; `frontend/posthoc_c1.7876/` (size tuning at 100%
contrast; read as data, no script here makes it).

**Outputs.** `results/macaque/fu2026_v1/frontend/`, `results/macaque/fu2026_v1/records/`.

**Verified.** `make_records.py` re-run on the baseline front end (252 records): arrays identical, fields equal within 10⁻⁶ except
the RF fit of the 10 neurons whose fit failed; nothing downstream reads those (stage P recomputes the RF). The baseline records
hold further fields that the later stages added.

## P. Sizes and the spatial-frequency floor

**In the reply.** Fig. 1j, Fig. S1: sRF_high, sRF_low (slope rule, 5%/deg), SI, blanking profiles, preferred gratings of at least one
cycle per MEI window (the floor set).

**Scripts.** `check_preferred_orientation.py`, `test_grating_screen_variants.py` (GPU, about 15 min), `set_floor_grating.py`,
`check_floor_set.py`, `distance_profile_macaque.py` (GPU), and the size protocol of `../2_field_sizes/` (`run_mrf_gsf.sh`,
`energy_sizes.py`) with the blanking, surround-alone and grating scripts of `../4_surround_controls/`.

**Driver.** `subset_dataset.py fu2026_v1 → fu2026_v1_slope` (all 252), `run_mrf_gsf.sh macaque` with `GRATING_WINDOW=mei
ST_PHASE=fixed MEI_GRATING=scaled RF_CENTRE=sparse`, rules, energy sizes, blanking, surround alone, grating controls, orientation
content, distance profile; then for the floor set the two checks, `set_floor_grating.py`, size tuning, fits and comparison with
`--grating record --phase fixed`, `check_floor_set.py`, energy sizes, distance profile.

**Outputs.** `results/macaque/fu2026_v1_slope_mrf_gsf/*`, `check_preferred_orientation.json`, `test_grating_screen_variants.json`,
`fu2026_v1_floor_mrf_gsf/*`, `distance_profile_macaque_slope[_floor].json`.

**Verified.** `check_preferred_orientation.json`: re-run, byte-identical. `set_floor_grating.py`: byte-identical `excluded.json`,
identical gratings in all 237 records with one. `check_floor_set.py` on the baseline floor set: 233 neurons, maximum deviation 0.
`test_grating_screen_variants.py`, `distance_profile_macaque.py`: GPU, not re-run.

## Q. Slope rate and the macaque null models

**In the reply.** Methods "sRF models": the macaque slope rate of 5%/deg, calibrated on simulated neurons; Fig. S1d: surrounds
re-optimised beyond sRF_low on null models A and B, scored on the simulated neurons (as Fig. 1g for the mouse).

**Scripts.** `null_sessions.py` (GPU), `null_train.sh` (training; needs the lab's recordings and the training code),
`null_pipeline.py` (GPU; stages `validate`, `protocol`), `null_reopt_macaque.py` (GPU), `slope_rate_calibration.py` (CPU),
`numpy_shim/` (numpy 2 compatibility for the trainer).

**Driver.** Per model `null_pipeline.py --stage validate`, `--stage protocol`; then `slope_rate_calibration.py`,
`null_reopt_macaque.py --tags model_a model_b`. By default the null models load their existing weights; `NEW_SESSIONS=1 TRAIN=1` adds
`null_sessions.py` and `null_train.sh`.

**Inputs.** `models/null_macaque/<tag>/{ground_truth.npz,trained/v1/convnext}` (not public).

**Outputs.** `results/null_macaque/<tag>/{null_pipeline.json,images.npz,reopt_slope.json,reopt_slope.npz}`,
`slope_rate_calibration.json`. Synthetic trials go to `results/macaque_null/<tag>/experiment/`; the links the trainer reads are made
under `$FU26_LINK_ROOT` (default `~/.cache/fu2026_letter_reply/macaque_null`).

**Verified.** `slope_rate_calibration.json`: re-run, byte-identical. Null models A / B and their simulated neurons: loaded on CPU and
the stored re-optimised stimuli (12 neurons × 5 images) re-scored; changes agree with `reopt_slope.json` within 4 × 10⁻⁴ percentage
points (`tests/macaque/test_null_twins.py`). The GPU scripts and the training: not re-run.

## R. Second model (evaluator)

**In the reply.** Methods: the held-out evaluator of the macaque, the same architecture retrained on the recordings with five new
seeds; every stimulus is scored on it as well as on the model it was optimised on.

**Scripts.** `train_v1_real.sh` (training; needs the lab's recordings), `validate_macaque_seeds.py` (GPU). The evaluator is used
through `MacaqueTwin(role="seedsib")` (`src/fu2026_letter_reply/macaque/twin.py`).

**Driver.** (`TRAIN=1`: `train_v1_real.sh convnext 11,12,13,14,15`), `validate_macaque_seeds.py`, then the slope set's stimuli scored
on the evaluator (`<set>_seedsib`): blanking, surround alone, grating controls, orientation content, distance profile `--twin seedsib`.

**Outputs.** `models/macaque_seedsib/{trained,ensemble,members,validation.json}`, `results/macaque/fu2026_v1_slope_mrf_gsf_seedsib/*`,
`distance_profile_macaque_slope_seedsib.json`. Experiment links under `$MACAQUE_REAL_EXPERIMENT` (default
`~/.cache/fu2026_letter_reply/macaque_real`).

**Verified.** GPU and lab recordings: not re-run.

## S. Re-optimisation beyond sRF_low, specificity

**In the reply.** Fig. 1j, Fig. S1: surrounds re-optimised outside the MEI mask and the sRF_low disk keep their facilitation (floor
set), compared with control stimuli of matched contrast in the same region.

**Scripts.** `reopt_outside_srf_macaque.py` (GPU), `reopt_outside_srf_macaque_score.py` (scores the stored stimuli on the evaluator; CPU
possible), `reopt_specificity_macaque.py` (CPU possible), `surround_specificity.py` (GPU).

**Outputs.** `results/macaque/reopt_outside_srf_macaque_floor{,_seedsib}.{json,npz}`, `reopt_specificity_macaque_floor.json`,
`fu2026_v1_slope_mrf_gsf_seedsib/surround_specificity_slope.json`.

**Verified.** `reopt_outside_srf_macaque_score.py --device cpu` on the stored stimuli (228 neurons): the part of the published
model identical, evaluator scores within 0.021 percentage points of the baseline (CPU against the original GPU run).
`reopt_specificity_macaque.py --device cpu` on the baseline inputs (228 neurons): every value within 0.021 percentage points.
`reopt_outside_srf_macaque.py`, `surround_specificity.py`: GPU, not re-run.

## T. Outpaintings of Fu et al. and the Gabor comparison

**In the reply.** Fig. 1j (a Gabor fitted to the MEI, with its own optimised surround) and Fig. S1f (Fu et al.'s own full-field
outpaintings, presented as in their paper, on both models); the searches behind the choice of example neurons.

**Scripts.** `../lab_extraction/fetch_fu_fullfield_outpaintings.py` (lab only), `match_fu_outpaintings.py`,
`supp_k_outpaint_scores.py` (GPU), `k_ortho_candidates.py`, `k_gabor_comparison.py`, `supp_candidates_search.py`,
`merge_supp_f_scores.py`; library `src/fu2026_letter_reply/macaque/outpaint.py`.

**Driver.** `match_fu_outpaintings.py`, `k_ortho_candidates.py` (slope set), `k_gabor_comparison.py --twin` (slope set) and `--twin
--centre gabor --neurons n003 n185 n089 --tag _gaborcentre` (floor set), `supp_k_outpaint_scores.py`, `supp_candidates_search.py`
(floor set), `supp_k_outpaint_scores.py --out supp_f_candidate_scores[2] --units ...`, `merge_supp_f_scores.py`.

**Inputs.** `data/fu_original/outpaint_full_*.npz`, `outpaint_group{262,259}.npz`, the scans' `<scan>_cnn.npz` (not public); records
and results of the two sets.

**Outputs.** `results/shared/fu_outpaint_match.json`, `results/macaque/{k_ortho_candidates,supp_candidates_search,
supp_k_outpaint_scores,supp_f_candidate_scores,supp_f_candidate_scores2,supp_f_candidates_merged_20261130}.json`,
`k_gabor_comparison{,_gaborcentre}.{json,npz}`. In the data release: `tables/macaque_outpaint_scores.csv`,
`tables/macaque_outpaint.csv`, `arrays/macaque_outpaint.h5`.

**Verified.** `k_ortho_candidates.json`, `fu_outpaint_match.json`, and `supp_candidates_search.json` on the baseline inputs: re-run,
byte-identical. The merged scores: equal as JSON. `k_gabor_comparison.json` (slope set) and `k_gabor_comparison_gaborcentre.json`
(floor set) re-run on CPU: all values within 0.01 in absolute terms (CPU against the original GPU run). `supp_k_outpaint_scores.py`: GPU, not re-run; the extraction: not
run.

**Note.** The unit lists for the candidate scores are taken from the stored score files.
