# Stages O–T: macaque

> Reading note: this is the record of how each stage was carried over from the working repository (not public) and checked. "Baseline" = the results of the original run (`FU26_BASELINE`); "re-run, byte-identical" = the script here, run on the same inputs, wrote the same file. Lab paths and DataJoint steps apply to the lab only.

Ported from the working repository in the same way as the mouse stages (scripts copied nearly unchanged; the computations do not change).
Driver `run/macaque.sh` (`.venv-macaque`). No GPU step was re-run, `~/.dj_env` is absent (DataJoint scripts: imports and `--help`
only). Every CPU step that works on existing data was re-run into
`FU26_ROOT=<scratch>/checks/<stage>` (with `FU26_BASELINE` = the original results tree) and compared
with the baseline file.

New in the library: `src/fu2026_letter_reply/macaque/sets.py` — `DS` / `TAG` (env `MACAQUE_DS`, `MACAQUE_TAG`), `ds_path`, `load`,
`to_img`, `PX0`, moved out of the draft-figure script `reply_figure3_macaque.py`, which the original pipeline scripts imported
(`import reply_figure3_macaque as M3`). Reads go through `paths.inputs`. The stage outputs below are read by the pipeline and by the
release exporter (`release/export_macaque.py`) only: Fig. 1j, Fig. S1 and the macaque numbers read the data release
(`release_macaque.py`; `regression/release_check.py` fails if they open any stage output).

Known gaps, decided with the plan's "check before porting": the zone steps of the original driver (`shared/surround_zones.py`,
`zone_summary.py`) and `surround_specificity.py` are **not ported**; nothing in the figure or `numbers.py` reads their output (it
only enters the per-neuron table of the original `final_summary.py`, as noted in `docs/stages_A-C_G-K.md` for the mouse).

## O. Front end

**Letter.** Methods "Macaque model": the 252 well-predicted neurons (r > 0.75) of Fu et al.'s V1 twin, run through the published
pipeline (dot-map RF, preferred grating, size tuning, MEI, mask, facilitatory / suppressive surrounds).

**Scripts.** `pipeline/macaque/run_published.py` (GPU; `CHUNK=i/k` splits it over workers; module-level script as before, so it has no
`--help`; imports checked), `pipeline/macaque/make_records.py` (CPU).

**Driver.** `bash run/macaque.sh O`: `CHUNK=i/4 run_published.py 252 0` ×4 in parallel, then `make_records.py`.

**Inputs.** The shipped twin (`third_party/fu_v1_twin`), `third_party/center-surround`; `frontend/stage1_all252.npz` (read
through `inputs` when present, else recomputed) and `frontend/posthoc_c1.7876/` (the 100 % curves, made by the original's
`posthoc_contrast.py`, which is not ported — read as data).

**Outputs.** `macaque/fu2026_v1/frontend/`, `macaque/fu2026_v1/records/`.

**Check.** `make_records.py` re-run on the baseline front end (252 records, 3 s): all fields equal to the baseline within 1e-6; the
10 neurons whose RF fit failed (`rf.good` False, inf / > 1 fit error) differ in the fit's noise, and `rf` has the three extra keys
of the newer `common/rf.py` (`sigma_x_px`, `sigma_y_px`, `rho`; the baseline has `diameter_sd`). Arrays identical. Nothing downstream
reads the differing fields (the letter's sets recompute the RF in stage P).

**Cut.** Nothing in the code (the docstring now says where the 100 % curves come from).

## P. Sizes and the SF floor

**Letter.** Fig. 1j, Fig. S1: sRF_high, sRF_low (slope rule, 5 %/deg), SI, blanking profiles, preferred gratings with SF ≥ 1 cycle
per MEI window ("floor").

**Scripts.** `pipeline/macaque/{check_preferred_orientation,test_grating_screen_variants,set_floor_grating,check_floor_set,
distance_profile_macaque}.py` (+ the shared chain `pipeline/shared/run_mrf_gsf.sh`, `energy_sizes`, `surround_outside_gsf`, ...
ported in stages A–C).

**Driver.** `bash run/macaque.sh P` — `subset_dataset.py fu2026_v1 -> fu2026_v1_slope` (all 252, seed 0), `run_mrf_gsf.sh macaque`
with `GRATING_WINDOW=mei ST_PHASE=fixed MEI_GRATING=scaled RF_CENTRE=sparse`, rules, energy sizes, blanking (as optimised, rescaled),
surround alone, grating controls, orientation content, distance profile (slope field); then for the floor set the two motivating
checks, `set_floor_grating.py`, size tuning / fits / comparison with `--grating record --phase fixed`, `check_floor_set.py`, energy
sizes, distance profile `_floor` (original `run_macaque_slope.sh` and `run_macaque_floor.sh`).

**Outputs.** `macaque/fu2026_v1_slope_mrf_gsf/*`, `macaque/check_preferred_orientation.json`,
`macaque/test_grating_screen_variants.json`, `macaque/fu2026_v1_floor_mrf_gsf/*`, `macaque/distance_profile_macaque_slope[_floor].json`.

**Checks.**

| Output | Check |
|---|---|
| `check_preferred_orientation.json` | re-run (13 s), byte-identical |
| `fu2026_v1_floor_mrf_gsf/excluded.json`, records' `grating`, `grating_unfloored` | `set_floor_grating.py` re-run: byte-identical `excluded.json` (n079, n105, n317, n334 + the neuron without a field), identical gratings in all 237 records with one; gratings changed in **119** records (the "119 of 233" of plan §5: 116 of them among the 233 with fields) |
| `check_floor_set.py` on the baseline floor set | 233 neurons, max deviation 0 |
| `test_grating_screen_variants.py`, `distance_profile_macaque.py` | GPU: `--help` and imports |

**Cut.** `distance_profile_macaque.figure()` (diagnostic figure of the original, also drew the Letter's Models A / B / C from
`letter_distance_profile.json`, not ported); the candidate printout at the end of `check_preferred_orientation.py` (read the draft
file `supp_a_candidates.json`). The json outputs are unchanged.

**Open.** `test_grating_screen_variants.json` (read by `check_floor_set.py`) is produced on the GPU only; `run/macaque.sh` re-runs it
as the original did (about 15 min).

## Q. Slope rate (5 %/deg) and the macaque null models

**Letter.** Methods "sRF models": the macaque slope rate 5 %/deg, calibrated on the simulated neurons (Model A truth 5.5 %/deg,
Model B 6.5 %/deg); Fig. S1d: surrounds re-optimised beyond sRF_low on null twins A and B, scored on the simulated neuron (as Fig. 1g
for the mouse).

**Scripts.** `pipeline/macaque/null_sessions.py` (GPU), `null_train.sh` (training recipe, `--help` only, needs the lab's experiment
folder), `null_pipeline.py` (GPU; stages `validate`, `protocol`), `null_reopt_macaque.py` (GPU, **new in this pass**: ported from
the original's `afc2a3f`), `pipeline/shared/slope_rate_calibration.py` (CPU), `pipeline/macaque/numpy_shim/` (numpy 2.4 shim for the
trainer). New in the library: `macaque.twin.stage_members` (see below).

**Driver.** `bash run/macaque.sh Q` — per model `null_pipeline.py --stage validate`, `--stage protocol` (`NEW_SESSIONS=1`,
`TRAIN=1` add `null_sessions.py` / `null_train.sh`), then `slope_rate_calibration.py`, `null_reopt_macaque.py --tags model_a model_b`.

**Decision: the null twins load their existing weights only**; training is ported, smoke-tested with `--help`.
The stored weights are `member_<k>.pth.tar`, the installed dualneuron (969b823) wants `v1_convnext_<k>.pth.tar`; `stage_members`
links the former under the latter's names in a temporary directory (the trees under FU26_DATA are read-only). Trainings from here on
(`null_train.sh`) write the new names, which `stage_members` passes through.

**Inputs.** `models/null_macaque/<tag>/{ground_truth.npz,trained/v1/convnext}` (FU26_DATA; read per file), the real V1 recordings
(`monkey_color/v1_monkey_data/V1_export`, for `null_sessions.py` only).

**Outputs.** `null_macaque/<tag>/{null_pipeline.json,images.npz,reopt_slope.json,reopt_slope.npz}`, `slope_rate_calibration.json`.

**Checks.**

| Output | Check |
|---|---|
| `slope_rate_calibration.json` | re-run (CPU), byte-identical |
| null twins A / B, ground truths | loaded through the ported path on CPU; the stored `reopt_slope.npz` stimuli (12 neurons × 5 images) re-scored on twin and truth: changes agree with `reopt_slope.json` to 4 × 10⁻⁴ percentage points (CPU vs GPU float32); `tests/macaque/test_null_twins.py` |
| `null_sessions`, `null_pipeline`, `null_reopt_macaque` | GPU: `--help` and imports |
| `null_train.sh` | `--help` of the trainer through the script (paths set up under the checks root) |

**Cut.** `null_pipeline.py`: the stages `specificity` and `alone` (outputs `specificity_<rule>.json`, `surround_alone.json`; the letter
does not read them; their imports with them) — `--contrasts mei 100` is kept (only `alone` used the 100 % curve). The original
`null_summary.py`, `null_train.sh`'s dualneuron-blocks `PYTHONPATH` (an optional `DUALNEURON_BLOCKS` replaces it).
Paths: the synthetic trials go to `results/macaque_null/<tag>/experiment/...` and the ground truth to `models/null_macaque/<tag>/`
(the original wrote both under the project's `data/` and `models/`); the experiment links the trainer reads live in
`$FU26_LINK_ROOT` (default `~/.cache/fu2026_letter_reply/macaque_null`; the lab share has no symbolic links).

**Open.** `null_pipeline.json` in the baseline was last written by a protocol run with `--contrasts mei 100`; `reopt_slope`
reads only its MEI-contrast curve and RF, so the driver uses the default.

## R. Seed sibling

**Letter.** Methods: the held-out evaluator of the macaque ("seed sibling"): the shipped V1 architecture retrained on the real recordings
with seeds 11–15; every stimulus is scored on it as well as on the model it was optimised on (Fig. 1i, S1).

**Scripts.** `pipeline/macaque/train_v1_real.sh` (training; `bash -n` only), `pipeline/macaque/validate_macaque_seeds.py` (GPU; `--help`
and imports checked). The sibling is read through `MacaqueTwin(role="seedsib")` (`macaque/twin.py`).

**Driver.** `bash run/macaque.sh R` — (`TRAIN=1`: `train_v1_real.sh convnext 11,12,13,14,15` into `models/macaque_seedsib/trained`),
`validate_macaque_seeds.py` (builds `models/macaque_seedsib/{ensemble,members}` and `validation.json`), the gate, then the rescoring
of the slope set on the sibling (original `run_macaque_seedsib.sh`): `<set>_seedsib` by `subset_dataset.py` + the four dataset-level
json copies, blanking (as optimised, `--rescale`), surround alone, grating controls, orientation content, distance profile
`--twin seedsib`. (The original's last step, the 1x budget scored on the sibling, is not ported; see S.)

**Agreement with the shipped twin** (`validation.json`): median per-neuron correlation of the new members with the shipped members' average 0.947,
against 0.971 among the shipped members themselves; correlation of the ensemble to the repeat average 0.833 (shipped 0.842). The sibling is used as it is.

**Inputs / outputs.** Real recordings (lab share); `models/macaque_seedsib/{trained,ensemble,members,validation.json}`,
`macaque/fu2026_v1_slope_mrf_gsf_seedsib/*`, `macaque/distance_profile_macaque_slope_seedsib.json`.

**Changes.** Writes go to `models_out("macaque_seedsib")`, the trained members are read per file (`paths.models`); the shipped members
are the vendored `third_party/fu_v1_twin/v1_convnext_<k>.pth.tar` (the original linked `member_<k>` from the sibling clone), and the
one-member folders carry both namings; experiment links under `$MACAQUE_REAL_EXPERIMENT` (default `~/.cache/fu2026_letter_reply/
macaque_real`). `train_v1_real.sh` keeps the `convnext` recipe only (`convnext_full`, a control with the private
dualneuron-blocks branch `v1-full-frame`, is not used by the letter).

**Check.** Imports and `--help` only (GPU, lab recordings). The sibling's weights were checked when the twin was ported (outputs on a fixed random
input bit-identical to the original code).

## S. Re-optimisation beyond sRF_low, specificity

**Letter.** Fig. 1j / S1 (macaque): surrounds re-optimised outside the MEI mask and the sRF_low disk keep their facilitation (floor set,
slope field 5 %/deg), and control stimuli of matched contrast in the same region (specificity).

**Scripts.** `pipeline/macaque/reopt_outside_srf_macaque.py` (GPU; Luca's `create_surround` batched on the shipped twin),
`reopt_outside_srf_macaque_score.py` (scores the stored stimuli on the seed sibling; CPU possible), `reopt_specificity_macaque.py`
(CPU possible), `pipeline/shared/surround_specificity.py` (GPU; the sibling's slope-rule stimuli).

**Driver.** `bash run/macaque.sh S` — `surround_specificity.py ... _seedsib --rule slope`; on the floor set (`MACAQUE_DS=fu2026_v1_floor_mrf_gsf
MACAQUE_TAG=_floor`) `reopt_outside_srf_macaque.py`, `reopt_outside_srf_macaque_score.py --role seedsib`, `reopt_specificity_macaque.py`
(original `run_macaque_floor.sh`).

**`budget_surrounds.py` is not ported** (plan: "check whether the letter uses it"). The letter does not use the macaque 1x-budget result:
`main.tex` mentions the budget once (l. 568), as the recipe of Fu et al. (SD 0.1) for the re-optimisation, and no macaque sentence cites
`budget_0.05[_seedsib].json`; neither the new figure code nor `numbers.py` reads it. The only reader is the original's per-neuron table
(`final_summary.py`, which in this repository `release/collect_table.py` replaces for the mouse; its mouse 1x-budget columns are likewise baseline
data). The two baseline files (`macaque/fu2026_v1_slope_mrf_gsf/budget_0.05{,_seedsib}.json`) stay readable through `FU26_BASELINE` for the
macaque release table; if that table should be regenerable, the script ports as is (GPU, 8 min per model; `--surround-std 0.05`, then
`--from-images --score seedsib`).

**Also not ported:** `reopt_outside_srf_select.py` (feeds `natural_rsa.py --neurons-from`, the macaque natural-image comparison, which neither
figure nor numbers read), the 1.25× scale runs (`--scale 1.25`), and `surround_specificity` on the shipped twin's `fitpeak` / `hybrid` rules;
`surround_specificity` itself is kept for the sibling's slope rule (the per-neuron table of the original `final_summary.py`).

**Outputs.** `macaque/reopt_outside_srf_macaque_floor{,_seedsib}.{json,npz}`, `macaque/reopt_specificity_macaque_floor.json`,
`macaque/fu2026_v1_slope_mrf_gsf_seedsib/surround_specificity_slope.json`.

**Checks.**

| Output | Check |
|---|---|
| `reopt_outside_srf_macaque_floor_seedsib.json` | `reopt_outside_srf_macaque_score.py --device cpu` re-run on the stored stimuli (228 neurons, 12.6 min): shipped part identical, sibling scores equal to the baseline within 0.021 percentage points (CPU vs the original GPU run; same neurons) |
| `reopt_specificity_macaque_floor.json` | `reopt_specificity_macaque.py --device cpu` re-run (both roles, 228 neurons, 24 min): all per-neuron medians within 0.021 percentage points of the baseline (CPU vs GPU); cohort medians shipped / sibling: facilitatory +10.8 / +3.6 %, suppressive −21.2 / −10.4 %, scrambled −2.7 / −2.4 %, other −0.3 / −1.3 %, noise −3.5 / −2.1 %, natural −2.5 / −1.9 % |
| `reopt_outside_srf_macaque.py`, `surround_specificity.py` | GPU: `--help` and imports |

**Cut.** `reopt_outside_srf_macaque.py`: the preview sheet for ≤ 12 neurons (matplotlib). `reopt_specificity_macaque.py`: its import of
`natural_surrounds` (the original library of the exploratory natural-image analyses) is replaced by the macaque branch of
`natural_images` (120 V1 stimuli, 93-px crops of the cached `images_crop93.npz`, seed 0), the same draw.

## T. Outpaintings of Fu et al. and the Gabor comparison

**Letter.** Fig. 1j (Model A: the Gabor fitted to the MEI, with its own optimised surround; the macaque neurons of panel k) and Fig. S1f: Fu et al.'s own full-field
outpaintings presented as in their paper ("low_fac": masked with the facilitatory surround's energy hull, contrast matched to the
composite) on the shipped twin and the seed sibling; panel k's surrounds and the Gabor neuron's surround; the candidate searches behind the
example choices (n342 in S1f).

**Scripts.** `pipeline/extract/fetch_fu_fullfield_outpaintings.py` (DataJoint, lab only), `pipeline/shared/match_fu_outpaintings.py`,
`pipeline/macaque/{supp_k_outpaint_scores,k_ortho_candidates,k_gabor_comparison,supp_candidates_search}.py`, new
`pipeline/macaque/merge_supp_f_scores.py`; library `macaque/outpaint.py` (`fu_style`, `wsd` — the only part of the original
`fu_outpaint_modulation.py` the letter uses; the script itself, a comparison of outpainting sets and presentations, is not ported).

**Driver.** `bash run/macaque.sh T` (`EXTRACT=1` for the DataJoint step) — `match_fu_outpaintings.py`, `k_ortho_candidates.py` (slope
set), `k_gabor_comparison.py --twin` (slope set) and `--twin --centre gabor --neurons n003 n185 n089 --tag _gaborcentre` (**floor
set**); the original `final_figure_ab.py` reads both files for the macaque Gabor panel (Fig. 1j); `supp_k_outpaint_scores.py` (n003 n122 n185 n089), `supp_candidates_search.py` (floor set), `supp_k_outpaint_scores.py
--out supp_f_candidate_scores[2] --units ...` (the 16 + 8 candidates, unit lists taken from the stored files), `merge_supp_f_scores.py`.

**Inputs.** `data/fu_original/outpaint_full_{2c8602f3,e99d7726,7d40c4d4}.npz`, `outpaint_group{262,259}.npz`, the scans' `<scan>_cnn.npz`
(FU26_DATA, read-only; the fetch script writes FU26_ROOT/data/fu_original, from where the three files are copied, as for
`fetch_fu_originals.py`), records and results of the floor / slope sets, `test_grating_screen_variants.json`.

**Outputs.** `shared/fu_outpaint_match.json`, `macaque/{k_ortho_candidates,supp_candidates_search,supp_k_outpaint_scores,supp_f_candidate_scores,
supp_f_candidate_scores2,supp_f_candidates_merged_20261130}.json`, `macaque/k_gabor_comparison{,_gaborcentre}.{json,npz}`. In the
data release (`release/export_macaque.py`): `tables/macaque_outpaint_scores.csv` (the merged scores of the 120 outpaintings of n003
and n342 with their pixel similarity, `macaque.outpaint.pixel_r`), `tables/macaque_outpaint.csv` (the two shown per neuron, selected
from it) and `arrays/macaque_outpaint.h5` (those four, as presented).

**Checks** (CPU, `checks/T`, `checks/T2`).

| Output | Check |
|---|---|
| `k_ortho_candidates.json`, `supp_candidates_search.json`, `shared/fu_outpaint_match.json` | re-run, byte-identical (match: macaque units equal the k-th record, as assumed; 4 min) |
| `supp_f_candidates_merged_20261130.json` | merge reconstructed (the original was a one-off command): equal as JSON (the original file has no indentation) |
| `k_gabor_comparison.json` (slope set, `--twin`) | re-run on CPU (6.7 min): all values equal within 0.2 % relative (CPU vs the GPU run; Gabor surround arrays to 2 × 10⁻⁷); `_settings` gains `centre`, the npz a `centre` array per neuron (the option is later than the baseline file) |
| `k_gabor_comparison_gaborcentre.json` | **floor** set re-run on CPU (4.3 min): all values within 0.1 % relative. Run on the slope set it differs in `srf_low` / `srf_high` (n003 0.68 vs 0.75°): the original run used the floor set, which the driver now says |
| `supp_k_outpaint_scores.py`, `fetch_fu_fullfield_outpaintings.py` | `--help` and imports (GPU; no DataJoint credentials here: the fetch code is the original's with the credential handling of `fetch_fu_originals.py`, untested) |

**Cut.** The candidate sheet of `k_ortho_candidates.py` (`candidates_k_macaque.png`), the preview of `k_gabor_comparison.py`
(`panel_k_gabor_preview*`), both only figures after the json is written; `fu_outpaint_modulation.py` except `fu_style`.

**Open.** The scores `supp_f_candidate_scores*.json` need the GPU (`supp_k_outpaint_scores.py`); the candidate lists are the stored ones
(the original ran them by hand after reading `supp_candidates_search.json`).

## Driver check

`FU26_BASELINE=... bash run/macaque.sh checks` (CPU re-runs of O–T into `checks/macaque`, 40 min): all 13 steps finished with rc 0.
