# Stages A–C and G–K (mouse pipeline)

> Reading note: this is the record of how each stage was carried over from the working repository (not public) and checked. "Baseline" = the results of the original run (`FU26_BASELINE`); "re-run, byte-identical" = the script here, run on the same inputs, wrote the same file. Lab paths and DataJoint steps apply to the lab only.

Ported from the working repository by "prune, don't rewrite": scripts copied nearly unchanged, dead branches cut, paths fixed; the computations do not change.
Drivers: `run/mouse_models.sh` (A, B), `run/mouse_sizes.sh` (C), `run/mouse_controls.sh` (G–K). Order of a full run:

```bash
GPU=0 bash run/mouse_models.sh                                # A: <scan>_fu, MEI check, seed sibling; B: sample, <scan>_fu_top75
GPU=0 bash run/mouse_sizes.sh                                 # C: <scan>_fu_top75_n150_slope_mrf_gsf (+ _seedsib)
GPU=0 bash run/mouse_controls.sh                              # G–K
GPU=0 STEPS="validate performance" bash run/mouse_models.sh   # A: evaluator gate, model performance
```

Every driver takes `SCANS="..."` (default the nine scans, `config.FU_SCANS`) and `STEPS="..."` (listed in its header),
logs to `$FU26_ROOT/logs/<group>_<date>.log`, and uses `.venv/bin/python` (or `PY=`).

**Checks.** No GPU re-runs (scope decision). GPU scripts: imported and `--help` run (all 35 ported Python scripts pass).
CPU steps re-run with `FU26_ROOT=<scratch>/checks/pipeline_ak` and the baseline overlay, and
compared with the baseline file (`results/` paths below are relative to FU26_ROOT, or to the baseline tree):

| Step | Datasets | Result |
|---|---|---|
| `fit_size_tuning.py --good-mrf` → size_tuning_fits.json | all 9 main sets | identical |
| `size_comparison.py --good-mrf` → size_comparison.json | all 9 | identical |
| `summation_rule.py` (dataset_rule) → summation_rule.json | all 9 | identical values; the port adds the field `slope_step` (written by the current code, absent from the baseline files, which predate it) |
| `energy_sizes.py --dataset` → energy_sizes.json | all 9 | identical values; the port adds the `*_hull85` fields and a longer `definition` (the code was extended after these files were made) |
| `subset_dataset.py --fresh` + `sizes.py` → `<scan>_fu_top75_n150_slope` (records, mei_contrast.json, subset.json) | 26865-5-17 | identical (150 records, json and npz) |
| `subset_dataset.py --copy-files ...` (evaluator copy) | 26865-5-17, 2 neurons | dataset files copied as the original's `cp` |
| `convert_fu_weights.py` (one-line manifest) | 26865-5-17 cnn seed 1009 | state dict identical |
| `model_performance.py` → model_performance.json (+ .md) | pooled | identical (json byte-identical; md as docs/model_performance.md) |
| `surround_alone_vs_centre.py` | pooled | byte-identical |
| `natural_top20_pscr.py` (± `--gratings`, ± `--si-range 0.05 0.1`) → image sets | all 9 × 4 sets | identical to `data/outpaint/*` (36 files) |
| `merge_peak_outpaint.py` → `outpaint_rsa_*_peak_kte_reopt_outside_own{.json,_images.npz}` | all 9 × 2 | npz identical; json identical except `images_file` (absolute output path) |
| `surround_modulation.py` (was `final_figure_surround_mod.load_natural` + `final_figure_ab.row4`) | pooled | summary identical to `final_figure_rework.json` row4/surround_modulation (n 858) |
| `natural_surround_example.py` (was `final_figure_j_examples.py`) | 28340-2-18:u6393 | json and npz byte/array-identical |

`pytest -q tests`: 47 passed.

## A. Mouse models

- **Letter:** converted Fu weights and the conversion check ("relative error < 5 × 10⁻⁵", `<scan>_fu/frontend.json`);
  the evaluator (seed sibling, 4 seeds × 9 scans, gate); model performance (r 0.61 ± 0.12, agreement 0.944–0.959).
- **Scripts:** `pipeline/extract/{fetch_fu_originals,convert_fu_weights}.py` (lab only), `pipeline/mouse/{make_fu_records,
  fu_mei_check,train_fu_seeds,validate_fu_seeds}.py`, `pipeline/shared/model_performance.py`; src `mouse/{fu_model,
  fu_twin,fu_train,train,data,mei,mei_batched}` (unchanged apart from `fu_twin.seedsib_validation`, below).
- **Driver:** `run/mouse_models.sh` steps `extract` (opt-in), `records`, `check`, `train`, later `validate`, `performance`.
- **Inputs:** DataJoint `jiakun_staticanalyses_modulation_base` / `jiakun_staticmodels` / `jiakun_staticnet_configs`,
  /dj-stor01; `data/fu_original/*`, `models/fu_original/state_dicts`, Zenodo scans.
- **Outputs:** `data/fu_original/<scan>[_cnn|_linear].{npz,json}` (extract `--out`, default FU26_ROOT/data/fu_original),
  `models/fu_original/state_dicts/*.pt`, `results/mouse/<scan>_fu/`, `results/mouse/fu_mei_check.json`,
  `models/fu_seedsib/<scan>/*` (training), validation.json, `results/mouse/model_performance.{json,md}`.
- **Checks:** convert (one blob) identical; model_performance identical; the rest imports + `--help`.
- **Changes / cut:**
  - fetch_fu_originals: writes to `--out` (FU26_DATA is read-only). New opt-in `--manifest` writes `MANIFEST.tsv` of the
    weight blobs: **reconstructed, not run** (the original manifest was made outside the repository; its format is
    reproduced from the existing file). convert_fu_weights takes `--manifest` / `--blobs`.
  - fu_mei_check: the column comparing the superseded retrained twin's MEI (`<scan>_step10`) is cut; the four neurons
    of the original check are now explicit (`--neurons`, default 28447-2-12:34, :85, 26865-5-17:373, :390).
  - validate_fu_seeds writes validation.json through `mouse.fu_twin.seedsib_validation` (next to retrained weights in
    FU26_ROOT, else `results/mouse/fu_seedsib/<scan>/`; read falls back to FU26_DATA/models/fu_seedsib). Reason: an
    FU26_ROOT `models/fu_seedsib/<scan>` folder holding only validation.json would hide the FU26_DATA weights from
    `paths.models`, which tests the folder, not the file.
  - model_performance no longer imports `final_summary`: the analysed-neuron list (`final_summary.load_mouse`'s filter:
    both slope fields finite and scored by the evaluator's blanking) is `analysed_neurons()`; the json's `definition`
    keeps the original text verbatim (constant) so the file stays identical; the .md goes to `results/mouse/`.
- **Open:** the gate is not enforced by the drivers for the controls (all nine scans passed; the driver logs a failed
  gate). `make_fu_records --units ... --suffix _cl` (stage N) is kept unchanged.

## B. Neuron selection

- **Letter:** Fu et al.'s less stringent selection (top 75% by averaged reliability and test-correlation rank), 150
  neurons per scan, 1,350 → 1,330 analysed.
- **Scripts:** `pipeline/mouse/{si_criterion_sample,make_top75_records}.py`, `pipeline/shared/subset_dataset.py`.
- **Driver:** `run/mouse_models.sh` steps `sample` (`--n 50 --seed 0`, then `--exclude --seed 1 --tag _add100 --n 100`;
  reconstructed from the docstring and the 50 / 100 neurons in the baseline files), `top75`; the draw of the 150 in
  `run/mouse_sizes.sh` step `subset`.
- **Outputs:** `results/mouse/si_criterion_sample_<scan>[_add100].json`, `results/mouse/<scan>_fu_top75/`.
- **Checks:** subset (fresh) identical; the rest imports + `--help`.
- **Changes / cut:** si_criterion_sample loads `pipeline/mouse/null_pipeline.py` (stage L, other agent) lazily from its
  own folder for `protocol` / `RADII` (was at import time from `scripts/mouse`); the replication sample (`_rep150`,
  `_top75rep`) is cut from the docs. subset_dataset reads dataset files with the overlay and has `--copy-files`
  (default `mei_contrast.json`, as before) so the evaluator copy takes the paper model's fields along (was `cp`).
- **Open:** si_criterion_sample depends on the other agent's `null_pipeline.py` keeping `protocol(twin, idx, amps)` and
  `RADII`.

## C. Size protocol

- **Letter:** RF centre (100% sparse noise), preferred grating in a disk of the MEI's size, size tuning at 100% and at
  the MEI's contrast (screening phase), slope rule (sRF_low, sRF_high), SI; groups 858 / 471 / 1 undefined; sizes.
- **Scripts:** `pipeline/shared/run_mrf_gsf.sh` and its steps `{sizes,subset_dataset,rf_mapping,set_mei_centre,
  preferred_grating,size_tuning,fit_size_tuning,size_comparison}.py`, `summation_rule.py`, `energy_sizes.py`;
  src `common/hybrid.dataset_rule`.
- **Driver:** `run/mouse_sizes.sh`: `<scan>_fu_top75` → subset `_n150_slope` (seed 0, fresh) → `RF_CENTRE=sparse
  MEI_GRATING=scaled GRATING_WINDOW=mei ST_PHASE=fixed run_mrf_gsf.sh mouse <scan>_fu_top75_n150_slope` →
  `summation_rule.py` → `energy_sizes.py` → evaluator copy `<dataset>_seedsib`. Reconstructed from run_fu_slope.sh
  (env), run_fu_tier1.sh (subset, rule, energy), run_fu_seedsib.sh / run_fu_sibling.sh (SIB=seedsib) and the
  replication driver, which spells out the same chain; logs fu_slope_20261112_*, fu_seedsib_run_20261112_*.
- **Outputs:** `results/mouse/<scan>_fu_top75_n150_slope[_mrf_gsf[_seedsib]]/` (records, mei_contrast,
  size_tuning_fits, size_comparison, summation_rule, energy_sizes).
- **Checks:** fits, comparison, rule, energy sizes on all nine sets; subset + sizes on 26865-5-17 (table above).
- **Changes / cut:** `summation_rule.py` is now the per-dataset CLI of `dataset_rule(refresh=True)` (the original ran
  it inline in run_fu_tier1.sh); the original `summation_rule.py` (hybrid-rule summary over all datasets, Letter models
  and null twins, `summation_rule_summary.json`) is cut. `dataset_rule` still writes the hybrid / fitted-peak / 95%
  fields: surround_outside_gsf, surround_alone and energy_sizes read them and the files stay identical.
  `common/hybrid.py` reads curves through `ds.input` (was `ds.records`, which missed baseline records).
  `set_mei_centre.py` reads / writes through `Dataset.load` / `save` (not used by the letter's sets, RF_CENTRE=sparse).
  `energy_sizes.py` uses argparse; without `--dataset` it runs the nine main sets (was `<scan>_fu_mrf_gsf` + macaque;
  `--suffix` cut). `run_mrf_gsf.sh` keeps its CLI and environment switches (stage N calls it), interpreter default
  `.venv/bin/python` or `MOUSE_PY`. Cut from the chain: zones (`surround_zones`, `zone_summary`), `surround_specificity`,
  the 1x budget (`high_budget`), the configuration sibling (`_sib`), `--rule hybrid/fitpeak` summaries.
- **Open:** the original `final_summary.py` still reads `zone_summary_slope.json`, `surround_specificity_slope.json`
  (seedsib) and `budget_1x[_seedsib].json` (main set) into its per-neuron table (zone/alone, spec/*, budget/*). No
  stage of the plan lists them and I found no letter sentence that uses them (main.tex grep: budget, specificity,
  zones); if numbers.py needs them, their scripts (`surround_zones`, `zone_summary`, `surround_specificity`,
  `mouse/high_budget`) have to be ported too.

## G. Blanking / distance profile

- **Letter:** Fig. 1d, f; the recorded neuron of Fig. 1k.
- **Scripts:** `pipeline/shared/surround_outside_gsf.py`, `pipeline/mouse/distance_profile.py`,
  `pipeline/mouse/surround_expansion.py`.
- **Driver:** `run/mouse_controls.sh` steps `blanking` (main set and `_seedsib`, ± `--rescale`), `profile`
  (`--n 0 --si-min -1 --stages 0 --kinds facilitatory|suppressive --null [gauss gauss_norm for 26865-5-17] --field slope
  --sibling seedsib --out distance_profile_top75_slope_seedsib[_sup]_<scan>`, from the fu_seedsib_run logs).
- **Outputs:** `surround_outside_gsf[_rescaled].json` per set, `results/mouse/distance_profile_top75_slope_seedsib[_sup]_<scan>.json`.
- **Checks:** imports + `--help` (GPU).
- **Changes / cut:** distance_profile reads the null twins' weights with `paths.models` and their stage-L results
  (`null_pipeline.json`, `images.npz`) per file with the overlay (`paths.inputs`), not through `null_dirs` (whose
  results folder is the write folder); `--null-arch twin` cut. The CLI is otherwise unchanged (stage L/M call it with
  `--no-fu --null-sibling`). surround_expansion is ported unchanged but not run: the letter's profiles use
  `--stages 0` (no grown surrounds), and its output is not read.

## H. Re-optimisation beyond sRF_low

- **Letter:** Fig. 1g, both groups; Methods numbers (+13.6% etc.).
- **Script:** `pipeline/mouse/reopt_outside_srf.py`. **Driver:** `mouse_controls.sh` step `reopt`: `--scans <scan> --scale 1`
  and `--scale 1.25` (logs reopt_outside_srf_20261117_*).
- **Outputs:** `results/mouse/reopt_outside_srf[_x1.25]_<scan>.{json,npz}`.
- **Checks:** imports + `--help`. **Cut:** the preview sheet for ≤ 12 neurons (matplotlib). The natural_rsa runs of
  run_reopt_outside_srf.sh (intersected region, `_reopt_outside_rand20`, `_outside_rand20`) are not used by the letter.

## I. Surround alone

- **Letter:** Methods "Surround alone" (n 1,323; 0.118 / 0.304 etc.).
- **Scripts:** `pipeline/shared/surround_alone.py` (`_seedsib`), `pipeline/mouse/surround_alone_vs_centre.py` (pooled,
  CPU). **Driver:** steps `alone`, `pooled`.
- **Outputs:** `<set>_seedsib/surround_alone.json`, `results/mouse/surround_alone_vs_centre.json`.
- **Checks:** surround_alone_vs_centre byte-identical; surround_alone imports + `--help`.
- **Changes:** surround_alone_vs_centre globs both trees (`inputs_glob`) and reads per file. Its groups (all, SI ≥ 0.1,
  SI < 0.05) are the original's; the letter quotes "all".

## J. Grating control

- **Letter:** Fig. 1h (iso at the centre phase, ortho), phase shifts, grating centre + iso ring (Methods).
- **Scripts:** `pipeline/shared/{grating_centre_footprint,mei_grating_surrounds,mei_grating_centre_phase,grating_surrounds,
  orientation_content}.py`. **Driver:** step `gratings`, all on `_seedsib`: grating_surrounds; mei_grating_surrounds
  `--region fu` (mei_grating_surrounds.json, read by final_summary; run_fu_footprint_fumask.sh); orientation_content;
  grating_centre_footprint (hull85); mei_grating_surrounds `--region hull85`; mei_grating_centre_phase (needs the
  footprint's centre phase). Order and arguments from run_fu_replication.sh / run_mei_grating_centre_phase.sh (the original
  hull85 runs have logs without the commands).
- **Outputs:** `grating_surrounds.json`, `mei_grating_surrounds[_hull85[_centrephase]].json`,
  `grating_centre_footprint_hull85.json`, `orientation_content.json` in `_seedsib`.
- **Checks:** imports + `--help` (GPU). **Changes:** docstring examples only. The paper-model copies (tier 2 on the main
  set) are dropped: the letter reads the evaluator's.

## K. Natural surrounds

- **Letter:** Fig. 1i (RSA, n 858); surround modulation beyond sRF_low (+13.1%, best 10% +5.8%, random −4.4%,
  scrambled −1.3%, gratings −6.5 / −7.2%); Fig. 1i's example tiles.
- **Scripts:** `pipeline/shared/{natural_rsa,merge_peak_outpaint}.py`, `pipeline/mouse/{natural_top20_pscr,
  surround_modulation,natural_surround_example}.py`.
- **Driver:** step `natural` per scan: `natural_rsa.py --pool all --conditions kept/total/energy kept/region/energy
  --random 20 --outside-srf --srf-scale 1 --surrounds-from reopt_outside_srf --region-mode own` (run_rsa_own.sh, x1 only
  is read). Step `pooled`: natural_top20_pscr (SI ≥ 0.1, then `--si-range 0.05 0.1`; each ± `--gratings`) → per scan
  `natural_rsa.py --conditions kept/total/energy --outside-srf --srf-scale 1 --surrounds-from reopt_outside_srf
  --region-mode own --outpaint-from <set> --tag <set>` (run_nat_top20_pscr.sh, log nat_top20_pscr_si050_20261125) →
  merge_peak_outpaint → surround_modulation → natural_surround_example `--key 28340-2-18:u6393 --pick mod --n-show 2`.
  The two SI ranges are scored separately, as originally: natural_rsa's "other" control draws among the neurons of one
  file, so one SI ≥ 0.05 run would not reproduce the merged files.
- **Outputs:** `_seedsib/natural_rsa_10k_kte+kre_reopt_outside_own_rand20{.json,_images.npz}`,
  `results/mouse/image_sets/<set>_{nat_top20_pscr,gratings}[_si050].npz` (was `data/outpaint/`),
  `_seedsib/outpaint_rsa_<set>_{nat_top20_pscr,gratings}[_si050|_peak]_kte_reopt_outside_own*`,
  `results/mouse/surround_modulation.json` (new), `results/mouse/final_figure_j_examples.{json,npz}` (name kept: Fig. 1
  reads it).
- **Checks:** image sets, merge, surround_modulation, example: identical (table above); natural_rsa imports + `--help`.
- **Changes / cut:**
  - natural_rsa: `MOUSE_SCANS` and `wsd` moved in from `natural_surrounds.py` (an exploratory regression analysis, not
    used by the letter, not ported); `--outpaint-from` reads image sets via `image_set()` (results/mouse/image_sets,
    else the original's FU26_DATA/data/outpaint); `--surrounds-from` / `--screen-from` read with the overlay. The
    macaque branch and `--centre leak` are kept unchanged (used by the macaque stages; leak reproduces early outputs only).
  - natural_top20_pscr: argparse; writes to results; its `--outpaint` mode (phase scrambles of our diffusion
    outpaintings) is cut with its import of `final_figure_j_examples`.
  - `surround_modulation.py` = `final_figure_surround_mod.load_natural` (fallback glob to superseded pscr files cut) +
    the summary `final_figure_ab.row4` stored in `num["surround_modulation"]`; the figure code can import
    `load_natural` / `summary` from it. The panel (violins) is not ported.
  - `natural_surround_example.py` = `final_figure_j_examples.py` without the diffusion-outpainting tile (the example
    scan has none; the `outpaint*` fields stay empty so the file is unchanged); default `--pick mod` (the letter's).
- **Diffusion outpaintings in the original figure:** `outpaint_rsa_<scan>_..._t250_s1_pooled20_kte+kre_reopt_outside_own.json`
  (3 scans) is read by `final_figure_g.load_outpaint`, called from `final_figure_g.panel_g`, which `final_figure_ab`
  calls for panel i with `outpaint=False`. The points are not drawn, but panel_g still (a) stores their statistics in
  `final_figure_rework.json` row3/i (`outpaint`, `outpaint_other_neuron`, `p_text.outpaint`) and (b) takes the lower axis
  limit from the 1st percentile of natural and outpainted r together. Without them the limit is the same (0.1; 1st
  percentile 0.1667 vs 0.1639; 4 natural points clipped either way), so the letter does not depend on them; the figure
  port can drop `load_outpaint`, which changes only those json fields. `final_figure_j_examples.py` read the diffusion
  npz files only for the three outpainted scans; the letter's example (28340-2-18) is not one of them.

## Edits outside `pipeline/` (all within my ownership)

- `src/fu2026_letter_reply/common/hybrid.py`: `dataset_rule` reads `ds.input("records", ...)` (baseline overlay).
- `src/fu2026_letter_reply/mouse/fu_twin.py`: new `seedsib_validation(scan, write=False)`.

## Notes for the merge

- `paths.models` decides per folder: any FU26_ROOT `models/<x>` folder (even a partial one, e.g. one converted state
  dict) hides the whole FU26_DATA folder. The convert check above was therefore moved to
  `checks/pipeline_ak/convert_check_models/`.
- The worktree needed `git submodule update --init` (third_party/Fu_et_al_2026) for tests/mouse/test_masks.py.
