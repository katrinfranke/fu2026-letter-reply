# Stages D–F and L–N: in vivo, null models, simulated neurons

> Reading note: this is the record of how each stage was carried over from the working repository (not public) and checked. "Baseline" = the results of the original run (`FU26_BASELINE`); "re-run, byte-identical" = the script here, run on the same inputs, wrote the same file. Lab paths and DataJoint steps apply to the lab only.

Ported from the working repository in the same way as stages A–C (scripts copied nearly unchanged; the computations do not change). Drivers:
`run/invivo.sh` (D, E, F, N) and `run/null.sh` (L, M). DataJoint steps are in `pipeline/extract/` (lab only; run by
`EXTRACT=1 bash run/invivo.sh`). No GPU step was re-run (scope decision); every CPU step that works on existing data
was re-run into `FU26_ROOT=<scratch>/checks/invivo_null` with the baseline overlay and
compared with the baseline file.

Summary of the checks:

| Output (baseline name) | Check |
|---|---|
| `mouse/invivo_dots/fits/summary.json` | re-run, byte-identical |
| `mouse/invivo_dots/fits/<scan>.json` (9) | re-run; identical except `boot` (bootstrap CIs of the Gaussian cross-check fit) in 34 of 1,350 neurons, which also differ between two re-runs of the port (run-to-run float nondeterminism in the fit); nothing of the figure or the letter reads `boot` |
| `mouse/matisse_size/{summary,fits,direction}.json` | re-run, byte-identical (sRF_high / MRF stays 0.81, n 222) |
| `mouse/s5_invivo_stats.json`, `s5_invivo_faronly{,_s5}.json`, `s5_invivo_mei_larger.json`, `invivo_whole_mei_larger.json` | re-run, byte-identical |
| `mouse/s5_invivo_whole/targets_<scan>.txt` (3) | reconstructed (`closed_loop_targets.py`), byte-identical |
| `mouse/null_strongb_{choice,summary}.json`, `null_threshold_sweep.json`, `null_vs_fu_slope.json` | re-run, byte-identical |
| `mouse/sim_neuron_wide_tuning_n646.json` | re-run on CPU: same amplitude (0.2) and grating; curve equal to < 2e-7 (relative), RF fit_err 0.020933 vs 0.020934 (float32, thread count) |
| GPU / DataJoint scripts | `--help` and imports (with `FU_ET_AL_2026_DIR` pointing at a checked-out `third_party/Fu_et_al_2026`); ground truth of `null_fu/26865-5-17/gauss_fac5` loads |

`pytest -q tests`: 47 passed (in a worktree the submodule `third_party/Fu_et_al_2026` is empty; with
`FU_ET_AL_2026_DIR` set to the main checkout's copy all pass, without it the 7 `test_masks` cases fail as before).

---

## D. In vivo MRF in Fu et al.'s mice

**Letter.** Fig. 1a–c; MEI / MRF 1.50 ± 0.35 (n 531); location agreement (r 0.84, offset 3.2°); MRF 16.9° (IQR 14.7–18.9°).

**Scripts.** `pipeline/extract/invivo_dot_responses.py` (lab), `pipeline/mouse/model_dot_responses.py` (GPU; now also
holds `dot_maps`, moved from the figure script `null_dot_maps.py`), `pipeline/mouse/dotmap_fits.py`,
`pipeline/mouse/dotmap_fit_summary.py`.

**Driver.** `bash run/invivo.sh D` — per scan `invivo_dot_responses.py <scan> --dataset <scan>_fu_top75_n150_mrfc_mrf_gsf`
(lab), `model_dot_responses.py <scan>`, `dotmap_fits.py <scan> --boot 200 --workers 24`; then
`dotmap_fit_summary.py <9 scans>` (original `scripts/mouse/run_invivo_dots.sh`).

**Inputs.** DataJoint (`pipeline_meso`, `pipeline_stimulus`, `pipeline_eye`, `jiakun_staticanalyses_RF`); records of the
main sample (unit ids and model index only); Fu et al.'s paper models.

**Outputs.** `mouse/invivo_dots/<scan>.npz`, `<scan>_model_cnn.npz`, `fits/<scan>.json`, `fits/summary.json`.

**Cut.** The diagnostic figures of `dotmap_fit_summary.py` (`invivo_dots/figs/regions_*.png`) and the driver's
`mrf_vs_mei_figure.py`; the replication-sample option texts (`invivo_dots_rep`).

**Open.** The letter's extracts name the sparse-noise-centred dataset `<scan>_fu_top75_n150_mrfc_mrf_gsf`, which the new
repository does not build. Only unit ids and model indices are read; the main set `<scan>_fu_top75_n150_slope_mrf_gsf`
has the same 150 neurons in the same order on all nine scans (checked), so the driver could switch to it (only the
stored `dataset` string would change). Kept as in the original for now.

## E. In vivo size tuning (Matisse2)

**Letter.** Fig. 1b–c: sRF_high / MRF 0.81 ± 0.98 (n 222, RF within 10° of the aperture); Methods: 5° → n 72, 0.62;
DoG fit 0.71; preferred orientation 0.76.

**Scripts.** `pipeline/extract/matisse_size_extract.py` (lab), `pipeline/mouse/matisse_size_analysis.py` (keeps
`selected`, `DEG_PER_WIDTH`, `response_reliability` for the figure code), `matisse_size_fit.py`,
`matisse_size_direction.py`.

**Driver.** `bash run/invivo.sh E` — `matisse_size_extract.py 17601-7-4 17604-5-8 18799-4-18 18979-2-5 18023-5-5
17601-4-8 17604-4-7 18023-3-13 17601-6-16` (lab; as the original extraction runs, logs `matisse_size_extract_*`), then
`matisse_size_analysis.py`, `matisse_size_fit.py`, `matisse_size_direction.py` (defaults).

**Outputs.** `mouse/matisse_size/<scan>.npz` (incl. `18023-5-5.npz`, read by the figure), `summary.json`, `fits.json`,
`direction.json`.

**Known issue (not changed).** `matisse_size_analysis.main` draws every random split (response reliability,
cross-validated curve, map reliability) from one generator, `rng = np.random.default_rng(0)`, consumed in sorted scan
order and unit order (and map reliability only for candidate units); `matisse_size_direction.main` does the same with its
own generator. A neuron's split therefore depends on every unit before it. With the original call (default arguments,
all nine extracted scans) the re-run reproduces summary.json byte for byte, i.e. **sRF_high / MRF = 0.81** (the 0.85
noted in the plan must come from a run with other settings, e.g. `summary_relaxed.json`). Seeding per neuron, as the plan
proposes, will move the value.

**Cut.** The diagnostic figures (`figs/matisse_size/fits_off*.png`, `direction_off*.png`; drawn after the json was
written, so the outputs do not change). `matisse_size_fit.py` stores its docstring in `fits.json` (`method`); that
docstring is kept verbatim (old paths) so the file stays identical.

## F. Model with in vivo noise

**Letter.** Fig. 1c: the model's field for the in vivo noise matches in vivo (20° vs 20.1°), n 1,324 neurons with finite
fields.

**Scripts.** `pipeline/mouse/matisse_model_size.py` (now a library: `fetch()` of the movies, lab only via `--fetch`, and
`stimulus_parts()`), `pipeline/mouse/matisse_model_optimal.py` (GPU).

**Driver.** `bash run/invivo.sh F` — `matisse_model_size.py --fetch` (lab), `matisse_model_optimal.py --scans <9 scans>
--role cnn` (the original was run per scan group without a log; outputs do not depend on the grouping).

**Inputs.** `mouse/matisse_model/movies_18023-5-5.npz`, `disks_ori0_18023-5-5.npz`; records of the main sets.

**Outputs.** `mouse/matisse_model/optimal_cnn_<scan>.json` (9).

**Cut.** Both `plot()` functions (they imported the figure module `final_figure_ab` and read the superseded
`final_figure_de.json`); the example mode of `matisse_model_size.py` (three neurons, `examples_<role>.json`, not used by
the letter).

**Check.** Imports and `--help` only (GPU).

## N. In vivo closed-loop tests

**Letter.** Whole-surround test over all closed-loop experiments with a model: 278 / 191 neurons (10 / 8 experiments;
9 / 7 mice), +37% / −52%; crop subset (Fu's Suppl. Fig. S5) 169 / 96 neurons, +36% → +19%, −53% → −36%; Methods
alternatives (S5 reconstruction, far-only cuts).

**Scripts.** `pipeline/extract/s5_invivo_extract.py` (lab), `pipeline/mouse/closed_loop_targets.py` (new, see below),
`s5_invivo_stats.py` (keeps `load`, `summarise`), `s5_invivo_faronly.py` (keeps `geometry`, `SOURCES`, `SOURCE`),
`s5_invivo_mei_larger.py`, `invivo_whole_mei_larger.py`.

**Driver.** `bash run/invivo.sh N`:
1. (lab) `s5_invivo_extract.py`; `... --types "surround new" "surround exc control" "diffusion surround" "diffusion
   surround noInh" --loop-groups 14 17 40 --out-dir s5_invivo_whole`; `... --types "natural surround minmax"
   --loop-groups 30 31 32 --out-dir s5_invivo_whole`.
2. (GPU) model sizes with the environment of `run_fu_s5_slope.sh` (`RF_CENTRE=sparse MEI_GRATING=scaled VARIANT=_s5
   GRATING_WINDOW=mei ST_PHASE=fixed`): `make_fu_records.py 30746-2-11 --cap 150` (loop 40's scan; original
   `run_prep_30746.sh`), then tier 1 with N 200 on 26726-1-13 26614-7-12 26865-5-17 26872-7-18 26426-11-19
   26614-4-11 30746-2-11 → `<scan>_fu_n200_s5_mrf_gsf`; for loops 30–32 `closed_loop_targets.py`,
   `make_fu_records.py <scan> --units <targets_<scan>.txt> --suffix _cl` and tier 1 with `FU_SET=_cl`, N 500 →
   `<scan>_fu_cl_n500_s5_mrf_gsf` (28340-2-18, 28447-2-12, 28543-3-18).
3. (CPU) `s5_invivo_stats.py`, `s5_invivo_faronly.py --source s5`, `--source old`, `s5_invivo_mei_larger.py`,
   `invivo_whole_mei_larger.py`.

The tier 1 of the original (`scripts/run_fu_tier1.sh`) is inlined as `tier1()` in `run/invivo.sh`: subset_dataset,
`run_mrf_gsf.sh`, `hybrid.dataset_rule` (summation_rule.json), energy_sizes, surround_outside_gsf (as is and
`--rescale`). Its zone steps (`surround_zones.py`, `zone_summary.py --rule fitpeak / hybrid / slope`) are left out: no
letter file reads them for these datasets.

**Reconstructed.** The `_cl` sets had no run script. Logs `fu_cl_s5_<scan>_20261124_2353.log` show the tier-1 steps
(`subset_dataset --dataset <scan>_fu_cl --to <scan>_fu_cl_n500_s5`, `run_mrf_gsf.sh`, ...) and the record step's output
("32 of 32 listed units have an MEI"). The unit lists `results/mouse/s5_invivo_whole/targets_<scan>.txt` had been
written by hand; `closed_loop_targets.py` rebuilds them from the extracts (sorted day-1 units of loops 30–32, no final
newline) byte for byte.

**Outputs.** `mouse/s5_invivo/*.{json,npz}`, `mouse/s5_invivo_whole/*.{json,npz}`, `targets_*.txt`;
`mouse/s5_invivo_stats.json`, `s5_invivo_faronly.json`, `s5_invivo_faronly_s5.json`, `s5_invivo_mei_larger.json`
(crop subset only, superseded for the whole-surround numbers), `invivo_whole_mei_larger.json` (letter text).

**Open.** `s5_invivo_faronly.py --source old` reads `<day1>_fu_n150_mrf_gsf` (first rerun; superseded protocol)
from the baseline; nothing in the new repository builds it. Its output `s5_invivo_faronly.json` is read by the number
summary. 26728-1-15 (suppressive crop mouse) has no converted model and stays without sizes, as in the letter.

---

## L. Null models A / B

**Letter.** Methods "Null models": Fu's surrounds facilitate Models A / B by +20.4 / +18.0%, re-optimised beyond
sRF_low +0.4 / −1.8% (evaluators +0.8 / +1.3%); suppression −21.2 / −23.3% → −0.4 / −4.6% (evaluators −0.9 / −3.5%;
Fig. 1g). Calibration of the 0.1%/deg rule (3.2σ / 2.9σ; +0.0 / −0.6% beyond; "less strict criteria ... up to +3%").
Stronger Model B (robustness).

**Scripts.** `pipeline/mouse/null_train.py`, `null_pipeline.py`, `null_reopt_slope.py` (incl. `--objective min`),
`null_calibrate_b.py`, `null_strongb_summary.py` (new: the two inline Python steps of `run_fu_null_strongb.sh`),
`null_threshold_sweep.py`, `null_vs_fu_slope.py`, `null_gt_threshold.py` (run in M; it reads `null_gt_panel.json`);
`src/fu2026_letter_reply/mouse/{ground_truth,null}.py`.

**Driver.** `bash run/null.sh L` (original `run_fu_null.sh`, `run_fu_null_sibling.sh`, `run_fu_null_modelc.sh`,
`run_fu_null_modelc_sib.sh`, `run_fu_null_strongb.sh`, the null part of `run_distance_profile_all.sh`, and the
two `null_reopt_slope.py` runs): for gauss, gauss_norm, gauss_fac5 — `null_train.py <flags>`, the sibling
(`--seeds 2718 3141 1618 4669 --out-suffix sib`), `null_pipeline.py --stage validate`, `--stage protocol --contrasts mei
100`; the calibration profiles `distance_profile.py --dataset 26865-5-17_fu_n150_mrf_gsf --no-fu --kinds facilitatory
--null-n 0 --stages 0 --out distance_profile_null_all` (and `--null gauss gauss_norm --null-sibling sib --out
distance_profile_null_all_sib`); the letter's profile `distance_profile.py --dataset 26865-5-17_fu_top75_n150_slope_mrf_gsf
--no-fu --field slope --kinds facilitatory --null gauss gauss_norm gauss_fac5 --null-n 0 --stages 0 --null-sibling sib
--out distance_profile_null_slope_sib`; `null_calibrate_b.py`, `null_strongb_summary.py --choose` (→ 2), the
gauss_norm_x2 twin + sibling + pipeline, its profile (`--out distance_profile_null_strongb_sib`),
`null_strongb_summary.py --tag gauss_norm_x2`; `null_reopt_slope.py` and `null_reopt_slope.py --objective min`;
`null_threshold_sweep.py`, `null_vs_fu_slope.py`. `bash run/null.sh summaries` runs only the CPU summaries.

**Inputs.** Scan 26865-5-17 (Zenodo), Fu's configuration for it, trained null twins `models/null_fu/26865-5-17/<tag>[_sib]`
(FU26_DATA), `results/null_fu/26865-5-17/<tag>/{null_pipeline.json,images.npz}`; stage G's
`distance_profile_top75_slope_seedsib_<scan>.json`, `distance_profile_top75_slope_26865-5-17.json`,
`surround_outside_gsf.json` (null_vs_fu_slope); `null_size_fits.json` (see Open).

**Outputs.** `mouse/null_reopt_slope.json` (facilitation), `null_reopt_slope_sup.json` (suppression),
`null_strongb_summary.json`, `distance_profile_null_slope_sib.json` (written by stage G's script), and the calibration
files `null_calibrate_b.json`, `null_strongb_choice.json`, `null_threshold_sweep.json`, `null_vs_fu_slope.json`,
`distance_profile_null_all[_sib].json`, `distance_profile_null_strongb_sib.json`.

**Changes.** `null_pipeline.py` no longer imports `mouse.selection` (from-scratch Walker twins): its two functions are
copied in (`ensemble_test_metrics`; `select_neurons` with the `dedup_threshold=None` path the null pipeline used —
identical selection). `null.py`: `null_input(scan, tag, name)` reads a null model's result file through the overlay
(per file: `null_dirs` creates the write folder under FU26_ROOT, so a folder-level fallback would hide the baseline);
`null_dirs(train=True)` gives the training folder (`null_train.py` writes through `models_out`). Read-modify-write of
`null_pipeline.json` (protocol stage): read with `null_input`, written under FU26_ROOT.

**Cut.** `--arch twin` (retrained-twin architecture, Walker cores, seeds) in `null_train.py` / `null_pipeline.py`; the
copy of the old `models/null/` ground truth in `null_train.py` (provenance kept in its docstring: the letter's null
twins reused that ground truth, same code and seeds); `null_pipeline.py` stages retune, zones and reopt (peak / hybrid
/ k × GSF95; superseded by `null_reopt_slope.py`) — the blanking inside `protocol` keeps its peak / hybrid disks so
`null_pipeline.json` is unchanged; the finite-RF null (`run_fu_null_finite.sh`), `null_alone`, `null_specificity`,
`null_summary`; the figure of `null_threshold_sweep.py`.

**Check.** CPU re-runs byte-identical: `null_strongb_choice.json`, `null_strongb_summary.json`,
`null_threshold_sweep.json`, `null_vs_fu_slope.json`. GPU scripts: imports and `--help`.

**Open.** `null_threshold_sweep.py` reads `null_size_fits.json`, the fit cache of the original
`null_plateau_rule.py` (rules before the slope rule; not ported, read from the baseline). The calibration profiles use
the first rerun's `26865-5-17_fu_n150_mrf_gsf` (geometry only, with `--no-fu`), also from the baseline.

## M. Model C″ simulated neurons

**Letter.** Methods "Simulated neurons with a patchy surround" and Fig. 1k: C″ (β 1) +30.8% (CI 30.1–31.4), +9.2%
beyond 3σ, +2.7% beyond sRF_low; MRF 2.2σ, sRF_low 4.0σ; Model A +21.6%, 2.1σ / 3.3σ; orthogonal ring β 1.2 +32.2%,
+10.9% beyond; dot protocol × 1.67; the Fig. 1k neuron (646), +1.6% of +34.9%.

**Scripts.** `pipeline/mouse/null_gt_surrounds.py` (keeps `GTObjective`), `null_gt_panel.py` (keeps `SCAN`, `units`),
`null_gt_mrf_scaled.py`, `null_gt_threshold.py`, `null_gt_examples.py`, `null_gt_beyond3s.py`,
`sim_neuron_wide_tuning.py`, `null_calibrate_c.py` (provenance; prints only).

**Driver.** `bash run/null.sh M` (reconstructed from the file times, logs `null_gt_panel_20261113_0428.log`,
`null_gt_panel_cbeta_20261113_0507.log`, `null_gt_threshold_20261114_0023.log`, and the stored model names): check of
the C″ ring probabilities from stage C's `orientation_content.json` (1,350 neurons → 0.30 / 0.453 / 0.21; checked);
`null_gt_surrounds.py`, `--betas 1 --patch-betas 5 2 1 --tag _patches`, `--betas 1 --patch-betas 2 1 --own-mei --tag
_ownmei` (gain choice); `null_gt_panel.py`; `null_gt_mrf_scaled.py` (scale auto = 1.665); `null_gt_panel.py --models
"C (β 1.2)" --c-beta 1.2 --dot-scale 1.665`; `null_gt_threshold.py`; `null_gt_examples.py --neuron 646 --tag _n646`;
`null_gt_beyond3s.py`; `sim_neuron_wide_tuning.py`.

**Inputs.** `models/null_fu/26865-5-17/{gauss,gauss_fac5}/ground_truth.npz` (filters, pool, ring),
`results/null_fu/26865-5-17/gauss_fac5/{null_pipeline.json,images.npz}`, `mouse/invivo_dots/26865-5-17.npz` (dot grid).

**Outputs.** `mouse/null_gt_panel.json`, `null_gt_beyond3s.{json,npz}`, `null_gt_examples_n646.{json,npz}`,
`sim_neuron_wide_tuning_n646.json`, `null_gt_threshold.json`, `null_gt_surrounds{,_patches,_ownmei}.json`.

**Changes.** `null_gt_panel.py` and `null_gt_mrf_scaled.py` imported `dot_maps` from the figure script
`null_dot_maps.py`; it now lives in `model_dot_responses.py` (unchanged code; the figure script should import it from
there). `null_gt_panel.json` is read-modify-write (`--models` merge, `null_gt_mrf_scaled.py`): read with `inputs`, written
with `results`.

**Cut.** The image sheet of `null_gt_surrounds.py` (`figs/null_gt_surrounds*.png`).

**Check.** `sim_neuron_wide_tuning.py` re-run on CPU (see table). The rest is GPU: imports and `--help`.

**Open.** "The same 150 Model A filters" (letter) vs the null-twin selections (not changed here; `docs/numbers.md`).
