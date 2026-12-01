# 3. In vivo analyses (stages D, E, F, N)

Driver: `bash analysis/3_in_vivo/run.sh [D] [E] [F] [N]` (default: all four). `EXTRACT=1` adds the lab-only database steps
(`../lab_extraction/`); without them the stages start from the extracted files (`DATA.md`). Upstream: the records of `1_models` and the
size protocol of `2_field_sizes`.

## D. In vivo MRF in Fu et al.'s mice

**In the reply.** Fig. 1a–c: the in vivo minimal response field (MRF) from dot maps, its agreement in location with the model's, and
the MEI size relative to it (n 531).

**Scripts.**

| Script | What |
|---|---|
| `../lab_extraction/invivo_dot_responses.py` | lab only: dot-mapping responses of the analysed neurons |
| `model_dot_responses.py` (GPU) | the same dots shown to Fu et al.'s model |
| `dotmap_fits.py` (CPU) | MRF fits of the in vivo and the model maps, with bootstrap (`--boot 200`) |
| `dotmap_fit_summary.py` (CPU) | summary over the nine scans |

**Outputs.** `results/mouse/invivo_dots/<scan>.npz`, `<scan>_model_cnn.npz`, `fits/<scan>.json`, `fits/summary.json`.

**Verified.** `fits/summary.json`: re-run, byte-identical. `fits/<scan>.json` (9): identical except the field `boot` (bootstrap CIs
of a Gaussian cross-check fit) in 34 of 1,350 neurons, which also differs between two runs of the same code; neither the figures
nor the numbers read it. `model_dot_responses.py`: GPU, not re-run.

**Note.** The extraction names the dataset `<scan>_fu_top75_n150_mrfc_mrf_gsf`, which no stage here builds. Only unit ids and
model indices are read from it; the main set `<scan>_fu_top75_n150_slope_mrf_gsf` holds the same 150 neurons in the same order on
all nine scans.

## E. In vivo size tuning

**In the reply.** Fig. 1b–c: sRF_high relative to the MRF in a separate in vivo dataset (5 mice, n 389); Methods "Summation fields
in vivo": the variants (DoG fit, preferred orientation) and the neurons whose sRF_high is at least twice the MRF.

**Scripts.**

| Script | What |
|---|---|
| `../lab_extraction/matisse_size_extract.py` | lab only: responses to disks of noise and the dot map of the same scan |
| `matisse_size_analysis.py` (CPU) | selection, reliability, size-tuning curves, sRF_high per neuron → `summary.json` |
| `matisse_size_recut.py` (CPU) | the same summary at map reliability > 0.2 (the reply's cut) without re-running the analysis |
| `matisse_size_fit.py` (CPU) | DoG fits → `fits.json` |
| `matisse_size_direction.py` (CPU) | direction variants → `direction.json` |
| `matisse_srf2x_crosstab.py` (CPU) | sRF_high ≥ 2 × MRF against the size-tuning peak → `srf2x_crosstab.json` |

**Outputs.** `results/mouse/matisse_size/<scan>.npz`, `summary.json`, `fits.json`, `direction.json`, `srf2x_crosstab.json`.

**Verified.** `summary.json`, `direction.json`: re-run, byte-identical. `fits.json`, `srf2x_crosstab.json`: every value identical (the
stored description of the method is worded differently).

**Note.** `matisse_size_analysis.py` and `matisse_size_direction.py` draw every random split (response reliability, cross-validated
curve, map reliability) from one random generator, consumed in sorted scan and unit order. A neuron's split therefore depends on the
units before it, and the result is reproduced only with the same list of extracted scans (the driver's).

## F. Model with the in vivo noise

**In the reply.** Fig. 1c and Table 1: the model's summation field measured with the noise pattern of the in vivo size-tuning
experiment (n 1,324 neurons with finite fields).

**Scripts.** `matisse_model_size.py` (the stimulus; `--fetch` gets the movies from the database, lab only),
`matisse_model_optimal.py` (GPU; `--scans <9 scans> --role cnn`).

**Inputs.** `results/mouse/matisse_model/movies_18023-5-5.npz`, `disks_ori0_18023-5-5.npz`; records of the main sets.

**Outputs.** `results/mouse/matisse_model/optimal_cnn_<scan>.json` (9).

**Verified.** GPU, not re-run.

## N. In vivo closed-loop tests

**In the reply.** The whole-surround test over all closed-loop experiments with a model (278 / 191 neurons), the subset with
cropped surrounds (Fu et al.'s Suppl. Fig. S5; 169 / 96 neurons), and the alternatives in the Methods.

**Scripts.**

| Script | What |
|---|---|
| `../lab_extraction/s5_invivo_extract.py` | lab only: closed-loop responses |
| `closed_loop_targets.py` (CPU) | unit lists of the target neurons of loops 30–32 (`targets_<scan>.txt`), from the extracts |
| `s5_invivo_stats.py` (CPU) | reconstruction of Fu et al.'s Suppl. Fig. S5 |
| `s5_invivo_faronly.py` (CPU) | far-surround-only cuts (`--source s5`, `--source old`) |
| `s5_invivo_mei_larger.py` (CPU) | crop subset, neurons whose MEI is larger than sRF_low |
| `invivo_whole_mei_larger.py` (CPU) | the whole-surround test |

**Driver.** (1) lab: extraction. (2) GPU: model sizes of the target neurons with the size protocol of `2_field_sizes`
(`../1_models/make_fu_records.py`, then `tier1()` in the driver: subset, `../2_field_sizes/run_mrf_gsf.sh`, slope rule, energy sizes, blanking) →
`<scan>_fu_n200_s5_mrf_gsf` and, for loops 30–32, `<scan>_fu_cl_n500_s5_mrf_gsf`. (3) CPU: the statistics.

**Outputs.** `results/mouse/s5_invivo/*`, `s5_invivo_whole/*`, `s5_invivo_stats.json`, `s5_invivo_faronly[_s5].json`,
`s5_invivo_mei_larger.json`, `invivo_whole_mei_larger.json`.

**Verified.** `s5_invivo_stats.json`, `s5_invivo_faronly{,_s5}.json`, `s5_invivo_mei_larger.json`, `invivo_whole_mei_larger.json`:
re-run, byte-identical. `targets_<scan>.txt` (3): byte-identical.

**Note.** `s5_invivo_faronly.py --source old` reads the datasets `<scan>_fu_n150_mrf_gsf` of an earlier protocol, which no stage
here builds (read from the baseline). One mouse of the crop subset (26728-1-15) has no converted model and stays without model
sizes.
