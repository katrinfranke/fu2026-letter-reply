# Data

What the analyses read and whether it is public. Paths are relative to `FU26_DATA` unless marked *results*, which are relative to
the result tree (`FU26_BASELINE` for the original run, `FU26_ROOT/results` for a re-run). The figure and the numbers need none of
this: they are rebuilt from the data release (last section).

## Mouse

| Item | Path | Size | Stages | Public? |
|---|---|---|---|---|
| Fu et al.'s scans, incl. the ~10k image pool | `data/mouse_zenodo_18156776/` | 5.0 GB | A–C, K, L | yes: Zenodo 10.5281/zenodo.18156776 |
| Fu et al.'s mouse model weights, converted to PyTorch | `models/fu_original/state_dicts/` (+ raw blobs, MANIFEST.tsv) | ≤ 3.3 GB | all mouse | no |
| Fu et al.'s stored tables: MEIs, masks, configs, stored activations | `data/fu_original/<scan>_cnn.npz`, `<scan>.json` | part of 1.7 GB | A | no |
| Evaluators (seed siblings) | `models/fu_seedsib/<scan>/` | 712 MB | all scoring | no |
| Null-model networks A/B (+ siblings) and their ground truth | `models/null_fu/`, *results* `null_fu/**/ground_truth.npz` | 0.9 GB | L, M | no |
| In vivo dot responses, Fu et al.'s mice | *results* `mouse/invivo_dots/<scan>.npz` (extract) | small | D | no |
| In vivo size-tuning dataset (5 mice) and its noise movies | *results* `mouse/matisse_size/*.npz`, `mouse/matisse_model/*_18023-5-5.npz` (extracts) | small | E, F | summaries in the data release |
| Closed-loop responses: crops and whole-surround loops | *results* `mouse/s5_invivo/`, `mouse/s5_invivo_whole/` (extracts) | small | N | no |
| Closed-loop MEIs / surrounds shown in vivo (for the model sizes) | in the `<scan>_fu_n200_s5` / `<day1>_fu_cl_n500_s5` records | small | N | no |

The extracts (*results* rows above) come from the lab's DataJoint database (`analysis/lab_extraction/`, lab only). Their per-neuron summaries
are in the data release; single-trial responses are not public.

## Macaque

| Item | Path | Public? |
|---|---|---|
| Fu et al.'s model of macaque V1 (their Fig. 4; 5-member ensemble) | `third_party/fu_v1_twin/` (weights included) | yes |
| Second model: same architecture, five new seeds (the evaluator) | `models/macaque_seedsib/` | no |
| Null-model networks A / B and their simulated neurons | `models/null_macaque/`, *results* `null_macaque/` | no |
| Fu et al.'s two outpainting sets (Fig. S1f) | `data/fu_original/outpaint_full_*.npz` | no |
| Macaque natural images | `data/macaque_v1/images_crop93.npz` | no |

## Data release

`fu2026_letter_reply_release.tar.gz` (169 MB; GitHub release `letter-release` of this repository; CC BY 4.0), made by `release/export.py`,
`release/export_macaque.py` and `release/finalize.py`: 25 CSV tables, 13 HDF5 arrays, `data_dictionary.csv` (every column and dataset:
unit, definition, stage, place in the reply), `numbers.csv` (every number of the reply with its source), source data of Figure 1 and
Figure S1, `MANIFEST.tsv`.

- Mouse: the 1,330 in silico neurons of Fu et al.'s nine models (MEIs, masks, optimized and re-optimized surrounds, summation fields,
  size tuning, modulations), keyed by `scan` + `unit_id` as in Fu et al.'s Zenodo deposit; simulated populations (Models A, B, C'').
- In vivo: the size-tuning dataset (5 mice, 389 neurons: MRF, sRF_high, trial-averaged size-tuning curves and dot maps), the in vivo
  MRFs of Fu et al.'s mice, per-neuron means of the closed-loop experiments. No single-trial responses or traces.
- Macaque: 252 neurons of Fu et al.'s model of macaque V1 (228 analysed): sizes, modulations on both models, specificity, images,
  model MRF dot maps, size-tuning curves and gratings; for the two neurons of Fig. S1f the scores of Fu et al.'s 120 outpaintings each
  (pixel similarity, modulation on both models) and the four outpaintings the figure shows.

Not in the release: model weights, scans, single-trial in vivo data, Fu et al.'s outpaintings other than the four Fig. S1f shows.
`regression/release_check.py --release <folder>` rebuilds Figure 1, Figure S1 and the numbers from the release alone and compares
them with the original run (figures pixel-identical, numbers equal).
