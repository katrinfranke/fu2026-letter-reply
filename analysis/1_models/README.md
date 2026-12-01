# 1. Mouse models and neuron selection (stages A, B)

Driver: `bash analysis/1_models/run.sh` (steps `records check sample top75 train`, later `validate performance`; `extract` is lab only).

## A. Mouse models

**In the reply.** Methods: Fu et al.'s models converted to PyTorch and the conversion check (`<scan>_fu/frontend.json`);
the evaluator (seed sibling: 4 new seeds × 9 scans, with a gate); model performance and the agreement between evaluator and paper
model.

**Scripts.**

| Script | What |
|---|---|
| `make_fu_records.py` (GPU) | `<scan>_fu`: Fu et al.'s own MEIs and surrounds on their rebuilt models, with the conversion check |
| `fu_mei_check.py` (GPU) | re-optimised against stored MEIs for four neurons (`--neurons`) |
| `train_fu_seeds.py` (GPU) | trains the evaluator: the paper configuration with four new seeds |
| `validate_fu_seeds.py` (GPU) | the evaluator against Fu et al.'s ensemble; writes `validation.json` with the gate |
| `model_performance.py` (CPU) | test correlation of the 1,330 analysed neurons |
| `../lab_extraction/{fetch_fu_originals,convert_fu_weights}.py` | lab only: Fu et al.'s tables and weights from the database |

Library: `src/fu2026_letter_reply/mouse/{fu_model,fu_twin,fu_train,train,data,mei,mei_batched}.py`.

**Inputs.** `data/fu_original/*`, `models/fu_original/state_dicts` (not public, `DATA.md`), Fu et al.'s Zenodo scans.

**Outputs.** `results/mouse/<scan>_fu/`, `results/mouse/fu_mei_check.json`, `models/fu_seedsib/<scan>/*` (training),
`validation.json` (next to retrained weights in `FU26_ROOT`, else `results/mouse/fu_seedsib/<scan>/`),
`results/mouse/model_performance.{json,md}`.

**Verified.** Weight conversion of one model (26865-5-17, cnn, seed 1009): state dict identical. `model_performance.py`: re-run,
json byte-identical. The other scripts: GPU, not re-run.

**Note.** The drivers of the later stages do not enforce the evaluator gate; a failed gate is written to the log (all nine scans
passed in the original run).

## B. Neuron selection

**In the reply.** Methods: Fu et al.'s less stringent selection (top 75% by averaged reliability and test-correlation rank), 150
neurons per scan; 1,350 selected, 1,330 analysed.

**Scripts.**

| Script | What |
|---|---|
| `si_criterion_sample.py` (GPU) | draws the neurons: 50 at random (`--n 50 --seed 0`), then 100 more (`--exclude --seed 1 --tag _add100 --n 100`) |
| `make_top75_records.py` (GPU) | `<scan>_fu_top75`: MEIs and surrounds with Fu et al.'s recipe on their model for those 150 neurons |
| `subset_dataset.py` (CPU) | copies a dataset or a subset of it; used by the later stages for every derived set |

**Outputs.** `results/mouse/si_criterion_sample_<scan>[_add100].json`, `results/mouse/<scan>_fu_top75/`.

**Verified.** `subset_dataset.py --fresh` on 26865-5-17: identical (150 records, json and npz). The other scripts: GPU, not re-run.
