# Analyses

The code that computed the results of the reply from the models and the recordings. Its output, packed by `release/`, is the data
release that `figures/` and `numbers.py` read. One folder per group of analyses; each has a `README.md` (what it shows in the reply,
scripts, inputs, outputs, what was verified) and a `run.sh` that runs its steps in order with the arguments of the reply's run.

| Folder | Stages | What | In the reply |
|---|---|---|---|
| [`1_models/`](1_models/README.md) | A, B | Fu et al.'s mouse models, the evaluators, neuron selection, model performance | Methods: models, evaluators, selection |
| [`2_field_sizes/`](2_field_sizes/README.md) | C | RF centre, preferred grating, size tuning, summation fields (sRF_high, sRF_low), sizes | Fig. 1d–f; Methods "sRF models" |
| [`3_in_vivo/`](3_in_vivo/README.md) | D, E, F, N | In vivo MRF, in vivo size tuning, the model with the in vivo noise, closed-loop tests | Fig. 1a–c; in vivo tests in the text |
| [`4_surround_controls/`](4_surround_controls/README.md) | G–K | Blanking profile, re-optimisation beyond sRF_low, surround alone, grating control, natural surrounds | Fig. 1d, f–i |
| [`5_null_models/`](5_null_models/README.md) | L, M | Null models A / B, simulated neurons with a patchy surround | Fig. 1g, k; Methods "Null models" |
| [`6_macaque/`](6_macaque/README.md) | O–T | Fu et al.'s model of macaque V1 | Fig. 1j, Fig. S1 |
| [`lab_extraction/`](lab_extraction/README.md) | | Extraction from the lab's database (lab only) | |

The stage letters (A–T) are the ones in the `stage` column of the data release's `data_dictionary.csv`. To find the code behind a
panel: the table above gives the folder, its `README.md` the stage and the scripts.

## Running

```bash
GPU=0 bash analysis/1_models/run.sh                                # A, B
GPU=0 bash analysis/2_field_sizes/run.sh                           # C
GPU=0 bash analysis/4_surround_controls/run.sh                     # G–K
GPU=0 STEPS="validate performance" bash analysis/1_models/run.sh   # A: evaluator gate, model performance
GPU=0 bash analysis/5_null_models/run.sh                           # L, M
GPU=0 bash analysis/3_in_vivo/run.sh                               # D, E, F, N (EXTRACT=1 adds the lab-only database steps)
GPU=0 bash analysis/6_macaque/run.sh                               # O–T (environment .venv-macaque)
```

Installation and the folders (`FU26_ROOT`, `FU26_DATA`, `FU26_BASELINE`) are described in the main `README.md`. Most stages need a GPU and
inputs that are only partly public (`DATA.md`). The drivers of folders 1, 2 and 4 take `SCANS="..."` (default: the nine scans,
`config.FU_SCANS`) and `STEPS="..."`; those of folders 3, 5 and 6 take stage letters (all listed in each driver's header). They log to
`$FU26_ROOT/logs/`. The scripts are also command-line tools of their own
(`--help`); scripts used by several stages live in the folder of the stage that introduces them and are called from the others by path.

Reading and writing: scripts write under `FU26_ROOT` and read each input from `FU26_ROOT` first, then from `FU26_BASELINE` (results) or
`FU26_DATA` (data, weights). For weights the choice is per folder: a `FU26_ROOT/models/<name>` folder, even a partial one, is used
instead of the `FU26_DATA` folder of the same name.

## What was verified

The reply's results come from the original run (the analysis run from which the figures and numbers were made). The scripts here are
the ones of that run, reorganised, with unchanged computations; they were checked against its results but not re-run end to end.
In the folder READMEs:

- "baseline" = the results of the original run (read through `FU26_BASELINE`);
- "re-run, identical" = the script here, run on the same inputs, wrote the same file (byte-identical where stated);
- "GPU, not re-run" = the script imports and shows its `--help`, but was not run for this check.

A few result files that the release table collects for the mouse have no script here and are read from the baseline
(`budget_1x[_seedsib].json`, `zone_summary_slope.json`, `surround_specificity_slope.json`); the reply does not use them.

Figure 1, Figure S1 and all numbers are checked separately, from the data release alone (`run/quickstart.sh`).
