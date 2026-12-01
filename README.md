# fu2026-letter-reply

Code and data behind the reply to Coen-Cagli et al.'s letter on Fu et al. (Neuron, 2026): Figure 1, Figure S1, Table 1 and
every number in the text.

<img src="regression/reference/figure_rework.png" width="380" alt="Figure 1 of the reply">

*Figure 1 of the reply (`regression/reference/figure_rework.png`), which the quick start below rebuilds pixel for pixel.*

## Quick start: rebuild Figure 1, Figure S1 and the numbers (CPU, a minute or two)

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and git; uv installs Python 3.11 and the packages itself.
The first install downloads about 5 GB (PyTorch); no GPU and no model weights are needed for this part.

```bash
git clone --recurse-submodules https://github.com/katrinfranke/fu2026-letter-reply.git
cd fu2026-letter-reply
uv sync
bash run/quickstart.sh
```

`run/quickstart.sh` downloads the data release (169 MB, see below), unpacks it into `work/release/`, checks every file against its checksum,
rebuilds Figure 1, Figure S1 and all numbers from it, and compares them with the original analysis run. It should print

```
release: 68 files, all equal to MANIFEST.tsv
figure: exit 0
figure S1: exit 0
numbers: exit 0
0 files still read from the original results / inputs (0 kinds):
figure1.json: 340 original values, 11 removed on purpose, 0 missing, 0 new, 0 different, 0 removed keys still written
figure1.png: 0 pixels differ from the frozen figure_rework.png
figS1.png: 0 pixels differ from the frozen supp_figure_macaque_floor.png
figS1.json: 192 frozen values, 0 different or missing
numbers.json: 531 result values, 0 differ from the expected ones; 0 differ from the letter (known list: docs/numbers.md)
REGRESSION OK
outputs: .../work/quickstart (figure1.png, figure1.pdf, figure1.json, figS1.png, figS1.pdf, figS1.json, numbers.json)
```

`REGRESSION OK` means both rebuilt figures are pixel-identical to the originals, every value Figure S1 records equals the original, and every
computed number equals the original value.
The line about "original results / inputs" matters only on a machine that also holds the original run; elsewhere it is always 0.

The rebuilt figures and the numbers are then in `work/quickstart/`. If you already downloaded the release, pass it:
`bash run/quickstart.sh <release.tar.gz or unpacked folder>`. Afterwards the steps also run by hand, without any setting:
`uv run python figures/fig1.py`, `uv run python figures/figS1.py` and `uv run python -m fu2026_letter_reply.numbers` (outputs in `work/results/`). `uv run pytest -q` runs the unit tests (about 1 min; tests that need
model weights or lab data are skipped).

## Finding a number or a panel

| You want | Look at |
|---|---|
| A number printed in the reply | `numbers.csv` in the data release (or `work/quickstart/numbers.json`): one row per printed number with its value, the sentence it is printed in, and where it comes from. Search for the sentence or the printed value. Details: `docs/numbers.md` |
| The data behind a panel of Figure 1 or Figure S1 | `figure1_source_data/`, `figureS1_source_data/` in the data release (one CSV per panel group); per-neuron data in `tables/` and `arrays/` |
| What a table column or array means | `data_dictionary.csv` in the data release: unit, definition, analysis stage, place in the reply |
| The code that draws a panel | `figures/fig1.py` (`panel_b`, `row2`, `row3`, `row4`, `panel_k` for the macaque panel j), helpers in `figures/fig1_parts.py`; Figure S1: `figures/figS1.py` |
| The code that computes a number | `src/fu2026_letter_reply/numbers.py`; each entry names its key, e.g. `main.mrf.mei_over_mrf_median` |
| How a result was produced from the models | `analysis/README.md`: one folder per group of analyses, each with its own README and run script |

## The data release

[`fu2026_letter_reply_release.tar.gz`](https://github.com/katrinfranke/fu2026-letter-reply/releases/tag/letter-release) (169 MB, CC BY 4.0):
25 CSV tables, 13 HDF5 arrays, a data dictionary, `numbers.csv`, source data of Figure 1 and Figure S1, and its own `README.md`.

- **Mouse:** the 1,330 in silico neurons of Fu et al.'s nine models (MEIs, masks, optimized and re-optimized surrounds, summation
  fields, size tuning, modulations), keyed by `scan` + `unit_id` as in Fu et al.'s Zenodo deposit; simulated populations.
- **In vivo:** the size-tuning dataset (5 mice, 389 neurons), the in vivo MRFs of Fu et al.'s mice, per-neuron means of the
  closed-loop experiments. No single-trial responses.
- **Macaque:** 252 neurons of Fu et al.'s model of macaque V1 (228 analysed): sizes, modulations, images, model MRF maps; for the two
  neurons of Figure S1f the scores of Fu et al.'s 120 outpaintings and the four outpaintings shown.

What is not public (model weights, single-trial data) is listed in `DATA.md`.

## What is checked, and what is not

- **Figure 1, Figure S1 and all numbers** are rebuilt from the data release and compared with the original analysis run: both figures
  pixel for pixel, the values Figure S1 records (`figS1.json`) and the 531 computed numbers value by value (`regression/`). This is what
  the quick start does.
- **The selection in Figure S1f** (the two of Fu et al.'s 120 outpaintings most similar to the facilitatory surround) is recomputed from
  the released scores of all 120; only the four outpaintings shown are released as images, so the scores themselves are taken as given.
- **The analyses** (model evaluation, summation fields, re-optimisation, null models, in vivo analyses; `analysis/`) are the scripts
  of the original run, reorganised without changing their computations and verified against its stored results; they were not
  re-run end to end, and most need a GPU and inputs that are only partly public (`DATA.md`).

"Original run" throughout means the analysis run from which the reply's figures and numbers were made.

## Layout

```
run/quickstart.sh          the quick start above
figures/                   Figure 1 and Figure S1 (from the data release)
src/fu2026_letter_reply/   library: geometry, stimuli, RF / size-tuning fits, surrounds, models; numbers.py (every number of the reply)
analysis/                  how the results were computed: one folder per group of analyses (README.md, run.sh, scripts);
                           lab_extraction/ = lab-only database extraction
run/figures.sh             the same three steps for an unpacked release in FU26_RELEASE (figures, numbers, regression check)
release/                   exporters of the data release (tables, HDF5 arrays, data dictionary)
regression/                the original run's frozen outputs (baseline_manifest.json, reference/) and the checks against them
docs/                      numbers.md (the numbers file)
third_party/               vendored code and submodules (third_party/README.md)
tests/                     unit tests
```

## Full install (analysis stages)

```bash
uv sync                     # default environment (.venv): figures, numbers, mouse stages
# the macaque stages need their own environment (a different neuralpredictors; the two conflict):
UV_PROJECT_ENVIRONMENT=.venv-macaque uv sync --no-default-groups --group macaque --group dev
uv sync --group extract     # lab only: DataJoint extraction (analysis/lab_extraction/)
cp .env.example .env        # then set the folders below
```

| Variable | What | Default |
|---|---|---|
| `FU26_ROOT` | everything this repository writes (`results/`, `models/`, `logs/`) | `<repo>/work` |
| `FU26_DATA` | read-only inputs: Fu et al.'s scans and tables, in vivo extracts, trained weights (`DATA.md`) | `<repo>/inputs` |
| `FU26_BASELINE` | optional, read-only: results of the original run, read wherever `FU26_ROOT` has no file yet | none |
| `FU26_RELEASE` | the unpacked data release | `FU26_ROOT/release` |

An audit hook refuses any write under `FU26_DATA` and `FU26_BASELINE` (`src/fu2026_letter_reply/paths.py`).

## Analyses

GPU for most stages. `analysis/README.md` is the map (panel or Methods section → folder → scripts). The drivers, in this order:

| Driver | Stages | What |
|---|---|---|
| `analysis/1_models/run.sh` | A, B | Fu et al.'s converted models, evaluators (validation), neuron selection, records |
| `analysis/2_field_sizes/run.sh` | C | RF centre, preferred grating, size tuning, summation fields, sizes |
| `analysis/4_surround_controls/run.sh` | G–K | blanking profile, re-optimisation beyond sRF_low, surround alone, grating control, natural surrounds |
| `analysis/5_null_models/run.sh` | L, M | null models A / B, simulated neurons with a patchy surround |
| `analysis/3_in_vivo/run.sh` | D, E, F, N | in vivo MRF, in vivo size tuning, model with the in vivo noise, closed-loop tests (`EXTRACT=1`: lab-only DataJoint steps) |
| `analysis/6_macaque/run.sh` | O–T | macaque model (environment `.venv-macaque`) |
| `run/figures.sh` | | Figure 1, Figure S1 and the numbers from the data release (`FU26_RELEASE`), then `regression/check.py` |

Per-stage details (content in the reply, scripts, inputs, outputs, what was verified): the `README.md` of each folder.
Training (GPU, days) is optional: evaluators (`train_fu_seeds.py`) and null-model
networks (`null_train.py`); by default the existing weights in `FU26_DATA/models` are loaded.

## Regression files

`regression/baseline_manifest.json` freezes the original run: every input file of Figure 1 and of the number summary (sha256) and the
figure's values. `regression/reference/` holds the original Figure 1 (`figure_rework.png`) and Figure S1
(`supp_figure_macaque_floor.png`, `.json`). `regression/check.py` requires `figure1.json` to equal the frozen values (except 11 values
of diffusion outpaintings the reply does not use), the figures to be pixel-identical to the references, and `numbers.json` to equal
`regression/numbers_expected.json`.

## Licence and citation

Code: MIT (`LICENSE`); third-party code keeps its licences (`third_party/README.md`). Data release: CC BY 4.0. Citation: `CITATION.cff`.
