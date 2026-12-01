# Letter numbers (`numbers.py`)

`src/fu2026_letter_reply/numbers.py` computes every number of the reply ("the letter" below) from the data release and compares it
with the printed text (the letter's LaTeX source as submitted: `main.tex`, `figures/Figure1_legend.tex`,
`figures/FigureS1_legend.tex`; the source is not part of this repository, so each entry carries the sentence it is printed in).
`bash run/quickstart.sh` runs it; by hand:

```bash
export FU26_RELEASE=<unpacked data release>
uv run python figures/fig1.py                            # first: figure1.json (values only the figure computes)
uv run python -m fu2026_letter_reply.numbers [--main main.tex --legend Figure1_legend.tex FigureS1_legend.tex]   # ~40 s, CPU
# --main / --legend (the letter's LaTeX source, if you have it): also check that every sentence is in the text
```

Output: `FU26_ROOT/results/numbers.json` (the release ships it as `numbers.csv`) and a report (counts, every mismatch; with `--main/--legend`, every entry whose
sentence is not found in the text). `tests/test_numbers.py` checks the formatting and, with `LETTER_MAIN_TEX` /
`LETTER_LEGEND_TEX` / `LETTER_LEGEND_S1_TEX` set, the written json against the text.

**Scope**: main text, Fig. 1 legend, Fig. S1 legend (the Appendix), Methods including "Macaque model", Table 1 (the "Mouse,
this study" rows computed, the other rows, macaque included, as literature: Table 1 has no "this study" macaque row).
Macaque entries: `methods.macaque.*` (the paragraph), `main.macaque.gabor_r_lo/hi` (r = 0.88–0.95), `legend.s1.*`,
`legend.j.*` (the Fig. 1j legend's +20 / +20 / +21 %).

## Entries

`{key: {value, printed, letter, match, kind, source, sentence[, note]}}`

- **key** `<section>.<topic>.<quantity>`; section `main`, `legend` (`legend.<panel>.*`, `legend.groups.*` for the
  legend's header), `methods` (`methods.<paragraph>.*`: `data`, `models`, `evaluators`, `mei`, `mrf`, `srf_vivo`,
  `srf_models`, `reopt`, `alone`, `null`, `patchy`, `gratings`, `natural`, `invivo`, `lit`, `stats`) or `table1`
  (`table1.lit.*` for published rows). A number printed twice has one key per sentence (e.g. `main.mrf.mei_over_mrf_median`
  and `methods.stats.mei_over_mrf_median`); groups: `peak` = SI ≥ 0.05, `nopeak` = SI < 0.05.
- **letter**: the number exactly as in the LaTeX source (`$-$39.8`, `1,330`, `8.3 $\times$ 10\textsuperscript{-17}`,
  `10\textsuperscript{-22}` for "p < …", words such as `four`, `a tenth`).
- **printed**: `value` formatted like `letter`; **match** = `printed == letter`, `None` when nothing is computed.
  Bounds ("less than 5 × 10⁻⁵", "within 1 percentage point") print the letter's bound when the value respects it.
- **kind**: `result` (computed here), `parameter` (a method setting; `value` read from the code that sets it where
  that code can be read, else `None` and `source` names the script), `literature` (not computed).
- **source**: file(s) and function; **sentence**: a verbatim fragment of the letter around the number (whitespace
  collapsed) — the text check looks for it.

The statistics follow the summaries of the original run; values only the
figure computes (bootstrap CIs, natural-surround RSA and modulation medians, Welch tests of Fig. 1b, model sRF_high with the in vivo
noise, the Fig. 1d/f/k example neurons) come from `figure1.json`. In vivo closed-loop and size-tuning statistics are recomputed from
the per-neuron tables of the release (`closed_loop.csv`, `invivo_size_tuning.csv`), not read from summary files.

## State (the submitted letter)

798 entries: 531 results, 189 parameters, 78 literature (main 82, legend 91, methods 547, table1 78); 144 of them macaque. All 649
checked entries match the printed number, and every sentence is found in the submitted text. `regression/numbers_expected.json` holds
the 531 result values; `regression/check.py` compares a re-run with it. Not covered: identifiers (scan and mouse ids, the Zenodo
DOI), constants of formulas, and the lower bound 0 of ranges.

The sentence and printed form of 238 entries are kept in `src/fu2026_letter_reply/letter_anchors.json` (applied in `numbers._add`) rather
than at the call site: the letter was reworded after these entries were written. Six numbers are not printed in the submitted letter and
carry `not_printed` there (the text check skips them; the values are still computed and compared): `main.perf.evaluator_agreement`
(r = 0.95; the Methods give the range per scan), `main.twox.share_nopeak` (64%; "Most of these neurons had no size-tuning peak"),
`main.nopeak.iso` (+8%; the Fig. 1k legend and the Methods give the value), `main.natural.random` (-4%; the Methods give the value),
`methods.mei.step_size_fu` (the step size stated in Fu et al.'s Methods) and `main.lit.awake_macaque` (0.6-1.0; the text gives the
range across studies, 0.6-1.6). Italics (`{\em in vivo}`) are ignored by the text check.

The Gabor-neuron numbers: the Gabor neuron's own-surround numbers (+30 / +10 / +18 %, 34 / 31 / 27 %) are read from the Gabor-as-centre run
(`k_gabor_comparison_gaborcentre.json`, Fig. 1j shows Model A with its own surround), the others from the default (MEI-centre) run; both runs are
in `tables/macaque_gabor.csv`.

### Macaque entries: sources and how the letter's numbers were reproduced

Read from the data release: `tables/macaque_{neurons,null_models,gabor,outpaint,setup}.csv` through
`release_macaque.py`; the statistics Fig. S1 records in `figS1.json` (b-f) are recomputed from `macaque_neurons.csv` with the same formulas
(`release_macaque.panel_stats`), the grating-screen summary from its per-neuron columns (the exporter asserts it equals the stored summary).
The tables come from the working files `macaque/{reopt_outside_srf_macaque_floor[_seedsib],reopt_specificity_macaque_floor,
test_grating_screen_variants,k_gabor_comparison[_gaborcentre],supp_a_candidates_floor}.json`, the floor set's records, `mei_contrast.json`,
`excluded.json`, and for panel f `supp_f_candidates_merged_20261130.json` with Fu et al.'s outpainting files (`macaque_outpaint_scores.csv`,
from which `macaque_outpaint.csv` is selected; nothing in the release is taken from a figure output). The `source` column of the entries names the table column. "Second model" = the seed sibling, "Fu et al.'s
model" = the shipped twin.
- CIs: percentile bootstrap (2,000 resamples, `default_rng(0)`, as `figS1.violin`); +10.9 (10.4–11.8) on Fu et al.'s model
  reproduces with it.
- Spearman ρ of SI with the re-optimized modulation (`fac_reopt`, `sup_reopt`): −0.01 / 0.28 (facilitation, second / Fu et al.),
  −0.60 / −0.60 (suppression). Specificity "medians −1.3 to −4.9 % / −0.3 to −6.3 %": range of the medians of scrambled, other
  neurons' surrounds, 1/f noise, natural, iso and orthogonal gratings; "94–100 %": the share of neurons whose re-optimized
  facilitation exceeds each of these, over both models (the legend's 96–100 % is the five contents of panel e on the second model).
- "43 neurons": the stored candidate list (`supp_a_candidates_floor.json`); it re-derives exactly with the criteria of the text when
  the grating orientation is the floored grating's (`test_grating_screen_variants.json`, `floor.d_ori` ≤ 15°); with the unfloored
  grating's it is 39 of the 43.
- "A third of the neurons" prefer < 0.6 cycles per window: 31.8 % prefer ≤ 0.74 cpd (`share_sf_le_074`, 74 of 233); 72 of 233 (30.9 %)
  have under 0.6 cycles in their own window.
- Fig. 1j / Gabor neurons are n003, n185, n089 (`K_MACAQUE` of `figures/fig1.py`); the legend's +20 / +20 / +21 are the neurons' own
  whole facilitation (20.4, 19.8, 20.7). The Gabor-neuron numbers of the Methods mix two runs of `k_gabor_comparison.py`: own response
  (+30 / +10 / +18) and off-axis share (34 / 31 / 27) match the Gabor-as-centre run, the others (+2 / 0 / 0, 32 / 11 / 19,
  −7 / 0 / −11) the default run.

### Values computed here (no file held them)

1.50 ± 0.35 and 0.89 ± 1.00 (SD with ddof 1), 0.61 ± 0.12; r = 0.95 (median of the nine per-scan medians of
`models/fu_seedsib/<scan>/validation.json`); 1,326 / 1,076 neurons, 10 / 8 experiments, 83 % and 86 % with SI ≥ 0.05
(in vivo); 472 → 470 / 3.6 points (in silico far-only crop); the iso phase shifts (90°, 180°, 270°); the 14 + 6
exclusions; the null-model reliability 0.42 (median of the target reliabilities in `ground_truth.npz`; the 1,330 analysed
neurons have 0.40); "up to +3 %" (above); the 99 % of a 3σ disk (analytic 1 − e^−4.5). Notes:
- `methods.models.n_excluded_size_tuning` (6): 4 have no field at the MEI's contrast, 2 have one but none at 100 %; the
  text says "at the MEI's contrast" for all 6.
- `main.mrf.srf_high_over_mrf*` (0.89): depends on scan and unit order through one shared random generator in the analysis; it is
  reproduced with the same list of scans (`analysis/3_in_vivo/README.md`).

### Not checked

- Results without a computable value: the in vivo MEI copy r = 0.998 and the comparison surrounds' r = 0.8–0.98
  (`invivo_whole_mei_larger.py` docstring; the images are not in the extracts).
- Macaque parameters without a value here (`source` names the script): test-correlation criterion 0.75, 5 networks, mask z 1.5, SD 0.10, SF range
  0.37–5.9 cpd, slope rate 5 %/deg and 3σ, 85 % energy region, candidate and outpainting settings (10 %, 15°, 5 %, 120, 20, 45°).
- Parameters whose value is not read from code here (`source` names the script): dot-map protocol (250 ms, 0.25 s windows, 1.4 SD pupil,
  59 × 59, 20 splits), Matisse2 protocol and model noise (8 directions, 100 trials, 289 shifts, 95 %), grating screen
  (36 orientations, 21 SFs 0.01–0.16 cpd, 41 disks, dots of 4 px, √2), natural surrounds (10,000 images, top 20, 2 of 20,
  3 scrambles, 4 grating phases), evaluator gate (0.01, 0.02), MEI mask (1.5 SD, two closings, 1 px), Model C'' 36
  phases and β, scale-bar 10°.
- Literature (74): Coen-Cagli et al.'s 2–3×, the 0.6–1.6× and 1.7–2.1× ranges, Fu et al.'s step size 0.1, mean chords
  31.3 / 51.4 / 46.1° and MRF at 1.5 SD, every published row of Table 1 (size, contrast, measure thresholds, footnotes).
