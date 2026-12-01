"""Every number of the reply ("the letter"), computed from the data release and checked against the printed text.

    uv run python -m fu2026_letter_reply.numbers [--main main.tex --legend Figure1_legend.tex FigureS1_legend.tex]

Target text: the letter's LaTeX source as submitted (its commit 7b82bc1): main.tex, figures/Figure1_legend.tex,
figures/FigureS1_legend.tex. Scope: the mouse numbers of the main text, of the Fig. 1 legend, of the Methods, and Table 1
("Mouse, this study" computed; the other rows as literature); macaque (``macaque()``): the Methods "Macaque model",
the Fig. S1 legend (the Appendix), the Fig. 1j legend and the main-text Gabor fits.

Writes FU26_ROOT/results/numbers.json, one entry per printed number:

    {key: {value, printed, letter, match, kind, source, sentence[, note]}}

``letter`` is the number exactly as printed in the LaTeX source (``$-$`` for a minus sign, ``{,}``-free thousands
commas, ``a $\\times$ 10\\textsuperscript{b}``); ``printed`` is the computed ``value`` formatted the same way; ``match``
is ``printed == letter`` (``None`` where no value is computed: literature, and parameters named by their script only). ``kind``: ``result`` (computed here), ``parameter`` (a method setting, read from the code that sets
it where that code is in this repository), ``literature`` (published values, not computed). Keys:
``<section>.<topic>.<quantity>`` with section ``main``, ``legend``, ``methods`` or ``table1`` (docs/numbers.md).

Statistics follow the summaries of the original run (the analysis run from which the reply's numbers were made) and
the analysis scripts surround_alone_vs_centre.py, s5_invivo_mei_larger.py, invivo_whole_mei_larger.py,
model_performance.py, null_reopt_slope.py; figures/fig1.py (figure1.json) gives the values only the figure computes:
bootstrap CIs, natural-surround statistics, the Welch tests of Fig. 1b, the simulated example neuron. Inputs: the data release (FU26_RELEASE) and figure1.json; build figure1.json first (``figures/fig1.py``).
run/quickstart.sh does both. docs/numbers.md describes the entries.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from fu2026_letter_reply.config import FU_SCANS, N_PER_SCAN, PEAK_SI
from fu2026_letter_reply.paths import REPO, inputs, results
from fu2026_letter_reply import release_invivo as RI
from fu2026_letter_reply import release_nulls as RN
from fu2026_letter_reply.release import mouse_neurons, table as release_table
from fu2026_letter_reply.table import load_mouse

LETTER = "Coen-Cagli-Letter-Reply 7b82bc1 (submitted)"
E = {}


# ---- formatting (LaTeX tokens as in the letter) --------------------------------------------------------------------

def _neg(s):
    return "$-$" + s[1:] if s.startswith("-") else s


def fx(d=1, sign=False):
    """Fixed decimals; sign=True prints + for positive values; minus as $-$."""
    return lambda v: _neg(f"{v:+.{d}f}" if sign else f"{v:.{d}f}")


def fint(v):
    return f"{int(round(v)):,}"


def fpct(d=0, sign=False):
    """A share (0-1) as a percentage number."""
    return lambda v: fx(d, sign)(100 * v)


def fsci(d=1):
    def f(p):
        m, e = f"{p:.{d}e}".split("e")
        return f"{m} $\\times$ 10\\textsuperscript{{{int(e)}}}"
    return f


def fpow(p):
    """p < 10^k with k = ceil(log10 p), as the figure prints it."""
    return f"10\\textsuperscript{{{int(math.ceil(math.log10(p)))}}}"


def fbound(letter):
    """A printed upper bound: the letter's bound when the value respects it, else the value."""
    return lambda v: letter if v <= float(letter) else f"{v:.2g}"


def fround10(v):
    """'about 60%': the share in % rounded to tens."""
    return f"{int(round(100 * v / 10.0)) * 10}"


# ---- entries -------------------------------------------------------------------------------------------------------

ANCHORS = json.loads((Path(__file__).parent / "letter_anchors.json").read_text())  # sentence / printed token in the submitted letter; "not_printed" for numbers the letter no longer prints


def _add(key, kind, value, fmt, letter, source, sentence, note=None):
    if key in E:
        raise KeyError(f"duplicate key {key}")
    if key in ANCHORS:  # "not_printed": the letter no longer prints this number; the value is still computed and checked
        sentence, letter = ANCHORS[key].get("sentence", sentence), ANCHORS[key].get("letter", letter)
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    printed = None
    if value is not None and fmt is not None:
        printed = fmt(value) if callable(fmt) else fmt.format(value)
    e = dict(value=value, printed=printed, letter=letter, match=None if printed is None else printed == letter,
             kind=kind, source=source, sentence=sentence)
    if ANCHORS.get(key, {}).get("not_printed"):
        e["not_printed"] = ANCHORS[key]["not_printed"]
    if note:
        e["note"] = note
    E[key] = e


def R(key, value, fmt, letter, source, sentence, note=None):
    _add(key, "result", value, fmt, letter, source, sentence, note)


def P(key, value, fmt, letter, source, sentence, note=None):
    _add(key, "parameter", value, fmt, letter, source, sentence, note)


def L(key, letter, source, sentence, note=None):
    _add(key, "literature", None, None, letter, source, sentence, note)


# ---- inputs --------------------------------------------------------------------------------------------------------

def rj(*p):
    f = inputs(*p)
    if not f.exists():
        raise FileNotFoundError(f)
    return json.loads(f.read_text())


def figure_json():
    f = inputs("figures", "figure1.json")
    if not f.exists():
        raise SystemExit(f"{f} missing: build it first with figures/fig1.py")
    return json.loads(f.read_text())


def col(rows, key, sel=None):
    return np.array([r.get(key, np.nan) for r in rows if sel is None or sel(r)], float)


def peak(r):
    return r["si"] is not None and r["si"] >= PEAK_SI


def nopeak(r):
    return r["si"] is not None and r["si"] < PEAK_SI


def med(v):
    v = np.asarray(v, float)
    return float(np.median(v[np.isfinite(v)]))


def share_pos(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.mean(v > 0))


def mice(scans):
    return len({s.split("-")[0] for s in scans})


def _style():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fig1_style", REPO / "figures" / "style.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SRC_TABLE = "table.load_mouse (results/mouse/<scan>_fu_top75_n150_slope_mrf_gsf[_seedsib]/...)"
SRC_FIG = "results/figures/figure1.json (figures/fig1.py)"


# ==== main sample, model performance ================================================================================

def sample(rows, F):
    n = len(rows)
    R("main.sample.n_insilico_head", n, fint, "1,330", SRC_TABLE, "in 1,330 {\\em in silico} neurons of Fu et al.")
    R("main.sample.n_insilico", n, fint, "1,330", SRC_TABLE, "We used {\\em in silico} neurons of 1,330 neurons recorded in 8 mice")
    R("main.sample.n_mice", mice({r["scan"] for r in rows}), fint, "8", SRC_TABLE + "; mice = animal ids of the scans",
      "neurons recorded in 8 mice of Fu et al.")
    R("main.sample.n_mice_size_tuning", F["b3"]["mice"]["size_tuning"], fint, "5", SRC_FIG + " b3.mice",
      "summation fields in an independent dataset from 5 mice")
    # Methods, "Neural predictive models": scans, draw, exclusions
    R("methods.models.n_scans", len(FU_SCANS), fint, "9", "config.FU_SCANS", "models of the 9 natural-image scans (8 mice)")
    R("methods.models.n_mice", mice(FU_SCANS), fint, "8", "config.FU_SCANS (animal ids)", "models of the 9 natural-image scans (8 mice)")
    P("methods.models.top_pct", 75, fint, "75", "analysis/1_models/si_criterion_sample.py (top 75% by the mean rank)", "kept the top 75\\% by the mean of the two ranks")
    P("methods.models.n_per_scan", N_PER_SCAN, fint, "150", "config.N_PER_SCAN", "and drew 150 neurons at random (1,350 in total)")
    chk = release_table("mouse_scan_checks")  # one row per scan (draw, exclusions, validation, conversion; release/export_misc.py)
    n_rec = int(chk.n_drawn.sum())
    R("methods.models.n_drawn", n_rec, fint, "1,350", "release tables/mouse_scan_checks.csv n_drawn (records of results/mouse/<scan>_fu_top75_n150_slope_mrf_gsf, count)",
      "and drew 150 neurons at random (1,350 in total)")
    # exclusions: no Gaussian fit to the model's sparse-noise map (record rf.good False, no size tuning), and no finite
    # slope-rule field at one of the two contrasts (summation_rule.json); computed by the export (no file held them)
    nofit, nofield, nofield_mei = (int(chk[c].sum()) for c in ("n_excluded_rf_fit", "n_excluded_no_field", "n_excluded_no_field_mei"))
    R("methods.models.n_excluded_rf_fit", nofit, fint, "14", "release tables/mouse_scan_checks.csv n_excluded_rf_fit (records rf.good == False, no summation_rule entry); computed by the export",
      "We excluded 14 neurons whose model sparse-noise map could not be fit")
    R("methods.models.n_excluded_size_tuning", nofield, fint, "6", "release tables/mouse_scan_checks.csv n_excluded_no_field (summation_rule.json: slope or slope100 not finite); computed by the export",
      "and 6 whose size tuning at the MEI's contrast never rose, leaving 1,330 neurons",
      note=f"{nofield_mei} of the {nofield} have no field at the MEI's contrast; the others have none at 100% (their SI "
           "is undefined); the text says 'at the MEI's contrast' for all 6")
    R("methods.models.n_left", n, fint, "1,330", SRC_TABLE, "never rose, leaving 1,330 neurons")
    si = col(rows, "si")
    R("methods.srf_models.n_si_undefined", int(np.isnan(si).sum()), lambda v: {1: "One"}.get(v, str(v)), "One", SRC_TABLE + " (si None)",
      "For one of the 1,330 neurons, SI is not defined")
    R("methods.srf_models.n_si_undefined_of", n, fint, "1,330", SRC_TABLE, "For one of the 1,330 neurons, SI is not defined")


def performance(rows):
    """model_performance.py: records' model.corr_to_average (paper model, test images), SD added here."""
    tc = mouse_neurons().model_test_corr.to_numpy(float)  # same order as rows (table.load_mouse)
    assert len(tc) == len(rows)
    si = col(rows, "si")
    src = "release tables/mouse_neurons.csv model_test_corr (records model.corr_to_average of results/mouse/<scan>_fu_top75_n150_slope_mrf_gsf), as model_performance.py"
    sd = float(np.std(tc, ddof=1))
    for key, sent in (("main.perf", "correlated at r = 0.61 $\\pm$ 0.12 (median $\\pm$ SD; Methods)"),
                      ("methods.models", "to the 100 held-out test images was 0.61 $\\pm$ 0.12 (median $\\pm$ SD; IQR 0.53--0.68"),
                      ("methods.stats", "the test correlation of the {\\em in silico} neurons (0.61 $\\pm$ 0.12, n = 1,330)")):
        R(f"{key}.test_corr_median", np.median(tc), fx(2), "0.61", src, sent)
        R(f"{key}.test_corr_sd", sd, fx(2), "0.12", src + "; SD (ddof 1) computed here", sent)
    R("methods.stats.test_corr_n", len(tc), fint, "1,330", src, "(0.61 $\\pm$ 0.12, n = 1,330)")
    R("methods.models.perf_n", len(tc), fint, "1,330", src, "For the 1,330 {\\em in silico} neurons, the correlation")
    P("methods.models.n_test_images", 100, fint, "100", "Fu et al.'s data (test tier, 100 repeated images); "
      "analysis/1_models/si_criterion_sample.py", "to the 100 held-out test images")
    R("methods.models.test_corr_q25", np.percentile(tc, 25), fx(2), "0.53", src, "IQR 0.53--0.68")
    R("methods.models.test_corr_q75", np.percentile(tc, 75), fx(2), "0.68", src, "IQR 0.53--0.68")
    R("methods.models.test_corr_peak", np.median(tc[si >= PEAK_SI]), fx(2), "0.61", src,
      "medians of 0.61 with and 0.60 without a size-tuning peak")
    R("methods.models.test_corr_nopeak", np.median(tc[si < PEAK_SI]), fx(2), "0.60", src,
      "medians of 0.61 with and 0.60 without a size-tuning peak")
    # evaluators
    chk = release_table("mouse_scan_checks").set_index("scan").loc[list(FU_SCANS)]
    ag = chk.agree_new_ensemble_vs_fu_ensemble_analysed.to_list()
    vsrc = ("release tables/mouse_scan_checks.csv agree_new_ensemble_vs_fu_ensemble_analysed (models/fu_seedsib/<scan>/validation.json "
            "agreement.new_ensemble_vs_fu_ensemble.analysed: median over the analysed neurons per scan)")
    R("main.perf.evaluator_agreement", np.median(ag), fx(2), "0.95", vsrc + "; median of the nine scan medians, computed here",
      "(agreement between the two, r = 0.95)")
    R("methods.evaluators.agreement_lo", min(ag), fx(3), "0.944", vsrc, "correlated at r = 0.944--0.959")
    R("methods.evaluators.agreement_hi", max(ag), fx(3), "0.959", vsrc, "correlated at r = 0.944--0.959")
    R("methods.evaluators.n_scans_range", len(ag), fint, "9", vsrc, "range over the 9 scans")
    R("methods.evaluators.n_passed", int(chk.pass_ok.sum()), fint, "9",
      "release tables/mouse_scan_checks.csv pass_ok (models/fu_seedsib/<scan>/validation.json pass.ok)", "all 9 evaluators passed")
    from fu2026_letter_reply.mouse.fu_train import FU_TRAIN
    P("methods.evaluators.n_seeds", int(chk.n_seeds_new.iloc[0]),
      lambda v: {4: "four"}.get(v, str(v)), "four", "release tables/mouse_scan_checks.csv n_seeds_new (models/fu_seedsib/<scan>/validation.json seeds.new)",
      "on the same data with four new random seeds")
    P("methods.evaluators.lr_1", FU_TRAIN["schedule"][0], "{:g}", "0.005", "mouse.fu_train.FU_TRAIN['schedule']",
      "learning rate of 0.005, then 0.001")
    P("methods.evaluators.lr_2", FU_TRAIN["schedule"][1], "{:g}", "0.001", "mouse.fu_train.FU_TRAIN['schedule']",
      "learning rate of 0.005, then 0.001")
    P("methods.evaluators.batch_size", FU_TRAIN["batch_size"], fint, "60", "mouse.fu_train.FU_TRAIN['batch_size']", "batch size 60")
    P("methods.evaluators.gate_val", None, None, "0.01", "analysis/1_models/validate_fu_seeds.py (validation.json pass.val_ok)",
      "within 0.01 of that of Fu et al.'s")
    P("methods.evaluators.gate_agreement", None, None, "0.02", "analysis/1_models/validate_fu_seeds.py (validation.json pass.agreement_ok)",
      "leave-one-out agreement minus 0.02")
    # conversion check: per-scan median relative error of the recomputed MEI activations
    rel = dict(zip(chk.index, chk.conversion_median_rel_err))
    R("methods.models.conversion_rel_err", max(rel.values()), fsci(0),
      "5 $\\times$ 10\\textsuperscript{-5}", "release tables/mouse_scan_checks.csv conversion_median_rel_err (results/mouse/<scan>_fu/frontend.json "
      "stored_vs_recomputed_mei_activation.median_rel_err; largest per-scan median)", "to a relative error of less than 5 $\\times$ 10\\textsuperscript{-5}",
      note="per-scan medians " + ", ".join(f"{v:.1e}" for v in rel.values()) + "; maxima up to "
           f"{chk.conversion_max_rel_err.max():.1%}")
    cfg = release_table("mouse_model_config").set_index("parameter").value
    ch, layers = int(cfg["core_hidden_channels"]), int(cfg["core_layers"])
    csrc = "release tables/mouse_model_config.csv (fu_config of models/null_fu/26865-5-17/gauss/selection.json, copied from the paper model)"
    P("methods.models.core_layers", layers, lambda v: {3: "three"}.get(v, str(v)), "three", csrc, "three-layer convolutional core with 32 channels")
    P("methods.models.core_channels", ch, fint, "32", csrc, "three-layer convolutional core with 32 channels")
    P("methods.models.n_networks", 4, lambda v: "four", "four", "Fu et al.'s ensembles (four seeds per scan; mouse.fu_model)",
      "Each model is an ensemble of four networks")


# ==== MRF, sizes (Fig. 1a-c, e, k; Table 1) ===========================================================================

def mrf(rows, F):
    mr = [r for r in rows if "mrf_vivo" in r and "mei" in r]
    ratio = np.array([r["mei"] / r["mrf_vivo"] for r in mr])
    src = SRC_TABLE + "; in vivo dot maps results/mouse/invivo_dots/fits/<scan>.json"
    R("main.mrf.mei_over_mrf_avg", np.median(ratio), fx(1), "1.5", src, "the MEIs were on average 1.5 times the size of")
    for key, sent in (("main.mrf", "(MEI / MRF, 1.50 $\\pm$ 0.35, median $\\pm$ SD of ratios; 531 neurons"),
                      ("methods.stats", "(MEI / MRF, 1.50 $\\pm$ 0.35, n = 531;")):
        R(f"{key}.mei_over_mrf_median", np.median(ratio), fx(2), "1.50", src, sent)
        R(f"{key}.mei_over_mrf_sd", np.std(ratio, ddof=1), fx(2), "0.35", src + "; SD (ddof 1) computed here", sent)
        R(f"{key}.mei_over_mrf_n", len(ratio), fint, "531", src, sent)
    vx, vy = np.array([r["mrf_vivo_xy"] for r in mr]).T
    mx, my = np.array([r["mrf_model_xy"] for r in mr]).T
    off = float(np.median(np.hypot(vx - mx, vy - my)))
    R("main.mrf.offset_median", off, fx(1), "3.2", src + " (median offset)", "(median offset, 3.2\\textdegree)")
    R("methods.mrf.offset_median", off, fx(1), "3.2", src, "with a median offset of 3.2\\textdegree{}")
    R("methods.mrf.r_x", np.corrcoef(vx, mx)[0, 1], fx(2), "0.84", src, "correlated with r = 0.84 (azimuth) and 0.86 (elevation)")
    R("methods.mrf.r_y", np.corrcoef(vy, my)[0, 1], fx(2), "0.86", src, "correlated with r = 0.84 (azimuth) and 0.86 (elevation)")
    mn_ = mouse_neurons()
    rmap = mn_.dotmap_r_map[mn_.mrf_included == 1].to_numpy(float)  # the 531 of mr, same neurons
    R("methods.mrf.r_map", np.median(rmap), fx(2), "0.70", "tables/mouse_neurons.csv dotmap_r_map, median over the 531; computed here",
      "the two maps correlated with a median r of 0.70")
    meta = dict(zip(release_table("mouse_dotmap_meta").parameter, release_table("mouse_dotmap_meta").value))
    msrc = "tables/mouse_dotmap_meta.csv (analysis/3_in_vivo/dotmap_fits.py)"
    P("methods.mrf.dot_size", meta["dot_diameter_deg"], fx(0), "7", msrc, "black and white dots (7\\textdegree{}; 250 ms)")
    ngrid = int(round(2 * meta["grid_half_extent_deg"] / meta["step_deg"])) + 1
    P("methods.mrf.grid_n", ngrid, fint, "9", msrc, "at 9 $\\times$ 9 positions spaced by 6.2\\textdegree{}")
    P("methods.mrf.grid_step", meta["step_deg"], fx(1), "6.2", msrc, "at 9 $\\times$ 9 positions spaced by 6.2\\textdegree{}")
    P("methods.mrf.smoothing", meta["smoothing_sigma_deg"] / meta["step_deg"], "{:g}", "0.5", msrc + " smoothing_sigma_deg / step_deg",
      "the map was smoothed (Gaussian, 0.5 grid steps)")
    for k, letter, sent in (("dot_duration_ms", "250", "black and white dots (7\\textdegree{}; 250 ms)"),
                            ("window_s", "0.25", "trace in the 0.25 s after its onset minus that in the 0.25 s before"),
                            ("pupil_sd", "1.4", "lay within 1.4 SD of its median over the scan"),
                            ("upsampled", "59", "upsampled to 59 $\\times$ 59 points (cubic)"),
                            ("threshold_pct", "25", "the region above 25\\% of the map's peak"),
                            ("split_half_splits", "20", "split-half reliability above 0.5 (20 random splits")):
        P(f"methods.mrf.{k}", None, None, letter, "analysis/lab_extraction/invivo_dot_responses.py, analysis/3_in_vivo/dotmap_fits.py", sent)
    P("methods.mrf.reliability_min", 0.5, "{:g}", "0.5", "table.load_mouse (f['reliability'] > 0.5)", "split-half reliability above 0.5")
    R("methods.mrf.n", len(mr), fint, "531", src, "lay inside the grid (n = 531, 8 mice)")
    R("methods.mrf.n_mice", mice({r["scan"] for r in mr}), fint, "8", src, "lay inside the grid (n = 531, 8 mice)")
    v, m = col(mr, "mrf_vivo"), col(mr, "mrf_model")
    for key, val, letter, sent in (
            ("main.mrf.model_mrf", np.median(m), "19.7", "were slightly larger (19.7\\textdegree{} vs.\\ 16.9\\textdegree"),
            ("main.mrf.vivo_mrf", np.median(v), "16.9", "were slightly larger (19.7\\textdegree{} vs.\\ 16.9\\textdegree"),
            ("methods.mrf.vivo_median", np.median(v), "16.9", "Median MRF sizes were 16.9\\textdegree{} {\\em in vivo} (IQR 14.7--18.9"),
            ("methods.mrf.vivo_q25", np.percentile(v, 25), "14.7", "(IQR 14.7--18.9\\textdegree{})"),
            ("methods.mrf.vivo_q75", np.percentile(v, 75), "18.9", "(IQR 14.7--18.9\\textdegree{})"),
            ("methods.mrf.model_median", np.median(m), "19.7", "19.7\\textdegree{} on the model (18.0--21.7\\textdegree{})"),
            ("methods.mrf.model_q25", np.percentile(m, 25), "18.0", "19.7\\textdegree{} on the model (18.0--21.7\\textdegree{})"),
            ("methods.mrf.model_q75", np.percentile(m, 75), "21.7", "19.7\\textdegree{} on the model (18.0--21.7\\textdegree{})"),
            ("table1.mrf_vivo", np.median(v), "16.9", "& awake & L2/3 2P & MRF & 16.9\\textdegree{} & 100"),
            ("table1.mrf_model", np.median(m), "19.7", "Model & -- & -- & MRF & 19.7\\textdegree{} & 100"),
            ("table1.mei", np.median(col(mr, "mei")), "25.2", "Model & -- & -- & MEI & 25.2\\textdegree{} & --")):
        R(key, float(val), fx(1), letter, src, sent)
    R("legend.c.mrf_vivo", np.median(v), fx(0), "17", src, "The MRF is 17\\textdegree{} in vivo and 20\\textdegree{} on the model")
    R("legend.c.mrf_model", np.median(m), fx(0), "20", src, "The MRF is 17\\textdegree{} in vivo and 20\\textdegree{} on the model")
    R("legend.c.mei", np.median(col(mr, "mei")), fx(0), "25", src + " (MEI of the 531 with an in vivo MRF, as figure c)",
      "the MEI 25\\textdegree{}")
    R("main.mrf.mei_rounded", np.median(col(mr, "mei")), fx(0), "25", src + " (MEI of the 531 with an in vivo MRF, as figure c)",
      "and thus smaller than the MEI (25\\textdegree{}; medians;")
    R("methods.srf_vivo.mrf_fu_mice", np.median(v), fx(1), "16.9", src, "(16.9\\textdegree{} in Fu et al.'s mice)")
    R("legend.b.mei_over_mrf", np.median(ratio), fx(1), "1.5", src, "The MEI is 1.5 times the MRF (531 neurons, 8 mice of Fu et al.)")
    R("legend.b.n_mei", len(ratio), fint, "531", src, "The MEI is 1.5 times the MRF (531 neurons, 8 mice of Fu et al.)")
    R("legend.b.n_mice_fu", mice({r["scan"] for r in mr}), fint, "8", src, "(531 neurons, 8 mice of Fu et al.)")
    R("table1.footnote_b.n_mrf", len(mr), fint, "531", src, "MRF and MEI, the 531 with an {\\em in vivo} MRF")
    # in vivo MRF by group (Methods, "Summation fields on the models")
    for g, sel, letter_v, letter_n in (("peak", peak, "16.8", "398"), ("nopeak", nopeak, "16.9", "133")):
        vv = col(mr, "mrf_vivo", sel)
        sent = "(medians, 16.8\\textdegree{} and 16.9\\textdegree{}; n = 398 and 133 of the 531 neurons"
        R(f"methods.srf_models.mrf_vivo_{g}", np.median(vv), fx(1), letter_v, src, sent)
        R(f"methods.srf_models.mrf_vivo_{g}_n", len(vv), fint, letter_n, src, sent)
    R("methods.srf_models.mrf_vivo_n_of", len(mr), fint, "531", src, "n = 398 and 133 of the 531 neurons")
    # Welch tests of Fig. 1b (figure)
    t = F["b3"]["test"]
    R("legend.b.p_neurons", t["neurons"]["p"], fpow, "10\\textsuperscript{-22}", SRC_FIG + " b3.test.neurons",
      "*, p $<$ 10\\textsuperscript{-22}, Welch t-test on log ratios")
    R("methods.stats.p_neurons", t["neurons"]["p"], fpow, "10\\textsuperscript{-22}", SRC_FIG + " b3.test.neurons",
      "across neurons (531 and 222; p $<$ 10\\textsuperscript{-22})")
    R("methods.stats.p_neurons_n_mei", t["neurons"]["n"][0], fint, "531", SRC_FIG, "across neurons (531 and 222;")
    R("methods.stats.p_neurons_n_srf", t["neurons"]["n"][1], fint, "222", SRC_FIG, "across neurons (531 and 222;")
    R("methods.stats.p_mice", t["mice"]["p"], fx(3), "6 $\\times$ 10\\textsuperscript{-5}", SRC_FIG + " b3.test.mice",
      "across mouse means (8 and 5 mice; p = 6 $\\times$ 10\\textsuperscript{-5})")
    R("methods.stats.p_mice_n_fu", t["mice"]["n"][0], fint, "8", SRC_FIG, "across mouse means (8 and 5 mice;")
    R("methods.stats.p_mice_n_st", t["mice"]["n"][1], fint, "5", SRC_FIG, "across mouse means (8 and 5 mice;")
    return mr


def matisse(F):
    """In vivo sRF_high (fast scans; the release's tables/invivo_size_tuning.csv)."""
    mt = RI.invivo_summary()
    c = mt["criteria"]
    src = "tables/invivo_size_tuning.csv (selection: curve reliability >= 0.7)"

    def sel(r, off):
        m, s_ = r["mrf"], r["size"]
        return bool(r["resp_rel"] >= c["min_resp_rel"] and s_["responsive"] and np.nan_to_num(s_["curve_rel"], nan=-1) >= 0.7
                    and m.get("ok") and not m["border"] and m["rel"] >= c["min_map_rel"] and m["offset"] <= off)
    fast = [k for k, d in mt["scans"].items() if d.get("protocol") == "fast"]
    out = {}
    for off in c["max_offset"]:
        v = [(k, r) for k in fast for r in mt["scans"][k]["units"].values() if sel(r, off)]
        mr = np.array([r["mrf"]["d25"] for _, r in v])
        pk = np.array([r["size"]["peak"] for _, r in v])
        out[off] = dict(n=len(v), ratio=pk / mr, peak=pk, mrf=mr, mice=mice({k for k, _ in v}))
    m10, m5 = out[10.0], out[5.0]
    sd = float(np.std(m10["ratio"], ddof=1))
    R("main.mrf.srf_high_over_mrf", np.median(m10["ratio"]), fx(1), "0.8", src, "was 0.8 times the MRF at the median")
    R("main.mrf.n_mice_other", m10["mice"], fint, "5", src, "In 5 other mice, we mapped each neuron's MRF")
    for key, sent in (("main.mrf", "In the 222 neurons whose MRF was centered on the stimulus, sRF\\textsubscript{high} / MRF was 0.81 $\\pm$ 0.98"),
                      ("methods.stats", "sRF\\textsubscript{high} / MRF, 0.81 $\\pm$ 0.98, n = 222)")):
        R(f"{key}.srf_high_over_mrf_median", np.median(m10["ratio"]), fx(2), "0.81", src, sent,
          note="depends on scan and unit order through one shared RNG (cross-validated direction choice)")
        R(f"{key}.srf_high_over_mrf_sd", sd, fx(2), "0.98", src + "; SD (ddof 1) computed here", sent)
        R(f"{key}.srf_high_n", m10["n"], fint, "222", src, sent)
    R("main.mrf.srf_high_vivo", np.median(m10["peak"]), fx(0), "20.1", src, "(20\\textdegree{} vs.\\ 20.1\\textdegree; Fig.~1c)")
    R("table1.srf_high_vivo", np.median(m10["peak"]), fx(1), "20.1", src, "& sRF\\textsubscript{high} & 20.1\\textdegree{} & 100")
    R("main.mrf.srf_high_vivo_rounded", np.median(m10["peak"]), fx(0), "20", src, "in an independent dataset, was 20\\textdegree{} (0.9 times the MRF)")
    R("methods.srf_vivo.mrf_median", np.median(m10["mrf"]), fx(1), "21.0", src, "The median MRF in this dataset was 21.0\\textdegree{}")
    P("methods.srf_vivo.nopeak_si", PEAK_SI, "{:g}", "0.05", "config.PEAK_SI", "(SI $<$ 0.05; SI as defined in the next section)")
    R("legend.c.srf_high_vivo", np.median(m10["peak"]), fx(0), "20", src, "sRF\\textsubscript{high} 20\\textdegree{} both in vivo and on the model")
    R("legend.b.srf_over_mrf", np.median(m10["ratio"]), fx(1), "0.8", src, "sRF\\textsubscript{high} is 0.8 times the MRF (222 neurons, 5 mice")
    R("legend.b.n_srf", m10["n"], fint, "222", src, "(222 neurons, 5 mice of an independent dataset)")
    R("legend.b.n_mice_st", m10["mice"], fint, "5", src, "(222 neurons, 5 mice of an independent dataset)")
    R("methods.srf_vivo.n", m10["n"], fint, "222", src, "of the aperture center (n = 222;")
    P("methods.srf_vivo.max_offset", 10.0, fx(0), "10", src + " criteria.max_offset", "their MRF center lay within 10\\textdegree{}")
    P("methods.srf_vivo.check_offset", 5.0, fx(0), "5", src + " criteria.max_offset", "5\\textdegree{}, n = 72, gave a median")
    R("methods.srf_vivo.n_5deg", m5["n"], fint, "72", src, "5\\textdegree{}, n = 72, gave a median")
    R("methods.srf_vivo.ratio_5deg", np.median(m5["ratio"]), fx(2), "0.62", src, "of 0.62)")
    P("methods.srf_vivo.resp_rel_min", c["min_resp_rel"], "{:g}", "0.9", src + " criteria.min_resp_rel",
      "split-half reliability of the response matrix $\\geq$ 0.9")
    P("methods.srf_vivo.curve_rel_min", 0.7, "{:g}", "0.7", "selection of the in vivo size-tuning neurons (curve_rel >= 0.7)",
      "correlation of the two cross-validated curves $\\geq$ 0.7")
    P("methods.srf_vivo.map_rel_min", c["min_map_rel"], "{:g}", "0.5", src + " criteria.min_map_rel", "with a map reliability $\\geq$ 0.5")
    st, arr = RI.invivo_sizes_table(), RI.invivo_arrays()
    near = (st.mrf_offset_deg <= 10.0).to_numpy()
    R("methods.srf_vivo.dog_ratio", np.median((st.dog_peak_deg / st.mrf_d25_deg)[near]), fx(2), "0.71",
      "tables/invivo_size_tuning.csv dog_peak_deg / mrf_d25_deg (fitted peak / MRF, RF within 10 deg)", "gave a similar ratio (0.71)")
    D, mrf_ = arr["disk_diameter_deg"], st.mrf_d25_deg.to_numpy()[near]
    po = D[np.argmax(arr["pref_orientation_curve"][near], 1)] / mrf_
    R("methods.srf_vivo.pref_orientation_ratio", np.median(po), fx(2), "0.76",
      "arrays/invivo_size_tuning.h5 pref_orientation_curve (preferred orientation, RF within 10 deg)", "rather than the best direction (0.76)")
    P("methods.srf_vivo.dot_size", np.mean([mt["scans"][k]["dot_size_deg"] for k in fast]), fx(1), "7.8", src + " scans.dot_size_deg",
      "(dots of 7.8\\textdegree{}; MRF as above)")
    D7 = np.array(next(iter(mt["scans"][fast[0]]["units"].values()))["size"]["D"])
    P("methods.srf_vivo.disk_min", D7.min(), fx(0), "10", src + " units.size.D", "disks of drifting orientation-filtered noise (10--70\\textdegree{} in")
    P("methods.srf_vivo.disk_max", D7.max(), fx(0), "70", src + " units.size.D", "disks of drifting orientation-filtered noise (10--70\\textdegree{} in")
    P("methods.srf_vivo.disk_step", np.median(np.diff(D7)), fx(0), "10", src + " units.size.D", "10\\textdegree{} steps; 8 directions")
    for k, letter, sent in (("n_directions", "8", "10\\textdegree{} steps; 8 directions; 100 trials per size and direction"),
                            ("n_trials", "100", "8 directions; 100 trials per size and direction"),
                            ("contrast", "100", "100\\% Michelson contrast)")):
        P(f"methods.srf_vivo.{k}", None, None, letter, "Jiakun Fu's Matisse2 protocol; analysis/lab_extraction/matisse_size_extract.py", sent)
    # model sRF_high with the in vivo noise (figure c)
    sm = F["c"]["srf_model"]
    R("main.mrf.srf_high_model", sm["median"], fx(0), "20", SRC_FIG + " c.srf_model (results/mouse/matisse_model)",
      "matched the one measured {\\em in vivo} (20\\textdegree{} vs.\\ 20.1\\textdegree")
    R("table1.srf_high_model_noise", sm["median"], fx(0), "20", SRC_FIG + " c.srf_model", "Model, noise as {\\em in vivo} & -- & -- & sRF\\textsubscript{high} & 20\\textdegree{}")
    R("legend.c.srf_high_model", sm["median"], fx(0), "20", SRC_FIG + " c.srf_model", "sRF\\textsubscript{high} 20\\textdegree{} both in vivo and on the model")
    R("methods.srf_vivo.model_n", sm["n"], fint, "1,324", SRC_FIG + " c.srf_model.n", "(n = 1,324 neurons with finite fields)")
    R("table1.footnote_b.n_noise", sm["n"], fint, "1,324", SRC_FIG + " c.srf_model.n", "noise as {\\em in vivo}, the 1,324 with a finite field")
    for k, letter, sent in (("model_n_directions", "8", "the first frame of each of the 8 directions"),
                            ("model_shifts", "289", "position (289 shifts within $\\pm$8 pixels)"),
                            ("model_shift_px", "8", "(289 shifts within $\\pm$8 pixels)"),
                            ("model_centre_pct", "95", "reached 95\\% of its maximum)")):
        P(f"methods.srf_vivo.{k}", None, None, letter, "analysis/3_in_vivo/matisse_model_optimal.py (SHIFT = 8 -> 17 x 17 = 289 shifts)", sent)


def sizes(rows, mr, F):
    src = SRC_TABLE + " (summation_rule.json slope / slope100; energy_sizes.json mei_z)"
    R("table1.srf_high_gratings", np.median(col(rows, "hi")), fx(1), "26.1", src + "; all neurons",
      "Model, gratings\\textsuperscript{b} & -- & -- & sRF\\textsubscript{high} & 26.1\\textdegree{}")
    R("table1.footnote_b.n_all", len(rows), fint, "1,330", src, "\\textsuperscript{b}All 1,330 {\\em in silico} neurons")
    n_pk, n_np = len([r for r in rows if peak(r)]), len([r for r in rows if nopeak(r)])
    R("main.groups.share_peak", 100 * n_pk / len(rows), fx(0), "65", SRC_TABLE + " (neurons with a peak / analysed neurons)",
      "We focus on the 858 neurons with a peak (65\\%)")
    for key, n_, letter, sent in (
            ("main.groups.n_peak", n_pk, "858", "From here on, we report the 858 neurons with a peak"),
            ("main.groups.n_nopeak", n_np, "471", "The 471 neurons without a peak are described in the last section"),
            ("legend.groups.n_peak", n_pk, "858", "SI $\\geq$ 0.05 (n = 858 in silico neurons)"),
            ("legend.groups.n_nopeak", n_np, "471", "SI $<$ 0.05 (n = 471)"),
            ("methods.srf_models.n_peak", n_pk, "858", "were taken to have a size-tuning peak (n = 858)"),
            ("methods.srf_models.n_nopeak", n_np, "471", "0.05 to have none (n = 471)"),
            ("main.nopeak.n", n_np, "471", "In these 471 {\\em in silico} neurons"),
            ("legend.k.n_nopeak", n_np, "471", "without a size-tuning peak (n = 471)")):
        R(key, n_, fint, letter, SRC_TABLE + " (SI = summation_rule.json si100)", sent)
    for key, letter, sent in (("main.groups.si_threshold", "0.05", "(suppression index, SI $\\geq$ 0.05)"),
                              ("legend.groups.si_threshold", "0.05", "Neurons with a size-tuning peak have SI $\\geq$ 0.05"),
                              ("methods.srf_models.si_threshold", "0.05", "Neurons with SI $\\geq$ 0.05 were taken to have")):
        P(key, PEAK_SI, "{:g}", letter, "config.PEAK_SI", sent)
    P("main.groups.si_threshold_pct", 100 * PEAK_SI, fx(0), "5", "config.PEAK_SI",
      "at least 5\\% below its maximum response")
    pk = lambda k: np.median(col(rows, k, peak))  # noqa: E731
    npk = lambda k: np.median(col(rows, k, nopeak))  # noqa: E731
    sent_pk = "Median sizes with a peak: sRF\\textsubscript{high} 22.7\\textdegree{}, sRF\\textsubscript{low} 26.2\\textdegree{}, MEI 25.7\\textdegree{}"
    sent_np = "without a peak: 35.8\\textdegree{}, 38.1\\textdegree{} and 27.8\\textdegree{}"
    R("methods.srf_models.srf_high_peak", pk("hi"), fx(1), "22.7", src, sent_pk)
    R("methods.srf_models.srf_low_peak", pk("lo"), fx(1), "26.2", src, sent_pk)
    R("methods.srf_models.mei_peak", pk("mei"), fx(1), "25.7", src, sent_pk)
    R("methods.srf_models.srf_high_nopeak", npk("hi"), fx(1), "35.8", src, sent_np)
    R("methods.srf_models.srf_low_nopeak", npk("lo"), fx(1), "38.1", src, sent_np)
    R("methods.srf_models.mei_nopeak", npk("mei"), fx(1), "27.8", src, sent_np)
    sent = "were larger than the MEI (35.8\\textdegree{} and 38.1\\textdegree{} versus 27.8\\textdegree{})"
    R("main.nopeak.srf_high", npk("hi"), fx(1), "35.8", src, sent)
    R("main.nopeak.srf_low", npk("lo"), fx(1), "38.1", src, sent)
    R("main.nopeak.mei", npk("mei"), fx(1), "27.8", src, sent)
    R("main.nopeak.mrf_vivo", np.median(col(mr, "mrf_vivo", nopeak)), fx(0), "17", src + "; in vivo MRF of the 133 with one",
      "was about half their size (17\\textdegree{}; Fig.~1k)")
    R("legend.e.mei_median", pk("mei"), fx(0), "26", src, "Dashed line, median MEI (26\\textdegree{})")
    # MEI contrast (Methods, "Summation fields on the models"; main text "about 14%")
    mc = np.array([RI.mei_contrast()[s] for s in FU_SCANS])
    csrc = "tables/mei_contrast.csv michelson (per scan)"
    R("main.srf.low_contrast", np.median(mc), fpct(0), "14", csrc + "; median over scans", "at low contrast (about 14\\%; sRF\\textsubscript{low};")
    R("methods.srf_models.mei_contrast_lo", mc.min(), fpct(1), "13.7", csrc, "13.7--15.2\\% Michelson contrast across scans")
    R("methods.srf_models.mei_contrast_hi", mc.max(), fpct(1), "15.2", csrc, "13.7--15.2\\% Michelson contrast across scans")
    # example neurons of the legend
    ex_d = F["row2"]["d_examples"][0]
    R("legend.d.si", ex_d["si"], fx(2), "0.54", SRC_FIG + " row2.d_examples", "Example in silico neuron with a size-tuning peak (SI 0.54)")
    R("legend.f.si", F["row2"]["f_example"]["si"], fx(2), "0.33", SRC_FIG + " row2.f_example",
      "an example neuron whose MEI is smaller than its sRF\\textsubscript{low} (SI 0.33)")
    rec_key = F["row4"]["k_no_peak"]["fs_columns"][0]["title"]
    s_, u_ = rec_key.split(":")
    si_rec = next(r["si"] for r in rows if r["scan"] == s_ and r["u"] == u_)
    R("legend.k.si_recorded", si_rec, fx(2), "0.00", SRC_TABLE + f" ({rec_key})", "(In silico neuron; SI 0.00)")


# ==== surrounds re-optimised beyond sRF_low (Fig. 1g) ================================================================

def reopt(rows, F):
    nd = mouse_neurons()  # same order as rows
    assert len(nd) == len(rows)
    for r, f_, s_ in zip(rows, nd.fac_mod_reopt_x1_pct, nd.sup_mod_reopt_x1_pct):
        if np.isfinite(f_):
            r["reopt/fac"], r["reopt/sup"] = float(f_), float(s_)
    src = "release tables/mouse_neurons.csv fac_mod_reopt_x1_pct, sup_mod_reopt_x1_pct (results/mouse/reopt_outside_srf_<scan>.json seedsib: fac_reopt, sup_reopt); Fu et al.'s surrounds: " + SRC_TABLE + " facilitatory|suppressive/x0"
    g = F["row2"]["g"]
    vf = g["fac"]["groups"][f"SI ≥ {PEAK_SI:g}"]["violins"]["Re-opt."]
    for grp, sel in (("peak", peak), ("nopeak", nopeak)):
        fac_r, sup_r = col(rows, "reopt/fac", sel), col(rows, "reopt/sup", sel)
        fac_o, sup_o = col(rows, "facilitatory/x0", sel), col(rows, "suppressive/x0", sel)
        if grp == "peak":
            sent = "With a peak (n = 858), the re-optimized facilitatory surrounds gave +13.6\\% (95\\% CI 12.7--14.6; 97\\% of neurons facilitated) against +21.9\\%"
            R("methods.reopt.peak.n", len(fac_r), fint, "858", src, "With a peak (n = 858), the re-optimized")
            R("methods.reopt.peak.fac", med(fac_r), fx(1, True), "+13.6", src, sent)
            R("methods.reopt.peak.fac_ci_lo", vf["ci"][0], fx(1), "12.7", SRC_FIG + " row2.g (bootstrap, 2,000 resamples, seed 0)", sent)
            R("methods.reopt.peak.fac_ci_hi", vf["ci"][1], fx(1), "14.6", SRC_FIG + " row2.g", sent)
            R("methods.reopt.peak.fac_share", share_pos(fac_r), fpct(0), "97", src, sent)
            R("methods.reopt.peak.fac_fu", med(fac_o), fx(1, True), "+21.9", src, sent)
            sent = "and the suppressive surrounds $-$39.8\\% against $-$42.6\\%"
            R("methods.reopt.peak.sup", med(sup_r), fx(1, True), "$-$39.8", src, sent)
            R("methods.reopt.peak.sup_fu", med(sup_o), fx(1, True), "$-$42.6", src, sent)
            R("main.reopt.share_facilitated", share_pos(fac_r), fpct(0), "97", src,
              "The re-optimized facilitatory surrounds still facilitated 97\\% of the neurons")
            R("main.reopt.retained", med(fac_r) / med(fac_o), fround10, "60", src + "; ratio of the medians",
              "retained about 60\\% of the original facilitation")
            sent = "facilitation goes from +22\\% to +14\\% and suppression from $-$43\\% to $-$40\\%"
            R("legend.g.fac_fu", med(fac_o), fx(0, True), "+22", src, sent)
            R("legend.g.fac_reopt", med(fac_r), fx(0, True), "+14", src, sent)
            R("legend.g.sup_fu", med(sup_o), fx(0, True), "$-$43", src, sent)
            R("legend.g.sup_reopt", med(sup_r), fx(0, True), "$-$40", src, sent)
        else:
            sent = "Without a peak (n = 471), they gave +8.7\\% against +27.4\\% (96\\% facilitated) and $-$13.6\\% against $-$31.9\\%"
            R("methods.reopt.nopeak.n", len(fac_r), fint, "471", src, sent)
            R("methods.reopt.nopeak.fac", med(fac_r), fx(1, True), "+8.7", src, sent)
            R("methods.reopt.nopeak.fac_fu", med(fac_o), fx(1, True), "+27.4", src, sent)
            R("methods.reopt.nopeak.fac_share", share_pos(fac_r), fpct(0), "96", src, sent)
            R("methods.reopt.nopeak.sup", med(sup_r), fx(1, True), "$-$13.6", src, sent)
            R("methods.reopt.nopeak.sup_fu", med(sup_o), fx(1, True), "$-$31.9", src, sent)
            sent_m = "(+9\\% and $-$14\\%, against +27\\% and $-$32\\% for the surrounds of Fu et al.)"  # main text, first Results section on neurons without a peak
            R("main.nopeak.reopt_fac", med(fac_r), fx(0, True), "+9", src, sent_m)
            R("main.nopeak.reopt_sup", med(sup_r), fx(0, True), "$-$14", src, sent_m)
            R("main.nopeak.fu_fac", med(fac_o), fx(0, True), "+27", src, sent_m)
            R("main.nopeak.fu_sup", med(sup_o), fx(0, True), "$-$32", src, sent_m)
    try:
        from fu2026_letter_reply.mouse.mei import SURROUND_PARAMS
    except Exception:  # torch / submodule missing
        SURROUND_PARAMS = {}
    P("methods.reopt.surround_sd", SURROUND_PARAMS.get("surround_std"), "{:g}", "0.1", "mouse.mei.SURROUND_PARAMS surround_std "
      "(the budget of the re-optimisation, analysis/4_surround_controls/reopt_outside_srf.py)", "(SD 0.1 weighted by one minus the MEI mask over the whole")
    P("methods.stats.n_boot", 2000, fint, "2,000", "figures/fig1_parts.ci_median (n=2000, rng seed 0)",
      "intervals of the median (2,000 resamples over neurons)")
    P("methods.stats.ci_pct", 95, fint, "95", "figures/fig1_parts.ci_median (2.5th-97.5th percentiles)",
      "Confidence intervals are 95\\% percentile bootstrap intervals")


# ==== surround alone (surround_alone_vs_centre.py) ===================================================================

def alone():
    CONDS = (("whole", "whole", None), ("beyond sRF_low", "beyond", None))
    nd = mouse_neurons()  # alone_* / with_mei_*: tables/mouse_neurons_extra.csv, rows only for neurons with all eight values
    nd = nd[nd.alone_fac_whole.notna()]
    rows = []
    for n_ in nd.itertuples():
        rows.append({(kind, lab, w): float(getattr(n_, f"{'alone' if w == 'alone' else 'with_mei'}_{kind[:3]}_{tag}"))
                     for kind in ("facilitatory", "suppressive") for lab, tag, _ in CONDS for w in ("alone", "with")})
    src = ("release tables/mouse_neurons_extra.csv alone_* / with_mei_* (results/mouse/<scan>_..._seedsib/surround_alone.json + "
           "surround_outside_gsf.json), as surround_alone_vs_centre.py")
    R("methods.alone.n", len(rows), fint, "1,323", src, "(medians; n = 1,323 neurons with all conditions)")
    out = {}
    for kind in ("facilitatory", "suppressive"):
        for lab, _, _ in CONDS:
            al = np.array([r[kind, lab, "alone"] for r in rows])
            wi = np.array([r[kind, lab, "with"] for r in rows])
            s = 1 if kind == "facilitatory" else -1
            out[kind, lab] = (np.median(al), np.median(wi), np.median(wi) / np.median(al), np.mean(s * wi > s * al))
    sents = {("facilitatory", "whole"): "Facilitatory surrounds gave 0.118 alone and 0.304 with the MEI when whole (2.6 times as much; more with the MEI in 96\\% of neurons)",
             ("facilitatory", "beyond sRF_low"): "and 0.036 and 0.112 beyond sRF\\textsubscript{low} (3.1 times; 93\\%)",
             ("suppressive", "whole"): "Suppressive surrounds gave $-$0.074 and $-$0.504 when whole (6.8 times; 100\\%)",
             ("suppressive", "beyond sRF_low"): "and $-$0.055 and $-$0.337 beyond sRF\\textsubscript{low} (6.2 times; 98\\%)"}
    letters = {("facilitatory", "whole"): ("0.118", "0.304", "2.6", "96"), ("facilitatory", "beyond sRF_low"): ("0.036", "0.112", "3.1", "93"),
               ("suppressive", "whole"): ("$-$0.074", "$-$0.504", "6.8", "100"), ("suppressive", "beyond sRF_low"): ("$-$0.055", "$-$0.337", "6.2", "98")}
    for (kind, lab), (a_, w_, fold, larger) in out.items():
        k = f"methods.alone.{kind[:3]}_{'whole' if lab == 'whole' else 'beyond'}"
        la = letters[kind, lab]
        R(k + ".alone", a_, fx(3), la[0], src, sents[kind, lab])
        R(k + ".with_mei", w_, fx(3), la[1], src, sents[kind, lab])
        R(k + ".fold", fold, fx(1), la[2], src, sents[kind, lab])
        R(k + ".larger_pct", larger, fpct(0), la[3], src, sents[kind, lab])


# ==== null models (Models A, B), simulated neurons with a patchy surround ============================================

def nulls(F, rows):
    src = "tables/null_models.csv, columns {fac,sup}_{full,reopt}_{truth,sibling}_pct (per neuron; medians as figures/fig1.py g)"
    d = {k: {t: {w: RN.models(t)[f"{k}_{w}_pct"].dropna().to_numpy() for w in ("full_truth", "reopt_truth", "reopt_sibling")}
             for t in ("gauss", "gauss_norm")} for k in ("fac", "sup")}
    m = {(k, t, w): float(np.median(d[k][t][w])) for k in d for t in ("gauss", "gauss_norm")
         for w in ("full_truth", "reopt_truth", "reopt_sibling")}
    n_ = {t: len(d["fac"][t]["full_truth"]) for t in ("gauss", "gauss_norm")}
    R("main.null.reopt_A", m["fac", "gauss", "reopt_truth"], fx(1, True), "+0.4", src,
      "the gap control removed the apparent facilitation in each (medians, +0.4\\% and $-$1.8\\%)")
    R("main.null.reopt_B", m["fac", "gauss_norm", "reopt_truth"], fx(1, True), "$-$1.8", src,
      "the gap control removed the apparent facilitation in each (medians, +0.4\\% and $-$1.8\\%)")
    sent = "simulated neurons without a facilitatory surround (150 each; Methods)"
    R("legend.g.null_n_A", n_["gauss"], fint, "150", src, sent)
    R("legend.g.null_n_B", n_["gauss_norm"], fint, "150", src, sent)
    sent = "with the surrounds of Fu et al., facilitation of +20\\% and +18\\% and suppression of $-$21\\% and $-$23\\%"
    R("legend.g.null_A_fu", m["fac", "gauss", "full_truth"], fx(0, True), "+20", src, sent)
    R("legend.g.null_B_fu", m["fac", "gauss_norm", "full_truth"], fx(0, True), "+18", src, sent)
    R("legend.g.null_A_fu_sup", m["sup", "gauss", "full_truth"], fx(0, True), "$-$21", src, sent)
    R("legend.g.null_B_fu_sup", m["sup", "gauss_norm", "full_truth"], fx(0, True), "$-$23", src, sent)
    sent = "re-optimized, +0.4\\% and $-$2\\%, and $-$0.4\\% and $-$5\\%"
    R("legend.g.null_A_reopt", m["fac", "gauss", "reopt_truth"], fx(1, True), "+0.4", src, sent)
    R("legend.g.null_B_reopt", m["fac", "gauss_norm", "reopt_truth"], fx(0, True), "$-$2", src, sent)
    R("legend.g.null_A_reopt_sup", m["sup", "gauss", "reopt_truth"], fx(1, True), "$-$0.4", src, sent)
    R("legend.g.null_B_reopt_sup", m["sup", "gauss_norm", "reopt_truth"], fx(0, True), "$-$5", src, sent)
    sent = "facilitated the simulated neurons by +20.4\\% (Model A) and +18.0\\% (Model B)"
    R("methods.null.fac_fu_A", m["fac", "gauss", "full_truth"], fx(1, True), "+20.4", src, sent)
    R("methods.null.fac_fu_B", m["fac", "gauss_norm", "full_truth"], fx(1, True), "+18.0", src, sent)
    sent = "by +0.4\\% and $-$1.8\\% (medians); on the evaluators, by +0.8\\% and +1.3\\%"
    R("methods.null.fac_reopt_A", m["fac", "gauss", "reopt_truth"], fx(1, True), "+0.4", src, sent)
    R("methods.null.fac_reopt_B", m["fac", "gauss_norm", "reopt_truth"], fx(1, True), "$-$1.8", src, sent)
    R("methods.null.fac_reopt_eval_A", m["fac", "gauss", "reopt_sibling"], fx(1, True), "+0.8", src, sent)
    R("methods.null.fac_reopt_eval_B", m["fac", "gauss_norm", "reopt_sibling"], fx(1, True), "+1.3", src, sent)
    sent = "changed the response by $-$21.2\\% (Model A) and $-$23.3\\% (Model B)"
    R("methods.null.sup_fu_A", m["sup", "gauss", "full_truth"], fx(1, True), "$-$21.2", src, sent)
    R("methods.null.sup_fu_B", m["sup", "gauss_norm", "full_truth"], fx(1, True), "$-$23.3", src, sent)
    sent = "by $-$0.4\\% and $-$4.6\\%; on the evaluators, by $-$0.9\\% and $-$3.5\\%"
    R("methods.null.sup_reopt_A", m["sup", "gauss", "reopt_truth"], fx(1, True), "$-$0.4", src, sent)
    R("methods.null.sup_reopt_B", m["sup", "gauss_norm", "reopt_truth"], fx(1, True), "$-$4.6", src, sent)
    R("methods.null.sup_reopt_eval_A", m["sup", "gauss", "reopt_sibling"], fx(1, True), "$-$0.9", src, sent)
    R("methods.null.sup_reopt_eval_B", m["sup", "gauss_norm", "reopt_sibling"], fx(1, True), "$-$3.5", src, sent)
    # calibration of the slope rule on the simulated neurons (null-twin set; field radius in units of sigma)
    csrc = "tables/null_models.csv lo_truth_deg / 2 / sigma_deg (the 150 simulated neurons of each null-twin set)"
    for t, lab, letters in (("gauss", "A", ("3.2", "3.16", "3.28")), ("gauss_norm", "B", ("2.9", "2.89", "3.02"))):
        tb = RN.models(t)
        tb = tb[tb.lo_truth_deg.notna()]
        v = (tb.lo_truth_deg / 2 / tb.sigma_deg).to_numpy()
        sent = ("placed the summation field at a radius of 3.2$\\sigma$ (Model A; IQR 3.16--3.28$\\sigma$)" if lab == "A" else
                "and 2.9$\\sigma$ (Model B; 2.89--3.02$\\sigma$)")
        R(f"methods.srf_models.null_field_{lab}", np.median(v), fx(1), letters[0], csrc, sent,
          note="the reply prints 3.2 sigma; the files give 3.27 sigma for Model A" if lab == "A" else None)
        R(f"methods.srf_models.null_field_{lab}_q25", np.percentile(v, 25), fx(2), letters[1], csrc, sent)
        R(f"methods.srf_models.null_field_{lab}_q75", np.percentile(v, 75), fx(2), letters[2], csrc, sent)
        R(f"methods.srf_models.null_n_{lab}", len(v), fint, "150", csrc, "On 150 simulated neurons of each model")
    bsrc = "tables/null_models.csv fac_kept_truth_pct (distance profile, truth, beyond at R = 1)"
    sent = "beyond which neither model kept facilitation (medians +0.0\\% and $-$0.6\\%)"
    for t, lab, letter in (("gauss", "A", "+0.0"), ("gauss_norm", "B", "$-$0.6")):
        v = RN.models(t).fac_kept_truth_pct.to_numpy(float)
        R(f"methods.srf_models.null_beyond_{lab}", np.median(v), fx(1, True), letter, bsrc, sent)
    sw = RN.sweep()
    sw = sw[sw.population.isin(("Model A, sibling twin", "Model B, sibling twin"))]
    vals = [m_ for k in ("Model A, sibling twin", "Model B, sibling twin") for m_ in
            sw[(sw.population == k) & (sw.rule == "slope") & (sw.threshold >= 0.002 - 1e-9) & (sw.threshold <= 0.005 + 1e-9)].median_pct]
    vals_pct = [m_ for k in ("Model A, sibling twin", "Model B, sibling twin") for m_ in
                sw[(sw.population == k) & (sw.rule == "pct") & sw.threshold.isin((97.5, 99.0, 99.25))].median_pct]
    R("methods.srf_models.less_strict_max", max(vals), fx(0, True), "+3",
      "tables/null_threshold_sweep.csv (sibling twin medians, slope thresholds 0.2-0.5%/deg on the fitted curves); max",
      "left up to +3\\% facilitation beyond the field on the evaluators of the null models",
      note=f"slope rule 0.2-0.5%/deg: up to {max(vals):+.2f}%; percent-of-maximum rules matched to 0.2-0.5%/deg "
           f"(97.5-99.25%): up to {max(vals_pct):+.2f}%")
    P("methods.srf_models.less_strict_lo", None, None, "0.2", "tables/null_threshold_sweep.csv (sweep)", "(0.2--0.5\\% per degree)")
    P("methods.srf_models.less_strict_hi", None, None, "0.5", "tables/null_threshold_sweep.csv (sweep)", "(0.2--0.5\\% per degree)")
    P("methods.srf_models.three_sigma", 3, fint, "3", "common.size_tuning (SLOPE_RATE comment: the 3-sigma size of Model A)",
      "whose envelope out to a radius of 3$\\sigma$")
    R("methods.srf_models.three_sigma_drive", 1 - math.exp(-4.5), fpct(0), "99",
      "analytic: a disk of radius 3 sigma on a linear Gaussian filter, 1 - exp(-9/2); computed here",
      "(a disk of this radius gives 99\\% of the maximal response)",
      note="the fitted Model A curves give 99.18% (from a script that is not part of this repository)")
    # null-model construction parameters (mouse.ground_truth)
    from fu2026_letter_reply.mouse import ground_truth as GT
    from fu2026_letter_reply.mouse import GEOMETRY as G
    gsrc = "mouse.ground_truth"
    P("methods.null.pool_size", GT.POOL_SIZE, fint, "10,000", gsrc + ".POOL_SIZE", "pool of 10,000 Gabor filters spread over the image")
    sent = "envelope SD $\\sigma$ 5.8--9.7\\textdegree{}, 0.4--0.6 cycles per $\\sigma$ (0.04--0.10 cycles per degree)"
    P("methods.null.sigma_lo", GT.SIGMA_PX[0] * G.deg_per_px, fx(1), "5.8", gsrc + ".SIGMA_PX x GEOMETRY.deg_per_px", sent)
    P("methods.null.sigma_hi", GT.SIGMA_PX[1] * G.deg_per_px, fx(1), "9.7", gsrc + ".SIGMA_PX x GEOMETRY.deg_per_px", sent)
    P("methods.null.cyc_per_sigma_lo", GT.CYCLES_PER_SIGMA[0], fx(1), "0.4", gsrc + ".CYCLES_PER_SIGMA", sent)
    P("methods.null.cyc_per_sigma_hi", GT.CYCLES_PER_SIGMA[1], fx(1), "0.6", gsrc + ".CYCLES_PER_SIGMA", sent)
    P("methods.null.cpd_lo", GT.CYCLES_PER_SIGMA[0] / (GT.SIGMA_PX[1] * G.deg_per_px), fx(2), "0.04", gsrc + " (cycles per sigma / sigma)", sent)
    P("methods.null.cpd_hi", GT.CYCLES_PER_SIGMA[1] / (GT.SIGMA_PX[0] * G.deg_per_px), fx(2), "0.10", gsrc + " (cycles per sigma / sigma)", sent)
    sent = "within $\\pm$7.8\\textdegree{} horizontally and $\\pm$5.8\\textdegree{} vertically"
    P("methods.null.jitter_x", GT.JITTER_PX[0] * G.deg_per_px, fx(1), "7.8", gsrc + ".JITTER_PX", sent)
    P("methods.null.jitter_y", GT.JITTER_PX[1] * G.deg_per_px, fx(1), "5.8", gsrc + ".JITTER_PX", sent)
    P("methods.null.drive_sd", GT.DRIVE_SD, fx(0), "1", gsrc + ".DRIVE_SD", "scaled to an SD of 1 over the training images")
    P("methods.null.aperture", 48, fint, "48", gsrc + " (docstring: 48-deg aperture; calibration analysis/5_null_models/null_calibrate_b.py)",
      "full-field and 48\\textdegree{} aperture versions")
    P("methods.null.target_ratio", GT.TARGET_MR, "{:g}", "0.84", gsrc + ".TARGET_MR", "matched that of Fu et al.'s neurons (0.84)")
    gt = RN.ground_truth()
    R("methods.null.reliability", np.median(gt["targets"]), fx(2), "0.42",
      "arrays/null_ground_truth.h5 targets (reliability drawn from the scan's recorded neurons)",
      "matched the distribution of the recorded neurons (median 0.42)",
      note=f"achieved {np.median(gt['achieved_reliability']):.3f}; the 1,330 analysed neurons have 0.40 (model_performance)")
    R("methods.null.n_simulated", gt["targets"].size, fint, "1,200", "arrays/null_ground_truth.h5 targets",
      "drew 150 of 1,200 simulated neurons at random from the top 25\\%")
    R("methods.null.n_drawn", n_["gauss"], fint, "150", src, "drew 150 of 1,200 simulated neurons")
    P("methods.null.top_pct", 25, fint, "25", "analysis/5_null_models/null_pipeline.py selection", "at random from the top 25\\% by model performance")
    P("methods.null.n_seeds", int(RN.setup("n_seeds")), lambda v: {4: "four"}.get(v, str(v)), "four",
      "tables/null_setup.csv n_seeds (selection.json best.all_seeds)", "(four seeds; training as for the evaluators)")

    # simulated neurons with a patchy surround (Model C'')
    gsrc = "tables/null_patchy.csv (radius = diameter / 2 / sigma)"

    def gtm(key):
        v = RN.patchy(key)
        sg = (v.sigma3_diameter_deg / 6).to_numpy()
        mrf_ = v.mrf_deg.to_numpy() / 2 / sg
        fld = v.srf_low_deg.to_numpy() / 2 / sg
        sc = v.mrf_dot_scale.iloc[0]
        return dict(mrf=np.median(mrf_), field=np.median(fld), whole=np.median(v.whole_pct), beyond=np.median(v.beyond_srf_low_pct),
                    n=len(v), scale=None if np.isnan(sc) else float(sc))
    A, C2, C1 = gtm("A"), gtm("C''"), gtm("C (β 1.2)")
    R("main.patchy.mrf_without", A["mrf"], fx(1), "2.1", gsrc, "(2.1$\\sigma$ without and 2.2$\\sigma$ with the surround)")
    R("main.patchy.mrf_with", C2["mrf"], fx(1), "2.2", gsrc, "(2.1$\\sigma$ without and 2.2$\\sigma$ with the surround)")
    b3 = RN.patchy("C''")
    bsrc = "tables/null_patchy.csv disk3s_* columns (the 150 Model C'' neurons)"
    whole, b3s, bf = (b3[f"disk3s_{k}_pct"].to_numpy(float) for k in ("whole", "beyond_3sigma", "beyond_field"))
    R("main.patchy.whole", med(whole), fx(1, True), "+30.8", bsrc, "of the +30.8\\% facilitation, only +2.7\\% remained")
    R("main.patchy.beyond_field", med(bf), fx(1, True), "+2.7", bsrc, "of the +30.8\\% facilitation, only +2.7\\% remained")
    pop = F["row4"]["k_no_peak"]["simulated"]["population"]
    sent = "the optimized surrounds facilitated by +30.8\\% (median; 95\\% CI 30.1--31.4), by +9.2\\% (8.6--9.8) beyond 3$\\sigma$ and by +2.7\\% (2.3--3.1)"
    R("methods.patchy.n", len(whole), fint, "150", bsrc, "Across the 150 neurons, the optimized surrounds")
    for k, v, letters in (("whole", whole, ("+30.8", "30.1", "31.4")), ("beyond_3sigma", b3s, ("+9.2", "8.6", "9.8")),
                          ("beyond_field", bf, ("+2.7", "2.3", "3.1"))):
        R(f"methods.patchy.{k}", med(v), fx(1, True), letters[0], bsrc, sent)
        R(f"methods.patchy.{k}_ci_lo", pop[k]["ci"][0], fx(1), letters[1], SRC_FIG + " row4.k_no_peak.simulated.population", sent)
        R(f"methods.patchy.{k}_ci_hi", pop[k]["ci"][1], fx(1), letters[2], SRC_FIG + " row4.k_no_peak.simulated.population", sent)
    R("methods.patchy.beta1_whole", C2["whole"], fx(1, True), "+30.8", gsrc + " (C'')", "At $\\beta$ = 1, the optimized surround facilitated these neurons by +30.8\\%")
    R("methods.patchy.fu_whole_paper", np.median(col(rows, "facilitatory/x0/paper")), fx(0, True), "+31",
      SRC_TABLE + " facilitatory/x0/paper (Fu et al.'s surrounds on the paper model, all 1,330)",
      "as Fu et al.'s surrounds facilitate Fu et al.'s models (+31\\%)")
    R("methods.patchy.mrf_sigma", C2["mrf"], fx(1), "2.2", gsrc + " (C'')", "the MRF lay at 2.2$\\sigma$ (radius) and sRF\\textsubscript{low} at 4.0$\\sigma$")
    R("methods.patchy.field_sigma", C2["field"], fx(1), "4.0", gsrc + " (C'')", "the MRF lay at 2.2$\\sigma$ (radius) and sRF\\textsubscript{low} at 4.0$\\sigma$")
    R("methods.patchy.A_whole", A["whole"], fx(1, True), "+21.6", gsrc + " (A)", "The same filters without the surround (Model A) gave +21.6\\%")
    R("methods.patchy.A_mrf_sigma", A["mrf"], fx(1), "2.1", gsrc + " (A)", "with the MRF at 2.1$\\sigma$")
    R("methods.patchy.A_field_sigma", A["field"], fx(1), "3.3", gsrc + " (A)", "sRF\\textsubscript{low} at 3.3$\\sigma$ (3.2$\\sigma$ in the separate size-tuning run")
    R("methods.patchy.A_field_sigma_calibration", E["methods.srf_models.null_field_A"]["value"], fx(1), "3.2", csrc,
      "(3.2$\\sigma$ in the separate size-tuning run of the calibration above)",
      note="the calibration file gives 3.27 sigma, as this run (3.28 sigma)")
    R("methods.patchy.C_whole", C1["whole"], fx(1, True), "+32.2", gsrc + " (C, beta 1.2)", "($\\beta$ = 1.2; +32.2\\%)")
    R("methods.patchy.C_beyond", C1["beyond"], fx(1, True), "+10.9", gsrc + " (C, beta 1.2)", "and +10.9\\% remained beyond")
    P("methods.patchy.C_beta", 1.2, "{:g}", "1.2", "analysis/5_null_models/null_gt_panel.py (model key 'C (β 1.2)')", "($\\beta$ = 1.2; +32.2\\%)")
    R("methods.patchy.dot_scale", C2["scale"] if C2["scale"] else A["scale"], fx(2), "1.67", gsrc + " mrf_dot_scale",
      "with dots and grid scaled by 1.67")
    P("methods.patchy.ring_radius", GT.FAC_RING_SIGMA, fx(1), "3.5", "mouse.ground_truth.FAC_RING_SIGMA", "(radius 3.5$\\sigma$, width $\\sigma$)")
    P("methods.patchy.n_sectors", GT.FAC_PATCHES, lambda v: {8: "eight"}.get(v, str(v)), "eight", "mouse.ground_truth.FAC_PATCHES",
      "split into eight sectors of polar angle")
    P("methods.patchy.kappa", GT.FAC_PATCH_KAPPA, fx(0), "4", "mouse.ground_truth.FAC_PATCH_KAPPA", "(von Mises, $\\kappa$ = 4)")
    P("methods.patchy.oblique_deg", np.degrees(GT.FAC_PATCH_ORIS[1]), fx(0), "45", "mouse.ground_truth.FAC_PATCH_ORIS", "oblique ($\\pm$45\\textdegree{})")
    P("methods.patchy.beta", 1, fint, "1", "analysis/5_null_models/null_gt_panel.py (model key C'')", "At $\\beta$ = 1, the optimized surround")
    P("methods.patchy.n_phases", None, None, "36", "analysis/5_null_models/null_gt_panel.py", "(MEI contrast, best of 36 phases)")
    # orientation shares of Fu et al.'s facilitatory surrounds (orientation_content.json, all analysed neurons)
    oc_ = release_table("mouse_orientation_content")
    sh = {k: oc_[f"fac_share_{k}"].dropna().tolist() for k in ("iso", "oblique", "orthogonal")}
    osrc = "tables/mouse_orientation_content.csv fac_share_* (median over the analysed neurons)"
    sent = "with probabilities matching the orientation content of the optimized facilitatory surrounds of Fu et al.\\ (0.30, 0.45 and 0.21"
    for k, letter in (("iso", "0.30"), ("oblique", "0.45"), ("orthogonal", "0.21")):
        R(f"methods.patchy.share_{k[:5]}", med(sh[k]) if sh[k] else None, fx(2), letter, osrc, sent)
    twin_set = set(map(str, RN.models("gauss").neuron_id))
    pn_neurons = list(RN.patchy("C''").neuron_id)
    R("methods.patchy.same_filters", len(twin_set & set(map(str, pn_neurons))), fint, "150",
      "tables/null_patchy.csv neurons vs the Model A null-twin set (tables/null_models.csv); computed here",
      "we added to each of the same 150 Model A filters",
      note=f"the Model C'' set has {len(pn_neurons)} filters; only these are among the 150 Model A neurons of the null models above")
    P("methods.patchy.three_sigma", 3, fint, "3", "analysis/5_null_models/null_gt_beyond3s.py", "inside a disk of radius 3$\\sigma$ on the Gabor center")
    P("methods.patchy.flat_share", 0.25, fx(2), "0.25", "orientation_content (22.5-deg bins of a flat spectrum)", "flat spectrum 0.25 each")
    ex = F["row4"]["k_no_peak"]["fs_columns"]
    R("methods.patchy.recorded_beyond", ex[0]["beyond_srf_low"], fx(1, True), "+1.8", SRC_FIG + " row4.k_no_peak.fs_columns[0]",
      "in the {\\em in silico} neuron, +1.8\\% of +19.9\\% facilitation remained beyond")
    R("methods.patchy.recorded_whole", ex[0]["whole"], fx(1, True), "+19.9", SRC_FIG + " row4.k_no_peak.fs_columns[0]",
      "in the {\\em in silico} neuron, +1.8\\% of +19.9\\% facilitation remained beyond")
    R("methods.patchy.simulated_beyond", ex[1]["beyond_srf_low"], fx(1, True), "+1.6", SRC_FIG + " row4.k_no_peak.fs_columns[1]",
      "and in the simulated neuron of Fig.~1k, +1.6\\% of +34.9\\%")
    R("methods.patchy.simulated_whole", ex[1]["whole"], fx(1, True), "+34.9", SRC_FIG + " row4.k_no_peak.fs_columns[1]",
      "and in the simulated neuron of Fig.~1k, +1.6\\% of +34.9\\%")
    R("legend.k.beyond_recorded", ex[0]["beyond_srf_low"], fx(0, True), "+2", SRC_FIG + " row4.k_no_peak.fs_columns[0]",
      "and only about +2\\% facilitation remains beyond it (shaded)")
    R("legend.k.beyond_simulated", ex[1]["beyond_srf_low"], fx(0, True), "+2", SRC_FIG + " row4.k_no_peak.fs_columns[1]",
      "and only about +2\\% facilitation remains beyond it (shaded)")
    P("legend.k.three_sigma", 3, fint, "3", "figures/fig1.py (k: 3-sigma circle of the simulated neuron)", "center (dashed, 3$\\sigma$)")


# ==== grating control (Fig. 1h) ======================================================================================

def gratings(rows):
    nd = mouse_neurons()  # same order as rows
    assert len(nd) == len(rows)
    for i, r in enumerate(rows):
        if np.isfinite(nd.grating_iso_pct[i]) and np.isfinite(nd.grating_ortho_pct[i]):
            r["gr/iso"], r["gr/ortho"] = float(nd.grating_iso_pct[i]), float(nd.grating_ortho_pct[i])
            for ph in (90, 180, 270):
                r[f"gr/iso{ph}"] = float(nd[f"grating_iso_shift{ph}_pct"][i])
    src = ("release tables/mouse_neurons.csv grating_iso_pct, grating_iso_shift<phase>_pct, grating_ortho_pct "
           "(results/mouse/<scan>_..._seedsib/mei_grating_surrounds_hull85_centrephase.json iso, iso_shift and "
           "mei_grating_surrounds_hull85.json ortho, mean of 4 phases), as figures/fig1_parts.mei_rows; optimized: " + SRC_TABLE + " facilitatory/x0")
    for grp, sel in (("peak", peak), ("nopeak", nopeak)):
        o, i, t = col(rows, "facilitatory/x0", sel), col(rows, "gr/iso", sel), col(rows, "gr/ortho", sel)
        if grp == "peak":
            sent = "Medians with a peak (n = 858): optimized surround +21.9\\%, iso $-$2.2\\% (41\\% of neurons facilitated), ortho $-$6.6\\%"
            R("methods.gratings.peak.n", len(i[np.isfinite(i)]), fint, "858", src, sent)
            R("methods.gratings.peak.optimized", med(o), fx(1, True), "+21.9", src, sent)
            R("methods.gratings.peak.iso", med(i), fx(1, True), "$-$2.2", src, sent)
            R("methods.gratings.peak.iso_share", share_pos(i), fpct(0), "41", src, sent)
            R("methods.gratings.peak.ortho", med(t), fx(1, True), "$-$6.6", src, sent)
            sent = "the modulation is +22\\% (Fac.), $-$2\\% (Iso) and $-$7\\% (Ortho)"
            R("legend.h.fac", med(o), fx(0, True), "+22", src, sent)
            R("legend.h.iso", med(i), fx(0, True), "$-$2", src, sent)
            R("legend.h.ortho", med(t), fx(0, True), "$-$7", src, sent)
            sent = "gave $-$6.8\\%, $-$9.1\\% and $-$5.2\\% with a peak"
            for ph, letter in ((90, "$-$6.8"), (180, "$-$9.1"), (270, "$-$5.2")):
                R(f"methods.gratings.peak.iso_shift{ph}", med(col(rows, f"gr/iso{ph}", sel)), fx(1, True), letter,
                  src + "; computed here (no file held the medians)", sent)
        else:
            sent = "without a peak (n = 471): +27.4\\%, +7.7\\% (84\\%) and $-$1.0\\%"
            R("methods.gratings.nopeak.n", len(i[np.isfinite(i)]), fint, "471", src, sent)
            R("methods.gratings.nopeak.optimized", med(o), fx(1, True), "+27.4", src, sent)
            R("methods.gratings.nopeak.iso", med(i), fx(1, True), "+7.7", src, sent)
            sent_m = "iso-oriented gratings facilitated these neurons modestly (+8\\%, against +27\\% for the optimized surrounds; Methods)"
            R("main.nopeak.iso", med(i), fx(0, True), "+8", src, sent_m)
            R("main.nopeak.optimized", med(o), fx(0, True), "+27", src, sent_m)
            R("methods.gratings.nopeak.iso_share", share_pos(i), fpct(0), "84", src, sent)
            R("methods.gratings.nopeak.ortho", med(t), fx(1, True), "$-$1.0", src, sent)
            sent = "and +2.5\\%, $-$1.7\\% and +3.3\\% without one"
            for ph, letter in ((90, "+2.5"), (180, "$-$1.7"), (270, "+3.3")):
                R(f"methods.gratings.nopeak.iso_shift{ph}", med(col(rows, f"gr/iso{ph}", sel)), fx(1, True), letter,
                  src + "; computed here (no file held the medians)", sent)
    for ph in (90, 180, 270):
        P(f"methods.gratings.shift{ph}", ph, fint, str(ph), "analysis/4_surround_controls/mei_grating_centre_phase.py (iso_shift order)",
          "Shifting the iso grating by 90\\textdegree{}, 180\\textdegree{} or 270\\textdegree{} of phase")
    # grating as the centre with an iso / orthogonal ring (grating_surrounds.json)
    gsrc = SRC_TABLE + " grating/iso (grating_surrounds.json surround.centre)"
    for grp, sel, letters in (("peak", peak, ("$-$6.7", "25", "+21.9")), ("nopeak", nopeak, ("+6.1", "82", "+27.4"))):
        sub = [r for r in rows if sel(r) and "grating/iso" in r]
        iso, opt = col(sub, "grating/iso"), col(sub, "facilitatory/x0")
        sent = ("neurons with a peak were suppressed ($-$6.7\\%; 25\\% facilitated)" if grp == "peak" else
                "and neurons without one facilitated (+6.1\\%; 82\\%)")
        R(f"methods.gratings.centre_{grp}.iso", np.median(iso), fx(1, True), letters[0], gsrc, sent)
        R(f"methods.gratings.centre_{grp}.iso_share", np.mean(iso > 0), fpct(0), letters[1], gsrc, sent)
        R(f"methods.gratings.centre_{grp}.optimized", np.median(opt), fx(1, True), letters[2], gsrc,
          "against +21.9\\% and +27.4\\% for the optimized surrounds")
    from fu2026_letter_reply.common.energy import HULL_FRACTION
    from fu2026_letter_reply.common.size_tuning import PHASES_36
    P("methods.gratings.footprint_energy", 100 * HULL_FRACTION, fx(0), "85", "common.energy.HULL_FRACTION (energy_hull)",
      "the smallest set of pixels holding 85\\% of the contrast energy")
    P("methods.gratings.n_phases_iso", len(PHASES_36), fint, "36", "common.size_tuning.PHASES_36", "(best of 36 phases, on the evaluator)")
    for k, letter, sent in (("blur_px", "1", "smoothed by 1 pixel"),
                            ("n_phases_ortho", "4", "ortho gratings were averaged over 4 phases")):
        P(f"methods.gratings.{k}", None, None, letter, "analysis/4_surround_controls/mei_grating_surrounds.py, mei_grating_centre_phase.py", sent)


# ==== natural surrounds (Fig. 1i) and surround modulation beyond sRF_low ============================================

def natural(F):
    i = F["row3"]["i"]["natural"]
    sm = F["row4"]["surround_modulation"]
    src = SRC_FIG + " row3.i.natural (natural_rsa_10k_kte+kre_reopt_outside_own_rand20.json, top20)"
    msrc = SRC_FIG + " row4.surround_modulation (outpaint_rsa_<d>_{nat_top20_pscr,gratings}_peak_kte_reopt_outside_own.json)"
    R("main.natural.share_closer_fac", i["above"], fpct(0), "90", src,
      "In 90\\% of neurons, these natural surrounds were more similar to the facilitatory than to the suppressive surround")
    R("legend.i.share_closer_fac", i["above"], fpct(0), "90", src, "It is higher for the facilitatory surround in 90\\% of neurons")
    R("legend.i.p", i["p"], fpow, "10\\textsuperscript{-125}", src, "(p $<$ 10\\textsuperscript{-125}, Wilcoxon signed-rank test)")
    R("methods.natural.n", i["n"], fint, "858", src, "(n = 858 neurons with a size-tuning peak)")
    R("methods.natural.share_closer_fac", i["above"], fpct(0), "90", src, "The correlation was higher for the facilitatory surround in 90\\% of neurons")
    R("methods.natural.delta_median", i["delta_median"], fx(2), "0.21", src, "(median difference 0.21;")
    R("methods.natural.p", i["p"], fpow, "10\\textsuperscript{-125}", src, "p $<$ 10\\textsuperscript{-125})")
    R("main.natural.best10", sm["nat_best"]["median"], fx(0, True), "+6", msrc, "(median, +6\\%)")
    R("main.natural.scrambled", sm["scr_of_best"]["median"], fx(0, True), "$-$1", msrc, "($-$1\\% and $-$4\\%)")
    R("main.natural.random", sm["random"]["median"], fx(0, True), "$-$4", msrc, "($-$1\\% and $-$4\\%)")
    P("main.natural.best_pct", 10, fint, "10", "analysis/4_surround_controls/natural_top20_pscr.py (best 2 of 20)",
      "the best 10\\% of the natural surrounds facilitated")
    R("methods.natural.n_modulation", sm["n"], fint, "858", msrc, "in the same 858 neurons")
    R("methods.natural.fac", sm["fac"]["median"], fx(1, True), "+13.1", msrc, "the re-optimized facilitatory surround itself gave +13.1\\%")
    R("methods.natural.best10", sm["nat_best"]["median"], fx(1, True), "+5.8", msrc, "gave +5.8\\% (87\\% of neurons facilitated)")
    R("methods.natural.best10_share", sm["nat_best"]["share_pos"], fpct(0), "87", msrc, "gave +5.8\\% (87\\% of neurons facilitated)")
    R("methods.natural.random", sm["random"]["median"], fx(1, True), "$-$4.4", msrc, "natural surrounds drawn at random gave $-$4.4\\%")
    R("methods.natural.scrambled", sm["scr_of_best"]["median"], fx(1, True), "$-$1.3", msrc, "the two best natural surrounds gave $-$1.3\\%")
    R("methods.natural.grating_iso", sm["grating_iso"]["median"], fx(1, True), "$-$6.5", msrc, "they gave $-$6.5\\% (iso) and $-$7.2\\% (ortho)")
    R("methods.natural.grating_ortho", sm["grating_ortho"]["median"], fx(1, True), "$-$7.2", msrc, "they gave $-$6.5\\% (iso) and $-$7.2\\% (ortho)")
    nsrc = "analysis/4_surround_controls/natural_rsa.py, natural_top20_pscr.py"
    for k, letter, sent in (("pool_size", "10,000", "unique full-field images of the dataset (about 10,000"),
                            ("n_best", "20", "and the 20 images whose centers drove"),
                            ("surround_sd", "0.1", "scaled to the surround's SD of 0.1"),
                            ("best_pct", "10", "The best 10\\% (2 of 20) of the natural surrounds"),
                            ("best_n", "2", "The best 10\\% (2 of 20) of the natural surrounds"),
                            ("n_random", "20", "and 20 natural surrounds drawn at random"),
                            ("n_scrambles", "3", "those of white noise (3 per image)"),
                            ("n_grating_phases", "4", "and averaged over 4 phases (0\\textdegree{}")):
        P(f"methods.natural.{k}", None, None, letter, nsrc, sent)
    P("legend.i.n_best", None, None, "20", nsrc, "averaged over its 20 best natural images")
    from fu2026_letter_reply.common.energy import ENERGY_FRACTION
    P("methods.natural.region_energy", 100 * ENERGY_FRACTION, fx(0), "95", "common.energy.ENERGY_FRACTION (energy_region default)",
      "(95\\% of the contrast energy of the MEI with the re-optimized")


# ==== in vivo closed-loop experiments ================================================================================

def _invivo_load():
    """The closed-loop target neurons (invivo_whole_mei_larger.load) from the release's tables/closed_loop.csv: one row per
    neuron and experiment, the mean response per stimulus class (np.float32, None where not shown) and the size-tuning
    geometry. Trial-level responses are not part of the release; every statistic below takes the per-neuron mean."""
    return [dict(r) for r in RI.closed_loop_rows()]


def invivo():
    rows = _invivo_load()
    src_w = ("tables/closed_loop.csv (results/mouse/s5_invivo{,_whole} + size tuning <day1>_fu_n200_s5_mrf_gsf / "
             "<day1>_fu_cl_n500_s5_mrf_gsf); as invivo_whole_mei_larger.py")
    # experiments and neurons shown each surround (Methods first paragraph; no file held the counts)
    for kind, letters in (("fac", ("10", "1,326", "9")), ("sup", ("8", "1,076", "8"))):
        v = [r for r in rows if r[kind] is not None]
        sent = ("10 experiments with facilitatory surrounds (1,326 neurons in 9 mice)" if kind == "fac" else
                "and 8 with suppressive surrounds (1,076 neurons in 8 mice)")
        R(f"methods.invivo.n_experiments_{kind}", len({r["loop"] for r in v}), fint, letters[0], src_w + "; loops; computed here", sent)
        R(f"methods.invivo.n_neurons_{kind}", len(v), fint, letters[1], src_w + "; computed here", sent)
        R(f"methods.invivo.n_mice_{kind}", mice({r["mouse"] for r in v}), fint, letters[2], src_w + "; computed here", sent)
    crop = [r for r in rows if r["src"] == "crop"]
    R("methods.invivo.n_experiments_crop", len({r["loop"] for r in crop}), fint, "5", src_w, "In 5 of them (those of their Fig.~S5")
    for kind, letters in (("fac", ("660", "4")), ("sup", ("560", "3"))):
        v = [r for r in crop if r[f"{kind}_masked"] is not None]
        sent = "(facilitatory surrounds, 660 neurons in 4 mice; suppressive surrounds, 560 neurons in 3 mice)"
        R(f"methods.invivo.n_crop_{kind}", len(v), fint, letters[0], src_w, sent)
        R(f"methods.invivo.n_crop_mice_{kind}", mice({r["mouse"] for r in v}), fint, letters[1], src_w, sent)
    nat = {r["loop"] for r in rows if r["stim"] and "natural" in r["stim"]}
    R("methods.invivo.n_natural_experiments", len(nat), fint, "3", src_w + " (stim_type 'natural surround ...')",
      "In the 3 experiments on natural surrounds")
    R("methods.invivo.mei_copy_r", None, None, "0.998", "invivo_whole_mei_larger.py docstring (hard-coded; images not in the extracts)",
      "(the same MEI, r = 0.998, with mean and contrast adjusted)")
    R("methods.invivo.compare_r_lo", None, None, "0.8", "invivo_whole_mei_larger.py docstring (hard-coded)",
      "(correlation with the stored surrounds of the same neuron, 0.8--0.98)")
    R("methods.invivo.compare_r_hi", None, None, "0.98", "invivo_whole_mei_larger.py docstring (hard-coded)",
      "(correlation with the stored surrounds of the same neuron, 0.8--0.98)")

    # geometry (in the rows): <day1>_fu_n200_s5_mrf_gsf, else the targets-only <day1>_fu_cl_n500_s5_mrf_gsf
    geo = lambda r: r["geo"] if r["geo"] is not None else r.get("geo_cl")  # noqa: E731
    have = [r for r in rows if geo(r) is not None and np.isfinite(geo(r)["lo"])]
    big = [r for r in have if geo(r)["mei_d"] > geo(r)["lo"]]
    ms = {r["mouse"] for r in have}

    def summ(v, kind):
        base = "mei" if kind == "fac" else "mei_sup"
        v = [r for r in v if r[base] is not None and r[kind] is not None and r[base] > 0]
        m = np.array([r[base] for r in v])
        f = np.array([r[kind] for r in v])
        mf = 100 * (f / m - 1)
        return dict(n=len(v), mice=mice({r["mouse"] for r in v}), med=float(np.median(mf)),
                    p=float(wilcoxon(f, m, alternative="greater" if kind == "fac" else "less").pvalue))
    res = {(k, lab): summ(v, k) for k in ("fac", "sup") for lab, v in (("big", big), ("have", have))}
    for kind, letters in (("fac", ("1,302", "278", "9")), ("sup", ("857", "191", "7"))):
        sent = ("(278 of 1,302 neurons with a facilitatory surround in 9 mice" if kind == "fac" else
                "and 191 of 857 with a suppressive surround in 7 mice; Methods)")
        R(f"main.invivo.n_{kind}_srf", res[kind, "have"]["n"], fint, letters[0], src_w, sent)
        R(f"main.invivo.n_{kind}_big", res[kind, "big"]["n"], fint, letters[1], src_w, sent)
        R(f"main.invivo.mice_{kind}_big", res[kind, "big"]["mice"], fint, letters[2], src_w, sent)
        sent2 = ("(1,302 and 857 neurons with an sRF\\textsubscript{low};")
        R(f"methods.invivo.n_{kind}_srf", res[kind, "have"]["n"], fint, letters[0], src_w, sent2)
        sent3 = ("278 neurons with a facilitatory surround in 9 mice" if kind == "fac" else "and 191 with a suppressive surround in 7 mice")
        R(f"methods.invivo.n_{kind}_big", res[kind, "big"]["n"], fint, letters[1], src_w, sent3)
        R(f"methods.invivo.mice_{kind}_big", res[kind, "big"]["mice"], fint, letters[2], src_w, sent3)
    sent = "(medians, +37\\% and $-$52\\%) as in all neurons of these experiments (+41\\% and $-$56\\%)"
    R("main.invivo.fac_big", res["fac", "big"]["med"], fx(0, True), "+37", src_w, sent)
    R("main.invivo.sup_big", res["sup", "big"]["med"], fx(0, True), "$-$52", src_w, sent)
    R("main.invivo.fac_all", res["fac", "have"]["med"], fx(0, True), "+41", src_w, sent)
    R("main.invivo.sup_all", res["sup", "have"]["med"], fx(0, True), "$-$56", src_w, sent)
    sent = "With the whole surround, facilitation was +37.0\\% (p = 8.3 $\\times$ 10\\textsuperscript{-17}; all neurons with an sRF\\textsubscript{low}, +41.1\\%)"
    R("methods.invivo.fac_big", res["fac", "big"]["med"], fx(1, True), "+37.0", src_w, sent)
    R("methods.invivo.fac_big_p", res["fac", "big"]["p"], fsci(1), "8.3 $\\times$ 10\\textsuperscript{-17}", src_w, sent)
    R("methods.invivo.fac_all", res["fac", "have"]["med"], fx(1, True), "+41.1", src_w, sent)
    sent = "and suppression $-$52.4\\% (p = 1.3 $\\times$ 10\\textsuperscript{-27}; all, $-$56.5\\%)"
    R("methods.invivo.sup_big", res["sup", "big"]["med"], fx(1, True), "$-$52.4", src_w, sent)
    R("methods.invivo.sup_big_p", res["sup", "big"]["p"], fsci(1), "1.3 $\\times$ 10\\textsuperscript{-27}", src_w, sent)
    R("methods.invivo.sup_all", res["sup", "have"]["med"], fx(1, True), "$-$56.5", src_w, sent)
    sent = "(median MEI 26.0\\textdegree{}, sRF\\textsubscript{low} 22.7\\textdegree{}; 83\\% with SI $\\geq$ 0.05)"
    R("methods.invivo.big_mei", np.median([geo(r)["mei_d"] for r in big]), fx(1), "26.0", src_w, sent)
    R("methods.invivo.big_srf_low", np.median([geo(r)["lo"] for r in big]), fx(1), "22.7", src_w, sent)
    R("methods.invivo.big_si_peak", np.mean([geo(r)["si"] >= PEAK_SI for r in big]), fpct(0), "83", src_w + "; computed here "
      "(the json holds SI >= 0.1: 76.6%)", sent)
    R("methods.invivo.n_scans_size_tuning", len(ms), lambda v: {10: "a tenth"}.get(v, str(v)), "a tenth", src_w + " (day-1 scans with an sRF_low)",
      "(the 9 scans above and a tenth, 30746-2-11, from a ninth mouse)")
    R("methods.invivo.n_mice_size_tuning", mice(ms), lambda v: {9: "a ninth"}.get(v, str(v)), "a ninth", src_w,
      "(the 9 scans above and a tenth, 30746-2-11, from a ninth mouse)")

    # cropped-surround experiments (s5_invivo_mei_larger.py: s5_invivo only, the s5 size-tuning source)
    src_c = "tables/closed_loop.csv (s5_invivo, crop experiments; geometry <day1>_fu_n200_s5_mrf_gsf); as s5_invivo_mei_larger.py"
    c_have = [r for r in crop if r["geo"] is not None and np.isfinite(r["geo"]["lo"])]
    c_big = [r for r in c_have if r["geo"]["mei_d"] > r["geo"]["lo"]]

    def csumm(v, kind):
        base = "mei"  # s5_invivo_stats.load: the MEI of the response scan (mei_modified)
        v = [r for r in v if r[base] is not None and r[kind] is not None and r[f"{kind}_masked"] is not None and r[base] > 0]
        m = np.array([r[base] for r in v])
        f = np.array([r[kind] for r in v])
        k = np.array([r[f"{kind}_masked"] for r in v])
        mf, mk = 100 * (f / m - 1), 100 * (k / m - 1)
        alt = "greater" if kind == "fac" else "less"
        return dict(n=len(v), mice=mice({r["mouse"] for r in v}), full=float(np.median(mf)), crop=float(np.median(mk)),
                    p_full=float(wilcoxon(f, m, alternative=alt).pvalue), p_crop=float(wilcoxon(f, k, alternative=alt).pvalue),
                    drop=float(np.median(mf - mk)))
    long = {"fac": "facilitatory", "sup": "suppressive"}
    cb = {k: csumm(c_big, k) for k in ("fac", "sup")}
    sent = "169 and 96 of the neurons in (a)"
    R("main.invivo.n_fac_crop", cb["fac"]["n"], fint, "169", src_c, sent)
    R("main.invivo.n_sup_crop", cb["sup"]["n"], fint, "96", src_c, sent)
    sent = "Yet removing it reduced facilitation from +36\\% to +19\\% and suppression from $-$53\\% to $-$36\\% (medians)"
    R("main.invivo.crop_fac_whole", cb["fac"]["full"], fx(0, True), "+36", src_c, sent)
    R("main.invivo.crop_fac_cropped", cb["fac"]["crop"], fx(0, True), "+19", src_c, sent)
    R("main.invivo.crop_sup_whole", cb["sup"]["full"], fx(0, True), "$-$53", src_c, sent)
    R("main.invivo.crop_sup_cropped", cb["sup"]["crop"], fx(0, True), "$-$36", src_c, sent)
    sent = "(169 with a facilitatory surround in 4 mice and 96 with a suppressive surround in 2 mice;"
    R("methods.invivo.crop_n_fac", cb["fac"]["n"], fint, "169", src_c, sent)
    R("methods.invivo.crop_mice_fac", cb["fac"]["mice"], fint, "4", src_c, sent)
    R("methods.invivo.crop_n_sup", cb["sup"]["n"], fint, "96", src_c, sent)
    R("methods.invivo.crop_mice_sup", cb["sup"]["mice"], fint, "2", src_c, sent)
    sent = "median MEI 24.6\\textdegree{}, sRF\\textsubscript{low} 21.0\\textdegree{}; 86\\% with SI $\\geq$ 0.05)"
    R("methods.invivo.crop_mei", np.median([r["geo"]["mei_d"] for r in c_big]), fx(1), "24.6", src_c, sent)
    R("methods.invivo.crop_srf_low", np.median([r["geo"]["lo"] for r in c_big]), fx(1), "21.0", src_c, sent)
    R("methods.invivo.crop_si_peak", np.mean([r["geo"]["si"] >= PEAK_SI for r in c_big]), fpct(0), "86",
      src_c + "; computed here (the json holds SI >= 0.1: 79%)", sent)
    sent = "the whole surround gave +36.2\\% (p = 2.9 $\\times$ 10\\textsuperscript{-11}) and $-$52.6\\% (p = 1.7 $\\times$ 10\\textsuperscript{-16})"
    R("methods.invivo.crop_fac_whole", cb["fac"]["full"], fx(1, True), "+36.2", src_c, sent)
    R("methods.invivo.crop_fac_whole_p", cb["fac"]["p_full"], fsci(1), "2.9 $\\times$ 10\\textsuperscript{-11}", src_c, sent)
    R("methods.invivo.crop_sup_whole", cb["sup"]["full"], fx(1, True), "$-$52.6", src_c, sent)
    R("methods.invivo.crop_sup_whole_p", cb["sup"]["p_full"], fsci(1), "1.7 $\\times$ 10\\textsuperscript{-16}", src_c, sent)
    sent = ("With the cropped surround, they were +19.1\\% (whole against cropped, p = 1.9 $\\times$ 10\\textsuperscript{-4}) "
            "and $-$35.8\\% (p = 2.5 $\\times$ 10\\textsuperscript{-6})")
    R("methods.invivo.crop_fac_cropped", cb["fac"]["crop"], fx(1, True), "+19.1", src_c, sent)
    R("methods.invivo.crop_fac_p", cb["fac"]["p_crop"], fsci(1), "1.9 $\\times$ 10\\textsuperscript{-4}", src_c, sent)
    R("methods.invivo.crop_sup_cropped", cb["sup"]["crop"], fx(1, True), "$-$35.8", src_c, sent)
    R("methods.invivo.crop_sup_p", cb["sup"]["p_crop"], fsci(1), "2.5 $\\times$ 10\\textsuperscript{-6}", src_c, sent)
    sent = "the median reduction per neuron was 14.4 and 15.1 percentage points"
    R("methods.invivo.crop_fac_drop", cb["fac"]["drop"], fx(1), "14.4", src_c, sent)
    R("methods.invivo.crop_sup_drop", -cb["sup"]["drop"], fx(1), "15.1", src_c + " (sign dropped)", sent)
    sent = "at most 1\\% of it lay inside the sRF\\textsubscript{low} disk in 77\\% (facilitatory) and 83\\% (suppressive) of these neurons"
    for kind, letter in (("fac", "77"), ("sup", "83")):
        ri = np.array([r["geo"][f"{long[kind]}_removed_inside"] for r in c_big])
        R(f"methods.invivo.crop_removed_inside_{kind}", np.mean(ri <= 0.01), fpct(0), letter,
          src_c + " (removed_inside_srf_low_in_subset over the MEI > sRF_low subset)", sent)
    P("methods.invivo.removed_inside_thr", 1, fint, "1", "s5_invivo_faronly --thr 0.01", sent)
    # two other selections
    sel5 = {k: csumm([r for r in c_have if r["geo"][f"{long[k]}_inside"] <= 0.05], k) for k in ("fac", "sup")}
    sent = "+36.6\\% (whole) and +21.5\\% (cropped; n = 88), and $-$54.3\\% and $-$36.9\\% (n = 90)"
    R("methods.invivo.inside5_fac_whole", sel5["fac"]["full"], fx(1, True), "+36.6", src_c, sent)
    R("methods.invivo.inside5_fac_cropped", sel5["fac"]["crop"], fx(1, True), "+21.5", src_c, sent)
    R("methods.invivo.inside5_fac_n", sel5["fac"]["n"], fint, "88", src_c, sent)
    R("methods.invivo.inside5_sup_whole", sel5["sup"]["full"], fx(1, True), "$-$54.3", src_c, sent)
    R("methods.invivo.inside5_sup_cropped", sel5["sup"]["crop"], fx(1, True), "$-$36.9", src_c, sent)
    R("methods.invivo.inside5_sup_n", sel5["sup"]["n"], fint, "90", src_c, sent)
    P("methods.invivo.inside_thr", 5, fint, "5", "s5_invivo_mei_larger.py (inside share <= 0.05)",
      "Neurons with at most 5\\% of the whole surround's contrast energy")
    # far only (s5_invivo_faronly.py --source s5, "paper set, far only <= 1%": fac 26726, 26865, 26872; sup 26865, 26872)
    paper = {"fac": ("26726-1-13", "26865-5-17", "26872-7-18"), "sup": ("26728-1-15", "26865-5-17", "26872-7-18")}
    far = {k: csumm([r for r in c_have if r["mouse"] in paper[k] and r["geo"][f"{long[k]}_removed_inside"] <= 0.01], k)
           for k in ("fac", "sup")}
    sent = "+31.2\\% and +14.8\\% (n = 190 in 3 mice; p = 2.8 $\\times$ 10\\textsuperscript{-4})"
    src_f = src_c.replace("s5_invivo_mei_larger.py", "s5_invivo_faronly.py --source s5 ('paper set, far only <= 1%')")
    R("methods.invivo.far1_fac_whole", far["fac"]["full"], fx(1, True), "+31.2", src_f, sent)
    R("methods.invivo.far1_fac_cropped", far["fac"]["crop"], fx(1, True), "+14.8", src_f, sent)
    R("methods.invivo.far1_fac_n", far["fac"]["n"], fint, "190", src_f, sent)
    R("methods.invivo.far1_fac_mice", far["fac"]["mice"], fint, "3", src_f, sent)
    R("methods.invivo.far1_fac_p", far["fac"]["p_crop"], fsci(1), "2.8 $\\times$ 10\\textsuperscript{-4}", src_f, sent)
    sent = "and $-$54.0\\% and $-$40.7\\% (n = 119 in 2 mice; p = 9.3 $\\times$ 10\\textsuperscript{-7})"
    R("methods.invivo.far1_sup_whole", far["sup"]["full"], fx(1, True), "$-$54.0", src_f, sent)
    R("methods.invivo.far1_sup_cropped", far["sup"]["crop"], fx(1, True), "$-$40.7", src_f, sent)
    R("methods.invivo.far1_sup_n", far["sup"]["n"], fint, "119", src_f, sent)
    R("methods.invivo.far1_sup_mice", far["sup"]["mice"], fint, "2", src_f, sent)
    R("methods.invivo.far1_sup_p", far["sup"]["p_crop"], fsci(1), "9.3 $\\times$ 10\\textsuperscript{-7}", src_f, sent)


def insilico_crop(rows):
    """The far-only criterion on the 1,330 in silico neurons: S5 crop (surround_outside_gsf s5_near_only) on the
    evaluator; geometry on the main set's records (Fu et al.'s images; sRF_low disk on the size-tuning centre), both
    in the release's tables/insilico_crop.csv."""
    t = RI.insilico_crop()
    ix = {(s, f"u{u}"): i for i, (s, u) in enumerate(zip(t.scan, t.unit_id))}
    d = []
    for r in rows:
        i = ix[r["scan"], r["u"]]
        if t.fac_removed_inside_srf_low[i] <= 0.01:
            d.append(t.fac_mod_whole_pct[i] - t.fac_mod_near_only_pct[i])
    assert np.isfinite(d).all()
    src = ("tables/insilico_crop.csv (fac_removed_inside_srf_low; fac_mod_whole_pct - fac_mod_near_only_pct, seed-sibling "
           "surround_outside_gsf.json x0 - s5_near_only); computed here")
    sent = "For the 472 of the 1,330 {\\em in silico} neurons that met this last criterion"
    R("methods.invivo.insilico_n", len(d), fint, "472", src, sent,
      note="472 counts the 1,332 neurons with a finite sRF_low (2 of them lack sRF_high and are not in the 1,330)")
    R("methods.invivo.insilico_of", len(rows), fint, "1,330", SRC_TABLE, sent)
    R("methods.invivo.insilico_drop", np.median(d), fx(1), "3.6", src, "reduced facilitation on the evaluator by 3.6 points")


# ==== replication sample =============================================================================================

def _replication_summary():
    """tables/mouse_replication.csv + mouse_replication_draws.csv as the replication_summary.json structure."""
    st, dr = release_table("mouse_replication"), release_table("mouse_replication_draws").set_index("draw")
    S = {}
    for draw, d in dr.iterrows():
        S[draw] = dict(n=int(d.n), groups={})
    for t in st.itertuples():
        S[t.draw]["groups"].setdefault(t.group, {})[t.quantity] = dict(n=int(t.n), median=t.median, q25=t.q25, q75=t.q75, share_pos=t.share_pos)
    return S


def replication():
    """Read from replication_summary.json (the replication run itself is not part of this repository)."""
    S = _replication_summary()
    src = "release tables/mouse_replication*.csv (results/mouse/replication_summary.json; the replication run is not part of this repository)"
    rep, ref = S["replication"], S["main_all"]
    R("methods.models.replication_n", rep["n"], fint, "1,326", src, "excluding the first (1,326 neurons)")
    deg = ("lo", "hi", "mei", "sup_size", "fac_size", "mrf_vivo", "mrf_model")
    pct = ("fac_full", "fac_reopt", "sup_full", "sup_reopt", "gr_opt", "gr_iso", "gr_ortho")
    for g, lp, ld, sent in (("peak", "1", "1", "every median was reproduced within 1 percentage point or 1\\textdegree{}"),
                            ("no_peak", "1.5", "1", "in neurons without a peak, within 1.5 percentage points or 1\\textdegree{}")):
        a, b = rep["groups"][g], ref["groups"][g]
        dp = max(abs(a[k]["median"] - b[k]["median"]) for k in pct)
        dd = max(abs(a[k]["median"] - b[k]["median"]) for k in deg)
        R(f"methods.models.replication_{g}_max_pct", dp, fbound(lp), lp, src + "; largest |replication - main| over the modulation medians", sent)
        R(f"methods.models.replication_{g}_max_deg", dd, fbound(ld), ld, src + "; largest |replication - main| over the size medians", sent)
    a = rep["groups"]["peak"]
    sent = "(e.g., MEI 1.50 times the {\\em in vivo} MRF; facilitation beyond sRF\\textsubscript{low} +14\\%; suppression beyond sRF\\textsubscript{low} $-$40\\%)"
    R("methods.models.replication_mei_mrf", a["mei_mrf"]["median"], fx(2), "1.50", src, sent)
    R("methods.models.replication_fac_reopt", a["fac_reopt"]["median"], fx(0, True), "+14", src, sent)
    R("methods.models.replication_sup_reopt", a["sup_reopt"]["median"], fx(0, True), "$-$40", src, sent)


# ==== parameters of the methods without a computed counterpart elsewhere ============================================

def parameters():
    from fu2026_letter_reply.mouse import GEOMETRY as G
    R("methods.data.n_mice_size_tuning", 5, fint, "5", "results/mouse/matisse_size/summary.json (fast scans; see methods.srf_vivo)",
      "was recorded in 5 other awake mice")
    P("methods.models.replication_per_scan", N_PER_SCAN, fint, "150", "config.N_PER_SCAN (the replication draw; its run is not part of this repository)", "on a second random draw of 150 neurons per scan")
    P("methods.evaluators.n_test_images", 100, fint, "100", "Fu et al.'s test tier (100 repeated images)",
      "Across the 100 held-out test images")
    P("main.srf.high_contrast", 100, fint, "100", "analysis/2_field_sizes/size_tuning.py (curve_100)",
      "at 100\\% contrast (sRF\\textsubscript{high}) and at low contrast")
    P("main.nopeak.si_threshold", PEAK_SI, "{:g}", "0.05", "config.PEAK_SI", "the size tuning reached a plateau (SI $<$ 0.05)")
    P("legend.groups.si_threshold_nopeak", PEAK_SI, "{:g}", "0.05", "config.PEAK_SI", "neurons without one SI $<$ 0.05 (n = 471)")
    P("methods.srf_models.si_threshold_nopeak", PEAK_SI, "{:g}", "0.05", "config.PEAK_SI", "and neurons with SI $<$ 0.05 to have none")
    P("methods.srf_models.si_contrast", 100, fint, "100", "summation_rule.json si100", "on the unsmoothed curve at 100\\% contrast")
    P("methods.srf_models.screen_contrast", 100, fint, "100", "analysis/2_field_sizes/preferred_grating.py",
      "and 36 phases at 100\\% contrast, inside a disk")
    P("methods.srf_models.size_contrast", 100, fint, "100", "analysis/2_field_sizes/size_tuning.py",
      "at the screening phase, at 100\\% Michelson contrast")
    P("methods.srf_vivo.bound_lo", 10, fint, "10", "results/mouse/matisse_size/summary.json units.size.D", "bounded by 10\\textdegree{} and 70\\textdegree{}")
    P("methods.srf_vivo.bound_hi", 70, fint, "70", "results/mouse/matisse_size/summary.json units.size.D", "bounded by 10\\textdegree{} and 70\\textdegree{}")
    P("methods.srf_vivo.model_disk_max", 70, fint, "70", "analysis/3_in_vivo/matisse_model_size.py",
      "presented this static pattern in disks of 0--70\\textdegree{}")
    P("methods.srf_vivo.model_disks", None, None, "10, 20, \\ldots, 70", "analysis/3_in_vivo/matisse_model_size.py",
      "among 10, 20, \\ldots, 70\\textdegree{}")
    P("methods.reopt.ci_pct", 95, fint, "95", "figures/fig1_parts.ci_median", "+13.6\\% (95\\% CI 12.7--14.6")
    P("methods.patchy.ci_pct", 95, fint, "95", "figures/fig1_parts.ci_median", "(median; 95\\% CI 30.1--31.4)")
    P("methods.gratings.footprint_blur", 1, fint, "1", "common.energy.energy_hull (sigma=1.0)", "filled to its convex hull and blurred by 1 pixel")
    P("methods.natural.n_images_avg", None, None, "20", "analysis/4_surround_controls/natural_rsa.py", "averaged over the 20 images")
    P("methods.natural.of_n", None, None, "20", "analysis/4_surround_controls/natural_top20_pscr.py", "The best 10\\% (2 of 20)")
    for ph in (0, 90, 180, 270):
        P(f"methods.natural.grating_phase{ph}", ph, fint, str(ph), "analysis/4_surround_controls/natural_top20_pscr.py",
          "averaged over 4 phases (0\\textdegree{}, 90\\textdegree{}, 180\\textdegree{} and 270\\textdegree{})")
    R("methods.invivo.n_fu_scans", len(FU_SCANS), fint, "9", "config.FU_SCANS", "(the 9 scans above and a tenth")
    P("methods.invivo.far1_thr", 1, fint, "1", "s5_invivo_faronly --thr 0.01", "Neurons with at most 1\\% of the removed energy")
    P("methods.mrf.threshold_reason", 25, fint, "25", "MRF definition (d25; analysis/3_in_vivo/dotmap_fits.py)",
      "its threshold at 25\\% of the peak is lower")
    P("methods.invivo.si_threshold_big", PEAK_SI, "{:g}", "0.05", "config.PEAK_SI", "83\\% with SI $\\geq$ 0.05)")
    P("methods.invivo.si_threshold_crop", PEAK_SI, "{:g}", "0.05", "config.PEAK_SI", "86\\% with SI $\\geq$ 0.05)")
    P("methods.patchy.three_sigma_ci", 3, fint, "3", "analysis/5_null_models/null_gt_beyond3s.py", "(8.6--9.8) beyond 3$\\sigma$")
    P("legend.d.greyscale_bits", 8, fint, "8", "figures/fig1.py (d: 8-bit screen values, figure1.json row2.d_greyscale_8bit)",
      "Gray scale in 8-bit screen values")
    from fu2026_letter_reply.common import size_tuning as ST
    P("methods.data.monitor_deg", G.width * G.deg_per_px, fx(0), "124", "mouse.GEOMETRY (64 px x 124/64 deg)",
      "monitor-width fraction $\\times$ 124\\textdegree{}")
    P("methods.data.input_h", G.height, fint, "36", "mouse.GEOMETRY", "the model input is 36 $\\times$ 64 pixels")
    P("methods.data.input_w", G.width, fint, "64", "mouse.GEOMETRY", "the model input is 36 $\\times$ 64 pixels")
    P("methods.data.deg_per_px", G.deg_per_px, fx(2), "1.94", "mouse.GEOMETRY.deg_per_px", "at 1.94\\textdegree{} per pixel")
    try:
        from fu2026_letter_reply.mouse.mei import MEI_PARAMS, SURROUND_PARAMS
    except Exception:  # torch / submodule missing: the values stay unchecked
        MEI_PARAMS, SURROUND_PARAMS = {}, {}
    msrc = "mouse.mei.MEI_PARAMS / SURROUND_PARAMS (Fu et al.'s deposited code, analysis/base.py)"
    P("methods.mei.n_iterations", MEI_PARAMS.get("num_iterations"), fint, "1,000", msrc, "(1,000 iterations; gradient blurred with a Gaussian of 1 pixel)")
    P("methods.mei.grad_blur", MEI_PARAMS.get("blur_sigma"), fint, "1", msrc, "(1,000 iterations; gradient blurred with a Gaussian of 1 pixel)")
    P("methods.mei.mei_sd", MEI_PARAMS.get("contrast"), "{:g}", "0.05", msrc, "fixed at 0.05 in z-scored input units")
    P("methods.mei.step_size", MEI_PARAMS.get("step_size"), "{:g}", "10", msrc, "We used the step size of the deposited code (10)")
    L("methods.mei.step_size_fu", "0.1", "Fu et al. (2026), STAR Methods", "Fu et al.'s Methods state 0.1")
    for k, letter, sent in (("mask_sd", "1.5", "the MEI exceeds 1.5 SD"), ("closings", "two", "after two binary closings"),
                            ("mask_blur", "1", "blurred with a Gaussian of 1 pixel.")):
        P(f"methods.mei.{k}", None, None, letter, "Fu et al.'s analysis/base.py (third_party/Fu_et_al_2026; mouse.mei docstring)", sent)
    P("methods.mei.surround_sd", SURROUND_PARAMS.get("surround_std"), "{:g}", "0.1", msrc, "at an SD of 0.1 weighted by one minus the mask")
    P("methods.mei.size_threshold", 0.5, "{:g}", "0.5", "common.geometry.Geometry.equal_area_diameter (mask > 0.5)",
      "the equal-area diameter of the mask region above 0.5")
    # longest chords on scan 26865-5-17 (our MEIs and surrounds on Fu et al.'s models)
    fc = release_table("mouse_fu_comparison")
    fc = fc[(fc.masks == "ours") & (fc.scan == "26865-5-17")].iloc[0]
    fo = {f"size_{k}": {"chord": fc[f"size_{k}_chord_deg"], "equal_area": fc[f"size_{k}_equal_area_deg"]} for k in ("mei", "facilitatory", "suppressive")}
    csrc = "release tables/mouse_fu_comparison.csv masks ours, scan 26865-5-17, size_*_chord_deg (results/mouse/fu_original_comparison.json ours/26865-5-17 size_*.chord; median chord; compare_fu_originals.py)"
    sent = "the longest chords here were 29.7\\textdegree{} (MEI), 54.7\\textdegree{} (facilitatory) and 49.4\\textdegree{} (suppressive)"
    note = None
    esrc = "release tables/mouse_fu_comparison.csv masks ours, scan 26865-5-17, size_*_equal_area_deg (median)"
    esent = "the median equal-area diameters were 26.3\\textdegree{} (MEI), 47.5\\textdegree{} (facilitatory) and 43.6\\textdegree{} (suppressive)"
    for k, name, letter in (("mei", "mei", "26.3"), ("fac", "facilitatory", "47.5"), ("sup", "suppressive", "43.6")):
        R(f"methods.mei.equal_area_{k}", fo[f"size_{name}"]["equal_area"], fx(1), letter, esrc, esent)
    R("methods.mei.chord_larger_pct", 100 * (fo["size_mei"]["chord"] / fo["size_mei"]["equal_area"] - 1), fx(0), "12",
      esrc + " and size_mei_chord_deg (MEI: median chord / median equal-area diameter - 1)", "which is about 12\\%")
    R("methods.mei.chord_n", int(fc["n"]), fint, "150", "release tables/mouse_fu_comparison.csv masks ours, scan 26865-5-17, n", "For 150 neurons of scan 26865-5-17")
    R("methods.mei.chord_mei", fo["size_mei"]["chord"], fx(1), "29.7", csrc, sent, note)
    R("methods.mei.chord_fac", fo["size_facilitatory"]["chord"], fx(1), "54.7", csrc, sent, note)
    R("methods.mei.chord_sup", fo["size_suppressive"]["chord"], fx(1), "49.4", csrc, sent, note)
    sent = "against means of 31.3\\textdegree{}, 51.4\\textdegree{} and 46.1\\textdegree{} across all neurons in Fu et al."
    for k, letter in (("mei", "31.3"), ("fac", "51.4"), ("sup", "46.1")):
        L(f"methods.mei.chord_fu_{k}", letter, "Fu et al. (2026), Fig. 2B", sent)
    fsent = "Fu et al.\\ reported 23.4\\textdegree{} for the MRF and 31.3\\textdegree{} for the MEI (means; ratio 1.34)"
    for k, letter in (("mrf", "23.4"), ("mei", "31.3"), ("ratio", "1.34")):
        L(f"methods.mrf.fu_reported_{k}", letter, "Fu et al. (2026)", fsent)
    P("methods.srf_models.window_energy_pct", None, None, "95", "analysis/2_field_sizes/preferred_grating.py (GRATING_WINDOW=mei: 95%-energy size of the MEI)",
      "the region holding 95\\% of the MEI's contrast energy")
    P("methods.patchy.n_filters", None, None, "150", "analysis/5_null_models/null_train.py (the simulated population)", "to each of 150 Model A filters")
    # size tuning on the models
    tsrc = "analysis/2_field_sizes/size_tuning.py, preferred_grating.py, rf_mapping.py"
    for k, letter, sent in (("dot_px", "4", "square dots (4 pixels, 7.75\\textdegree{})"),
                            ("n_ori", "36", "The preferred grating was the best of 36 orientations"),
                            ("n_sf", "21", "21 spatial frequencies (0.01--0.16 cycles per degree"),
                            ("sf_lo", "0.01", "(0.01--0.16 cycles per degree, log-spaced)"),
                            ("sf_hi", "0.16", "(0.01--0.16 cycles per degree, log-spaced)"),
                            ("n_disks", "41", "disks of 0--70\\textdegree{} diameter in 41 steps")):
        P(f"methods.srf_models.{k}", None, None, letter, tsrc, sent)
    from fu2026_letter_reply.common.size_tuning import PHASES_36
    P("methods.srf_models.n_phase", len(PHASES_36), fint, "36", "common.size_tuning.PHASES_36", "and 36 phases at 100\\% contrast")
    P("methods.srf_models.max_disk", 2 * G.max_disk_radius_deg, fx(0), "70", "mouse.GEOMETRY.max_disk_radius_deg (diameter)",
      "disks of 0--70\\textdegree{} diameter in 41 steps")
    P("methods.srf_models.dot_deg", 4 * G.deg_per_px, fx(2), "7.75", "4 px x mouse.GEOMETRY.deg_per_px", "square dots (4 pixels, 7.75\\textdegree{})")
    P("methods.srf_models.contrast_factor", None, None, "$\\sqrt{2}$", "common.units.equal_rms_amplitude (amplitude of a sinusoid = sqrt(2) x RMS)",
      "to $\\sqrt{2}$ times the median RMS contrast of the MEIs inside")
    P("methods.srf_models.slope_rate", 100 * ST.SLOPE_RATE, "{:g}", "0.1", "common.size_tuning.SLOPE_RATE",
      "grows by less than 0.1\\% per degree")
    P("methods.srf_models.slope_rate_calibrated", 100 * ST.SLOPE_RATE, "{:g}", "0.1", "common.size_tuning.SLOPE_RATE",
      "The criterion of 0.1\\% per degree was set on the null models")
    P("methods.srf_models.slope_step", ST.SLOPE_STEP, "{:g}", "0.05", "common.size_tuning.SLOPE_STEP", "interpolated (PCHIP, 0.05\\textdegree{} steps)")
    P("methods.srf_models.slope_sigma", ST.SLOPE_SIGMA, lambda v: {1.0: "one"}.get(v, str(v)), "one", "common.size_tuning.SLOPE_SIGMA",
      "smoothed (Gaussian, one size step)")
    # published sizes, Table 1 conversion
    d25 = 2 * math.sqrt(2 * math.log(4))
    P("methods.lit.d25_sigma", d25, fx(2), "3.33", "computed: diameter at 25% of a Gaussian's peak = 2 sqrt(2 ln 4) sigma",
      "($d_{25} = 3.33\\,\\sigma$)")
    P("methods.mrf.d25_definition_pct", 25, fint, "25", "MRF definition (d25)", "in which the response exceeds 25\\% of the peak")
    P("methods.lit.d25_pct", 25, fint, "25", "MRF definition (d25)", "the diameter of the region above 25\\% of the peak of an equivalent")
    st = _style()
    P("legend.violin_pct", st.VIOL_PCT, lambda v: f"{v[0]}nd and {v[1]}th", "2nd and 98th", "figures/style.py VIOL_PCT",
      "between the 2nd and 98th percentiles")
    P("legend.scale_bar", None, None, "10", "figures/fig1.py (scale-bar labels, hard-coded '10°')",
      "Scale bars, 10\\textdegree{} (a--i, k)")
    P("legend.d.contrast", 100, fint, "100", "figures/fig1.py (d: curve at 100% contrast)", "size tuning at 100\\% contrast (dashed)")
    for k, letter, sent in (("contrast_mrf_vivo", "100", "& awake & L2/3 2P & MRF & 16.9\\textdegree{} & 100"),
                            ("contrast_mrf_model", "100", "Model & -- & -- & MRF & 19.7\\textdegree{} & 100"),
                            ("contrast_srf_vivo", "100", "& sRF\\textsubscript{high} & 20.1\\textdegree{} & 100"),
                            ("contrast_srf_noise", "100", "& sRF\\textsubscript{high} & 20\\textdegree{} & 100"),
                            ("contrast_srf_gratings", "100", "& sRF\\textsubscript{high} & 26.1\\textdegree{} & 100")):
        P(f"table1.{k}", 100, fint, letter, "protocol (dots and gratings at 100% contrast)", sent)


def literature():
    for key, letter, sent in (
            ("main.intro.cc_sf_over_mrf", "2--3", "They expect the summation field to be 2--3 times the minimum response field (MRF)"),
            ("main.mrf.cc_expect", "2--3", "and expect it to be 2--3 times the MRF"),
            ("main.lit.ratio_2_3_fold", "2--3", "These sizes differ from the 2--3-fold ratio"),
            ("main.lit.awake_macaque", "0.6--1.0", "sRF\\textsubscript{high} is 0.6--1.0 times the MRF\\cite{Kapadia1999,Gieselmann2008}"),
            ("main.lit.awake_macaque_all", "0.6--1.6", "(0.6--1.6 times across studies; Table~1)"),
            ("methods.srf_models.murgas_contrast", "10", "as in awake mice at about 10\\% contrast")):
        L(key, letter, "published studies (Table 1)", sent)
    for key, letter, sent in (("murgas2020_rf", "17.7", "RF map, FWHM & 17.7"), ("durand2016_awake", "15.7", "RF map, area $>$35\\% & 15.7"),
            ("niell2008", "17.0", "RF map, FWHM & 17.0"), ("gao2010_rf", "9.8", "RF map, $\\pm$2 SD & 9.8"),
            ("tan2015", "19.3--21.3", "19.3--21.3\\textdegree{}"), ("durand2016_anesth", "14.3", "RF map, area $>$35\\% & 14.3"),
            ("roth2016", "25.0", "RF map, half max & 25.0"), ("smith2010", "17.4", "17.4\\textdegree{} & n.s."),
            ("murgas2020_gsf", "11.7 / 13.7", "GSF, fit peak & 11.7 / 13.7"), ("keller2020a", "13.1", "GSF, fit peak & 13.1"),
("mossing2021", "8.0 / 22.0", "8.0 / 22.0"),
            ("dipoppa2018", "15.0", "15.0\\textdegree{}\\textsuperscript{a}"), ("vaiceliunaite2013_awake_mean", "19.8", "19.8\\textdegree{}"),
            ("vaiceliunaite2013_paired", "21.9 / 27.9", "21.9 / 27.9"), ("adesnik2012", "27", "GSF, peak & 27"),
            ("plomp2019", "21.7", "GSF, RoG peak & 21.7"), ("ayaz2013", "16", "size-tuned units) & 16\\textdegree{}"),
            ("vangeneugden2019_awake", "20.0", "20.0\\textdegree{}\\textsuperscript{a} & 100"), ("gao2010_gsf", "33.3", "33.3"),
            ("self2014", "17.5", "17.5"), ("vandenbergh2010", "28.9", "28.9"), ("vaiceliunaite2013_anesth", "32.7", "32.7"),
            ("nienborg2013", "22.8", "22.8"), ("vangeneugden2019_anesth", "42.0", "42.0"),
            ("kapadia1999", "0.6 / 2.2", "0.6 / 2.2"), ("kagan2002", "1.5--1.6", "grating width / CRF width & 1.5--1.6"),
            ("gieselmann2008", "1.02", "1.02"), ("roberts2007", "1.5 / 1.9", "1.5 / 1.9"),
            ("cavanaugh2002", "${\\approx}$2 / ${\\approx}$5", "${\\approx}$2 / ${\\approx}$5"),
            ("shushruth2009", "2.4 / 4.0", "2.4 / 4.0"), ("angelucci2002", "2.2", "summation field / MRF\\textsuperscript{e} & 2.2")):
        L(f"table1.lit.{key}", letter, "Table 1 (published study)", sent)
    # contrast column, measure definitions and footnotes of the published rows
    for key, letter, sent in (
            ("niell2008_contrast", "100", "RF map, FWHM & 17.0\\textdegree{} & 100"),
            ("murgas2020_gsf_contrast", "80 / 10", "11.7 / 13.7\\textdegree{}\\textsuperscript{a} & 80 / 10"),
            ("keller2020a_contrast", "100", "GSF, fit peak & 13.1\\textdegree{} & 100"),
            ("mossing2021_contrast", "100 / 6", "8.0 / 22.0\\textdegree{}\\textsuperscript{a} & 100 / 6"),
            ("vaiceliunaite2013_paired_contrast", "100", "21.9 / 27.9\\textdegree{} & 100 / $c_{50}$"),
            ("adesnik2012_contrast", "100", "27\\textdegree{}\\textsuperscript{c} & 100"),
            ("ayaz2013_contrast", "100", "16\\textdegree{} & 100"),
            ("vangeneugden2019_awake_contrast", "100", "20.0\\textdegree{}\\textsuperscript{a} & 100"),
            ("self2014_contrast", "80", "17.5\\textdegree{} & 80"),
            ("vandenbergh2010_contrast", "99", "28.9\\textdegree{} & 99"),
            ("nienborg2013_contrast", "100", "22.8\\textdegree{} & 100"),
            ("vangeneugden2019_anesth_contrast", "100", "42.0\\textdegree{}\\textsuperscript{a} & 100"),
            ("kapadia1999_contrast", "50--70 / $\\leq$20", "0.6 / 2.2 & 50--70 / $\\leq$20"),
            ("kagan2002_contrast", "50", "1.5--1.6 & 50"),
            ("roberts2007_contrast", "100 / 7--48", "1.5 / 1.9 & 100 / 7--48"),
            ("cavanaugh2002_contrast", "100 / 6", "${\\approx}$5 & 100 / 6"),
            ("shushruth2009_contrast", "50--80 / 4--30", "2.4 / 4.0 & 50--80 / 4--30"),
            ("angelucci2002_contrast", "75", "& 2.2 & 75"),
            ("durand2016_threshold", "35", "RF map, area $>$35\\%"),
            ("gao2010_rf_sd", "2", "RF map, $\\pm$2 SD"),
            ("smith2010_z", "4", "RF map, $z>4$"),
            ("ayaz2013_measure", "95", "GSF, 95\\% of max"),
            ("gao2010_gsf_measure", "90", "GSF, 90\\% (plateau cells)"),
            ("nienborg2013_measure", "98", "GSF, 98\\% of max"),
            ("footnote_c_apparent", "22", "on a tilted monitor (22\\textdegree{})"),
            ("footnote_f_widths", "2", "Full widths taken as 2$\\sigma$"),
            ("footnote_g_ecc", "2--3", "At 2--3\\textdegree{} eccentricity"),
            ("footnote_g_ratio", "0.9", "0.9 at 6--7\\textdegree{}"),
            ("footnote_g_ecc2", "6--7", "0.9 at 6--7\\textdegree{}"),
            ("footnote_g_medians", "10 and 18", "(medians 10 and 18\\% in two monkeys)"),
            ("footnote_h_n_high", "217", "same cells (n = 217)"),
            ("footnote_h_fold", "2.5", "twice the 2.5-fold increase of the GSF"),
            ("footnote_h_n_low", "79", "other cells (n = 79)")):
        L(f"table1.lit.{key}", letter, "Table 1 (published study)", sent)
    L("methods.mrf.fu_mrf_sd", "1.5", "Fu et al. (2026), STAR Methods (their MRF)", "Gaussian fitted to the On and Off maps, at 1.5 SD")


# ==== macaque model (Methods "Macaque model", Appendix / Fig. S1 legend, Fig. 1j legend, main-text Gabor fits) =========

def fz(sign=True):
    """Whole percent; a value that rounds to zero prints as 0 (as the letter prints 0\\%)."""
    return lambda v: "0" if round(v) == 0 else fx(0, sign)(v)


def fthird(v):
    return "a third" if 0.30 <= v < 0.37 else f"{100 * v:.0f}\\%"


def _ci_median(v):
    bs = np.median(np.random.default_rng(0).choice(v, (2000, len(v))), axis=1)  # as figures/figS1.violin
    return [float(x) for x in np.percentile(bs, [2.5, 97.5])]


def macaque():
    """Macaque entries, read from the data release only (tables/macaque_*.csv through release_macaque)."""
    from fu2026_letter_reply import release_macaque as RM
    N, A = RM.neurons(), RM.analysed()
    F = RM.panel_stats()
    gab, gab_c = RM.gabor("default"), RM.gabor("gaborcentre")
    SU = RM.setup()
    mc, excl, cand = dict(n=int(SU["n_neurons"]), michelson=SU["mei_michelson_median"]), N[N.excluded_floor == 1], N[N.a_candidate_rank.notna()]
    t = N[N.has_grating_screen == 1]
    sv = {tag: dict(share_sf_le_074=float((t.base_grating_sf_cpd <= 0.74).mean()), hi_median=float(t[f"{tag}_srf_high_deg"].median()),
                    lo_median=float(t[f"{tag}_srf_low_deg"].median()),
                    share_lo_below_hi=float((t[f"{tag}_srf_low_deg"] < t[f"{tag}_srf_high_deg"]).mean())) for tag in ("base", "floor")}
    ss = "tables/macaque_neurons.csv (has_grating_screen)"
    assert len(A) == F["n_neurons"] == 228
    S1 = "tables/macaque_* (Fig. S1 statistics, release_macaque.panel_stats)"
    Z = "$-$"
    # -- Methods "Macaque model": model and settings
    sent = "and its 252 neurons with a test correlation above 0.75"
    R("methods.macaque.n_neurons", mc["n"], fint, "252", "tables/macaque_setup.csv n_neurons", sent)
    P("methods.macaque.test_corr_min", None, "{:g}", "0.75", "macaque.twin (correlations.npy); analysis/6_macaque/run_published.py", sent)
    P("methods.macaque.n_networks", None, fint, "5", "macaque.twin.stage_members (n=5)", "an ensemble of 5 networks")
    P("methods.macaque.mask_z", None, "{:g}", "1.5", "published function of Fu et al. (analysis/6_macaque/make_records.py)", "masks (z-score 1.5)")
    P("methods.macaque.surround_sd", None, "{:.2f}", "0.10", "macaque.surround_opt.optimize_surrounds surround_std=0.10", "surrounds (SD 0.10)")
    sent = "spatial frequencies 0.37--5.9 cycles per degree"
    P("methods.macaque.sf_lo", None, "{:g}", "0.37", "analysis/2_field_sizes/run_mrf_gsf.sh (--sf-min 0.37, GRATING_WINDOW=mei)", sent)
    P("methods.macaque.sf_hi", None, "{:g}", "5.9", "analysis/2_field_sizes/run_mrf_gsf.sh (--sf-max 5.9)", sent)
    R("methods.macaque.mei_contrast", 100 * mc["michelson"], fx(1), "14.6", "tables/macaque_setup.csv mei_michelson_median",
      "the MEI's contrast, 14.6\\% Michelson")
    P("methods.macaque.slope_rate", None, fint, "5", "analysis/6_macaque/slope_rate_calibration.py (5 %/deg of the range)",
      "the slope criterion was 5\\% of the range per degree")
    P("methods.macaque.field_sigma", None, fint, "3", "results/macaque/slope_rate_calibration.json (Model A / B simulated neurons)",
      "at about 3$\\sigma$")
    # -- the SF floor
    lowcyc = sv["base"]["share_sf_le_074"]
    R("methods.macaque.low_sf_share", lowcyc, fthird, "a third", ss + " summary.base.share_sf_le_074 (preferred SF <= 0.74 cpd, i.e. under 0.6 cycles in the 0.6-deg window)",
      "In a third of the neurons, the preferred grating had less than 0.6 cycles")
    P("methods.macaque.low_sf_cycles", None, "{:g}", "0.6", "analysis/6_macaque/test_grating_screen_variants.py", "had less than 0.6 cycles across the MEI-sized disk")
    P("methods.macaque.sf_floor_cycles", 1, lambda v: "one", "one", "analysis/6_macaque/set_floor_grating.py (SF floor, one cycle per MEI window)",
      "grating to at least one cycle across that disk")
    changed = int(t.grating_changed.sum())
    sent = "This changed the grating in 119 of 233 neurons"
    R("methods.macaque.floor_changed", changed, fint, "119", ss + " neurons: base.sf != floor.sf",
      sent, "116 of the 233 neurons with a field; the records of all 237 neurons with a grating differ in 119 (the letter's count includes 3 without a field; docs/stages_O-T.md, stage P)")
    R("methods.macaque.floor_of", len(t), fint, "233", ss + " neurons", sent)
    sent = "sRF\\textsubscript{high} 0.79\\textdegree{} and 0.78\\textdegree{}"
    R("methods.macaque.hi_before", sv["base"]["hi_median"], fx(2), "0.79", ss + " summary.base.hi_median", sent)
    R("methods.macaque.hi_after", sv["floor"]["hi_median"], fx(2), "0.78", ss + " summary.floor.hi_median", sent)
    sent = "sRF\\textsubscript{low} 1.00\\textdegree{} and 1.01\\textdegree{}"
    R("methods.macaque.lo_before", sv["base"]["lo_median"], fx(2), "1.00", ss + " summary.base.lo_median", sent)
    R("methods.macaque.lo_after", sv["floor"]["lo_median"], fx(2), "1.01", ss + " summary.floor.lo_median", sent)
    sent = "from 29\\% to 9\\%"
    R("methods.macaque.lo_below_hi_before", sv["base"]["share_lo_below_hi"], fpct(0), "29", ss + " summary.base.share_lo_below_hi", sent)
    R("methods.macaque.lo_below_hi_after", sv["floor"]["share_lo_below_hi"], fpct(0), "9", ss + " summary.floor.share_lo_below_hi", sent)
    sent = "We excluded 4 neurons that the restricted grating drove to less than half"
    R("methods.macaque.n_excluded", len(excl), fint, "4", "tables/macaque_neurons.csv excluded_floor", sent)
    sent = "and 1 without a finite summation field, leaving 228 neurons"
    R("methods.macaque.n_no_field", len(t) - len(excl) - F["n_neurons"], fint, "1", ss + " neurons minus excluded.json minus " + S1 + " n_neurons", sent)
    R("methods.macaque.n_final", F["n_neurons"], fint, "228", S1 + " n_neurons", sent)
    P("methods.macaque.screen_contrast", None, None, "100", "analysis/2_field_sizes/preferred_grating.py", "The preferred grating was screened at 100\\% contrast in an MEI-sized disk")
    P("methods.macaque.size_contrast", None, None, "100", "analysis/2_field_sizes/size_tuning.py", "presented at its best phase, at 100\\% contrast and at the MEI's contrast")
    P("methods.macaque.spec_n_natural", None, None, "10", "analysis/6_macaque/reopt_specificity_macaque.py (draws per neuron)", "(10 per neuron from 120 macaque V1 stimuli)")
    P("methods.macaque.spec_n_images", None, None, "120", "analysis/6_macaque/reopt_specificity_macaque.py (the macaque image set)", "(10 per neuron from 120 macaque V1 stimuli)")
    P("methods.macaque.hull_energy", None, fint, "85", "results/macaque/<set>/energy_sizes.json (facilitatory_hull85)", "the region holding 85\\% of its contrast energy")
    # -- median sizes
    c = F["c"]
    for key, letter, sent in (("mrf", "0.60", "Median sizes: model MRF 0.60\\textdegree{}"), ("mei", "0.75", "MEI 0.75\\textdegree{} (Fu et al.'s mask)"),
                              ("hi", "0.78", "sRF\\textsubscript{high} 0.78\\textdegree{}, sRF\\textsubscript{low}"),
                              ("lo", "1.01", "sRF\\textsubscript{low} 1.01\\textdegree{}, MEI with its facilitatory"),
                              ("fac", "1.52", "MEI with its facilitatory surround 1.52\\textdegree{}"),
                              ("sup", "1.65", "with its suppressive surround 1.65\\textdegree{}")):
        R(f"methods.macaque.size_{key}", c[key]["median"], fx(2), letter, S1 + f" c.{key}.median", sent)
    # -- re-optimized surrounds on the second model (seed sibling) and on Fu et al.'s model
    for role, name in (("seedsib", "second"), ("shipped", "fu")):
        pre = "second" if role == "seedsib" else "fu"
        g = lambda k: A[f"{pre}_{k.replace('_original', '_orig')}_pct"].to_numpy(float)  # noqa: E731
        d = F["d"]["Retrained model"] if role == "seedsib" else None
        fo, fr, so, sr = g("fac_original"), g("fac_reopt"), g("sup_original"), g("sup_reopt")
        src = f"tables/macaque_neurons.csv {pre}_fac|sup_orig|reopt_pct"
        if role == "seedsib":
            sent = "facilitated 80\\% of neurons, by +3.6\\% (95\\% CI 2.7--4.3) against +11.2\\% (9.3--12.8)"
            R("methods.macaque.second.fac_share", share_pos(fr), fpct(0), "80", src, sent)
            R("methods.macaque.second.fac", med(fr), fx(1, True), "+3.6", src, sent)
            ci = _ci_median(fr)
            R("methods.macaque.second.fac_ci_lo", ci[0], fx(1), "2.7", src + "; bootstrap, 2,000 resamples, seed 0", sent)
            R("methods.macaque.second.fac_ci_hi", ci[1], fx(1), "4.3", src + "; bootstrap", sent)
            R("methods.macaque.second.fac_fu", med(fo), fx(1, True), "+11.2", src, sent)
            ci = _ci_median(fo)
            R("methods.macaque.second.fac_fu_ci_lo", ci[0], fx(1), "9.3", src + "; bootstrap", sent)
            R("methods.macaque.second.fac_fu_ci_hi", ci[1], fx(1), "12.8", src + "; bootstrap", sent)
            sent = "suppression went from $-$18.7\\% to $-$10.8\\%"
            R("methods.macaque.second.sup_fu", med(so), fx(1, True), "$-$18.7", src, sent)
            R("methods.macaque.second.sup", med(sr), fx(1, True), "$-$10.8", src, sent)
        else:
            sent = "they facilitated all 228 neurons, by +10.9\\% (10.4--11.8) against +19.3\\%"
            R("methods.macaque.fu.n_facilitated", int((fr > 0).sum()), fint, "228", src, sent)
            R("methods.macaque.fu.fac", med(fr), fx(1, True), "+10.9", src, sent)
            ci = _ci_median(fr)
            R("methods.macaque.fu.fac_ci_lo", ci[0], fx(1), "10.4", src + "; bootstrap, 2,000 resamples, seed 0", sent)
            R("methods.macaque.fu.fac_ci_hi", ci[1], fx(1), "11.8", src + "; bootstrap", sent)
            R("methods.macaque.fu.fac_fu", med(fo), fx(1, True), "+19.3", src, sent)
            sent = "suppression went from $-$31.6\\% to $-$21.2\\%"
            R("methods.macaque.fu.sup_fu", med(so), fx(1, True), "$-$31.6", src, sent)
            R("methods.macaque.fu.sup", med(sr), fx(1, True), "$-$21.2", src, sent)
    # -- Models A / B on the macaque grid
    nm = F["d"]["null_models"]
    P("methods.macaque.null.n", nm["Model A"]["n"], fint, "150", S1 + " d.null_models.n", "(150 neurons each)")
    for fld, key, pairs, sent in (
            ("fac_original", "fac_fu", ("+12.5", "+8.1"), "facilitated by +12.5\\% and +8.1\\% and suppressed"),
            ("sup_original", "sup_fu", ("$-$13.7", "$-$16.0"), "suppressed by $-$13.7\\% and $-$16.0\\% (Models A and B)"),
            ("fac_reopt", "fac_reopt", ("+0.1", "$-$4.8"), "by +0.1\\% and $-$4.8\\% (facilitatory)"),
            ("sup_reopt", "sup_reopt", ("$-$0.1", "$-$7.0"), "(facilitatory) and $-$0.1\\% and $-$7.0\\% (suppressive)")):
        for mdl, letter in zip(("A", "B"), pairs):
            R(f"methods.macaque.null.{key}_{mdl}", nm[f"Model {mdl}"][fld], fx(1, True), letter, S1 + f" d.null_models.Model {mdl}.{fld}", sent)
    # -- specificity
    contents = ("scrambled", "other", "noise", "natural", "grating_iso", "grating_orth")
    sp = {r: {k: A[f"{pre}_spec_{c}_pct"].to_numpy(float) for k, c in (("facilitatory", "fac"), ("suppressive", "sup"), *((x, x) for x in contents))}
          for r, pre in (("seedsib", "second"), ("shipped", "fu"))}
    srcs = "tables/macaque_neurons.csv *_spec_*_pct "
    meds = {r: [med(sp[r][k]) for k in contents] for r in sp}
    sent = "medians $-$1.3\\% to $-$4.9\\% on the second model"
    R("methods.macaque.spec.second_max", max(meds["seedsib"]), fx(1, True), "$-$1.3", srcs + "seedsib, medians of scrambled, other, noise, natural, grating_iso, grating_orth", sent)
    R("methods.macaque.spec.second_min", min(meds["seedsib"]), fx(1, True), "$-$4.9", srcs + "seedsib", sent)
    sent = "$-$0.3\\% to $-$6.3\\% on Fu et al.'s"
    R("methods.macaque.spec.fu_max", max(meds["shipped"]), fx(1, True), "$-$0.3", srcs + "shipped", sent)
    R("methods.macaque.spec.fu_min", min(meds["shipped"]), fx(1, True), "$-$6.3", srcs + "shipped", sent)
    sh_ = [float(np.mean(sp[r]["facilitatory"] > sp[r][k])) for r in sp for k in contents]
    sent = "facilitated more than each of them in 94--100\\% of neurons"
    R("methods.macaque.spec.share_lo", min(sh_), fpct(0), "94", srcs + "both models, share of neurons with facilitatory > content", sent)
    R("methods.macaque.spec.share_hi", max(sh_), fpct(0), "100", srcs + "both models", sent)
    si = A.si_100.to_numpy(float)
    from scipy.stats import spearmanr
    rho = lambda role, k: float(spearmanr(si, A[f"{'second' if role == 'seedsib' else 'fu'}_{k}_pct"])[0])  # noqa: E731
    src = "tables/macaque_neurons.csv: Spearman of si_100 with {second|fu}_fac_reopt_pct | sup_reopt_pct"
    R("methods.macaque.spec.rho_fac_second", rho("seedsib", "fac_reopt"), fx(2), "$-$0.01", src, "(Spearman $\\rho$ = $-$0.01; 0.28 on Fu et al.'s model)")
    R("methods.macaque.spec.rho_fac_fu", rho("shipped", "fac_reopt"), fx(2), "0.28", src, "(Spearman $\\rho$ = $-$0.01; 0.28 on Fu et al.'s model)")
    sent = "($\\rho$ = $-$0.60 on both)"
    R("methods.macaque.spec.rho_sup_second", rho("seedsib", "sup_reopt"), fx(2), "$-$0.60", src, sent)
    R("methods.macaque.spec.rho_sup_fu", rho("shipped", "sup_reopt"), fx(2), "$-$0.60", src, sent)
    # -- example neurons, outpaintings
    sent = "chosen by eye among the 43 neurons whose"
    R("methods.macaque.a_candidates", len(cand), fint, "43", "tables/macaque_neurons.csv a_candidate_rank (re-derived: |sRF_high/MEI - 1| <= 0.1, sRF_low >= sRF_high, "
      "floored grating within 15 deg of the MEI orientation, second-model facilitation > 5% whole and > 0 re-optimized: the same 43)", sent)
    P("methods.macaque.a_tol", None, fint, "10", "analysis/6_macaque/supp_candidates_search.py (selection of the Fig. S1a candidates)", "sRF\\textsubscript{high} was within 10\\% of the MEI")
    P("methods.macaque.a_ori", None, fint, "15", "analysis/6_macaque/supp_candidates_search.py (selection of the Fig. S1a candidates)", "whose preferred grating was within 15\\textdegree{} of the MEI's orientation")
    P("methods.macaque.a_fac_min", None, fint, "5", "analysis/6_macaque/supp_candidates_search.py (selection of the Fig. S1a candidates)", "facilitated by more than 5\\% on the second model")
    P("methods.macaque.f_n_outpaintings", None, fint, "120", "Fu et al. (2026), their two published outpainting sets (analysis/6_macaque/supp_k_outpaint_scores.py)", "In Fig.~S1f, Fu et al.'s 120 outpaintings of each MEI")
    P("methods.macaque.f_energy", None, fint, "85", "figures/figS1.py (energy_hull 0.85)", "region holding 85\\% of the facilitatory surround's energy")
    P("methods.macaque.j_n_candidates", None, fint, "20", "analysis/6_macaque/k_ortho_candidates.py (top 20 by off-axis share)", "among the 20 neurons with the largest share")
    P("methods.macaque.j_ori", None, fint, "45", "analysis/6_macaque/k_ortho_candidates.py", "orientations more than 45\\textdegree{} from the MEI's dominant orientation")
    # -- Fig. 1j: Gabor neurons (n003, n185, n089 in the order of the figure)
    J = ["n003", "n185", "n089"]
    gs = "tables/macaque_gabor.csv (run default) "
    r_ = [gab[u]["fit_r"] for u in J]
    sent = "(correlation with the MEI, 0.95, 0.88 and 0.93)"
    for u, v, letter in zip(J, r_, ("0.95", "0.88", "0.93")):
        R(f"methods.macaque.gabor_r_{u}", v, fx(2), letter, gs + f"{u}.fit_r", sent)
    for key, fld, fmt, ls, sent in (
            ("own_response", "gabor_response_fac_own_pct", fz(True), ("+30", "+10", "+18"), "it facilitated the Gabor neuron by +30\\%, +10\\% and +18\\%"),
            ("off_gabor", "off_share_gabor_surround", fpct(0), ("34", "31", "27"), "34\\%, 31\\% and 27\\% lay at orientations"),
            ("off_neuron", "off_share_model_surround", fpct(0), ("75", "85", "74"), "against 75\\%, 85\\% and 74\\% for the {\\em in silico} neuron"),
            ("drive_neuron_surround", "gabor_drive_fac_model_surround_pct", fz(True), ("+2", "0", "0"), "changed the drive of the Gabor neuron by +2\\%, 0\\% and 0\\%"),
            ("drive_own", "gabor_drive_fac_own_pct", fx(0), ("32", "11", "19"), "added 32\\%, 11\\% and 19\\%"),
            ("neuron_response", "model_response_fac_gabor_surround_pct", fz(True), ("$-$7", "0", "$-$11"), "response of the {\\em in silico} neuron by $-$7\\%, 0\\% and $-$11\\%")):
        for u, letter in zip(J, ls):
            # the Gabor neuron's own surround: the Gabor-as-centre run (k_gabor_comparison.py --centre gabor --tag _gaborcentre; Fig. 1j shows
            # Model A with its own surround; the letter means this run); the other Gabor numbers are the default (MEI-centre) run
            own = key in ("own_response", "off_gabor")
            R(f"methods.macaque.gabor_{key}_{u}", (gab_c if own else gab)[u][fld], fmt, letter,
              gs.replace("(run default)", "(run gaborcentre)" if own else "(run default)") + f"{u}.{fld}", sent)
    R("main.macaque.gabor_r_lo", min(r_), fx(2), "0.88", gs + "fit_r (n003, n185, n089), minimum", "(r = 0.88--0.95)")
    R("main.macaque.gabor_r_hi", max(r_), fx(2), "0.95", gs + "fit_r, maximum", "(r = 0.88--0.95)")
    # -- Fig. 1j legend
    sent = "(+20\\%, +20\\% and +21\\%)"
    for u, letter in zip(J, ("+20", "+20", "+21")):
        R(f"legend.j.fac_{u}", gab[u]["model_fac_whole_pct"], fx(0, True), letter, gs + f"{u}.model_fac_whole_pct", sent)
    # -- Fig. S1 legend
    L1 = "legend.s1."
    R(L1 + "n", F["n_neurons"], fint, "228", S1 + " n_neurons", "(their Fig.~4), 228 neurons")
    P(L1 + "image_deg", 2.67, "{:g}", "2.67", "macaque.GEOMETRY (93 px x 2.67/93 deg)", "the whole 2.67\\textdegree{} image")
    P(L1 + "scale_bar", None, "{:g}", "0.5", "figures/figS1.py", "(scale bar, 0.5\\textdegree{})")
    sent = "The MEI is 1.26 times and sRF\\textsubscript{high} 1.31 times the MRF (medians)"
    R(L1 + "b.mei_over_mrf", F["b"]["mei_over_mrf"]["median"], fx(2), "1.26", S1 + " b", sent)
    R(L1 + "b.srf_over_mrf", F["b"]["srf_high_over_mrf"]["median"], fx(2), "1.31", S1 + " b", sent)
    R(L1 + "b.mei_over_srf", F["b"]["mei_over_srf_high"], fx(2), "0.95", S1 + " b.mei_over_srf_high", "(median ratio 0.95)")
    for key, letter, sent in (("mrf", "0.60", "Diameters: model MRF 0.60\\textdegree{}"), ("mei", "0.75", "MEI 0.75\\textdegree{}, sRF"),
                              ("hi", "0.78", "sRF\\textsubscript{high} 0.78\\textdegree{}, sRF\\textsubscript{low} 1.01"),
                              ("lo", "1.01", "sRF\\textsubscript{low} 1.01\\textdegree{}, MEI with its suppressive"),
                              ("sup", "1.65", "suppressive surround 1.65\\textdegree{} and with its facilitatory"),
                              ("fac", "1.52", "facilitatory surround 1.52\\textdegree{} (medians")):
        R(L1 + f"c.{key}", c[key]["median"], fx(2), letter, S1 + f" c.{key}.median", sent)
    d = F["d"]["Retrained model"]
    sent = "Facilitation goes from +11\\% to +4\\%, and 80\\% of neurons remain facilitated"
    R(L1 + "d.fac_fu", d["fac_original"]["median"], fx(0, True), "+11", S1 + " d", sent)
    R(L1 + "d.fac_reopt", d["fac_reopt"]["median"], fx(0, True), "+4", S1 + " d", sent)
    R(L1 + "d.fac_share", d["fac_reopt"]["share_pos"], fpct(0), "80", S1 + " d", sent)
    sent = "suppression goes from $-$19\\% to $-$11\\% (medians)"
    R(L1 + "d.sup_fu", d["sup_original"]["median"], fx(0, True), "$-$19", S1 + " d", sent)
    R(L1 + "d.sup_reopt", d["sup_reopt"]["median"], fx(0, True), "$-$11", S1 + " d", sent)
    P(L1 + "d.null_n", nm["Model A"]["n"], fint, "150", S1 + " d.null_models.n", "(150 each; Methods)")
    for fld, key, pairs, sent in (
            ("fac_original", "fac_fu", ("+12", "+8"), "facilitation of +12\\% and +8\\% and suppression"),
            ("sup_original", "sup_fu", ("$-$14", "$-$16"), "suppression of $-$14\\% and $-$16\\%"),
            ("fac_reopt", "fac_reopt", ("+0.1", "$-$5"), "re-optimized, +0.1\\% and $-$5\\%"),
            ("sup_reopt", "sup_reopt", ("$-$0.1", "$-$7"), "and $-$0.1\\% and $-$7\\%.")):
        for mdl, letter in zip(("A", "B"), pairs):
            R(L1 + f"d.null_{key}_{mdl}", nm[f"Model {mdl}"][fld], fx(0, True) if "." not in letter else fx(1, True), letter,
              S1 + f" d.null_models.Model {mdl}.{fld}", sent)
    e = F["e"]["Retrained model"]
    sent = "Medians: +3.6\\%, $-$2.4\\%, $-$1.9\\%, $-$4.9\\%, $-$2.3\\% and $-$10.4\\%"
    for key, letter in (("facilitatory", "+3.6"), ("scrambled", "$-$2.4"), ("natural", "$-$1.9"), ("grating_iso", "$-$4.9"),
                        ("grating_orth", "$-$2.3"), ("suppressive", "$-$10.4")):
        R(L1 + f"e.{key}", e[key]["median"], fx(1, True), letter, S1 + f" e.{key}.median", sent)
    sa = e["share_fac_above"]
    sent = "facilitates more than each of the other contents in 96--100\\% of neurons"
    R(L1 + "e.share_lo", min(sa.values()), fpct(0), "96", S1 + " e.share_fac_above", sent)
    R(L1 + "e.share_hi", max(sa.values()), fpct(0), "100", S1 + " e.share_fac_above", sent)
    f = F["f"]
    sent = "r = 0.46--0.49 and 0.58--0.62, against medians of 0.06 over all 120"
    R(L1 + "f.r_n003_lo", min(f["n003"]["pixel_r"]), fx(2), "0.46", S1 + " f.n003.pixel_r", sent)
    R(L1 + "f.r_n003_hi", max(f["n003"]["pixel_r"]), fx(2), "0.49", S1 + " f.n003.pixel_r", sent)
    R(L1 + "f.r_n342_lo", min(f["n342"]["pixel_r"]), fx(2), "0.58", S1 + " f.n342.pixel_r", sent)
    R(L1 + "f.r_n342_hi", max(f["n342"]["pixel_r"]), fx(2), "0.62", S1 + " f.n342.pixel_r", sent)
    R(L1 + "f.r_median", np.mean([f[u]["pixel_r_median"] for u in ("n003", "n342")]), fx(2), "0.06", S1 + " f.<neuron>.pixel_r_median (0.063, 0.059)", sent)
    P(L1 + "f.n_outpaintings", None, fint, "120", "Fu et al. (2026), their two published outpainting sets", "Fu et al.'s 120 outpaintings of the MEI")


def srf2x():
    """sRF_high >= 2 x MRF against the size-tuning peak in vivo (tables/invivo_srf2x.csv: matisse_srf2x_crosstab.py; letter, first Results section and Methods)."""
    from fu2026_letter_reply import release_invivo as RI
    X = RI.srf2x()
    src = "release tables/invivo_srf2x.csv (analysis/3_in_vivo/matisse_srf2x_crosstab.py -> srf2x_crosstab.json)"
    m, f = (lambda k: X["measured", k]), (lambda k: X["fitted", k])  # noqa: E731
    sent = "In 20\\% of them, sRF\\textsubscript{high} was at least twice the MRF, as Coen-Cagli et al.\\ expect. Most of these neurons (64\\%) had no size-tuning peak"
    R("main.twox.share", m("share_2x"), fpct(0), "20", src, sent)
    R("main.twox.share_nopeak", m("share_of_2x_without_peak"), fpct(0), "64", src, sent)
    sent = "although their MRF was as large as that of the neurons with a peak (21\\textdegree{} in both)"
    R("main.twox.mrf_nopeak", m("median_mrf_no_peak"), fx(0), "21", src, sent)
    R("main.twox.mrf_peak", m("median_mrf_peak"), fx(0), "21", src, sent)
    sent = "Without a size-tuning peak (SI $<$ 0.05) were 13\\% of the neurons on the measured curves and 19\\%"
    R("methods.twox.nopeak_measured", m("share_no_peak"), fpct(0), "13", src, sent)
    R("methods.twox.nopeak_fitted", f("share_no_peak"), fpct(0), "19", src, sent)
    sent = "sRF\\textsubscript{high} was at least twice the MRF in 77 of the 389 neurons (20\\%); 49 of them had no"
    R("methods.twox.n_2x", m("n_2x"), fint, "77", src, sent)
    R("methods.twox.n", m("n"), fint, "389", src, sent)
    R("methods.twox.share", m("share_2x"), fpct(0), "20", src, sent)
    R("methods.twox.n_2x_nopeak", m("n_2x_no_peak"), fint, "49", src, sent)
    sent = "size-tuning peak, and 49 of the 52 neurons without a peak had an sRF\\textsubscript{high} of at least twice"
    R("methods.twox.nopeak_2x", m("n_2x_no_peak"), fint, "49", src, sent)
    R("methods.twox.n_nopeak", m("n_no_peak"), fint, "52", src, sent)
    sent = "the MRF (median, 3.3 times; in 45, sRF\\textsubscript{high} was the largest disk)"
    R("methods.twox.nopeak_ratio", m("median_ratio_no_peak"), fx(1), "3.3", src, sent)
    R("methods.twox.nopeak_largest_disk", m("n_no_peak_at_largest_disk"), fint, "45", src, sent)
    sent = "On the fitted curves, sRF\\textsubscript{high} was at least twice the MRF in 84 neurons (22\\%), of which 67"
    R("methods.twox.fit_n_2x", f("n_2x"), fint, "84", src, sent)
    R("methods.twox.fit_share", f("share_2x"), fpct(0), "22", src, sent)
    R("methods.twox.fit_n_2x_nopeak", f("n_2x_no_peak"), fint, "67", src, sent)
    sent = "(80\\%) had no peak"
    R("methods.twox.fit_share_nopeak", f("share_of_2x_without_peak"), fpct(0), "80", src, sent)
    sent = "The MRF did not differ between neurons without and with a peak (medians, 20.9\\textdegree{} and 21.2\\textdegree{})"
    R("methods.twox.mrf_nopeak", m("median_mrf_no_peak"), fx(1), "20.9", src, sent)
    R("methods.twox.mrf_peak", m("median_mrf_peak"), fx(1), "21.2", src, sent)


# ==== run ============================================================================================================

def build():
    E.clear()
    F = figure_json()
    rows, done = load_mouse()
    if len(done) != len(FU_SCANS):
        raise SystemExit(f"table.load_mouse found {len(done)} of {len(FU_SCANS)} scans")
    sample(rows, F)
    performance(rows)
    mr = mrf(rows, F)
    matisse(F)
    sizes(rows, mr, F)
    reopt(rows, F)
    alone()
    nulls(F, rows)
    gratings(rows)
    natural(F)
    invivo()
    srf2x()
    insilico_crop(rows)
    replication()
    parameters()
    literature()
    macaque()
    return E


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def check_text(entries, *texts):
    """Entries whose sentence is not in the letter, or whose letter token is not in its sentence."""
    plain = lambda x: re.sub(r"\{\\em ([^{}]*)\}", r"\1", x)  # noqa: E731  # italics ({\em in vivo}) do not matter for the match
    t = norm(plain(" ".join(texts)))
    bad = []
    for k, e in entries.items():
        if e.get("not_printed"):
            continue
        if norm(plain(e["sentence"])) not in t:
            bad.append((k, "sentence not in the letter"))
        elif norm(e["letter"]) not in norm(plain(e["sentence"])):
            bad.append((k, "letter token not in the sentence"))
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--main", help="main.tex of the submitted letter, to check the sentences")
    ap.add_argument("--legend", nargs="+", help="figures/Figure1_legend.tex (and FigureS1_legend.tex) of the submitted letter")
    args = ap.parse_args(argv)
    ent = build()
    out = results("numbers.json")
    out.write_text(json.dumps(dict(sorted(ent.items())), indent=1, ensure_ascii=False, default=float))
    kinds, sections = {}, {}
    for k, e in ent.items():
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
        sections[k.split(".")[0]] = sections.get(k.split(".")[0], 0) + 1
    checked = [e for e in ent.values() if e["match"] is not None]
    mism = {k: e for k, e in ent.items() if e["match"] is False}
    print(f"{len(ent)} entries -> {out}")
    print("by kind: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    print("by section: " + ", ".join(f"{k} {v}" for k, v in sorted(sections.items())))
    print(f"checked {len(checked)}, match {len(checked) - len(mism)}, mismatch {len(mism)}, "
          f"unchecked {len(ent) - len(checked)} (literature, parameters without code here, values in no extract)")
    for k, e in sorted(mism.items()):
        print(f"  MISMATCH {k}: letter {e['letter']!r}, computed {e['printed']!r} ({e['value']:.6g})" + (f" -- {e['note']}" if e.get("note") else ""))
    if args.main or args.legend:
        texts = [Path(p).read_text() for p in [args.main, *(args.legend or [])] if p]
        bad = check_text(ent, *texts)
        print(f"text check: {len(bad)} entries not found" + "".join(f"\n  {k}: {why}" for k, why in bad))
    return ent


if __name__ == "__main__":
    main(sys.argv[1:])
