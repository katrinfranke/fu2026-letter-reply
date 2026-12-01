"""Release module "misc": the remaining inputs of numbers.py (sample, performance, reopt, alone, replication, parameters).

Called by export.py as ``export(out, neurons_df)``. Writes

    tables/mouse_scan_checks.csv         one row per scan: draw / exclusion / analysed counts, the evaluator validation
                                         (agreement with Fu et al.'s ensemble, pass flags), the conversion check, the
                                         MEI contrast
    tables/mouse_neurons_extra.csv       per-neuron columns that are not in mouse_neurons.csv (surround alone vs with the
                                         MEI), keyed by scan + unit_id; release.mouse_neurons() merges it
    tables/mouse_orientation_content.csv orientation shares of the MEI and of the re-optimised surrounds, all 1,350 analysed
                                         neurons (the 20 excluded ones included: the letter's median is over all analysed)
    tables/mouse_replication.csv         medians / quartiles of the replication draw and of the main sample (long format)
    tables/mouse_replication_draws.csv   sizes of those samples
    tables/mouse_fu_comparison.csv       our MEIs / surrounds on Fu et al.'s models vs their own masks (per scan)
    tables/mouse_model_config.csv        configuration of Fu et al.'s model that the letter quotes

Collector only: reads the working results (paths.inputs / models); the numbers code reads the release.
"""
import json

import numpy as np
import pandas as pd

from columns import COLUMNS, check_defined, define

from fu2026_letter_reply.config import FU_SCANS, eval_set, main_set
from fu2026_letter_reply.paths import inputs, inputs_glob, models


def _rj(*p):
    return json.loads(inputs(*p).read_text())


# ---- definitions -------------------------------------------------------------------------------------------------------
TS = "mouse_scan_checks"
define(TS, "scan", "", "Fu et al.'s scan id (9 scans, one row each)", "A")
define(TS, "n_drawn", "", "Neurons drawn for the main sample (random 150 of the top 75 % by the mean rank of the two criteria, "
       "records written by the size-tuning stage)", "A", "Methods, Neural predictive models")
define(TS, "n_excluded_rf_fit", "", "Drawn neurons without a Gaussian fit to the model's sparse-noise map (no size tuning computed)", "C", "Methods, Neural predictive models")
define(TS, "n_excluded_no_field", "", "Drawn neurons with a size-tuning curve but no finite slope-rule field at the MEI's contrast or at 100 % contrast", "C", "Methods, Neural predictive models")
define(TS, "n_excluded_no_field_mei", "", "Of those, the neurons without a field at the MEI's contrast (the others have none at 100 %)", "C", "Methods, Neural predictive models")
define(TS, "n_analysed", "", "Neurons of this scan in mouse_neurons.csv", "export", "Methods, Neural predictive models")
define(TS, "n_scan_neurons", "", "Neurons of the scan with a model (the pool the draw was taken from)", "A")
define(TS, "n_seeds_new", "", "Seeds of the evaluator ensemble (Fu et al.'s configuration retrained on the same data)", "A", "Methods, Evaluators")
for kind, text in (("fu_vs_other_fu", "a network of Fu et al.'s ensemble vs another of their networks"),
                   ("new_vs_fu", "a retrained network vs a network of Fu et al.'s ensemble"),
                   ("cfgsib_vs_fu", "a network of the configuration sibling (Fu et al.'s configuration and seeds) vs one of theirs"),
                   ("new_vs_other_new", "a retrained network vs another retrained network"),
                   ("new_ensemble_vs_fu_ensemble", "the retrained (evaluator) ensemble vs Fu et al.'s ensemble"),
                   ("cfgsib_ensemble_vs_fu_ensemble", "the configuration sibling's ensemble vs Fu et al.'s ensemble")):
    for stat, st_text in (("all", "median over all neurons of the scan"), ("analysed", "median over the scan's analysed neurons")):
        define(TS, f"agree_{kind}_{stat}", "r", f"Pearson r of the predicted responses to the test images, {text}: {st_text}", "A", "Methods, Evaluators")
    if kind.endswith("ensemble_vs_fu_ensemble") or kind == "new_vs_fu":
        for stat in ("q25", "q75"):
            define(TS, f"agree_{kind}_analysed_{stat}", "r", f"{stat.upper()} of the same over the analysed neurons", "A", "Methods, Evaluators")
define(TS, "val_fu", "r", "Validation correlation of Fu et al.'s ensemble (held-out validation images)", "A", "Methods, Evaluators")
define(TS, "val_new", "r", "Validation correlation of the retrained evaluator ensemble", "A", "Methods, Evaluators")
define(TS, "pass_val", "", "1 where the evaluator's validation correlation is within the gate (0.01) of Fu et al.'s", "A", "Methods, Evaluators")
define(TS, "pass_agreement", "", "1 where the evaluator's agreement with Fu et al.'s ensemble passes the leave-one-out gate (0.02)", "A", "Methods, Evaluators")
define(TS, "pass_ok", "", "1 where both evaluator gates passed", "A", "Methods, Evaluators")
define(TS, "conversion_median_rel_err", "", "Converted Fu et al. network: median over the neurons of |recomputed - stored| / stored activation to the stored MEI "
       "(activation recomputed with our code vs the activation stored in Fu et al.'s tables)", "A", "Methods, Neural predictive models")
define(TS, "conversion_max_rel_err", "", "The same, largest relative error over the scan's neurons", "A", "Methods, Neural predictive models")
define(TS, "conversion_n_mei", "", "Neurons with a stored MEI in the conversion check", "A")
define(TS, "mei_michelson", "fraction", "Michelson contrast (0-1) of the grating at the MEI's contrast, the contrast of sRF_low: amplitude = sqrt(2) x the median RMS contrast of the MEIs inside their masks", "C", "Methods, Summation fields")
define(TS, "mei_rms_median", "", "Median RMS contrast of the MEIs inside their masks (model input units)", "C", "Methods, Summation fields")
define(TS, "mei_rms_q25", "", "25th percentile of the MEI RMS contrast", "C")
define(TS, "mei_rms_q75", "", "75th percentile of the MEI RMS contrast", "C")
define(TS, "mei_amplitude", "model input units", "Amplitude of the grating at the MEI's contrast (sqrt(2) x mei_rms_median)", "C", "Methods, Summation fields")
define(TS, "mei_contrast_n", "", "Neurons entering the MEI contrast statistics", "C")

TE = "mouse_neurons_extra"
define(TE, "scan", "", "Scan id (key with unit_id into mouse_neurons.csv; rows only for the neurons that have all eight values)", "A")
define(TE, "unit_id", "", "Unit id", "A")
for kind, kname in (("fac", "facilitatory"), ("sup", "suppressive")):
    for lab, where in (("whole", "the whole surround"), ("beyond", "the part of the surround beyond sRF_low (grey inside)")):
        define(TE, f"alone_{kind}_{lab}", "x centre", f"Response to the {kname} surround ({where}) alone minus the response to grey, as a share of the response "
               "to the masked MEI minus grey (seed-sibling evaluator; surround_alone.json)", "surround_alone", "Methods, Surround alone")
        define(TE, f"with_mei_{kind}_{lab}", "x centre", f"The same {kname} surround ({where}) added to the masked MEI: change of the response, as a share of the "
               "masked MEI's response minus grey (modulation / 100 x MEI response / (MEI response - grey); surround_outside_gsf.json)", "surround_alone", "Methods, Surround alone")

TO = "mouse_orientation_content"
define(TO, "scan", "", "Scan id", "A")
define(TO, "unit_id", "", "Unit id", "A")
define(TO, "in_main_sample", "", "1 for the neurons of mouse_neurons.csv; 0 for the analysed neurons excluded from the 1,330", "export")
for what, text in (("mei", "the MEI"), ("fac", "the facilitatory surround"), ("sup", "the suppressive surround")):
    for k, kt in (("iso", "iso-oriented (within 22.5 deg of the neuron's preferred orientation)"), ("oblique", "oblique"), ("orthogonal", "orthogonal")):
        define(TO, f"{what}_share_{k}", "", f"Share of the contrast energy of {text} in the {kt} band of orientations", "orientation_content", "Methods, Patchy surrounds")

TR = "mouse_replication"
define(TR, "draw", "", "replication = second random draw of 150 neurons per scan; main_all = the main sample; main_same_scans = the main sample "
       "restricted to the replication's scans (the same here)", "replication", "Methods, Neural predictive models")
define(TR, "group", "", "peak = SI >= 0.05, no_peak = SI < 0.05", "replication")
define(TR, "quantity", "", "lo / hi = sRF_low / sRF_high (deg), mei / fac_size / sup_size = mask diameters (deg), fac_full / fac_reopt / sup_full / sup_reopt = "
       "modulation by the whole / re-optimised surrounds (%), gr_opt / gr_iso / gr_ortho = optimised / iso / ortho surround in the grating control (%), "
       "mrf_vivo / mrf_model (deg), mei_mrf = MEI diameter / in vivo MRF", "replication")
for c, t in (("n", "neurons"), ("median", "median"), ("q25", "25th percentile"), ("q75", "75th percentile"), ("share_pos", "share of neurons with a positive value")):
    define(TR, c, "", f"{t} of the quantity in the group", "replication")
TD = "mouse_replication_draws"
define(TD, "draw", "", "As in mouse_replication", "replication")
for c, t in (("n", "neurons"), ("n_peak", "neurons with SI >= 0.05"), ("n_no_peak", "neurons with SI < 0.05"), ("n_si_nan", "neurons with SI undefined"),
             ("share_peak", "share with SI >= 0.05"), ("share_si010", "share with SI >= 0.10")):
    define(TD, c, "", f"Sample size: {t}", "replication")

TF = "mouse_fu_comparison"
define(TF, "masks", "", "ours = our MEIs and surrounds (optimised on Fu et al.'s model) measured with our code; fu = Fu et al.'s own stored MEIs / surrounds and masks", "compare_fu_originals")
define(TF, "scan", "", "Scan id (includes the excluded 10th scan, 30746-2-11)", "A")
define(TF, "n", "", "Neurons compared", "compare_fu_originals")
define(TF, "mei_activation", "response", "Mean activation of the MEI on Fu et al.'s model", "compare_fu_originals")
define(TF, "mod_facilitatory_pct", "%", "Median modulation by the facilitatory surround", "compare_fu_originals")
define(TF, "mod_suppressive_pct", "%", "Median modulation by the suppressive surround", "compare_fu_originals")
define(TF, "frac_facilitated", "", "Share of neurons facilitated", "compare_fu_originals")
define(TF, "frac_suppressed", "", "Share of neurons suppressed", "compare_fu_originals")
for what in ("mei", "facilitatory", "suppressive"):
    for m, t in (("equal_area", "equal-area diameter of the mask"), ("chord", "longest chord of the mask"), ("energy95", "diameter of the region with 95 % of the contrast energy")):
        define(TF, f"size_{what}_{m}_deg", "deg", f"Median over the neurons: {t} ({what})", "compare_fu_originals", "Methods, MEI" if m == "chord" else "")

TM = "mouse_model_config"
define(TM, "parameter", "", "Name of the setting", "A")
define(TM, "value", "", "Value", "A")
define(TM, "definition", "", "What it is", "A")


# ---- collectors --------------------------------------------------------------------------------------------------------

def scan_checks(df):
    rows = []
    for s in FU_SCANS:
        base = main_set(s)
        recs = sorted(p.stem for p in inputs_glob("*.json", "mouse", base, "records"))
        rule = _rj("mouse", base, "summation_rule.json")["neurons"]
        nofit = nofield = nofield_mei = 0
        for u in recs:
            if u not in rule:
                rec = _rj("mouse", base, "records", f"{u}.json")
                nofit += int(not rec.get("rf", {}).get("good", False))
                continue
            bad = [v is None or not np.isfinite(v) for v in (rule[u].get(k) for k in ("slope", "slope100"))]
            nofield += int(any(bad))
            nofield_mei += int(bad[0])
        v = json.loads(models("fu_seedsib", s, "validation.json").read_text())
        fe = _rj("mouse", f"{s}_fu", "frontend.json")
        cv = fe["stored_vs_recomputed_mei_activation"]
        mc = _rj("mouse", base, "mei_contrast.json")
        d = dict(scan=s, n_drawn=len(recs), n_excluded_rf_fit=nofit, n_excluded_no_field=nofield, n_excluded_no_field_mei=nofield_mei,
                 n_analysed=int((df.scan == s).sum()), n_scan_neurons=v["n_neurons"], n_seeds_new=len(v["seeds"]["new"]))
        for kind, a in v["agreement"].items():
            for stat in ("all", "analysed"):
                d[f"agree_{kind}_{stat}"] = a[stat]
            if kind.endswith("ensemble_vs_fu_ensemble") or kind == "new_vs_fu":
                d[f"agree_{kind}_analysed_q25"], d[f"agree_{kind}_analysed_q75"] = a["analysed_q25"], a["analysed_q75"]
        p = v["pass"]
        d.update(val_fu=p["val_fu"], val_new=p["val_new"], pass_val=int(bool(p["val_ok"])), pass_agreement=int(bool(p["agreement_ok"])),
                 pass_ok=int(bool(p["ok"])), conversion_median_rel_err=cv["median_rel_err"], conversion_max_rel_err=cv["max_rel_err"],
                 conversion_n_mei=fe["n_with_mei"], mei_michelson=mc["michelson"], mei_rms_median=mc["rms_median"],
                 mei_rms_q25=mc["rms_q25"], mei_rms_q75=mc["rms_q75"], mei_amplitude=mc["amplitude"], mei_contrast_n=mc["n"])
        rows.append(d)
    out = pd.DataFrame(rows)
    check_defined(TS, out)
    return out[[c for (t, c) in COLUMNS if t == TS]]


def neurons_extra():
    CONDS = (("whole", "full", "x0"), ("beyond", "slope", "slope"))
    rows = []
    for s in FU_SCANS:
        A = _rj("mouse", eval_set(s), "surround_alone.json")["neurons"]
        O = _rj("mouse", eval_set(s), "surround_outside_gsf.json")["neurons"]
        for k, a in A.items():
            if k not in O or not a["centre"] > a["grey"]:
                continue
            o, r = O[k], dict(scan=s, unit_id=int(k.lstrip("u")))
            try:  # as surround_alone_vs_centre.py: neurons with all eight values
                for kind, kname in (("fac", "facilitatory"), ("sup", "suppressive")):
                    for lab, ca, co in CONDS:
                        r[f"alone_{kind}_{lab}"] = a["alone"][kname][ca]["share"]
                        r[f"with_mei_{kind}_{lab}"] = o[kname][co]["modulation_pct"] / 100 * o["base"] / (a["centre"] - a["grey"])
            except KeyError:
                continue
            rows.append(r)
    out = pd.DataFrame(rows)
    check_defined(TE, out)
    return out[[c for (t, c) in COLUMNS if t == TE]]


def orientation_content(df):
    have = {(s, int(u)) for s, u in zip(df.scan, df.unit_id)}
    rows = []
    for s in FU_SCANS:
        oc = _rj("mouse", eval_set(s), "orientation_content.json")
        for u, v in oc.get("neurons", oc).items():
            if not (isinstance(v, dict) and "facilitatory" in v and "iso" in v["facilitatory"]["shares"]):
                continue
            r = dict(scan=s, unit_id=int(u.lstrip("u")), in_main_sample=int((s, int(u.lstrip("u"))) in have))
            for k in ("iso", "oblique", "orthogonal"):
                r[f"mei_share_{k}"] = v["mei"][k]
                r[f"fac_share_{k}"] = v["facilitatory"]["shares"][k]
                r[f"sup_share_{k}"] = v["suppressive"]["shares"][k]
            rows.append(r)
    out = pd.DataFrame(rows)
    check_defined(TO, out)
    return out[[c for (t, c) in COLUMNS if t == TO]]


def replication():
    S = _rj("mouse", "replication_summary.json")
    stats, draws = [], []
    for draw in ("replication", "main_same_scans", "main_all"):
        d = S[draw]
        draws.append(dict(draw=draw, **{k: d[k] for k in ("n", "n_peak", "n_no_peak", "n_si_nan", "share_peak", "share_si010")}))
        for g, qs in d["groups"].items():
            for q, v in qs.items():
                stats.append(dict(draw=draw, group=g, quantity=q, **{k: v[k] for k in ("n", "median", "q25", "q75", "share_pos")}))
    a, b = pd.DataFrame(stats), pd.DataFrame(draws)
    check_defined(TR, a)
    check_defined(TD, b)
    return a, b


def fu_comparison():
    fo = _rj("mouse", "fu_original_comparison.json")
    rows = []
    for masks in ("ours", "fu"):
        for s, d in fo[masks].items():
            r = dict(masks=masks, scan=s, n=d["n"], mei_activation=d["mei_activation"], mod_facilitatory_pct=d["modulation_pct"]["facilitatory"],
                     mod_suppressive_pct=d["modulation_pct"]["suppressive"], frac_facilitated=d["frac_facilitated"], frac_suppressed=d["frac_suppressed"])
            for what in ("mei", "facilitatory", "suppressive"):
                for m in ("equal_area", "chord", "energy95"):
                    r[f"size_{what}_{m}_deg"] = d[f"size_{what}"][m]
            rows.append(r)
    out = pd.DataFrame(rows)
    check_defined(TF, out)
    return out[[c for (t, c) in COLUMNS if t == TF]]


def model_config():
    cfg = json.loads(models("null_fu", "26865-5-17", "gauss", "selection.json").read_text())["fu_config"]
    rows = [dict(parameter="core_layers", value=cfg["core"]["layers"], definition="Convolutional layers of the core of Fu et al.'s model "
                 "(configuration copied from the paper model)"),
            dict(parameter="core_hidden_channels", value=cfg["core"]["hidden_channels"], definition="Channels per layer of the core")]
    out = pd.DataFrame(rows)
    check_defined(TM, out)
    return out


def export(out, neurons_df):
    t = out / "tables"
    scan_checks(neurons_df).to_csv(t / "mouse_scan_checks.csv", index=False)
    neurons_extra().to_csv(t / "mouse_neurons_extra.csv", index=False)
    orientation_content(neurons_df).to_csv(t / "mouse_orientation_content.csv", index=False)
    a, b = replication()
    a.to_csv(t / "mouse_replication.csv", index=False)
    b.to_csv(t / "mouse_replication_draws.csv", index=False)
    fu_comparison().to_csv(t / "mouse_fu_comparison.csv", index=False)
    model_config().to_csv(t / "mouse_model_config.csv", index=False)
