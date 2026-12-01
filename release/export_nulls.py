"""Release: null models and simulated neurons (Models A, B, C''; stages L, M).

Called by release/export.py (``export(out, neurons_df)``). Writes

    tables/null_models.csv          Models A, B and the patchy-surround set (gauss_fac5): per simulated neuron, the modulations
                                    of Fu et al.'s and of re-optimised surrounds, summation fields, MRF, beyond-field remainder
    tables/null_patchy.csv          the 150 filters of the patchy-surround experiment under Models A, B, C, C'', C (beta 1.2)
    tables/null_threshold_sweep.csv slope / percent threshold sweep of the summation-field rule on the null models (medians)
    tables/null_setup.csv           construction facts of the null models (number of training seeds)
    arrays/null_examples.h5         stimuli, curves and wide tuning curve of the example simulated neuron (646)
    arrays/null_ground_truth.h5     parameters, filters and normalisation pool of the simulated neurons (26865-5-17 statistics)

Neuron ids of the null tables are indices (0-1199) into the 1,200 simulated neurons of the ground truth.
"""
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from columns import COLUMNS, check_defined, define, write_h5

from fu2026_letter_reply.paths import inputs, models

SCAN = "26865-5-17"
SETS = {"A": "gauss", "B": "gauss_norm", "C''": "gauss_fac5"}  # null_fu model tags
SC = "stage L"

# ---- tables/null_models.csv ------------------------------------------------------------------------------------------
T = "null_models"
define(T, "model", "", "Simulated population: A = linear-nonlinear Gabor neurons (null_fu tag gauss), B = A with divisive normalisation (gauss_norm), "
       "C'' = A with the patchy facilitatory ring (gauss_fac5)", "L", "Methods, Null models")
define(T, "neuron_id", "", "Index of the simulated neuron among the 1,200 of the ground truth (arrays/null_ground_truth.h5, axis 0)", "L")
define(T, "sigma_deg", "deg", "Envelope SD of the neuron's Gabor filter", "L", "Methods, Null models")
define(T, "srf_low_deg", "deg", "Summation field at the MEI's contrast on the simulated neuron's seed-sibling twin evaluators, slope rule "
       "(null_reopt_slope; Models A, B only)", "L", "Methods, Summation fields")
for kind, kname in (("fac", "facilitatory"), ("sup", "suppressive")):
    for w, wname in (("full_truth", "Fu et al.'s recipe, optimised on the paper-model twin, scored on the simulated neuron (truth)"),
                     ("reopt_truth", "the surround re-optimised outside sRF_low, scored on the simulated neuron (truth)"),
                     ("full_sibling", "Fu et al.'s recipe scored on the seed-sibling evaluator"),
                     ("reopt_sibling", "the re-optimised surround scored on the seed-sibling evaluator"),
                     ("full_twin", "Fu et al.'s recipe scored on the twin it was optimised on"),
                     ("reopt_twin", "the re-optimised surround scored on the twin")):
        define(T, f"{kind}_{w}_pct", "%", f"{kname.capitalize()} surround, modulation of the masked-MEI response: {wname}", "reopt_slope", "Fig. 1g")
for w in ("truth", "twin", "sibling"):
    define(T, f"mrf_{w}_deg", "deg", f"MRF (25 % of the dot map's peak) of the simulated neuron's dot map on the {w} ({'ground truth' if w == 'truth' else 'twin' if w == 'twin' else 'seed-sibling evaluator'})", "null_dot_maps", "Methods, Null models")
    define(T, f"mrf_{w}_x_deg", "deg", f"Azimuth of the {w} MRF peak", "null_dot_maps")
    define(T, f"mrf_{w}_y_deg", "deg", f"Elevation of the {w} MRF peak", "null_dot_maps")
    define(T, f"mrf_{w}_ok", "", f"1 where the {w} MRF region was found", "null_dot_maps")
    define(T, f"mrf_{w}_border", "", f"1 where the {w} MRF region touches the border of the grid", "null_dot_maps")
define(T, "lo_truth_deg", "deg", "Summation field (slope rule) of the ground-truth neuron's size-tuning curve; empty if undefined", "null_dot_maps", "Methods, Summation fields")
define(T, "hi_truth_deg", "deg", "The same at 100 % contrast (ground truth)", "null_dot_maps")
define(T, "lo_twin_deg", "deg", "Summation field of the paper-model twin's curve", "null_dot_maps")
define(T, "hi_twin_deg", "deg", "The same at 100 % contrast (twin)", "null_dot_maps")
for w in ("truth", "twin", "sibling"):
    define(T, f"fac_kept_{w}_pct", "%", f"Modulation by the stored (Fu et al.) facilitatory surround kept beyond sRF_low (R = 1 of the distance profile), on the {w}", "distance_profile_null", "Methods, Summation fields")

# ---- tables/null_patchy.csv ------------------------------------------------------------------------------------------
TP = "null_patchy"
PATCHY = {"A": "A", "B": "B", "C": "C", "C''": "C''", "C (β 1.2)": "C (β 1.2)"}
define(TP, "model", "", "Variant of the simulated neuron: A = Gabor filter only; B = with divisive normalisation; C = ring of facilitatory pool at 3.5 sigma, "
       "orthogonal orientations; C'' = ring split into 8 sectors with orientations drawn from Fu et al.'s orientation shares (beta 1); "
       "C (β 1.2) = C at beta 1.2", "L", "Methods, Patchy surrounds")
define(TP, "neuron_id", "", "Index of the simulated neuron among the 1,200 of the ground truth; the same 150 filters in every variant", "L")
define(TP, "mrf_deg", "deg", "MRF diameter (dot map, 25 % of the peak, dots and grid scaled by mrf_dot_scale)", "null_gt_panel", "Methods, Patchy surrounds")
define(TP, "mrf_ok", "", "1 where the MRF region was found", "null_gt_panel")
define(TP, "mrf_dots_fixed_deg", "deg", "MRF diameter with unscaled dots; empty for C (β 1.2)", "null_gt_panel")
define(TP, "mrf_dot_scale", "", "Scale factor of the dots and the grid of the dot map (1.67)", "null_gt_panel", "Methods, Patchy surrounds")
define(TP, "srf_low_deg", "deg", "Summation field at the MEI's contrast, slope rule", "null_gt_panel", "Methods, Summation fields")
define(TP, "sigma3_diameter_deg", "deg", "Diameter of a disk of radius 3 sigma on the Gabor centre (6 sigma)", "null_gt_panel")
define(TP, "mei_diameter_deg", "deg", "Equal-area diameter of the simulated neuron's MEI mask", "null_gt_panel")
define(TP, "whole_pct", "%", "Modulation of the masked-MEI response by the neuron's optimised facilitatory surround (Fu et al.'s recipe on the simulated neuron)", "null_gt_panel", "Methods, Patchy surrounds")
define(TP, "beyond_srf_low_pct", "%", "The same with the surround grey inside sRF_low", "null_gt_panel", "Methods, Patchy surrounds")
define(TP, "disk3s_whole_pct", "%", "Model C'' only: whole-surround modulation as evaluated with both disks centred on the Gabor (null_gt_beyond3s)", "null_gt_beyond3s", "Methods, Patchy surrounds")
define(TP, "disk3s_beyond_3sigma_pct", "%", "Model C'' only: modulation with the surround grey inside a disk of radius 3 sigma on the Gabor centre", "null_gt_beyond3s", "Methods, Patchy surrounds")
define(TP, "disk3s_beyond_field_pct", "%", "Model C'' only: modulation with the surround grey inside sRF_low (disk on the Gabor centre)", "null_gt_beyond3s", "Methods, Patchy surrounds")

# ---- tables/null_threshold_sweep.csv ---------------------------------------------------------------------------------
TS = "null_threshold_sweep"
define(TS, "population", "", "Model A or B, evaluated on the simulated neurons themselves or on the seed-sibling twins", "L")
define(TS, "rule", "", "slope = smallest diameter beyond which the curve gains less than `threshold` per degree (fraction per degree); pct = smallest diameter reaching `threshold` % of the maximum", "L")
define(TS, "threshold", "", "Threshold of the rule (slope: fraction of the response per degree; pct: percent of the curve's maximum)", "L")
define(TS, "field_median_deg", "deg", "Median summation field over the 150 neurons", "L")
define(TS, "median_pct", "%", "Median facilitation left beyond the field (150 neurons)", "L", "Methods, Summation fields")
define(TS, "mean_pct", "%", "Mean of the same", "L")
define(TS, "p95_pct", "%", "95th percentile of the same", "L")
define(TS, "above_1pct", "", "Fraction of neurons with more than 1 % facilitation left beyond the field", "L")

# ---- tables/null_setup.csv -------------------------------------------------------------------------------------------
TU = "null_setup"
define(TU, "item", "", "Name of the construction fact", "L")
define(TU, "value", "", "Value", "L")
define(TU, "source", "", "Where the fact comes from", "L")

# ---- arrays ----------------------------------------------------------------------------------------------------------
TE = "null_examples"
for m in ("A", "C''"):
    define(TE, f"{m}_mei", "model input units", f"Model {m}: MEI of the example simulated neuron (646), masked", "L")
    define(TE, f"{m}_mask", "", f"Model {m}: mask of the MEI", "L")
    define(TE, f"{m}_facilitatory", "model input units", f"Model {m}: MEI with the optimised facilitatory surround (composite)", "L")
for m in PATCHY:
    define(TE, f"curve_{m}", "response", f"Size-tuning curve at the MEI's contrast of each simulated neuron (150, 41) under Model {m}; radii 0-35 deg (41 values)", "null_gt_panel")
define(TE, "neuron_ids", "", "neuron_id of the 150 rows of the curve arrays (same order as tables/null_patchy.csv per model)", "L")
define(TE, "wide_radii_deg", "deg", "Radii of the wide size-tuning curve of the example simulated neuron (out to 102 deg)", "sim_neuron_wide_tuning")
define(TE, "wide_curve", "response", "Size-tuning curve of the example simulated neuron out to 102 deg (CPU recomputation)", "sim_neuron_wide_tuning")
define(TE, "wide_amp", "", "Grating contrast amplitude of the wide curve", "sim_neuron_wide_tuning")
define(TE, "wide_max_abs_diff_vs_stored", "", "Largest absolute difference of the wide curve against the stored 0-70 deg curve where they overlap", "sim_neuron_wide_tuning")
define(TE, "units_gray", "model input units", "Grey level of the stimuli", "L")
define(TE, "units_pixel_min", "model input units", "Smallest input unit of the stimulus range (scan statistics)", "L")
define(TE, "units_pixel_max", "model input units", "Largest input unit of the stimulus range", "L")
define(TE, "centre_deg", "deg", "Centre (x, y) of the example neuron's Gabor filter (y up)", "L")
define(TE, "sigma_deg_example", "deg", "Envelope SD of the example neuron", "L")
define(TE, "example_neuron", "", "neuron_id of the example neuron", "L")

TG = "null_ground_truth"
for k in ("x", "y", "theta", "phase", "sigma", "cycles_per_sigma", "k"):
    define(TG, f"param_{k}", "px / rad", f"Ground-truth Gabor parameter `{k}` of the 1,200 simulated neurons (pixels of the 36 x 64 input, radians, cycles per sigma)", "L", "Methods, Null models")
define(TG, "filters", "", "Linear filters of the 1,200 simulated neurons (36 x 64, scaled to a drive SD of 1 over the training images)", "L")
define(TG, "pool", "", "Normalisation / facilitation pool of Model B and C'' (10,000 Gabor filters, scaled to a drive SD of 1)", "L", "Methods, Null models")
define(TG, "pool_w", "", "Weight of the divisive pool term, calibrated to a population modulation ratio of 0.84 (patchy-surround model)", "L")
define(TG, "targets", "r", "Model A's target reliability per simulated neuron (drawn from the scan's recorded neurons)", "L", "Methods, Null models")
define(TG, "achieved_reliability", "r", "Reliability achieved by the Poisson gain of Model A's neuron", "L")


def _j(*p):
    return json.loads(inputs("mouse", *p).read_text())


def _flag(v):
    return np.nan if v is None else float(bool(v))


def null_models():
    reopt = {"fac": _j("null_reopt_slope.json"), "sup": _j("null_reopt_slope_sup.json")}
    dots = _j("null_dot_maps.json")["null"]
    dp = _j("distance_profile_null_slope_sib.json")
    k1 = int(np.argmin(abs(np.asarray(dp["r_beyond"], float) - 1)))
    rows = []
    for model, tag in SETS.items():
        ids = sorted(map(int, dots[tag]))
        dpn = dp["null"][f"{tag}/facilitatory"]
        assert sorted(map(int, dpn["neurons"])) == ids
        dpr = {int(u): i for i, u in enumerate(dpn["neurons"])}
        rr = {}
        if tag in reopt["fac"]:
            f, s = reopt["fac"][tag], reopt["sup"][tag]
            assert f["neurons"] == s["neurons"] and f["srf_low"] == s["srf_low"]
            assert sorted(f["neurons"]) == ids
            assert list(dpn["srf_low"]) == f["srf_low"] and list(dpn["neurons"]) == f["neurons"]
            for i, u in enumerate(f["neurons"]):
                rr[u] = {"srf_low_deg": f["srf_low"][i]}
                for kind, d in (("fac", f), ("sup", s)):
                    for w in ("full_truth", "reopt_truth", "full_sibling", "reopt_sibling", "full_twin", "reopt_twin"):
                        rr[u][f"{kind}_{w}_pct"] = d[w][i]
        for u in (list(rr) if rr else ids):
            n = dots[tag][str(u)]
            r = dict(model=model, neuron_id=u, sigma_deg=n["sigma"], lo_truth_deg=n["lo_truth"], hi_truth_deg=n["hi_truth"],
                     lo_twin_deg=n["lo_twin"], hi_twin_deg=n["hi_twin"])
            r.update(rr.get(u, {}))
            for w in ("truth", "twin", "sibling"):
                m = n[w]
                r.update({f"mrf_{w}_deg": m["mrf"], f"mrf_{w}_x_deg": m["x"], f"mrf_{w}_y_deg": m["y"],
                          f"mrf_{w}_ok": _flag(m["ok"]), f"mrf_{w}_border": _flag(m["border"]),
                          f"fac_kept_{w}_pct": dpn["per_neuron"][w]["beyond"][dpr[u]][k1]})
            rows.append(r)
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c not in ("model", "neuron_id"):
            df[c] = df[c].astype(float)
    check_defined(T, df)
    return df[[c for (t, c) in COLUMNS if t == T]]


def null_patchy():
    panel = _j("null_gt_panel.json")
    b3 = _j("null_gt_beyond3s.json")["rows"]
    rows, curves = [], {}
    ids = panel["neurons"]
    for model in PATCHY:
        v = panel["models"][model]
        curves[model] = np.array([v[str(u)]["curve"] for u in ids], np.float32)
        for u in ids:
            r = v[str(u)]
            d = dict(model=model, neuron_id=u, mrf_deg=r["mrf"], mrf_ok=float(bool(r["mrf_ok"])),
                     mrf_dots_fixed_deg=r.get("mrf_dots_fixed", np.nan), mrf_dot_scale=r.get("mrf_dot_scale", np.nan),
                     srf_low_deg=r["field"], sigma3_diameter_deg=r["s3"], mei_diameter_deg=r["mei"],
                     whole_pct=r["whole"], beyond_srf_low_pct=r["beyond"])
            if model == "C''":
                b = b3[str(u)]
                assert b["field"] == r["field"] and b["three_sigma_diameter"] == r["s3"]
                assert b["stored_whole"] == r["whole"] and b["stored_beyond"] == r["beyond"]
                d.update(disk3s_whole_pct=b["whole"], disk3s_beyond_3sigma_pct=b["beyond_3sigma"], disk3s_beyond_field_pct=b["beyond_field"])
            rows.append(d)
    assert panel["neurons"] == _j("null_gt_beyond3s.json")["neurons"]
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c != "model":
            df[c] = df[c].astype(float)
    df["neuron_id"] = df["neuron_id"].astype(int)
    check_defined(TP, df)
    return df[[c for (t, c) in COLUMNS if t == TP]], curves, np.asarray(ids)


def threshold_sweep():
    rows = []
    for pop, d in _j("null_threshold_sweep.json").items():
        for rule in ("slope", "pct"):
            for e in d[rule]:
                rows.append(dict(population=pop, rule=rule, threshold=e["threshold"], field_median_deg=e["field_median"],
                                 median_pct=e["median"], mean_pct=e["mean"], p95_pct=e["p95"], above_1pct=e["above_1pct"]))
    df = pd.DataFrame(rows)
    check_defined(TS, df)
    return df


def setup():
    sel = json.loads(models("null_fu", SCAN, "gauss", "selection.json").read_text())
    s = "models/null_fu/26865-5-17/gauss/selection.json"
    df = pd.DataFrame([dict(item="n_seeds", value=len(sel["best"]["all_seeds"]), source=s + " best.all_seeds")])
    check_defined(TU, df)
    return df


def _scalar(h, name, value, table):
    d = h.create_dataset(name, data=value)
    d.attrs["description"] = COLUMNS[(table, name)]["definition"]
    d.attrs["units"] = COLUMNS[(table, name)]["unit"]


def export(out, neurons_df):
    out = Path(out)
    nm = null_models()
    nm.to_csv(out / "tables" / "null_models.csv", index=False)
    pt, curves, ids = null_patchy()
    pt.to_csv(out / "tables" / "null_patchy.csv", index=False)
    threshold_sweep().to_csv(out / "tables" / "null_threshold_sweep.csv", index=False)
    setup().to_csv(out / "tables" / "null_setup.csv", index=False)
    E = _j("null_gt_examples_n646.json")
    Z = np.load(inputs("mouse", "null_gt_examples_n646.npz"))
    W = _j("sim_neuron_wide_tuning_n646.json")
    assert W["neuron"] == E["neuron"]
    arr = {}
    for m in ("A", "C''"):
        for k in ("mei", "mask", "facilitatory"):
            arr[f"{m}_{k}"] = Z[f"{m}/{k}"]
    for m, c in curves.items():
        arr[f"curve_{m}"] = c
    arr["neuron_ids"] = ids.astype(np.int32)
    arr["wide_radii_deg"] = np.asarray(W["radii_deg"], float)
    arr["wide_curve"] = np.asarray(W["curve"], float)
    arr["centre_deg"] = np.asarray(E["centre_deg"], float)
    common = dict(note="null models and simulated neurons; see data_dictionary.csv", tables="tables/null_models.csv, null_patchy.csv")
    write_h5(out / "arrays" / "null_examples.h5", arr, common, "", TE)
    with h5py.File(out / "arrays" / "null_examples.h5", "a") as h:
        _scalar(h, "wide_amp", float(W["amp"]), TE)
        _scalar(h, "wide_max_abs_diff_vs_stored", float(W["max_abs_diff_vs_stored"]), TE)
        _scalar(h, "sigma_deg_example", float(E["sigma_deg"]), TE)
        _scalar(h, "example_neuron", int(E["neuron"]), TE)
        for k in ("gray", "pixel_min", "pixel_max"):
            _scalar(h, f"units_{k}", float(E["units"][k]), TE)
    gt = np.load(models("null_fu", SCAN, "gauss_fac5") / "ground_truth.npz")
    ga = np.load(models("null_fu", SCAN, "gauss") / "ground_truth.npz")
    arr = {f"param_{k}": gt[f"param_{k}"] for k in ("x", "y", "theta", "phase", "sigma", "cycles_per_sigma", "k")}
    arr["filters"] = gt["filters"]
    arr["pool"] = gt["pool"]
    arr["targets"] = ga["targets"]
    arr["achieved_reliability"] = ga["achieved_reliability"]
    write_h5(out / "arrays" / "null_ground_truth.h5", arr,
             dict(note="ground truth of the patchy-surround model (gauss_fac5, 1,200 neurons); targets / achieved_reliability are those of Model A (gauss)"), "", TG)
    with h5py.File(out / "arrays" / "null_ground_truth.h5", "a") as h:
        _scalar(h, "pool_w", float(gt["pool_w"]), TG)
    print(f"null models: {len(nm)} + {len(pt)} rows")
