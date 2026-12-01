"""Release export, in vivo side: the independent 5-mouse size-tuning dataset, its model counterpart, the closed-loop
experiments, the cropped-surround check on the 1,330 in silico neurons, and the MEI contrast per scan.

Called by export.py (``export(out, neurons_df)``). Writes

  tables/invivo_size_tuning.csv, arrays/invivo_size_tuning.h5    222 neurons (5 mice), Matisse2 disks of drifting noise
  arrays/model_matisse.h5                                        model on the same noise, aligned with mouse_neurons.csv
  tables/closed_loop.csv                                         one row per target neuron x closed-loop experiment
  tables/insilico_crop.csv                                       cropped-surround criterion + modulations, 1,330 neurons
  tables/mei_contrast.csv                                        Michelson contrast of the MEIs per scan

Summaries only: trial-level responses of the in vivo extracts are not written (per neuron and class the mean and the
number of trials). Column definitions are registered with ``define`` (data_dictionary.csv).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from columns import COLUMNS, check_defined, define, write_h5  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "3_in_vivo"))
import matisse_size_analysis as MA  # noqa: E402
from fu2026_letter_reply.config import FU_SCANS, eval_set, main_set  # noqa: E402
from fu2026_letter_reply.paths import inputs, inputs_glob  # noqa: E402

MIN_CURVE_REL = 0.7  # selection of the in vivo size-tuning neurons (curve_rel >= 0.7)

# ---- definitions ------------------------------------------------------------------------------------------------------
T = "invivo_size_tuning"
define(T, "scan", "", "Scan (session) id of the size-tuning recording; 5 mice of an independent dataset (not Fu et al.'s mice), one 'fast' scan each", "E", "Fig. 1b-c, Methods")
define(T, "unit_id", "", "Unit id in the scan", "E")
define(T, "neuron_index", "", "Row position in this table = first axis of arrays/invivo_size_tuning.h5", "export")
define(T, "aperture_x_deg", "deg", "Azimuth of the centre of the stimulus aperture (screen coordinates)", "E", "Methods")
define(T, "aperture_y_deg", "deg", "Elevation of the centre of the stimulus aperture", "E")
define(T, "dot_size_deg", "deg", "Diameter of the dots of the dot-map (MRF) stimulus", "E", "Methods")
define(T, "resp_rel", "r", "Split-half reliability of the neuron's response matrix (selection: >= 0.9)", "E", "Methods")
define(T, "curve_rel", "r", "Correlation of the size-tuning curves of the two cross-validation halves (selection: >= 0.7)", "E", "Methods")
define(T, "responsive", "", "1 where the neuron responds to the size-tuning stimulus (selection)", "E")
define(T, "mrf_d25_deg", "deg", "In vivo minimal response field: diameter of the region above 25 % of the dot map's peak", "E", "Fig. 1b-c")
define(T, "mrf_x_deg", "deg", "Azimuth of the peak of the MRF", "E")
define(T, "mrf_y_deg", "deg", "Elevation of the peak of the MRF", "E")
define(T, "mrf_ok", "", "1 where the MRF region was found", "E")
define(T, "mrf_border", "", "1 where the MRF region touches the border of the dot grid", "E")
define(T, "mrf_map_rel", "r", "Reliability of the dot map (selection: >= 0.5)", "E", "Methods")
define(T, "mrf_offset_deg", "deg", "Distance between the MRF centre and the centre of the stimulus aperture (selection: <= 10 deg; 72 neurons <= 5 deg)", "E", "Methods")
define(T, "srf_high_deg", "deg", "In vivo sRF_high: diameter of the disk with the peak response among 10-70 deg (10-deg steps, best direction chosen "
       "on the first half of the trials, curve on the second and vice versa)", "E", "Fig. 1b-c, Table 1")
define(T, "pref_direction_half1_deg", "deg", "Preferred drift direction, first cross-validation half", "E")
define(T, "pref_direction_half2_deg", "deg", "Preferred drift direction, second cross-validation half", "E")
define(T, "dog_peak_deg", "deg", "Peak of a difference-of-Gaussians-type fit (matisse_size/fits.json) to the size-tuning curve", "E", "Methods")
define(T, "mouse", "", "Mouse id (first part of the scan id)", "E")

TA = "invivo_size_tuning_arrays"
define(TA, "disk_diameter_deg", "deg", "Disk diameters of the size-tuning stimulus (7 values, 10-70 deg)", "E")
define(TA, "curve", "response", "Cross-validated size-tuning curve (preferred direction), (n, 7); axis 0 = neuron_index of tables/invivo_size_tuning.csv", "E", "Fig. 1b")
define(TA, "pref_orientation_curve", "response", "Size-tuning curve at the preferred orientation (all directions of that orientation), (n, 7)", "E", "Methods")

define(TA, "dotmap_amp", "response", "In vivo dot map of the neuron (noise-corrected response amplitude per dot position, polarities pooled), (n, nx, ny) on the "
       "scan's dot grid; the trial-level responses are not released", "E", "Fig. 1b")
define(TA, "dotmap_xs", "screen widths", "Azimuth of the dot-grid columns (fractions of the screen width; x 124 deg per width = deg), (n, nx)", "E")
define(TA, "dotmap_ys", "screen widths", "Elevation of the dot-grid rows, (n, ny)", "E")
define(TA, "trial_sem", "response", "Standard error over the repeats of the response to the preferred direction at each disk size (grey-screen response subtracted), "
       "in the units of `curve`, (n, 7)", "E", "Fig. 1b")
define(TA, "trial_sd", "response", "Standard deviation over the repeats of the same responses, (n, 7)", "E")
define(TA, "n_trials", "", "Number of repeats per disk size used for trial_sem / trial_sd", "E")

TM = "model_matisse"
define(TM, "diameters_deg", "deg", "Disk diameters of the model's size-tuning readout (71 values)", "H")
define(TM, "noise_curve", "response", "Paper model's response to the optimal Matisse2 noise pattern (stored in vivo noise, best direction and position "
       "in the grating-field window, in vivo contrast) in hard disks; (n, 71); axis 0 = neuron_index of tables/mouse_neurons.csv, NaN rows for neurons without a result", "H", "Fig. 1c, Methods")
define(TM, "noise_field", "deg", "Summation field of that noise curve (NaN where not finite)", "H")
define(TM, "grating_field", "deg", "Summation field of the grating curve of the same neuron (NaN where not finite)", "H")

TC = "closed_loop"
define(TC, "experiment_set", "", "'crop': experiment with whole and cropped surrounds (results/mouse/s5_invivo, the Fig. S5 experiments of Fu et al.); "
       "'whole': whole surround only (s5_invivo_whole)", "S5", "Methods, in vivo experiments")
define(TC, "loop_group", "", "Closed-loop experiment (loop group); trials of all response scans of the loop are pooled", "S5")
define(TC, "mouse", "", "Day-1 scan (the scan in which the MEIs were computed) = scan id of the neuron in mouse_neurons.csv-style tables", "S5")
define(TC, "unit_id", "", "Unit id of the target neuron in the day-1 scan", "S5")
define(TC, "stim_type", "", "Stimulus type of the (first) response scan of the loop, as recorded", "S5")
for k, text in (("mei", "the MEI (the 'mei_modified' stimulus of the response scan)"),
                ("mei_sup", "the MEI used as the baseline of the suppressive surround (mei_modified_inh; the MEI where absent)"),
                ("fac", "the MEI with its facilitatory surround (exc_surround, else compare_exc)"),
                ("sup", "the MEI with its suppressive surround (inh_surround, else compare_inh)"),
                ("fac_masked", "the MEI with the facilitatory surround cropped to the region outside the sRF_low disk (control_exc_surround)"),
                ("sup_masked", "the MEI with the suppressive surround cropped (control_inh_surround)")):
    define(TC, f"{k}_mean", "response", f"Mean over the trials (stimulus presentations, blank excluded) of the neuron's response to {text}; "
           "NaN where the neuron was not shown it. Trial-level responses are not released", "S5", "Methods, in vivo experiments")
    define(TC, f"{k}_n_trials", "", f"Number of trials behind {k}_mean", "S5")
for kind, nm in (("fac", "facilitatory"), ("sup", "suppressive")):
    define(TC, f"{kind}_mod_whole_pct", "%", f"Modulation by the whole {nm} surround: 100 x ({kind}_mean / {'mei' if kind == 'fac' else 'mei_sup'}_mean - 1)",
           "S5", "Methods, in vivo experiments")
    define(TC, f"{kind}_mod_cropped_pct", "%", f"Modulation by the cropped {nm} surround: 100 x ({kind}_masked_mean / mei_mean - 1)", "S5")
for tag, ds, extra in (("s5", "<day1>_fu_n200_s5_mrf_gsf", " (size tuning of the neuron's own twin, the s5 source)"),
                       ("cl", "<day1>_fu_cl_n500_s5_mrf_gsf", " (targets-only closed-loop twin; used where the s5 set has no record)")):
    define(TC, f"geo_{tag}_available", "", f"1 where the neuron has a size-tuning record in {ds}{extra}", "S5")
    define(TC, f"srf_low_{tag}_deg", "deg", f"sRF_low of the neuron on {ds} (slope rule; NaN where not finite)", "S5", "Methods, in vivo experiments")
    define(TC, f"srf_high_{tag}_deg", "deg", f"sRF_high of the neuron on {ds} (slope rule, 100 % contrast)", "S5")
    define(TC, f"si_{tag}", "", f"Size-tuning suppression index at 100 % contrast on {ds}", "S5")
    define(TC, f"mei_diameter_{tag}_deg", "deg", f"Equal-area diameter of the MEI's mask on {ds}", "S5")
for kind, nm in (("fac", "facilitatory"), ("sup", "suppressive")):
    define(TC, f"{kind}_removed_inside_srf_low", "", f"Cropped experiments only: share of the contrast energy of the {nm} surround that cropping removed "
           "and that lay inside the sRF_low disk (disk on the size-tuning centre); NaN otherwise", "S5", "Methods, in vivo experiments")
    define(TC, f"{kind}_inside_srf_low", "", f"Cropped experiments only: share of the {nm} surround's contrast energy inside the sRF_low disk", "S5")

TI = "insilico_crop"
define(TI, "scan", "", "Fu et al.'s scan id (as mouse_neurons.csv)", "A")
define(TI, "unit_id", "", "Unit id in the scan", "A")
define(TI, "neuron_index", "", "Row of mouse_neurons.csv", "export")
define(TI, "fac_removed_inside_srf_low", "", "Share of the contrast energy of the facilitatory surround outside the extended MEI mask that lies inside the "
       "sRF_low disk (disk on the size-tuning centre): what cropping the surround would remove from within the summation field", "S5", "Methods, in vivo experiments")
define(TI, "fac_mod_whole_pct", "%", "Modulation by the whole facilitatory surround, seed-sibling evaluator (surround_outside_gsf.json x0); NaN without an entry", "S5")
define(TI, "fac_mod_near_only_pct", "%", "Modulation by the facilitatory surround cropped as in the in vivo experiments (s5_near_only), seed-sibling evaluator", "S5")

TS = "mei_contrast"
define(TS, "scan", "", "Fu et al.'s scan id", "C")
define(TS, "michelson", "", "Michelson contrast of the MEIs of the scan's main set (the contrast of the sRF_low gratings); in [0, 1]", "C", "Methods, Summation fields")


def _rj(*p):
    f = inputs(*p)
    return json.loads(f.read_text()) if f.exists() else None


def _scan_mouse(s):
    return s.split("-")[0]


# ---- 5-mouse size-tuning dataset --------------------------------------------------------------------------------------

def size_tuning():
    S = _rj("mouse", "matisse_size", "summary.json")
    c = S["criteria"]
    fits = {(r["scan"], r["unit"]): r for r in _rj("mouse", "matisse_size", "fits.json")["rows"]}
    dirs = {(r["scan"], r["unit"]): r for r in _rj("mouse", "matisse_size", "direction.json")}

    def selected(r):
        m, s = r["mrf"], r["size"]
        return bool(r["resp_rel"] >= c["min_resp_rel"] and s["responsive"] and np.nan_to_num(s["curve_rel"], nan=-1) >= MIN_CURVE_REL
                    and m["ok"] and not m["border"] and m["rel"] >= c["min_map_rel"] and m["offset"] <= max(c["max_offset"]))
    rows, curve, pori, D = [], [], [], None
    extra = dict(dotmap_amp=[], dotmap_xs=[], dotmap_ys=[], trial_sem=[], trial_sd=[], n_trials=[])
    zs = {}
    for s, d in S["scans"].items():
        if d.get("protocol") != "fast":
            continue
        for u, r in d["units"].items():
            if not selected(r):
                continue
            m, z = r["mrf"], r["size"]
            f = fits[(s, int(u))]
            dr = dirs[(s, int(u))]
            assert f["mrf"] == m["d25"] and dr["D"] == z["D"] and f["D"] == z["D"]
            assert D is None or D == z["D"]
            D = z["D"]
            rows.append(dict(scan=s, unit_id=int(u), mouse=_scan_mouse(s), aperture_x_deg=d["aperture_deg"][0], aperture_y_deg=d["aperture_deg"][1],
                             dot_size_deg=d["dot_size_deg"], resp_rel=r["resp_rel"], curve_rel=z["curve_rel"], responsive=int(z["responsive"]),
                             mrf_d25_deg=m["d25"], mrf_x_deg=m["x"], mrf_y_deg=m["y"], mrf_ok=int(m["ok"]), mrf_border=int(m["border"]),
                             mrf_map_rel=m["rel"], mrf_offset_deg=m["offset"], srf_high_deg=z["peak"],
                             pref_direction_half1_deg=z["pref"][0], pref_direction_half2_deg=z["pref"][1], dog_peak_deg=f["fit"]["peak"]))
            curve.append(z["curve"])
            pori.append(dr["preferred orientation"])
            if s not in zs:
                with np.load(inputs("mouse", "matisse_size", f"{s}.npz")) as f:
                    zs[s] = {k: f[k] for k in f.files}
            zz = zs[s]
            idx, xs, ys = MA.dot_index(zz)
            k = int(np.where(zz["unit_ids"] == int(u))[0][0])
            extra["dotmap_amp"].append(MA.amp_map(zz["d_post"][k] - zz["d_pre"][k], idx))
            extra["dotmap_xs"].append(xs)
            extra["dotmap_ys"].append(ys)
            post = zz["m_post"][k]
            disk = (zz["m_inner"] > 0) & (zz["m_outer"] == 0)
            radii = np.unique(zz["m_r"][disk & (zz["m_r"] > 0)])
            base = post[disk & (zz["m_r"] == 0)].mean()
            tr = [np.sort(np.where(disk & (zz["m_r"] == rr) & (zz["m_ori"] == z["pref"][0]))[0]) for rr in radii]
            nt = min(len(t) for t in tr)
            Tm = np.array([post[t[:nt]] for t in tr]).T - base
            extra["trial_sem"].append(Tm.std(0, ddof=1) / np.sqrt(nt))
            extra["trial_sd"].append(Tm.std(0, ddof=1))
            extra["n_trials"].append(nt)
    assert len(rows) == len(fits) == len(dirs)
    df = pd.DataFrame(rows)
    df.insert(2, "neuron_index", np.arange(len(df)))
    cols = [k for (t, k) in __import__("columns").COLUMNS if t == T]
    check_defined(T, df)
    arrays = dict(disk_diameter_deg=np.asarray(D, float), curve=np.asarray(curve, float), pref_orientation_curve=np.asarray(pori, float),
                  **{k: np.asarray(v) for k, v in extra.items()})
    return df[cols], arrays, c


def model_matisse(df):
    """Per neuron of mouse_neurons.csv: the paper model on the in vivo noise (matisse_model/optimal_cnn_<scan>.json)."""
    res, D = {}, None
    for s in FU_SCANS:
        z = _rj("mouse", "matisse_model", f"optimal_cnn_{s}.json")
        if z is not None:
            D = np.asarray(z["diameters"], float)
            res.update(z["neurons"])
    n = len(df)
    curve, nf, gf = np.full((n, len(D)), np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i, (s, u) in enumerate(zip(df.scan, df.unit_id)):
        v = res.get(f"{s}:u{u}")
        if v is not None:
            curve[i] = v["noise_curve"]
            nf[i], gf[i] = v["noise_field"], v["grating_field"]  # may be NaN (JSON NaN)
    return dict(diameters_deg=D, noise_curve=curve, noise_field=nf, grating_field=gf)


# ---- closed-loop experiments ------------------------------------------------------------------------------------------

def _load_loops():
    """invivo_whole_mei_larger.load: trials pooled per (loop, day-1 scan, unit); the first file's stim_type is kept."""
    out = {}
    for src, d_ in (("crop", "s5_invivo"), ("whole", "s5_invivo_whole")):
        for js in inputs_glob("*.json", "mouse", d_):
            d = json.loads(js.read_text())
            z = np.load(js.with_suffix(".npz"))
            for key, n in d["neurons"].items():
                def r(cl):
                    k = f"{key}/{cl}/image"
                    return z[k] if k in z.files else None
                mei = r("mei_modified")
                row = dict(src=src, loop=d["loop_group"], mouse=d["day1"], unit=n["day1_unit"], mei=mei,
                           mei_sup=r("mei_modified_inh") if r("mei_modified_inh") is not None else mei,
                           fac=r("exc_surround") if r("exc_surround") is not None else r("compare_exc"),
                           sup=r("inh_surround") if r("inh_surround") is not None else r("compare_inh"),
                           fac_masked=r("control_exc_surround"), sup_masked=r("control_inh_surround"), stim=d.get("stim_type"))
                k = (d["loop_group"], d["day1"], n["day1_unit"])
                if k in out:
                    for c_ in ("mei", "mei_sup", "fac", "sup", "fac_masked", "sup_masked"):
                        a_, b_ = out[k][c_], row[c_]
                        out[k][c_] = a_ if b_ is None else b_ if a_ is None else np.concatenate([a_, b_])
                else:
                    out[k] = row
    return list(out.values())


_RULE = {}


def _geometry(ds, unit, energy):
    """s5_invivo_faronly.geometry on one size-tuning dataset; None where the record is missing."""
    from fu2026_letter_reply.common import stimuli
    from fu2026_letter_reply.common.masks import extended_mask
    from fu2026_letter_reply.mouse import GEOMETRY as G
    p = inputs("mouse", ds, "records", f"u{unit}.json")
    if not p.exists():
        return None
    rec = json.loads(p.read_text())
    a = np.load(inputs("mouse", ds, "records", f"u{unit}.npz"))
    if "curve_mei" not in a.files or "radii_deg" not in a.files:
        return None
    if ds not in _RULE:
        _RULE[ds] = _rj("mouse", ds, "summation_rule.json")["neurons"]
    rule = _RULE[ds].get(f"u{unit}", {})
    lo, hi = (np.nan if rule.get(k) is None else rule.get(k) for k in ("slope", "slope100"))
    si = rule.get("si100", np.nan)
    out = dict(lo=float(lo), hi=float(hi), si=float(si) if si is not None else np.nan, mei_d=G.equal_area_diameter(a["mask"]))
    if energy and np.isfinite(lo):
        cx, cy = rec["grating"]["window_centre_px"]
        x0, y0 = G.px_to_deg(cx, cy, px_origin=0.5)
        disk = stimuli.disk(G, x0, y0, lo / 2) > 0.5
        ext = extended_mask(a["mask"])
        for kind in ("facilitatory", "suppressive"):
            e = (a[kind] - a["mei"] * a["mask"]) ** 2
            removed = e * (1 - ext)
            out[f"{kind}_removed_inside"] = float((removed * disk).sum() / max(removed.sum(), 1e-12))
            out[f"{kind}_inside"] = float((e * disk).sum() / max(e.sum(), 1e-12))
    return out


def closed_loop():
    loops = _load_loops()
    S5, CL = "{day1}_fu_n200_s5_mrf_gsf", "{day1}_fu_cl_n500_s5_mrf_gsf"
    out = []
    for r in loops:
        d = dict(experiment_set=r["src"], loop_group=r["loop"], mouse=r["mouse"], unit_id=r["unit"], stim_type=r["stim"] or "")
        for k in ("mei", "mei_sup", "fac", "sup", "fac_masked", "sup_masked"):
            a = r[k]
            # float32 mean of the pooled trials, as the figure's statistics take it; stored exactly (a float32 is a double)
            d[f"{k}_mean"] = float(a.mean()) if a is not None else np.nan
            d[f"{k}_n_trials"] = len(a) if a is not None else 0
        for kind, base in (("fac", "mei"), ("sup", "mei_sup")):
            f, m = r[kind], r[base]
            d[f"{kind}_mod_whole_pct"] = float(100 * (f.mean() / m.mean() - 1)) if f is not None and m is not None and m.mean() > 0 else np.nan
            k_ = r[f"{kind}_masked"]
            m = r["mei"]
            d[f"{kind}_mod_cropped_pct"] = float(100 * (k_.mean() / m.mean() - 1)) if k_ is not None and m is not None and m.mean() > 0 else np.nan
        for tag, ds, energy in (("s5", S5, r["src"] == "crop"), ("cl", CL, False)):
            g = _geometry(ds.format(day1=r["mouse"]), r["unit"], energy)
            d[f"geo_{tag}_available"] = int(g is not None)
            g = g or {}
            for key, name in (("lo", f"srf_low_{tag}_deg"), ("hi", f"srf_high_{tag}_deg"), ("si", f"si_{tag}"), ("mei_d", f"mei_diameter_{tag}_deg")):
                d[name] = g.get(key, np.nan)
            if tag == "s5":
                for kind, nm in (("fac", "facilitatory"), ("sup", "suppressive")):
                    d[f"{kind}_removed_inside_srf_low"] = g.get(f"{nm}_removed_inside", np.nan)
                    d[f"{kind}_inside_srf_low"] = g.get(f"{nm}_inside", np.nan)
        out.append(d)
    df = pd.DataFrame(out)
    check_defined(TC, df)
    return df[[k for (t, k) in __import__("columns").COLUMNS if t == TC]]


# ---- cropped-surround criterion on the in silico neurons ---------------------------------------------------------------

def insilico_crop(df):
    from fu2026_letter_reply.common import stimuli
    from fu2026_letter_reply.common.masks import extended_mask
    from fu2026_letter_reply.mouse import GEOMETRY as G
    og = {s: _rj("mouse", eval_set(s), "surround_outside_gsf.json")["neurons"] for s in FU_SCANS}
    rows = []
    for i, (s, u, lo) in enumerate(zip(df.scan, df.unit_id, df.srf_low_deg)):
        rec = json.loads(inputs("mouse", main_set(s), "records", f"u{u}.json").read_text())
        a = np.load(inputs("mouse", main_set(s), "records", f"u{u}.npz"))
        cx, cy = rec["grating"]["window_centre_px"]
        x0, y0 = G.px_to_deg(cx, cy, px_origin=0.5)
        disk = stimuli.disk(G, x0, y0, lo / 2) > 0.5
        e = (a["facilitatory"] - a["mei"] * a["mask"]) ** 2
        removed = e * (1 - extended_mask(a["mask"]))
        f = og[s].get(f"u{u}", {}).get("facilitatory", {})
        rows.append(dict(scan=s, unit_id=u, neuron_index=i,
                         fac_removed_inside_srf_low=float((removed * disk).sum() / max(removed.sum(), 1e-12)),
                         fac_mod_whole_pct=f["x0"]["modulation_pct"] if "x0" in f else np.nan,
                         fac_mod_near_only_pct=f["s5_near_only"]["modulation_pct"] if "s5_near_only" in f else np.nan))
    t = pd.DataFrame(rows)
    check_defined(TI, t)
    return t


TX = "invivo_srf2x"
define(TX, "group", "", "measured = on the measured size-tuning curves (grey subtracted), fitted = on the difference-of-Gaussians fits within 0-70 deg, in_silico = the in silico neurons "
       "scored on noise disks / their preferred grating", "E", "Methods, Summation fields in vivo")
define(TX, "key", "", "Quantity: n (neurons of Fig. 1b's selection), median_ratio (sRF_high / MRF), n_2x / share_2x (sRF_high >= 2 x MRF), n_no_peak / share_no_peak (SI < 0.05), "
       "n_2x_no_peak, share_of_2x_without_peak, share_of_no_peak_2x, share_of_peak_2x, median_ratio_no_peak / median_ratio_peak, median_mrf_no_peak / median_mrf_peak (deg), "
       "n_no_peak_at_largest_disk (sRF_high at the largest disk); in_silico: n, share_no_peak_noise, share_no_peak_grating", "E")
define(TX, "value", "", "Value", "E")


def srf2x():
    """sRF_high >= 2 x MRF against the size-tuning peak (matisse_srf2x_crosstab.py), flat."""
    d = _rj("mouse", "matisse_size", "srf2x_crosstab.json")
    rows = [dict(group=g, key=k, value=v) for g in ("measured", "fitted", "in_silico") for k, v in d[g].items()]
    rows.append(dict(group="criterion", key="si_min", value=d["si_min"]))
    df = pd.DataFrame(rows)
    check_defined(TX, df)
    return df


def export(out, df):
    srf2x().to_csv(out / "tables" / "invivo_srf2x.csv", index=False)
    tab, arr, c = size_tuning()
    tab.to_csv(out / "tables" / "invivo_size_tuning.csv", index=False)
    write_h5(out / "arrays" / "invivo_size_tuning.h5", arr,
             dict(release_version="1", table="tables/invivo_size_tuning.csv", note="axis 0 = neuron_index of tables/invivo_size_tuning.csv",
                  min_resp_rel=c["min_resp_rel"], min_map_rel=c["min_map_rel"], min_curve_rel=MIN_CURVE_REL, max_offset_deg=np.asarray(c["max_offset"], float),
                  selection="split-half response reliability >= min_resp_rel, responsive, curve_rel >= min_curve_rel, MRF found and off the border, "
                            "map reliability >= min_map_rel, MRF centre within max_offset_deg (the larger) of the aperture centre"), "", TA)
    write_h5(out / "arrays" / "model_matisse.h5", model_matisse(df),
             dict(release_version="1", table="tables/mouse_neurons.csv", note="axis 0 = neuron_index of tables/mouse_neurons.csv"), "", TM)
    closed_loop().to_csv(out / "tables" / "closed_loop.csv", index=False)
    insilico_crop(df).to_csv(out / "tables" / "insilico_crop.csv", index=False)
    pd.DataFrame([dict(scan=s, michelson=_rj("mouse", main_set(s), "mei_contrast.json")["michelson"]) for s in FU_SCANS]).to_csv(
        out / "tables" / "mei_contrast.csv", index=False)


if __name__ == "__main__":  # add the table to an existing release folder (and its dictionary rows)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    a = ap.parse_args()
    srf2x().to_csv(a.release / "tables" / "invivo_srf2x.csv", index=False)
    dd = pd.read_csv(a.release / "data_dictionary.csv", keep_default_na=False)
    new = pd.DataFrame([v for (t, _), v in COLUMNS.items() if t == TX])
    pd.concat([dd[dd.table != TX], new], ignore_index=True).to_csv(a.release / "data_dictionary.csv", index=False)
