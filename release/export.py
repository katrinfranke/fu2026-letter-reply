"""Export the data release (mouse side): working results -> tables, arrays, data dictionary.

    .venv/bin/python release/export.py [--out <folder>]      # default: FU26_RELEASE (FU26_ROOT/release)

Reads the working results through paths.inputs (the only code that does; the figure and numbers code read the release),
writes CSV tables (tables/), HDF5 arrays (arrays/) and ``data_dictionary.csv``. The column definitions live once, here
(``COLUMNS``): the dictionary is written from them, and the writers refuse a column that has no definition.
CPU only, about 1 min.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "release"))
from columns import COLUMNS, check_defined, define, write_dictionary, write_h5  # noqa: E402
from collect_table import K, best, collect_rows, neurons as _neurons  # noqa: E402

from fu2026_letter_reply.config import FU_SCANS, main_set, eval_set  # noqa: E402
from fu2026_letter_reply.paths import inputs, release_out  # noqa: E402

RELEASE_VERSION = "1"

# ---- column definitions (written to data_dictionary.csv) --------------------------------------------------------------
T = "mouse_neurons"
define(T, "scan", "", "Fu et al.'s scan (session) id, e.g. 26426-11-19; one mouse per scan, 9 scans (the 10th, 30746-2-11, is excluded)", "A")
define(T, "unit_id", "", "Unit id in the scan; the same ids as `neurons/unit_ids` of Fu et al.'s Zenodo deposit (10.5281/zenodo.18156776). "
       "With `scan` it identifies the neuron in every table and array", "A")
define(T, "neuron_index", "", "Row position of the neuron in this table = first axis of every array in arrays/mouse_*.h5", "export")
define(T, "scan_index", "", "Position of the neuron in the scan's response matrix (0-based, Fu et al.'s ordering)", "A")
define(T, "model_test_corr", "r", "Pearson correlation between the paper model's prediction and the mean response over the 100 held-out "
       "test images (in vivo, repeated images)", "A", "Methods, Models")
define(T, "si_100", "", "Size-tuning suppression index at 100 % contrast: (peak - plateau) / peak of the model's size-tuning curve. "
       "Peak group: si_100 >= 0.05", "C", "Fig. 1, Methods")
define(T, "srf_low_deg", "deg", "Summation field at the MEI's contrast (sRF_low), slope rule: the smallest diameter beyond which the "
       "curve gains less than 0.1 % per degree. Diameter of the grating disk", "C", "Methods, Summation fields")
define(T, "srf_high_deg", "deg", "Summation field at 100 % contrast (sRF_high), slope rule", "C", "Methods, Summation fields")
define(T, "rf_to_mei_centre_deg", "deg", "Distance between the centre of the size-tuning disks (RF centre) and the centre of the MEI's mask", "G")
define(T, "mei_diameter_deg", "deg", "Equal-area diameter of the MEI's mask (Fu et al.'s mask)", "C", "Fig. 1b, Table 1")
define(T, "fac_surround_diameter_deg", "deg", "Equal-area diameter of the facilitatory surround's mask (Fu et al.'s mask)", "C")
define(T, "sup_surround_diameter_deg", "deg", "Equal-area diameter of the suppressive surround's mask (Fu et al.'s mask)", "C")
for kind, kname in (("fac", "facilitatory"), ("sup", "suppressive")):
    define(T, f"{kind}_mod_whole_pct", "%", f"Modulation of the response to the masked MEI by the whole optimised {kname} surround (Fu et al.'s "
           "stimulus), seed-sibling evaluator: (response - masked-MEI response) / masked-MEI response", "G", "Fig. 1d-e")
    define(T, f"{kind}_mod_whole_paper_pct", "%", f"As {kind}_mod_whole_pct, on Fu et al.'s paper model (on which the surround was optimised)", "G")
    define(T, f"{kind}_mod_blank_srf_low_pct", "%", f"{kname.capitalize()} surround blanked (set to grey) inside sRF_low, seed-sibling evaluator", "G", "Fig. 1d-e")
    define(T, f"{kind}_mod_blank_srf_high_pct", "%", f"{kname.capitalize()} surround blanked inside sRF_high, seed-sibling evaluator", "G")
for tag, name in (("x1", "sRF_low"), ("x1p25", "1.25 x sRF_low")):
    for kind, kname in (("fac", "facilitatory"), ("sup", "suppressive")):
        define(T, f"{kind}_mod_reopt_{tag}_pct", "%", f"{kname.capitalize()} surround re-optimised outside {name} (grey inside), "
               "seed-sibling evaluator; modulation of the masked-MEI response", "reopt_outside_srf", "Fig. 1f")
define(T, "dotmap_reliability", "r", "Split-half reliability of the in vivo dot map (Fu et al.'s mice); empty where the neuron has no dot-map fit", "D", "Methods, MRF")
define(T, "dotmap_r_map", "r", "Correlation between the in vivo and the model dot map", "D", "Methods, MRF")
define(T, "mrf_regions_ok", "", "1 where both MRF regions (in vivo, model) were found and neither touches the border of the grid", "D")
define(T, "mrf_vivo_deg", "deg", "In vivo minimal response field: diameter of the region above 25 % of the dot map's peak (upsampled map)", "D", "Fig. 1b-c")
define(T, "mrf_model_deg", "deg", "The same on the model's dot map", "D", "Fig. 1b-c")
for w in ("vivo", "model"):
    define(T, f"mrf_{w}_x_deg", "deg", f"Azimuth of the peak of the {w} MRF (screen coordinates of the dot grid)", "D")
    define(T, f"mrf_{w}_y_deg", "deg", f"Elevation of the peak of the {w} MRF", "D")
define(T, "mrf_included", "", "1 for the 531 neurons of the MRF comparison: dotmap_reliability > 0.5 and mrf_regions_ok", "D", "Fig. 1b-c, Methods")

define(T, "grating_centre_iso_pct", "%", "Optimal grating in the MEI's mask (centre) with the grating continued iso-oriented into the surround: modulation "
       "relative to the centre alone, seed-sibling evaluator (grating_surrounds.json, surround.centre)", "grating_surrounds", "Methods, Gratings")
define(T, "grating_centre_ortho_pct", "%", "As grating_centre_iso_pct with an orthogonal surround grating (mean over 4 phases)", "grating_surrounds", "Methods, Gratings")
define(T, "grating_iso_pct", "%", "Modulation of the response to the masked MEI by an iso-oriented grating in the surround footprint (hull85: the smallest "
       "set of pixels holding 85 % of the optimised surround's contrast energy), at the phase of the optimal centre grating, contrast-matched to the "
       "optimised surround; seed-sibling evaluator", "mei_grating_surrounds", "Fig. 1h")
for ph in (90, 180, 270):
    define(T, f"grating_iso_shift{ph}_pct", "%", f"As grating_iso_pct with the grating's phase shifted by {ph} deg", "mei_grating_surrounds", "Methods, Gratings")
define(T, "grating_ortho_pct", "%", "As grating_iso_pct with an orthogonal grating, mean over 4 phases", "mei_grating_surrounds", "Fig. 1h")
define(T, "fac_mod_reopt_energy_pct", "%", "Re-optimised facilitatory surround (outside sRF_low), confined to its 95 %-energy region, contrast-matched; "
       "modulation of the masked-MEI response, evaluator (natural_rsa, condition kept/total/energy)", "natural_rsa", "Methods, Natural surrounds")
define(T, "sup_mod_reopt_energy_pct", "%", "The same for the re-optimised suppressive surround", "natural_rsa", "Methods, Natural surrounds")
define(T, "nat_top20_r_fac", "r", "Mean over the neuron's 20 best natural surrounds (the 20 pool images whose centres drive the neuron most) of the Pearson r, "
       "across the twin's whole population, between the response pattern to the MEI + that natural surround and the pattern to the MEI + the "
       "neuron's re-optimised facilitatory surround (same region, contrast-matched)", "natural_rsa", "Fig. 1i")
define(T, "nat_top20_r_sup", "r", "The same against the re-optimised suppressive surround", "natural_rsa", "Fig. 1i")
define(T, "nat_mod_best10_pct", "%", "Modulation of the masked-MEI response by the best 10 % (2 of 20) of the neuron's 20 best natural surrounds, mean of those 2", "natural_rsa", "Methods, Natural surrounds")
define(T, "nat_mod_mean_pct", "%", "Mean modulation over the 20 best natural surrounds", "natural_rsa")
define(T, "nat_mod_worst10_pct", "%", "Mean of the 2 weakest of the 20 best natural surrounds", "natural_rsa")
define(T, "nat_mod_random20_pct", "%", "Mean modulation over 20 natural surrounds drawn at random (outside the top 20)", "natural_rsa", "Methods, Natural surrounds")
define(T, "nat_scr_of_best2_pct", "%", "Modulation by the phase-scrambled versions (3 per image) of the 2 best natural surrounds, mean", "natural_top20_pscr", "Methods, Natural surrounds")
define(T, "nat_scr_best10_pct", "%", "Best 10 % of all 60 phase-scrambled surrounds (mean of the 6 best)", "natural_top20_pscr")
define(T, "surround_grating_iso_pct", "%", "Iso grating in the re-optimised region (confined like the natural surrounds), mean over 4 phases", "outpaint_rsa", "Methods, Natural surrounds")
define(T, "surround_grating_ortho_pct", "%", "Orthogonal grating in the re-optimised region, mean over 4 phases", "outpaint_rsa", "Methods, Natural surrounds")

T2 = "mouse_images"
define(T2, "mei", "model input units", "MEI: the most exciting image on the paper model, (n, 36, 64), z-scored input units (grey = 0)", "A")
define(T2, "mask", "", "Fu et al.'s binary mask of the MEI", "A")
define(T2, "fac_surround", "model input units", "Facilitatory-surround composite: MEI * mask + optimised surround", "A")
define(T2, "sup_surround", "model input units", "Suppressive-surround composite", "A")
define(T2, "fac_mask", "", "Mask of the facilitatory surround's centre (Fu et al.)", "A")
define(T2, "sup_mask", "", "Mask of the suppressive surround's centre (Fu et al.)", "A")

T3 = "mouse_size_tuning"
define(T3, "radii_deg", "deg", "Radii of the size-tuning disks (41 values)", "C")
define(T3, "curve_100", "response", "Model size-tuning curve at 100 % contrast (paper model), response of the neuron to the grating in a disk of each radius", "C")
define(T3, "curve_mei", "response", "Size-tuning curve at the MEI's contrast", "C")

T4 = "mouse_profiles"
define(T4, "r_beyond", "x sRF_low", "Blanking radii of the profiles, in units of sRF_low (21 values; R = 1 is index 8): the facilitatory surround is kept "
       "only beyond R x sRF_low / 2", "distance_profile", "Fig. 1d-e")
define(T4, "fac_kept_paper", "%", "Modulation by the stored facilitatory surround kept beyond R x sRF_low, paper model, (n, 21); NaN row for the "
       "neuron without a profile", "distance_profile", "Fig. 1d-e")
define(T4, "fac_kept_sibling", "%", "The same on the seed-sibling evaluator", "distance_profile", "Fig. 1d-e")


# ---- mouse neurons ---------------------------------------------------------------------------------------------------

def _reopt():
    out = {}
    for tag, key in (("", "x1"), ("_x1.25", "x1p25")):
        for s in FU_SCANS:
            fp = inputs("mouse", f"reopt_outside_srf{tag}_{s}.json")
            if fp.exists():
                for k, n in json.loads(fp.read_text())["neurons"].items():
                    sc, u = k.split(":")
                    out.setdefault((sc, u), {}).update({f"fac_mod_reopt_{key}_pct": n["seedsib"]["fac_reopt"],
                                                        f"sup_mod_reopt_{key}_pct": n["seedsib"]["sup_reopt"]})
    return out


def mouse_neurons():
    rows, _ = collect_rows()
    ro = _reopt()
    out = []
    for n, r in enumerate(rows):
        s, u = r["scan"], r["u"]
        rec = json.loads(inputs("mouse", main_set(s), "records", f"{u}.json").read_text())
        fit = _neurons(json.loads(inputs("mouse", "invivo_dots", "fits", f"{s}.json").read_text())).get(u.lstrip("u"))
        d = dict(scan=s, unit_id=int(u.lstrip("u")), neuron_index=n, scan_index=rec["index"],
                 model_test_corr=rec["model"]["corr_to_average"], si_100=r["si"], srf_low_deg=r["lo"], srf_high_deg=r["hi"],
                 rf_to_mei_centre_deg=r["offset"], mei_diameter_deg=r["mei"], fac_surround_diameter_deg=r["fac_size"],
                 sup_surround_diameter_deg=r["sup_size"])
        for kind, kname in (("fac", "facilitatory"), ("sup", "suppressive")):
            d[f"{kind}_mod_whole_pct"] = r[f"{kname}/x0"]
            d[f"{kind}_mod_whole_paper_pct"] = r[f"{kname}/x0/paper"]
            d[f"{kind}_mod_blank_srf_low_pct"] = r[f"{kname}/slope"]
            d[f"{kind}_mod_blank_srf_high_pct"] = r[f"{kname}/slope100"]
        d.update({k: ro.get((s, u), {}).get(k, np.nan) for k in (c for (t, c) in COLUMNS if t == T and "_reopt" in c)})
        if fit:
            a, b = fit["regions_data"]["d25"], fit["regions_model"]["d25"]
            d.update(dotmap_reliability=fit["reliability"], dotmap_r_map=fit["r_map"],
                     mrf_regions_ok=int(bool(a["ok"] and b["ok"] and not a["touches_border"] and not b["touches_border"])),
                     mrf_vivo_deg=a["diameter"], mrf_model_deg=b["diameter"], mrf_vivo_x_deg=a["x"], mrf_vivo_y_deg=a["y"],
                     mrf_model_x_deg=b["x"], mrf_model_y_deg=b["y"])
        d["mrf_included"] = int("mrf_vivo" in r)
        out.append(d)
    df = pd.DataFrame(out)
    for k, v in surround_columns(df).items():
        df[k] = v
    cols = [c for (t, c) in COLUMNS if t == T]
    check_defined(T, df)
    return df[cols], rows


def surround_columns(df):
    """Per-neuron grating and natural-surround measures (NaN where a neuron has none), same order as df."""
    out = {c: np.full(len(df), np.nan) for (t, c) in COLUMNS if t == T and c.startswith(("grating_", "nat_", "surround_grating", "fac_mod_reopt_energy", "sup_mod_reopt_energy"))}
    pos_in = {}
    for i, (s_, u) in enumerate(zip(df.scan, df.unit_id)):
        pos_in.setdefault(s_, {})[f"u{u}"] = i
    for s_ in FU_SCANS:
        ev, mn = eval_set(s_), main_set(s_)
        gr = _neurons(json.loads(inputs("mouse", ev, "grating_surrounds.json").read_text()))
        h85 = _neurons(json.loads(inputs("mouse", ev, "mei_grating_surrounds_hull85.json").read_text()))
        cp = _neurons(json.loads(inputs("mouse", ev, "mei_grating_surrounds_hull85_centrephase.json").read_text()))
        nj = json.loads(inputs("mouse", ev, "natural_rsa_10k_kte+kre_reopt_outside_own_rand20.json").read_text())["neurons"]
        nz = np.load(inputs("mouse", ev, "natural_rsa_10k_kte+kre_reopt_outside_own_rand20_images.npz"))
        pz = np.load(inputs("mouse", ev, f"outpaint_rsa_{mn}_nat_top20_pscr_peak_kte_reopt_outside_own_images.npz"))
        gz = np.load(inputs("mouse", ev, f"outpaint_rsa_{mn}_gratings_peak_kte_reopt_outside_own_images.npz"))
        pz_ids, gz_ids = {str(x) for x in pz["neuron_ids"]}, {str(x) for x in gz["neuron_ids"]}
        for u, i in pos_in[s_].items():
            if u in gr:
                g = gr[u]["surround"]["centre"]
                out["grating_centre_iso_pct"][i], out["grating_centre_ortho_pct"][i] = g["iso"][0], float(np.mean(g["ortho"]))
            if u in cp and u in h85:
                out["grating_iso_pct"][i] = float(cp[u]["iso"])
                out["grating_ortho_pct"][i] = float(np.mean(h85[u]["matched"]["ortho"]))
                for k, ph in enumerate((90, 180, 270)):
                    out[f"grating_iso_shift{ph}_pct"][i] = float(cp[u]["iso_shift"][k])
            if u not in nj:
                continue
            c = nj[u]["conditions"]["kept/total/energy"]
            out["fac_mod_reopt_energy_pct"][i], out["sup_mod_reopt_energy_pct"][i] = c["mod_fac"], c["mod_sup"]
            t20 = c.get("top20")
            if t20:
                out["nat_top20_r_fac"][i], out["nat_top20_r_sup"][i] = t20["r_fac"], t20["r_sup"]
            if t20 and c.get("random20"):
                pos = {k: j for j, k in enumerate(nz[f"{u}__chosen"])}
                mod_n = nz[f"{u}__{K}__mod"]
                top = mod_n[[pos[k] for k in nz[f"{u}__top20"]]]
                rnd = mod_n[[pos[k] for k in nz[f"{u}__random20"]]]
                out["nat_mod_best10_pct"][i], out["nat_mod_mean_pct"][i] = best(top), float(top.mean())
                out["nat_mod_worst10_pct"][i], out["nat_mod_random20_pct"][i] = -best(-top), float(rnd.mean())
                if u in pz_ids:
                    m_ = pz[f"{u}__{K}__mod"][:80]
                    orig, scr = m_[:20], m_[20:80].reshape(20, 3)
                    out["nat_scr_of_best2_pct"][i] = float(scr[np.argsort(orig)[::-1][:2]].mean())
                    out["nat_scr_best10_pct"][i] = best(scr.ravel())
                if u in gz_ids:
                    mg = gz[f"{u}__{K}__mod"][:8]
                    out["surround_grating_iso_pct"][i], out["surround_grating_ortho_pct"][i] = float(mg[:4].mean()), float(mg[4:].mean())
    return out


def images(df):
    keys = dict(mei="mei", mask="mask", fac_surround="facilitatory", sup_surround="suppressive",
                fac_mask="facilitatory_mask", sup_mask="suppressive_mask")
    arr = {k: np.zeros((len(df), 36, 64), np.float32) for k in keys}
    st = dict(radii_deg=None, curve_100=np.zeros((len(df), 41), np.float32), curve_mei=np.zeros((len(df), 41), np.float32))
    for i, (s, u) in enumerate(zip(df.scan, df.unit_id)):
        a = np.load(inputs("mouse", main_set(s), "records", f"u{u}.npz"))
        for k, v in keys.items():
            arr[k][i] = a[v]
        for k in ("curve_100", "curve_mei"):
            st[k][i] = a[k]
        r = np.asarray(a["radii_deg"], float)
        if st["radii_deg"] is None:
            st["radii_deg"] = r
        assert np.array_equal(st["radii_deg"], r)
    return arr, st


TD = "mouse_dotmap_meta"
define(TD, "parameter", "", "Parameter of the in vivo dot-map (MRF) analysis of Fu et al.'s mice", "D", "Methods, MRF")
define(TD, "value", "", "Value (identical for the 9 scans)", "D")
define(TD, "definition", "", "Meaning", "D")
DOTMAP_MEANING = dict(step_deg="spacing of the dot grid (deg)", smoothing_sigma_deg="Gaussian smoothing of the dot map (deg)",
                      grid_half_extent_deg="half extent of the dot grid (deg)", dot_diameter_deg="dot diameter (deg)",
                      n_boot="bootstrap repeats of the map reliability")


def dotmap_meta():
    metas = [json.loads(inputs("mouse", "invivo_dots", "fits", f"{s}.json").read_text())["meta"] for s in FU_SCANS]
    m0 = {k: v for k, v in metas[0].items() if k not in ("scan", "map")}  # map = 'energy' (response measure)
    assert all({k: v for k, v in m.items() if k not in ("scan", "map")} == m0 for m in metas)
    return pd.DataFrame([dict(parameter=k, value=v, definition=DOTMAP_MEANING[k]) for k, v in m0.items()])


def profiles(df):
    idx = {(s, int(u)): i for i, (s, u) in enumerate(zip(df.scan, df.unit_id))}
    pa = np.full((len(df), 21), np.nan)
    sb = np.full((len(df), 21), np.nan)
    rb = None
    for s in FU_SCANS:
        d = json.loads(inputs("mouse", f"distance_profile_top75_slope_seedsib_{s}.json").read_text())
        f = d["fu"]["facilitatory/stored"]["per_neuron"]
        r = np.array(d["r_beyond"], float)
        assert rb is None or np.array_equal(rb, r)
        rb = r
        for i, u in enumerate(d["neurons"]):
            k = idx[(s, int(u.lstrip("u")))]
            assert d["si100"][i] == df.si_100[k] and d["srf_low"][i] == df.srf_low_deg[k] and d["srf_high"][i] == df.srf_high_deg[k]
            pa[k], sb[k] = f["paper"]["beyond"][i], f["sibling"]["beyond"][i]
    return dict(r_beyond=rb, fac_kept_paper=pa, fac_kept_sibling=sb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or release_out()
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "arrays").mkdir(parents=True, exist_ok=True)
    df, _ = mouse_neurons()
    df.to_csv(out / "tables" / "mouse_neurons.csv", index=False)
    arr, st = images(df)
    common = dict(release_version=RELEASE_VERSION, table="tables/mouse_neurons.csv",
                  note="axis 0 = neuron_index of tables/mouse_neurons.csv")
    write_h5(out / "arrays" / "mouse_images.h5", arr, dict(common, image_shape="36 x 64 pixels (height x width), 1 pixel = 124 / 64 = 1.9375 deg"), "", T2)
    write_h5(out / "arrays" / "mouse_size_tuning.h5", st, dict(common), "", T3)
    dotmap_meta().to_csv(out / "tables" / "mouse_dotmap_meta.csv", index=False)
    write_h5(out / "arrays" / "mouse_profiles.h5", profiles(df), dict(common), "", T4)
    for name in ("export_invivo", "export_examples", "export_nulls", "export_misc", "export_macaque"):  # one module each; optional
        try:
            mod = __import__(name)
        except ModuleNotFoundError as e:
            if e.name != name:
                raise
            continue
        mod.export(out, df)
    write_dictionary(out)
    print(f"{len(df)} neurons -> {out}")


if __name__ == "__main__":
    main()
