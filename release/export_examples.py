"""Release export, part "examples": what only the example panels of Figure 1 need, and the per-scan image statistics.

Called by release/export.py (``export(out, neurons_df)``). Writes

    tables/mouse_scans.csv           scan, image_mean, image_std   (the model input units, z-scoring of the scan's images)
    arrays/mouse_reopt_images.h5     re-optimised facilitatory / suppressive surround (outside sRF_low) of every table neuron
                                     (axis 0 = neuron_index; NaN rows where the neuron has none)
    arrays/examples.h5               one group per example neuron, ``<scan>/u<unit_id>``: only the arrays and numbers the
                                     example panels read (images, MEIs, curves and sizes of the example neurons are in the
                                     population files, found with the group's ``neuron_index``)

Trial-level in vivo responses are NOT released: the example dot maps are the (9 x 9) amplitude maps derived from them.
Reads the working results through paths.inputs (as export.py does); the figure code reads the release through
fu2026_letter_reply.release_examples.
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "release"))
sys.path.insert(0, str(REPO / "pipeline" / "mouse"))
from columns import COLUMNS, define  # noqa: E402

from fu2026_letter_reply.config import FU_SCANS, eval_set, main_set  # noqa: E402
from fu2026_letter_reply.paths import image_statistics, inputs  # noqa: E402

RELEASE_VERSION = "1"

# the example neurons of Figure 1 and what each panel reads of them: scan:unit -> parts (see EX_PARTS)
EXAMPLES = {
    "26726-1-13:u5074": ("dotmaps",),                                  # a: neuron 1
    "26872-7-18:u850": ("dotmaps",),                                   # a: neuron 2
    "28340-2-18:u2438": ("rec", "dotmaps", "sup_profile"),            # d: SI 0.54 neuron
    "26865-5-17:u6572": ("rec", "dotmaps"),                           # k: recorded neuron without a size-tuning peak
    "28340-2-18:u791": ("reopt",),                                    # g: re-optimised surround, MEI < sRF_low
    "26872-7-18:u6477": ("rec", "gratings"),                          # h: neuron 1
    "28543-3-18:u4813": ("rec", "gratings"),                          # h: neuron 2
}
NATURAL_EXAMPLE = "28340-2-18:u6393"                                  # i: natural surrounds (final_figure_j_examples)
EXAMPLES[NATURAL_EXAMPLE] = ("natural",)

T = "mouse_scans"
define(T, "scan", "", "Fu et al.'s scan id (the 9 scans of tables/mouse_neurons.csv)", "A")
define(T, "image_mean", "pixel value", "Mean of the scan's natural images (statistics/images/all/mean of the scan's file in Fu et al.'s Zenodo deposit, "
       "10.5281/zenodo.18156776); the model's input z-scoring: input unit = (pixel - image_mean) / image_std, grey = 0", "A", "Methods, Models")
define(T, "image_std", "pixel value", "Standard deviation of the scan's natural images (statistics/images/all/std)", "A", "Methods, Models")

T5 = "mouse_reopt_images"
define(T5, "fac_reopt", "model input units", "Facilitatory surround re-optimised outside sRF_low (contrast only outside the MEI's mask and outside a grey disk of "
       "sRF_low on the size-tuning centre, Fu et al.'s recipe and norm), composite MEI * mask + surround, (n, 36, 64), float32; NaN where the neuron has no "
       "re-optimisation", "reopt_outside_srf", "Fig. 1f-g")
define(T5, "sup_reopt", "model input units", "The same for the suppressive surround", "reopt_outside_srf", "Fig. 1f-g")

E = "examples"
EX_ATTRS = {}  # scalar attributes of an example group: name -> (unit, definition, stage, letter)


def attr(name, unit, definition, stage, letter=""):
    EX_ATTRS[name] = (unit, definition)
    define(E, name, unit, definition + " [attribute of the group]", stage, letter)


def dset(name, unit, definition, stage, letter=""):
    define(E, name, unit, definition + " [dataset of the group]", stage, letter)


attr("neuron_index", "", "Row of the neuron in tables/mouse_neurons.csv = first axis of arrays/mouse_*.h5 (MEI, surrounds, curves, sizes of the example are there)", "export")
attr("panel", "", "Panel(s) of Figure 1 that show the neuron", "export")
attr("rf_x_px", "pixel", "Centre of the 100 % sparse-noise RF fit (size-tuning centre), x in model-image pixels (0 = left edge of the first pixel), records rf.x", "C", "Methods, Summation fields")
attr("rf_y_px", "pixel", "Same, y (0 = top edge)", "C")
for c, cn in (("100", "at 100 % contrast"), ("mei", "at the MEI's contrast")):
    attr(f"grating_{c}_ori_rad", "rad", f"Orientation of the preferred grating of the size-tuning curve {cn}", "C", "Fig. 1d")
    attr(f"grating_{c}_sf_cpd", "cycles/deg", f"Spatial frequency of the preferred grating of the size-tuning curve {cn}", "C")
    attr(f"grating_{c}_phase_rad", "rad", f"Phase of the grating of the size-tuning curve {cn}", "C")
    attr(f"grating_{c}_amplitude", "model input units", f"Amplitude (contrast) of the grating of the size-tuning curve {cn}", "C")
dset("dotmap_vivo", "response amplitude", "In vivo dot map, (9, 9) [x, y]: polarity-pooled response amplitude sqrt(max(E, 0)) per dot position, from the "
     "in vivo responses of Fu et al.'s sparse-noise (dot) experiment (the trial-level responses are not released)", "D", "Fig. 1a, d")
dset("dotmap_model", "response amplitude", "The model's dot map of the same neuron on the same 9 x 9 grid", "D", "Fig. 1a, d")
dset("sup_kept_sibling", "%", "Modulation by the suppressive surround kept beyond R x sRF_low on the seed-sibling evaluator, 21 radii (r_beyond of "
     "arrays/mouse_profiles.h5); the facilitatory profiles of all neurons are in mouse_profiles.h5", "distance_profile", "Fig. 1d")
dset("reopt_images", "model input units", "(7, 36, 64), float64: centre (MEI * mask), facilitatory Fu et al. original, original blanked inside sRF_low, "
     "re-optimised; suppressive original, blanked, re-optimised (composites with the MEI)", "reopt_outside_srf", "Fig. 1g")
dset("reopt_disk", "", "(36, 64) mask of the grey disk of sRF_low in the re-optimisation", "reopt_outside_srf", "Fig. 1g")
for k, kn in (("fac_original", "Fu et al.'s facilitatory surround"), ("fac_reopt", "the facilitatory surround re-optimised outside sRF_low"),
              ("sup_original", "Fu et al.'s suppressive surround"), ("sup_reopt", "the suppressive surround re-optimised outside sRF_low")):
    attr(f"reopt_{k}_pct", "%", f"Modulation of the masked-MEI response by {kn}, seed-sibling evaluator", "reopt_outside_srf", "Fig. 1g")
attr("grating_footprint_centre_phase_rad", "rad", "Phase of the optimal centre grating in the MEI's mask (grating continued into the hull85 footprint, "
     "grating_centre_footprint_hull85)", "mei_grating_surrounds", "Fig. 1h")
attr("grating_footprint_optimised_pct", "%", "Modulation by the optimised facilitatory surround in that experiment, seed-sibling evaluator", "mei_grating_surrounds", "Fig. 1h")
attr("grating_footprint_iso_pct", "%", "Modulation by the iso-oriented grating (the optimal centre grating continued into the footprint)", "mei_grating_surrounds", "Fig. 1h")
attr("grating_hull85_target_contrast", "model input units", "RMS contrast the grating surrounds are matched to (that of the optimised surround in the hull85 footprint)", "mei_grating_surrounds", "Fig. 1h")
dset("grating_hull85_iso_pct", "%", "Modulation by the iso grating in the hull85 footprint at 4 phases (0, 90, 180, 270 deg), contrast-matched", "mei_grating_surrounds", "Fig. 1h")
dset("grating_hull85_ortho_pct", "%", "Modulation by the orthogonal grating in the hull85 footprint at 4 phases", "mei_grating_surrounds", "Fig. 1h")
attr("grating_hull85_centre_phase_rad", "rad", "Phase of the optimal centre grating of the hull85 centre-phase run (iso grating tile of h)", "mei_grating_surrounds", "Fig. 1h")
attr("grating_hull85_iso_centre_phase_pct", "%", "Modulation by the iso grating at the centre's phase (= table column grating_iso_pct)", "mei_grating_surrounds", "Fig. 1h")
dset("natural_fac", "model input units", "(36, 64) MEI + re-optimised facilitatory surround, Fig. 1i example (composite)", "natural_surround_example", "Fig. 1i")
dset("natural_sup", "model input units", "(36, 64) MEI + re-optimised suppressive surround", "natural_surround_example", "Fig. 1i")
dset("natural_images", "model input units", "(2, 36, 64) MEI + the two most facilitating of the neuron's 20 best natural surrounds (centre contrast-matched, in the "
     "facilitatory region outside sRF_low)", "natural_surround_example", "Fig. 1i")
dset("natural_region", "", "(36, 64) region of the outpainted / natural surround (display window)", "natural_surround_example", "Fig. 1i")
dset("natural_mask", "", "(36, 64) MEI mask", "natural_surround_example", "Fig. 1i")
dset("natural_disk", "", "(36, 64) grey disk of sRF_low", "natural_surround_example", "Fig. 1i")
dset("natural_pool_index", "", "Index of each of the two natural surrounds in the natural-image pool", "natural_surround_example", "Fig. 1i")
dset("natural_centre_ratio", "", "Response to the natural image's centre relative to the MEI's", "natural_surround_example", "Fig. 1i")
dset("natural_r_fac", "r", "Pearson r (twin population) between the pattern for MEI + this natural surround and the one for MEI + the re-optimised facilitatory surround", "natural_surround_example", "Fig. 1i")
dset("natural_r_sup", "r", "The same against the suppressive surround", "natural_surround_example", "Fig. 1i")
dset("natural_mod_pct", "%", "Modulation of the masked-MEI response by each natural surround", "natural_surround_example", "Fig. 1i")
attr("natural_md5", "", "md5 of the first natural-surround image", "natural_surround_example")
attr("natural_trained", "", "1 if the first natural image was in the twin's training set", "natural_surround_example")
attr("natural_fac_reopt_pct", "%", "Modulation by the re-optimised facilitatory surround (tile of the example)", "natural_surround_example", "Fig. 1i")
attr("natural_sup_reopt_pct", "%", "Modulation by the re-optimised suppressive surround", "natural_surround_example", "Fig. 1i")


def _w(g, name, data, **kw):
    assert (E, name) in COLUMNS, f"examples/{name} has no definition"
    d = g.create_dataset(name, data=data, compression="gzip", compression_opts=4, **kw)
    d.attrs["description"] = COLUMNS[(E, name)]["definition"]
    d.attrs["units"] = COLUMNS[(E, name)]["unit"]


def _a(g, name, v):
    assert name in EX_ATTRS, f"examples/{name} has no definition"
    g.attrs[name] = v


def dot_maps(d, m, u):
    """In vivo and model dot maps (9 x 9, polarity pooled) of one neuron (fig1_parts.dot_maps of the working-results version)."""
    import dotmap_fits as F
    idx, xs, ys, levels = F.conditions(d)
    k = list(d["unit_ids"]).index(int(u))
    resp = (d["post"][k] - d["pre"][k])[d["fixed"]]
    dmap = F.amp_map(*F.stats(resp, idx))
    mx, my, ml = (np.round(m[c], 3) for c in ("dot_x", "dot_y", "dot_level"))
    mm = np.zeros((2, F.N, F.N))
    for c in range(len(mx)):
        mm[list(levels).index(ml[c]), list(xs).index(mx[c]), list(ys).index(my[c])] = m["responses"][k, c]
    return dmap, F.amp_map(mm, 0.0)


def _neurons(d):
    return d.get("neurons", d)


def scans_table(out):
    rows = []
    for s in FU_SCANS:
        m, sd = image_statistics(s)
        rows.append(dict(scan=s, image_mean=m, image_std=sd))
    df = pd.DataFrame(rows)
    assert all((T, c) in COLUMNS for c in df.columns)
    df.to_csv(out / "tables" / "mouse_scans.csv", index=False)
    return df


def reopt_images(out, df):
    n = len(df)
    arr = {k: np.full((n, 36, 64), np.nan, np.float32) for k in ("fac_reopt", "sup_reopt")}
    pos = {(s, int(u)): i for i, (s, u) in enumerate(zip(df.scan, df.unit_id))}
    for s in FU_SCANS:
        z = np.load(inputs("mouse", f"reopt_outside_srf_{s}.npz"))
        for k in z.files:
            if k.endswith("_disk"):
                continue
            sc, u = k.rsplit("_u", 1)
            i = pos.get((sc, int(u)))
            if i is not None:
                arr["fac_reopt"][i], arr["sup_reopt"][i] = z[k][3], z[k][6]
    with h5py.File(out / "arrays" / "mouse_reopt_images.h5", "w") as h:
        h.attrs.update(release_version=RELEASE_VERSION, table="tables/mouse_neurons.csv", note="axis 0 = neuron_index of tables/mouse_neurons.csv",
                       image_shape="36 x 64 pixels (height x width), 1 pixel = 124 / 64 = 1.9375 deg")
        for k, v in arr.items():
            d = h.create_dataset(k, data=v, compression="gzip", compression_opts=4)
            d.attrs["description"], d.attrs["units"] = COLUMNS[(T5, k)]["definition"], COLUMNS[(T5, k)]["unit"]
    return {k: int(np.isfinite(v[:, 0, 0]).sum()) for k, v in arr.items()}


def example_group(h, key, parts, df):
    s, u = key.split(":")
    uid = int(u.lstrip("u"))
    i = int(df.index[(df.scan == s) & (df.unit_id == uid)][0])
    g = h.require_group(f"{s}/u{uid}")
    _a(g, "neuron_index", i)
    ds, ev = main_set(s), eval_set(s)
    rec = json.loads(inputs("mouse", ds, "records", f"u{uid}.json").read_text())
    rec_sib = json.loads(inputs("mouse", ev, "records", f"u{uid}.json").read_text())
    # the main and the seed-sibling set hold the same records of these neurons (images, RF, size-tuning gratings): stored once
    a, a_sib = np.load(inputs("mouse", ds, "records", f"u{uid}.npz")), np.load(inputs("mouse", ev, "records", f"u{uid}.npz"))
    assert rec["rf"] == rec_sib["rf"] and rec["size_tuning"] == rec_sib["size_tuning"]
    assert all(np.array_equal(a[k], a_sib[k]) for k in ("mei", "mask", "facilitatory", "suppressive"))
    if "rec" in parts or "gratings" in parts:
        _a(g, "rf_x_px", float(rec["rf"]["x"]))
        _a(g, "rf_y_px", float(rec["rf"]["y"]))
        for c in ("100", "mei"):
            st = rec["size_tuning"][c]
            for k, f in (("ori_rad", "ori"), ("sf_cpd", "sf_cpd"), ("phase_rad", "phase"), ("amplitude", "amplitude")):
                _a(g, f"grating_{c}_{k}", float(st[f]))
    if "dotmaps" in parts:
        d = np.load(inputs("mouse", "invivo_dots", f"{s}.npz"))
        m = np.load(inputs("mouse", "invivo_dots", f"{s}_model_cnn.npz"))
        dmap, mmap = dot_maps(d, m, uid)
        _w(g, "dotmap_vivo", dmap)
        _w(g, "dotmap_model", mmap)
    if "sup_profile" in parts:
        dp = json.loads(inputs("mouse", f"distance_profile_top75_slope_seedsib_sup_{s}.json").read_text())
        sp = np.asarray(dp["fu"]["suppressive/stored"]["per_neuron"]["sibling"]["beyond"][dp["neurons"].index(f"u{uid}")], float)
        assert len(sp) == 21
        _w(g, "sup_kept_sibling", sp)
    if "reopt" in parts:
        z = np.load(inputs("mouse", f"reopt_outside_srf_{s}.npz"))
        e = json.loads(inputs("mouse", f"reopt_outside_srf_{s}.json").read_text())["neurons"][f"{s}:u{uid}"]["seedsib"]
        _w(g, "reopt_images", z[f"{s}_u{uid}"])
        _w(g, "reopt_disk", z[f"{s}_u{uid}_disk"])
        for k in ("fac_original", "fac_reopt", "sup_original", "sup_reopt"):
            _a(g, f"reopt_{k}_pct", float(e[k]))
    if "gratings" in parts:
        fp = _neurons(json.loads(inputs("mouse", ev, "grating_centre_footprint_hull85.json").read_text()))[f"u{uid}"]
        h85 = _neurons(json.loads(inputs("mouse", ev, "mei_grating_surrounds_hull85.json").read_text()))[f"u{uid}"]
        cp = _neurons(json.loads(inputs("mouse", ev, "mei_grating_surrounds_hull85_centrephase.json").read_text()))[f"u{uid}"]
        assert json.loads(inputs("mouse", ev, "mei_grating_surrounds_hull85_centrephase.json").read_text()).get("region") == "hull85"
        assert len(fp["iso"]) >= 1
        _a(g, "grating_footprint_centre_phase_rad", float(fp["centre_phase"]))
        _a(g, "grating_footprint_optimised_pct", float(fp["optimised"]))
        _a(g, "grating_footprint_iso_pct", float(fp["iso"][0]))
        _a(g, "grating_hull85_target_contrast", float(h85["targets"]["matched"]))
        _w(g, "grating_hull85_iso_pct", np.asarray(h85["matched"]["iso"], float))
        _w(g, "grating_hull85_ortho_pct", np.asarray(h85["matched"]["ortho"], float))
        _a(g, "grating_hull85_centre_phase_rad", float(cp["centre_phase"]))
        _a(g, "grating_hull85_iso_centre_phase_pct", float(cp["iso"]))
    if "natural" in parts:
        z = np.load(inputs("mouse", "final_figure_j_examples.npz"))
        info = json.loads(inputs("mouse", "final_figure_j_examples.json").read_text())
        assert info["key"] == f"{s}:u{uid}" and info["outpaint"] == {} and info["outpaint_all"] == []
        for k, src in (("natural_fac", "fac"), ("natural_sup", "sup"), ("natural_images", "natural"), ("natural_region", "outpaint_region"),
                       ("natural_mask", "mask"), ("natural_disk", "disk")):
            _w(g, k, z[src])
        na = info["natural_all"]
        assert na[0]["pool_index"] == info["natural"]["pool_index"] and len(na) == 2
        for k, f in (("pool_index", "pool_index"), ("centre_ratio", "centre_ratio"), ("r_fac", "r_fac"), ("r_sup", "r_sup"), ("mod_pct", "mod")):
            _w(g, f"natural_{k}", np.asarray([q[f] for q in na], np.int64 if f == "pool_index" else float))
        _a(g, "natural_md5", info["natural"]["md5"])
        _a(g, "natural_trained", int(info["natural"]["trained"]))
        _a(g, "natural_fac_reopt_pct", float(info["fac_reopt"]))
        _a(g, "natural_sup_reopt_pct", float(info["sup_reopt"]))
    _a(g, "panel", ", ".join(sorted(parts)))


def export(out, df):
    scans = scans_table(out)
    n_re = reopt_images(out, df)
    with h5py.File(out / "arrays" / "examples.h5", "w") as h:
        h.attrs.update(release_version=RELEASE_VERSION, note="one group per example neuron of Figure 1, <scan>/u<unit_id>; see data_dictionary.csv (table 'examples')",
                       scalar_attributes=json.dumps({k: dict(unit=u, description=d) for k, (u, d) in EX_ATTRS.items()}))
        for key, parts in EXAMPLES.items():
            example_group(h, key, parts, df)
    print(f"examples: {len(EXAMPLES)} example neurons, {len(scans)} scans, re-optimised images {n_re}")
