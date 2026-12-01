"""Release: the macaque side (Fu et al.'s Fig. 4 model of macaque V1; stages O-T, Fig. S1, Fig. 1j).

Called by release/export.py (``export(out, neurons_df)``; the mouse table is not used). Reads the working results through
paths.inputs (set and tag: MACAQUE_DS / MACAQUE_TAG, default the SF-floored set), writes

    tables/macaque_neurons.csv       one row per neuron of the model (252, test correlation > 0.75): status (analysed, exclusions, floor flags),
                                     sizes, SI, grating before / after the SF floor, modulations on both models, specificity
    tables/macaque_null_models.csv   Models A and B of Coen-Cagli et al. on the macaque grid (150 simulated neurons each), Fig. S1d
    tables/macaque_gabor.csv         the Gabor-neuron comparison of Fig. 1j (default run and the Gabor-as-centre run)
    tables/macaque_outpaint.csv      Fig. S1f: the two outpaintings shown per example neuron and the neuron's summaries (from the scores table)
    tables/macaque_outpaint_scores.csv  Fig. S1f: each of Fu et al.'s 120 outpaintings of the two example neurons: pixel similarity, modulation on both models
    tables/macaque_setup.csv         set-wide facts the numbers cite (MEI contrast, candidate search)
    arrays/macaque_images.h5         MEI, mask, surrounds and surround masks of every neuron (axis 0 = neuron_index of macaque_neurons.csv)
    arrays/macaque_size_tuning.h5    size-tuning curves at 100 % and at the MEI's contrast (axis 0 as above)
    arrays/macaque_outpaint.h5       the four outpaintings Fig. S1f shows, as presented (<unit>/<outpaint_idx>)
    arrays/macaque_gabor.h5          the images of Fig. 1j (axis 0 = row of the default run in tables/macaque_gabor.csv)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from columns import check_defined, define, write_h5  # noqa: E402

os.environ.setdefault("MACAQUE_DS", "fu2026_v1_floor_mrf_gsf")
os.environ.setdefault("MACAQUE_TAG", "_floor")
from fu2026_letter_reply.macaque import sets as MS  # noqa: E402
from fu2026_letter_reply.macaque.outpaint import pixel_r, presented  # noqa: E402
from fu2026_letter_reply.paths import data, inputs  # noqa: E402

ST = "stages O-T"
R_ = lambda *p: json.loads(inputs("macaque", *p).read_text())  # noqa: E731
ROLES = (("fu", "shipped", "Fu et al.'s model (the shipped twin)"), ("second", "seedsib", "the second model (seed sibling, five new seeds)"))

# ---- macaque_neurons --------------------------------------------------------------------------------------------------
T = "macaque_neurons"
define(T, "unit", "", "Neuron id of the macaque model (n000-n251; index into the 252 neurons with test correlation > 0.75 of Fu et al.'s Fig. 4 model)", "O")
define(T, "neuron_index", "", "Row position = first axis of arrays/macaque_images.h5 and arrays/macaque_size_tuning.h5", "export")
define(T, "analysed", "", "1 for the 228 neurons of Fig. S1 and the macaque numbers: a finite sRF_high and sRF_low, a good model MRF fit, not excluded", "P", "Methods, Macaque model")
define(T, "has_grating_screen", "", "1 where the neuron has a preferred grating and summation fields in the grating screen (233 neurons)", "P")
define(T, "excluded_floor", "", "1 where the SF-floored grating drives the neuron to less than half of the unfloored one (4 neurons, excluded)", "P", "Methods, Macaque model")
define(T, "floor_drive_vs_unfloored", "", "Response to the floored grating / response to the unfloored grating; empty where the floor changed nothing or the neuron has no field", "P")
define(T, "grating_changed", "", "1 where the SF floor changed the preferred grating's spatial frequency (116 of the 233 neurons with a field)", "P", "Methods, Macaque model")
define(T, "a_candidate_rank", "", "Rank among the 43 candidates of the Fig. S1a example search (empty: not a candidate)", "T", "Fig. S1a")
define(T, "mei_diameter_deg", "deg", "Equal-area diameter of the MEI's mask (z-score 1.5, Fu et al.'s mask)", "O", "Fig. S1b-c")
define(T, "fac_hull85_diameter_deg", "deg", "Equal-area diameter of the MEI with its facilitatory surround: the region holding 85 % of the energy of the surround", "O", "Fig. S1c")
define(T, "sup_hull85_diameter_deg", "deg", "The same for the suppressive surround", "O", "Fig. S1c")
define(T, "mrf_diameter_deg", "deg", "Diameter of the model's minimal response field (sparse-noise dot map at 100 % contrast, Gaussian fit)", "P", "Fig. S1b-c")
define(T, "mrf_good", "", "1 where the MRF fit is good", "P")
define(T, "rf_x_px", "px", "Centre of the MRF fit in the model's 93-px image (x, column)", "P", "Fig. 1j")
define(T, "rf_y_px", "px", "Centre of the MRF fit (y, row)", "P", "Fig. 1j")
define(T, "srf_high_deg", "deg", "Summation field at 100 % contrast (slope rule, 5 % of the range per degree), floored grating", "P", "Fig. S1c")
define(T, "srf_low_deg", "deg", "Summation field at the MEI's contrast (slope rule), floored grating", "P", "Fig. S1c")
define(T, "si_100", "", "Suppression index at 100 % contrast (floored grating)", "P")
define(T, "grating_window_deg", "deg", "Diameter of the MEI window; the grating screen is restricted to this size range", "P")
define(T, "grating_sf_floor_cpd", "cpd", "Lowest spatial frequency allowed (one cycle across the MEI window)", "P", "Methods, Macaque model")
define(T, "mei_orientation_deg", "deg", "Dominant orientation of the MEI", "P")
for tag, tname in (("base", "before the SF floor"), ("floor", "after the SF floor (the set of the letter)")):
    define(T, f"{tag}_grating_sf_cpd", "cpd", f"Spatial frequency of the preferred grating {tname}", "P", "Methods, Macaque model")
    define(T, f"{tag}_grating_ori_deg", "deg", f"Orientation of the preferred grating {tname}", "P")
    define(T, f"{tag}_grating_d_ori_deg", "deg", f"Angle between the preferred grating and the MEI's orientation {tname}", "P", "Fig. S1a")
    define(T, f"{tag}_srf_high_deg", "deg", f"sRF_high {tname}", "P", "Methods, Macaque model")
    define(T, f"{tag}_srf_low_deg", "deg", f"sRF_low {tname}", "P", "Methods, Macaque model")
define(T, "fu_fac_whole_pct", "%", "Modulation of the masked-MEI response by the whole facilitatory surround of Fu et al., Fu et al.'s model (distance-profile run; "
       "agrees with fu_fac_orig_pct to < 0.001)", "P", "Fig. 1j")
define(T, "fu_sup_whole_pct", "%", "The same for the whole suppressive surround (distance-profile run; agrees with fu_sup_orig_pct to < 0.001)", "P", "Fig. S1a")
define(T, "size_tuning_ori_rad", "rad", "Orientation of the size-tuning grating (the floored preferred grating; common.stimuli.grating convention), both contrasts", "P", "Fig. S1a")
define(T, "size_tuning_sf_cpd", "cpd", "Spatial frequency of the size-tuning grating, both contrasts", "P", "Fig. S1a")
define(T, "size_tuning_phase_rad", "rad", "Phase of the size-tuning grating (fixed at the screening phase), both contrasts", "P", "Fig. S1a")
define(T, "size_tuning_amplitude_100", "z", "Amplitude of the size-tuning grating at 100 % contrast (model input units)", "P", "Fig. S1a")
define(T, "size_tuning_amplitude_mei", "z", "Amplitude of the size-tuning grating at the MEI's contrast (model input units)", "P", "Fig. S1a")
for pre, role, rname in ROLES:
    for kind, kname in (("fac", "facilitatory"), ("sup", "suppressive")):
        define(T, f"{pre}_{kind}_orig_pct", "%", f"Modulation of the masked-MEI response by Fu et al.'s {kname} surround, on {rname}", "S", "Methods, Macaque model")
        define(T, f"{pre}_{kind}_blank_pct", "%", f"The {kname} surround blanked (grey) inside sRF_low, on {rname}", "S")
        define(T, f"{pre}_{kind}_reopt_pct", "%", f"The {kname} surround re-optimised beyond sRF_low (grey inside), on {rname}", "S", "Methods, Macaque model; Fig. S1d")
    define(T, f"{pre}_reopt_allowed_frac", "", f"Fraction of the surround region (outside sRF_low) the re-optimisation may use, on {rname}", "S")
    for c, cname in (("fac", "the re-optimised facilitatory surround"), ("sup", "the re-optimised suppressive surround"),
                     ("scrambled", "the facilitatory surround phase-scrambled"), ("other", "another neuron's surround"), ("noise", "1/f noise"),
                     ("natural", "random natural-image content"), ("grating_iso", "an iso-oriented grating"), ("grating_orth", "an orthogonal grating")):
        define(T, f"{pre}_spec_{c}_pct", "%", f"Specificity test: modulation by {cname} of the same contrast in the re-optimised region, on {rname} "
               "(median of 10 draws where random)", "S", "Fig. S1e")
BASE_COLS = None


def neurons():
    sib, shp = R_("reopt_outside_srf_macaque_floor_seedsib.json")["neurons"], R_("reopt_outside_srf_macaque_floor.json")["neurons"]
    spec = R_("reopt_specificity_macaque_floor.json")["neurons"]
    var = R_("test_grating_screen_variants.json")["neurons"]
    dp = R_("distance_profile_macaque_slope_floor.json")
    en = R_(f"{MS.DS}/energy_sizes.json")["neurons"]
    ex = R_(f"{MS.DS}/excluded.json")["neurons"]
    cand = {u: int(k) for k, u in R_("supp_a_candidates_floor.json")["candidates"].items()}
    units = sorted(p.stem for p in MS.ds_path("records").glob("n*.json"))
    dpi = {u: i for i, u in enumerate(dp["neurons"])}
    rows = []
    for i, u in enumerate(units):
        rec = json.loads(MS.ds_path("records", f"{u}.json").read_text())
        assert rec["index"] == int(u[1:])
        m = rec["mrf"]["100"]
        r = dict(unit=u, neuron_index=i, has_grating_screen=int(u in var), excluded_floor=int(u in ex), a_candidate_rank=cand.get(u),
                 floor_drive_vs_unfloored=ex[u]["drive_vs_unfloored"] if u in ex else None,
                 mrf_diameter_deg=m["diameter_deg"], mrf_good=int(bool(m.get("good"))), rf_x_px=m["x"], rf_y_px=m["y"])
        if u in en:
            r.update(mei_diameter_deg=en[u]["mei_z"], fac_hull85_diameter_deg=en[u]["facilitatory_hull85"], sup_hull85_diameter_deg=en[u]["suppressive_hull85"])
        if u in dpi:
            k = dpi[u]
            r.update(si_100=dp["si100"][k], srf_high_deg=dp["srf_high"][k], srf_low_deg=dp["srf_low"][k],
                     fu_fac_whole_pct=dp["per_neuron"]["facilitatory"]["beyond"][k][0], fu_sup_whole_pct=dp["per_neuron"]["suppressive"]["beyond"][k][0])
        if "size_tuning" in rec:
            st = rec["size_tuning"]
            assert all(st["100"][q] == st["mei"][q] for q in ("ori", "sf_cpd", "phase")), u  # one grating, two contrasts
            r.update(size_tuning_ori_rad=st["100"]["ori"], size_tuning_sf_cpd=st["100"]["sf_cpd"], size_tuning_phase_rad=st["100"]["phase"],
                     size_tuning_amplitude_100=st["100"]["amplitude"], size_tuning_amplitude_mei=st["mei"]["amplitude"])
        if u in var:
            v = var[u]
            r.update(grating_window_deg=v["window_deg"], grating_sf_floor_cpd=v["sf_floor"], mei_orientation_deg=v["mei_ori"])
            for tag in ("base", "floor"):
                r.update({f"{tag}_grating_sf_cpd": v[tag]["sf"], f"{tag}_grating_ori_deg": v[tag]["ori"], f"{tag}_grating_d_ori_deg": v[tag]["d_ori"],
                          f"{tag}_srf_high_deg": v[tag]["hi"], f"{tag}_srf_low_deg": v[tag]["lo"]})
            r["grating_changed"] = int(abs(v["base"]["sf"] - v["floor"]["sf"]) > 1e-9)
        for pre, role, _ in ROLES:
            src = (sib if role == "seedsib" else shp).get(u)
            if src:
                g = src[role]
                for kind in ("fac", "sup"):
                    r.update({f"{pre}_{kind}_orig_pct": g[f"{kind}_original"], f"{pre}_{kind}_blank_pct": g[f"{kind}_blanked"],
                              f"{pre}_{kind}_reopt_pct": g[f"{kind}_reopt"]})
                r[f"{pre}_reopt_allowed_frac"] = src["allowed_frac"]
            if u in spec:
                s = spec[u][role]
                r.update({f"{pre}_spec_{c}_pct": s[{"fac": "facilitatory", "sup": "suppressive"}.get(c, c)] for c in
                          ("fac", "sup", "scrambled", "other", "noise", "natural", "grating_iso", "grating_orth")})
        rows.append(r)
    df = pd.DataFrame(rows)
    df["analysed"] = (df.mrf_good.eq(1) & np.isfinite(df.srf_high_deg) & np.isfinite(df.srf_low_deg) & df.excluded_floor.eq(0)).astype(int)
    assert int(df.analysed.sum()) == len(sib) == 228 and set(df.unit[df.analysed == 1]) == set(sib), "analysed set differs from the re-optimisation set"
    assert (df.has_grating_screen.sum(), df.grating_changed.sum(), df.excluded_floor.sum()) == (233, 116, 4)
    cols = ["unit", "neuron_index", "analysed", "has_grating_screen", "excluded_floor", "floor_drive_vs_unfloored", "grating_changed", "a_candidate_rank",
            "mei_diameter_deg", "fac_hull85_diameter_deg", "sup_hull85_diameter_deg", "mrf_diameter_deg", "mrf_good", "rf_x_px", "rf_y_px", "srf_high_deg",
            "srf_low_deg", "si_100", "grating_window_deg", "grating_sf_floor_cpd", "mei_orientation_deg"]
    cols += [f"{t}_{c}" for t in ("base", "floor") for c in ("grating_sf_cpd", "grating_ori_deg", "grating_d_ori_deg", "srf_high_deg", "srf_low_deg")]
    cols += ["size_tuning_ori_rad", "size_tuning_sf_cpd", "size_tuning_phase_rad", "size_tuning_amplitude_100", "size_tuning_amplitude_mei"]
    cols += ["fu_fac_whole_pct", "fu_sup_whole_pct"] + [f"{p}_{k}" for p, _, _ in ROLES for k in
                                    ["fac_orig_pct", "fac_blank_pct", "fac_reopt_pct", "sup_orig_pct", "sup_blank_pct", "sup_reopt_pct", "reopt_allowed_frac"]
                                    + [f"spec_{c}_pct" for c in ("fac", "sup", "scrambled", "other", "noise", "natural", "grating_iso", "grating_orth")]]
    df = df[cols]
    check_defined(T, df)
    # the grating screen's stored summary must follow from the per-neuron columns (numbers.py recomputes it from them)
    sm = R_("test_grating_screen_variants.json")["summary"]
    d = df[df.has_grating_screen == 1]
    for tag in ("base", "floor"):
        assert np.isclose(d[f"{tag}_srf_high_deg"].median(), sm[tag]["hi_median"], rtol=0, atol=1e-12), tag
        assert np.isclose(d[f"{tag}_srf_low_deg"].median(), sm[tag]["lo_median"], rtol=0, atol=1e-12), tag
        assert np.isclose((d[f"{tag}_srf_low_deg"] < d[f"{tag}_srf_high_deg"]).mean(), sm[tag]["share_lo_below_hi"], rtol=0, atol=1e-12), tag
    assert np.isclose((d.base_grating_sf_cpd <= 0.74).mean(), sm["base"]["share_sf_le_074"], rtol=0, atol=1e-12)
    return df, units


# ---- macaque_null_models ----------------------------------------------------------------------------------------------
TN = "macaque_null_models"
define(TN, "model", "", "A = linear-nonlinear Gabor neuron, B = A with divisive normalisation (Coen-Cagli et al.'s models, on the macaque grid)", "Q", "Fig. S1d")
define(TN, "sim_neuron", "", "Index of the simulated neuron (150 per model)", "Q")
define(TN, "srf_low_deg", "deg", "sRF_low of the simulated neuron's twin, slope rule (5 % of the range per degree)", "Q")
for kind, kname in (("fac", "facilitatory"), ("sup", "suppressive")):
    for w, wname in (("original", "Fu et al.'s recipe"), ("reopt", "re-optimised beyond sRF_low")):
        for who, wh in (("twin", "the twin"), ("truth", "the simulated neuron (ground truth)")):
            define(TN, f"{kind}_{w}_{who}_pct", "%", f"Modulation of the masked-MEI response by the {kname} surround ({wname}), on {wh}", "Q", "Fig. S1d")


def null_models():
    rows = []
    for tag, lab in (("model_a", "A"), ("model_b", "B")):
        d = json.loads(inputs("null_macaque", tag, "reopt_slope.json").read_text())
        assert d["n"] == len(d["neurons"]) == 150
        for k, v in d["neurons"].items():
            r = dict(model=lab, sim_neuron=int(k), srf_low_deg=v["srf_low"])
            r.update({f"{kd}_{w}_{who}_pct": v[f"{kd}_{w}_{who}"] for kd in ("fac", "sup") for w in ("original", "reopt") for who in ("twin", "truth")})
            rows.append(r)
    df = pd.DataFrame(rows)
    check_defined(TN, df)
    return df


# ---- macaque_gabor ---------------------------------------------------------------------------------------------------
TG = "macaque_gabor"
GAB = (("run", "", "Run: `default` = Gabor and macaque neuron share the envelope balance, `gaborcentre` = the surround re-optimised around the Gabor itself "
        "(the letter's Gabor-neuron numbers mix the two; docs/numbers.md)", "T", "Fig. 1j"),
       ("unit", "", "Macaque neuron the Gabor was fitted to", "T", "Fig. 1j"),
       ("fit_r", "r", "Correlation between the fitted Gabor and the MEI", "T", "Fig. 1j; main text"),
       ("fit_r_in_mask", "r", "The same inside the MEI's mask", "T"),
       ("centre_drive", "", "Response of the Gabor neuron to the Gabor (its centre), model units", "T"),
       ("gabor_drive_fac_own_pct", "%", "Change of the Gabor neuron's drive by the facilitatory surround optimised for it", "T", "Fig. 1j"),
       ("gabor_drive_fac_model_surround_pct", "%", "Change of the Gabor neuron's drive by the macaque neuron's own facilitatory surround", "T", "Fig. 1j"),
       ("gabor_response_fac_own_pct", "%", "Change of the Gabor neuron's response by its own optimised surround", "T", "Fig. 1j"),
       ("off_share_gabor_surround", "", "Share of the Gabor neuron's surround energy at orientations > 45 deg from the MEI's", "T", "Fig. 1j"),
       ("off_share_model_surround", "", "The same for the macaque neuron's facilitatory surround", "T", "Fig. 1j"),
       ("surround_pattern_r", "r", "Correlation between the two surrounds", "T"),
       ("model_fac_whole_pct", "%", "Change of the macaque neuron's response by its own whole facilitatory surround", "T", "Fig. 1j legend"),
       ("srf_low_deg", "deg", "sRF_low of the macaque neuron", "T"), ("srf_high_deg", "deg", "sRF_high of the macaque neuron", "T"),
       ("model_response_fac_own_pct", "%", "Change of the macaque neuron's response by its own facilitatory surround (re-evaluation)", "T"),
       ("model_response_fac_gabor_surround_pct", "%", "Change of the macaque neuron's response by the Gabor's optimised surround", "T", "Fig. 1j"),
       ("gabor_x0_px", "px", "Gabor fit: centre x", "T"), ("gabor_y0_px", "px", "Gabor fit: centre y", "T"),
       ("gabor_sd_carrier_px", "px", "Gabor fit: SD of the envelope along the carrier", "T"), ("gabor_sd_bars_px", "px", "Gabor fit: SD across the bars", "T"),
       ("gabor_carrier_deg", "deg", "Gabor fit: carrier orientation", "T"), ("gabor_sf_cpd", "cpd", "Gabor fit: spatial frequency", "T"),
       ("gabor_phase", "rad", "Gabor fit: phase", "T"))
for g in GAB:
    define(TG, *g)
GAB_KEYS = ["fit_r", "fit_r_in_mask", "centre_drive", "gabor_drive_fac_own_pct", "gabor_drive_fac_model_surround_pct", "gabor_response_fac_own_pct",
            "off_share_gabor_surround", "off_share_model_surround", "surround_pattern_r", "model_fac_whole_pct", "model_response_fac_own_pct",
            "model_response_fac_gabor_surround_pct"]
GAB_FIT = dict(gabor_x0_px="x0", gabor_y0_px="y0", gabor_sd_carrier_px="sd_carrier_px", gabor_sd_bars_px="sd_bars_px", gabor_carrier_deg="carrier_deg",
               gabor_sf_cpd="sf_cpd", gabor_phase="phase")


def gabor():
    rows = []
    for run, f in (("default", "k_gabor_comparison.json"), ("gaborcentre", "k_gabor_comparison_gaborcentre.json")):
        for u, v in R_(f).items():
            if u.startswith("_"):
                continue
            r = dict(run=run, unit=u, **{k: v[k] for k in GAB_KEYS}, srf_low_deg=v["srf_low"], srf_high_deg=v["srf_high"])
            r.update({k: v["gabor"][j] for k, j in GAB_FIT.items()})
            rows.append(r)
    df = pd.DataFrame(rows)
    check_defined(TG, df)
    return df[[g[0] for g in GAB]]


# ---- macaque_outpaint, macaque_outpaint_scores, arrays/macaque_outpaint.h5 ------------------------------------------------
F_UNITS, N_SHOWN = ("n003", "n342"), 2  # the neurons of Fig. S1f and the outpaintings shown per neuron
TOS = "macaque_outpaint_scores"
define(TOS, "unit", "", "Example neuron of Fig. S1f", "T", "Fig. S1f")
define(TOS, "outpaint_idx", "", "Index (0-119) of the outpainting among Fu et al.'s 120 of this neuron (their two published sets, 60 each, in that order)", "T")
define(TOS, "pixel_r", "r", "Pixel correlation between the presented outpainting and the neuron's facilitatory surround (both minus the masked MEI; weighted by "
       "the facilitatory composite's 85 % energy hull outside the MEI mask; macaque.outpaint.pixel_r)", "T", "Fig. S1f")
define(TOS, "fu_pct", "%", "Modulation of the masked-MEI response by the presented outpainting, on Fu et al.'s model", "T", "Fig. S1f")
define(TOS, "second_pct", "%", "The same on the second model", "T", "Fig. S1f")
TO = "macaque_outpaint"
define(TO, "unit", "", "Example neuron of Fig. S1f", "T", "Fig. S1f")
define(TO, "order", "", "Position of the outpainting among the two shown (most similar to the facilitatory surround in pixel space first)", "T")
define(TO, "outpaint_idx", "", "Index (0-119) of the outpainting among Fu et al.'s 120 (their two published sets, 60 each); image: arrays/macaque_outpaint.h5", "T")
define(TO, "pixel_r", "r", "Pixel correlation (weighted by the surround's energy) between the outpainting and the neuron's facilitatory surround", "T", "Fig. S1f")
define(TO, "same_on_retrained_pct", "%", "Modulation of the neuron's response by this outpainting's surround, on the second model", "T", "Fig. S1f")
define(TO, "best_shipped_pct", "%", "The same on Fu et al.'s model", "T")
define(TO, "pixel_r_median_all120", "r", "Median of pixel_r over all 120 outpaintings of this neuron", "T", "Fig. S1f legend")
define(TO, "fac_shipped_pct", "%", "Modulation by the neuron's own facilitatory surround, Fu et al.'s model (evaluated with the outpaintings)", "T")
define(TO, "fac_second_pct", "%", "The same on the second model", "T")
TOA = "macaque_outpaint_images"


def define_outpaint_images(shown):
    """One dictionary row per image written (the shown outpaintings; their indices follow from the scores table)."""
    for u, i in zip(shown.unit, shown.outpaint_idx):
        define(TOA, f"{u}/{i}", "z", f"Outpainting {i} of Fu et al. for neuron {u} as Fig. S1f presents it: masked MEI inside the MEI mask, the outpainting "
               "outside it (facilitatory composite's 85 % energy hull, contrast matched to the composite), 93 x 93 px, float64", "T", "Fig. S1f")
F_SCORES = "supp_f_candidates_merged_20261130.json"  # modulation of every outpainting on both models (analysis/6_macaque/merge_supp_f_scores.py)


def outpaint_scores():
    """The 240 rows of macaque_outpaint_scores and {unit: [120 presented images]}: Fu et al.'s outpaintings of the two neurons
    (data/fu_original/outpaint_full_*.npz), presented and compared with the facilitatory surround as Fig. S1f does."""
    sc = R_(F_SCORES)["neurons"]
    zo = [np.load(data("fu_original", f"outpaint_full_{h}.npz")) for h in ("2c8602f3", "e99d7726")]
    rows, ims = [], {}
    for u in F_UNITS:
        a = np.load(MS.ds_path("records", f"{u}.npz"))
        ops = np.concatenate([z["image"][z["unit"] == int(u[1:])] for z in zo])
        ims[u] = presented(ops, a["mei"], a["mask"], a["facilitatory"])
        rs = pixel_r(ims[u], a["mei"], a["mask"], a["facilitatory"])
        fu, sec = sc[u]["shipped"]["outpaint"], sc[u]["seedsib"]["outpaint"]
        assert len(ops) == len(fu) == len(sec) == 120, u
        rows += [dict(unit=u, outpaint_idx=i, pixel_r=float(rs[i]), fu_pct=fu[i], second_pct=sec[i]) for i in range(120)]
    df = pd.DataFrame(rows)
    check_defined(TOS, df)
    return df, ims


def outpaint(scores):
    """macaque_outpaint (4 rows) from the scores table: per neuron the N_SHOWN outpaintings with the highest pixel_r."""
    sc = R_(F_SCORES)["neurons"]
    rows = []
    for u in F_UNITS:
        s = scores[scores.unit == u].sort_values("outpaint_idx")
        rs = s.pixel_r.to_numpy()
        for k, i in enumerate(int(i) for i in np.argsort(-rs)[:N_SHOWN]):
            rows.append(dict(unit=u, order=k, outpaint_idx=i, pixel_r=rs[i], same_on_retrained_pct=s.second_pct.iloc[i], best_shipped_pct=s.fu_pct.iloc[i],
                             pixel_r_median_all120=float(np.median(rs)), fac_shipped_pct=sc[u]["shipped"]["fac"], fac_second_pct=sc[u]["seedsib"]["fac"]))
    df = pd.DataFrame(rows)
    check_defined(TO, df)
    return df


# ---- macaque_setup -----------------------------------------------------------------------------------------------------
TS = "macaque_setup"
define(TS, "key", "", "Name of the set-wide quantity", "O")
define(TS, "value", "", "Value", "O")
define(TS, "definition", "", "Meaning", "O")


def setup():
    mc = R_(f"{MS.DS}/mei_contrast.json")
    c = R_("supp_a_candidates_floor.json")
    rows = [("n_neurons", mc["n"], "neurons of the model (test correlation > 0.75)"),
            ("mei_michelson_median", mc["michelson"], "median Michelson contrast of the MEIs (the contrast of the sizes at the MEI's contrast)"),
            ("mei_rms_median", mc["rms_median"], "median RMS contrast of the MEIs (model input units)"),
            ("mei_amplitude", mc["amplitude"], "amplitude of the median-contrast grating (model input units)"),
            ("a_n_eligible", c["n_eligible"], "neurons eligible for the Fig. S1a candidate search before the sRF_high / orientation / facilitation criteria"),
            ("set", MS.DS, "dataset of the results (slope-rule sizes, SF-floored gratings)")]
    df = pd.DataFrame(rows, columns=["key", "value", "definition"])
    check_defined(TS, df)
    return df


# ---- arrays -----------------------------------------------------------------------------------------------------------
TI, TC, TA = "macaque_images", "macaque_size_tuning", "macaque_gabor_images"
IMG = dict(mei="mei", mask="mask", fac_surround="facilitatory", sup_surround="suppressive", fac_mask="facilitatory_composite_mask",
           sup_mask="suppressive_composite_mask")
define(TI, "mei", "z", "MEI (model input units: z-scored, grey = 0), 93 x 93 px", "O", "Fig. 1j, S1a")
define(TI, "mask", "", "Mask of the MEI (Fu et al.'s mask, z-score 1.5)", "O")
define(TI, "fac_surround", "z", "Facilitatory surround of Fu et al., optimised on Fu et al.'s model (the surround image alone, grey inside the mask)", "O", "Fig. 1j")
define(TI, "sup_surround", "z", "Suppressive surround of Fu et al.", "O")
define(TI, "fac_mask", "", "Composite mask of the facilitatory surround", "O")
define(TI, "sup_mask", "", "Composite mask of the suppressive surround", "O")
define(TI, "dot_map_100", "", "Model MRF: sparse-noise dot map at 100 % contrast (response per dot position, the map the MRF fit is made on), 93 x 93 px, float64 "
       "(NaN where a neuron has none)", "P", "Fig. S1a")
define(TC, "radii_deg", "deg", "Radii of the size-tuning disks", "P")
define(TC, "curve_100", "", "Size tuning of the floored grating at 100 % contrast (model response, mean over phases)", "P", "Fig. S1a")
define(TC, "curve_mei", "", "Size tuning at the MEI's contrast", "P", "Fig. S1a")
for k, d in (("mei", "MEI"), ("mask", "MEI mask"), ("facilitatory", "Fu et al.'s facilitatory surround of the neuron"),
             ("gabor", "the fitted Gabor"), ("gabor_facilitatory", "the facilitatory surround optimised for the fitted Gabor (default run)")):
    define(TA, k, "z", f"{d}, 93 x 93 px, one row per neuron of the default run of tables/macaque_gabor.csv", "T", "Fig. 1j")
define(TA, "gabor_gaborcentre", "z", "The fitted Gabor of the Gabor-as-centre run (rows of the default run; NaN where that run has no neuron)", "T", "Fig. 1j")
define(TA, "gabor_facilitatory_gaborcentre", "z", "The facilitatory surround optimised around the Gabor itself (Gabor-as-centre run; NaN where that run has no neuron): Model A's surround in Fig. 1j",
       "T", "Fig. 1j")


def arrays(out, df, units, gab):
    n = len(units)
    A = {k: np.zeros((n, 93, 93), np.float32) for k in IMG}
    A["dot_map_100"] = np.full((n, 93, 93), np.nan, np.float64)
    C = dict(radii_deg=None, curve_100=np.full((n, 41), np.nan, np.float32), curve_mei=np.full((n, 41), np.nan, np.float32))
    for i, u in enumerate(units):
        a = np.load(MS.ds_path("records", f"{u}.npz"))
        for k, v in IMG.items():
            A[k][i] = a[v]
        if "dot_map_100" in a.files:
            assert a["dot_map_100"].dtype == np.float64
            A["dot_map_100"][i] = a["dot_map_100"]
        if "radii_deg" not in a.files:  # neurons without a grating screen have no size-tuning curve (rows stay NaN)
            continue
        for k in ("curve_100", "curve_mei"):
            C[k][i] = a[k]
        r = np.asarray(a["radii_deg"], float)
        if C["radii_deg"] is None:
            C["radii_deg"] = r
        assert np.array_equal(C["radii_deg"], r)
    common = dict(table="tables/macaque_neurons.csv", note="axis 0 = neuron_index of tables/macaque_neurons.csv", image_px="93 x 93 pixels, 2.67 deg / 93 per pixel")
    write_h5(out / "arrays" / "macaque_images.h5", A, common, "", TI)
    write_h5(out / "arrays" / "macaque_size_tuning.h5", C, common, "", TC)
    gz = np.load(inputs("macaque", "k_gabor_comparison.npz"))
    gd = gab[gab.run == "default"]
    G = {k: np.stack([gz[f"{u}/{k}"] for u in gd.unit]).astype(np.float64) for k in ("mei", "mask", "facilitatory", "gabor", "gabor_facilitatory")}
    gc = np.load(inputs("macaque", "k_gabor_comparison_gaborcentre.npz"))
    gcd = gab[gab.run == "gaborcentre"]
    for k in ("gabor", "gabor_facilitatory"):  # the Gabor-as-centre run (Fig. 1j right column); its units are a subset of the default run's
        G[f"{k}_gaborcentre"] = np.full((len(gd), 93, 93), np.nan)
        for u in gcd.unit:
            G[f"{k}_gaborcentre"][list(gd.unit).index(u)] = gc[f"{u}/{k}"]
    write_h5(out / "arrays" / "macaque_gabor.h5", G, dict(table="tables/macaque_gabor.csv", note="axis 0 = rows of the default run of tables/macaque_gabor.csv"),
             "", TA)


def export(out, neurons_df=None):
    t = out / "tables"
    df, units = neurons()
    df.to_csv(t / "macaque_neurons.csv", index=False)
    null_models().to_csv(t / "macaque_null_models.csv", index=False)
    gab = gabor()
    gab.to_csv(t / "macaque_gabor.csv", index=False)
    scores, ims = outpaint_scores()
    scores.to_csv(t / "macaque_outpaint_scores.csv", index=False)
    shown = outpaint(scores)
    shown.to_csv(t / "macaque_outpaint.csv", index=False)
    define_outpaint_images(shown)
    write_h5(out / "arrays" / "macaque_outpaint.h5", {f"{u}/{i}": ims[u][i] for u, i in zip(shown.unit, shown.outpaint_idx)},
             dict(table="tables/macaque_outpaint.csv", note="dataset <unit>/<outpaint_idx> = row of tables/macaque_outpaint.csv"), "", TOA)
    setup().to_csv(t / "macaque_setup.csv", index=False)
    arrays(out, df, units, gab)
    print(f"macaque: {len(df)} neurons ({int(df.analysed.sum())} analysed)")


def main():
    """Add the macaque tables / arrays to an existing release folder (and its data_dictionary.csv rows), leaving the mouse files untouched."""
    import argparse
    from columns import COLUMNS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", type=Path, required=True)
    a = ap.parse_args()
    for sub in ("tables", "arrays"):
        (a.release / sub).mkdir(exist_ok=True)
    export(a.release)
    dd = pd.read_csv(a.release / "data_dictionary.csv", keep_default_na=False)
    new = pd.DataFrame([v for (t, _), v in COLUMNS.items() if t.startswith("macaque")])
    pd.concat([dd[~dd.table.str.startswith("macaque")], new], ignore_index=True).to_csv(a.release / "data_dictionary.csv", index=False)
    print(f"data_dictionary.csv: {len(new)} macaque rows", file=sys.stderr)


if __name__ == "__main__":
    main()
