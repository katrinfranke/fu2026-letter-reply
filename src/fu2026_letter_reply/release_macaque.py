"""Readers of the macaque part of the data release (tables/macaque_*.csv, arrays/macaque_*.h5; definitions in release/export_macaque.py).

Nothing here reads the working results. ``panel_stats`` recomputes the statistics Fig. S1 records in figS1.json (b-f) from the tables, with the
same formulas as figures/figS1.py, so the macaque numbers (numbers.py) need the release only.
"""
from functools import lru_cache

import numpy as np

from fu2026_letter_reply.release import array, table

ROLE = {"fu": "shipped", "second": "seedsib"}


def neurons():
    """tables/macaque_neurons.csv (252 rows; row = neuron_index)."""
    return table("macaque_neurons")


def analysed():
    """The 228 neurons of Fig. S1 (rows of ``neurons`` with analysed == 1), in unit order."""
    n = neurons()
    return n[n.analysed == 1].reset_index(drop=True)


@lru_cache(maxsize=None)
def gabor(run="default"):
    """{unit: row as dict} of tables/macaque_gabor.csv for one run ('default' or 'gaborcentre')."""
    g = table("macaque_gabor")
    g = g[g.run == run]
    return {r["unit"]: r for r in g.to_dict("records")}


@lru_cache(maxsize=None)
def setup():
    """{key: value} of tables/macaque_setup.csv (numbers as floats where they parse)."""
    out = {}
    for k, v in zip(*(table("macaque_setup")[c] for c in ("key", "value"))):
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v
    return out


def image(key, unit):
    """arrays/macaque_images.h5[key] of one neuron."""
    return array("macaque_images", key)[int(neurons().set_index("unit").neuron_index[unit])]


def gabor_image(key, unit, run="default"):
    """arrays/macaque_gabor.h5[key] of one neuron (rows follow the default run of tables/macaque_gabor.csv)."""
    g = table("macaque_gabor")
    units = list(g[g.run == "default"].unit)
    return array("macaque_gabor", key if run == "default" or key == "mei" else f"{key}_{run}")[units.index(unit)]


def _stat(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return dict(n=int(len(v)), median=float(np.percentile(v, 50)), share_pos=float(np.mean(v > 0)))


@lru_cache(maxsize=None)
def panel_stats():
    """The values of figS1.json that the numbers cite: n_neurons, b, c[key].median, d (Retrained model + null_models), e, f."""
    a = analysed()
    c = {k: _stat(a[col]) for k, col in (("mrf", "mrf_diameter_deg"), ("mei", "mei_diameter_deg"), ("hi", "srf_high_deg"), ("lo", "srf_low_deg"),
                                         ("sup", "sup_hull85_diameter_deg"), ("fac", "fac_hull85_diameter_deg"))}
    mei_r, hi_r = a.mei_diameter_deg / a.mrf_diameter_deg, a.srf_high_deg / a.mrf_diameter_deg
    b = dict(mei_over_mrf=dict(median=float(10 ** np.percentile(np.log10(mei_r), 50))),
             srf_high_over_mrf=dict(median=float(10 ** np.percentile(np.log10(hi_r), 50))),
             mei_over_srf_high=float(np.median(mei_r / hi_r)))
    d = {k: _stat(a[f"second_{k.split('_')[0]}_{'orig' if k.endswith('original') else 'reopt'}_pct"])
         for k in ("fac_original", "fac_reopt", "sup_original", "sup_reopt")}
    nm = {}
    for m in ("A", "B"):
        t = table("macaque_null_models")
        t = t[t.model == m]
        nm[f"Model {m}"] = dict({k: float(np.median(t[f"{k}_truth_pct"])) for k in
                                 ("fac_original", "fac_reopt", "sup_original", "sup_reopt")}, n=int(len(t)))
    conds = ("fac", "scrambled", "natural", "grating_iso", "grating_orth", "sup")
    e = {({"fac": "facilitatory", "sup": "suppressive"}.get(k, k)): _stat(a[f"second_spec_{k}_pct"]) for k in conds}
    e["share_fac_above"] = {({"sup": "suppressive"}.get(k, k)): float(np.mean(a.second_spec_fac_pct > a[f"second_spec_{k}_pct"])) for k in conds[1:]}
    o = table("macaque_outpaint")
    f = {u: dict(pixel_r=list(g.sort_values("order").pixel_r), pixel_r_median=float(g.pixel_r_median_all120.iloc[0])) for u, g in o.groupby("unit")}
    return dict(n_neurons=int(len(a)), b=b, c=c, d=dict({"Retrained model": d}, null_models=nm), e=dict({"Retrained model": e}), f=f)


# ---- Fig. S1 ----------------------------------------------------------------------------------------------------------
# The loaders of figures/figS1.py: each returns the structure the figure's drawing code indexes (the stage outputs' layout),
# built from the tables and arrays.


@lru_cache(maxsize=None)
def per_neuron():
    """{unit: dict(si, lo, hi, fac_whole, sup_whole, mei, fac, sup)} for the neurons with sizes (finite si_100; 232), in unit order:
    SI, sRF_low / sRF_high, whole-surround modulation on Fu et al.'s model, MEI and hull diameters."""
    n = neurons()
    n = n[n.si_100.notna()]
    return {r["unit"]: dict(si=r["si_100"], lo=r["srf_low_deg"], hi=r["srf_high_deg"], fac_whole=r["fu_fac_whole_pct"], sup_whole=r["fu_sup_whole_pct"],
                            mei=r["mei_diameter_deg"], fac=r["fac_hull85_diameter_deg"], sup=r["sup_hull85_diameter_deg"]) for r in n.to_dict("records")}


def record(unit):
    """The per-neuron facts Fig. S1 reads: rf (MRF centre, px), mrf['100'] (diameter_deg, good), size_tuning[c] (amplitude, ori, sf_cpd,
    phase of the size-tuning grating; c = '100' or 'mei', where the neuron has one)."""
    r = neurons().set_index("unit").loc[unit]
    out = dict(rf=dict(x=float(r.rf_x_px), y=float(r.rf_y_px)), mrf={"100": dict(diameter_deg=float(r.mrf_diameter_deg), good=bool(r.mrf_good))})
    if np.isfinite(r.size_tuning_sf_cpd):
        out["size_tuning"] = {c: dict(amplitude=float(r[f"size_tuning_amplitude_{c}"]), ori=float(r.size_tuning_ori_rad), sf_cpd=float(r.size_tuning_sf_cpd),
                                      phase=float(r.size_tuning_phase_rad)) for c in ("100", "mei")}
    return out


def record_arrays(unit):
    """{name: array} of one neuron as the stage records name them: mei, mask, facilitatory, suppressive, dot_map_100 (arrays/macaque_images.h5),
    radii_deg, curve_100, curve_mei (arrays/macaque_size_tuning.h5)."""
    out = {k: image(key, unit) for k, key in (("mei", "mei"), ("mask", "mask"), ("facilitatory", "fac_surround"), ("suppressive", "sup_surround"),
                                             ("dot_map_100", "dot_map_100"))}
    i = int(neurons().set_index("unit").neuron_index[unit])
    out.update(radii_deg=array("macaque_size_tuning", "radii_deg"), curve_100=array("macaque_size_tuning", "curve_100")[i],
               curve_mei=array("macaque_size_tuning", "curve_mei")[i])
    return out


def excluded():
    """Units excluded by the SF floor, sorted."""
    n = neurons()
    return sorted(n.unit[n.excluded_floor == 1])


def second_model():
    """{unit: {'seedsib': {fac,sup}_{original,reopt}}} of the 228 analysed neurons on the second model (Fig. S1a, d, f)."""
    return {r["unit"]: {ROLE["second"]: {f"{k}_{w}": r[f"second_{k}_{'orig' if w == 'original' else 'reopt'}_pct"]
                                         for k in ("fac", "sup") for w in ("original", "reopt")}} for r in analysed().to_dict("records")}


def specificity():
    """{unit: {'seedsib': {facilitatory, suppressive, scrambled, natural, grating_iso, grating_orth, other, noise}}} on the second model (Fig. S1e)."""
    cs = ("fac", "sup", "scrambled", "other", "noise", "natural", "grating_iso", "grating_orth")
    return {r["unit"]: {ROLE["second"]: {({"fac": "facilitatory", "sup": "suppressive"}.get(c, c)): r[f"second_spec_{c}_pct"] for c in cs}}
            for r in analysed().to_dict("records")}


def null_model_neurons():
    """{'model_a' / 'model_b': {sim_neuron: {<kind>_<original|reopt>_<twin|truth>: %}}} (tables/macaque_null_models.csv; Fig. S1d)."""
    t = table("macaque_null_models")
    cols = [c for c in t.columns if c.endswith("_pct")]
    return {f"model_{m.lower()}": {int(r["sim_neuron"]): {c[:-4]: r[c] for c in cols} for r in g.to_dict("records")} for m, g in t.groupby("model")}


def outpaint_scores(unit):
    """tables/macaque_outpaint_scores.csv rows of one neuron, in outpainting order (outpaint_idx 0-119)."""
    s = table("macaque_outpaint_scores")
    s = s[s.unit == unit].sort_values("outpaint_idx").reset_index(drop=True)
    assert (s.outpaint_idx.to_numpy() == np.arange(len(s))).all()
    return s


def outpaint_image(unit, idx):
    """arrays/macaque_outpaint.h5[<unit>/<idx>]: an outpainting Fig. S1f shows, as presented (float64); only the shown ones are released."""
    return array("macaque_outpaint", f"{unit}/{int(idx)}")


def outpaint_shown(unit):
    """tables/macaque_outpaint.csv rows of one neuron (the outpaintings shown, in order)."""
    o = table("macaque_outpaint")
    return o[o.unit == unit].sort_values("order").reset_index(drop=True)
