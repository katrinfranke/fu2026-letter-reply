"""Per-neuron summation fields under the rules of the reply, cached in summation_rule.json.

Main text: the slope rule for every neuron (common.size_tuning.slope_field: the measured curve,
smoothed, first size after the steepest rise where the slope < 0.1% of the range per degree in the mouse, 5% in
the macaque; size_tuning.SLOPE_RATES), at MEI contrast
("slope", sRF_low) and at 100% ("slope100", sRF_high). Supplementary: the hybrid rule (the fitted peak of the
MEI-contrast curve where the 100% curve shows clear surround suppression, SI >= HYBRID_SI, the 95% point
otherwise), the fitted peak and the fitted 95% point.

``dataset_rule`` computes them from a dataset's records and size_comparison.json; the scripts that need a
per-neuron disk read them from there.
"""
import numpy as np

from fu2026_letter_reply.common.size_tuning import HYBRID_SI, SLOPE_SIGMA, hybrid_rule, slope_field, slope_kwargs, suppression_index

FILE = "summation_rule.json"


def dataset_rule(ds, geometry, refresh=False):
    """{neuron id: dict(si100, simei, fit95, fitpeak, hybrid, rule, slope, slope100, slope_flags)} for every neuron in
    size_comparison.json."""
    kw = slope_kwargs(ds.species)
    cached = None if refresh else ds.read_json(FILE)
    if cached and cached.get("threshold") == HYBRID_SI and cached.get("slope_rate") == kw["rate"] \
            and cached.get("slope_sigma") == SLOPE_SIGMA:
        return cached["neurons"]
    comp = ds.read_json("size_comparison.json")["neurons"]
    out = {}
    for nid in comp:
        a = np.load(ds.input("records", f"{nid}.npz"))
        radii, mx = a["radii_deg"], geometry.max_disk_radius_deg
        si100 = suppression_index(radii, a["curve_100"], mx) if "curve_100" in a else float("nan")
        simei = suppression_index(radii, a["curve_mei"], mx) if "curve_mei" in a else float("nan")
        fit95, peak = comp[nid]["mei"]["gsf"]["fit95"], comp[nid]["mei"]["gsf"]["fitpeak"]
        d, rule = hybrid_rule(si100, fit95, peak)
        sl = {c: slope_field(radii, a[f"curve_{c}"], mx, **kw) if f"curve_{c}" in a else
              dict(diameter=float("nan"), reached=False, two_hump=False) for c in ("mei", "100")}
        out[nid] = dict(si100=si100, simei=simei, fit95=fit95, fitpeak=peak, hybrid=d, rule=rule,
                        slope=sl["mei"]["diameter"], slope100=sl["100"]["diameter"],
                        slope_flags={c: dict(reached=v["reached"], two_hump=v["two_hump"]) for c, v in sl.items()})
    ds.write_json(FILE, dict(threshold=HYBRID_SI, slope_rate=kw["rate"], slope_step=kw["step"], slope_sigma=SLOPE_SIGMA, neurons=out))
    return out
