"""Working-results collector (used by export.py only; the readers use the release): the mouse per-neuron table: one row per neuron of the main sample with every per-neuron measure the figure and the
numbers use (from the original repository's final_summary.load_mouse).

Values are the seed sibling's (the held-out evaluator) unless a key says ``/paper`` (Fu et al.'s paper model, on which
MEIs and surrounds were optimised) or in vivo. Sizes are diameters in degrees; modulations in % of the response to the
masked MEI. Neurons enter when both slope-rule fields are finite and the blanking result exists.
"""
import json

import numpy as np

from fu2026_letter_reply.config import FU_SCANS, eval_set, main_set
from fu2026_letter_reply.paths import inputs


def rj(*p):
    f = inputs(*p)
    return json.loads(f.read_text()) if f.exists() else None


def neurons(d):
    return d.get("neurons", d) if isinstance(d, dict) else {}


def collect_rows():
    """One row per neuron with every per-neuron measure (seed sibling unless named paper/in vivo)."""
    rows, done = [], []
    for s in FU_SCANS:
        base, sib = main_set(s), eval_set(s)
        rule = neurons(rj("mouse", base, "summation_rule.json"))
        en = neurons(rj("mouse", base, "energy_sizes.json"))
        og = neurons(rj("mouse", sib, "surround_outside_gsf.json"))
        ogr = neurons(rj("mouse", sib, "surround_outside_gsf_rescaled.json"))
        ogp = neurons(rj("mouse", base, "surround_outside_gsf.json"))
        if not (rule and og):
            continue
        done.append(s)
        spec = neurons(rj("mouse", sib, "surround_specificity_slope.json"))
        alone = neurons(rj("mouse", sib, "surround_alone.json"))
        gr = neurons(rj("mouse", sib, "grating_surrounds.json"))
        mg = neurons(rj("mouse", sib, "mei_grating_surrounds.json"))
        zs = neurons(rj("mouse", sib, "zone_summary_slope.json"))
        oc = neurons(rj("mouse", sib, "orientation_content.json"))
        bud = {m: neurons(rj("mouse", base, f)) for m, f in (("sib", "budget_1x_seedsib.json"), ("paper", "budget_1x.json"))}
        fits = neurons(rj("mouse", "invivo_dots", "fits", f"{s}.json"))
        dp = rj("mouse", f"distance_profile_top75_slope_seedsib_{s}.json")
        prof = {}
        if dp:
            rb = np.asarray(dp["r_beyond"], float)
            ks = {r: int(np.argmin(abs(rb - r))) for r in (1.0, 1.25, 1.5, 2.0)}
            b = dp["fu"]["facilitatory/stored"]["per_neuron"]["sibling"]["beyond"]
            prof = {u: {r: b[i][k] for r, k in ks.items()} for i, u in enumerate(dp["neurons"])}
        for u, ru in rule.items():
            if not (np.isfinite(ru.get("slope", np.nan)) and np.isfinite(ru.get("slope100", np.nan))) or u not in og:
                continue
            r = dict(scan=s, u=u, si=ru["si100"], lo=ru["slope"], hi=ru["slope100"], offset=og[u]["rf_to_mei_centre_deg"])
            e = en.get(u)
            if e:
                r.update(mei=e["mei_z"], fac_size=e["facilitatory_z"], sup_size=e["suppressive_z"])  # Fu et al.'s masks
            for kind in ("facilitatory", "suppressive"):
                for c in ("x0", "slope", "slope100", "peak"):
                    r[f"{kind}/{c}"] = og[u][kind].get(c, {}).get("modulation_pct", np.nan)
                    r[f"{kind}/{c}/restored"] = ogr.get(u, {}).get(kind, {}).get(c, {}).get("modulation_pct", np.nan)
                    r[f"{kind}/{c}/paper"] = ogp.get(u, {}).get(kind, {}).get(c, {}).get("modulation_pct", np.nan)
            if u in prof:
                r.update({f"profile/{k}": v for k, v in prof[u].items()})
            if u in spec:
                m = spec[u]["mei"]
                r["spec/facilitatory"] = m["facilitatory"][0]
                for k in ("suppressive", "scrambled", "other", "noise", "grating_iso", "grating_orth"):
                    r[f"spec/{k}"] = float(np.median(m[k]))
            if u in alone:
                for c in ("full", "slope"):
                    r[f"alone/{c}"] = alone[u]["alone"]["facilitatory"].get(c, {}).get("share", np.nan)
            if u in gr:
                g = gr[u]["surround"]["centre"]
                r.update(**{"grating/iso": g["iso"][0], "grating/ortho": float(np.mean(g["ortho"]))})
            if u in mg:
                m = mg[u]["matched"]
                r.update(**{"meigr/iso": float(np.mean(m["iso"])), "meigr/iso_best": float(np.max(m["iso"])),
                            "meigr/ortho": float(np.mean(m["ortho"])), "meigr/iso_alone": float(np.mean(m["iso_alone"])),
                            "meigr/optimised": mg[u]["optimised"]["facilitatory"]})
            if u in zs:
                f = zs[u]["facilitatory"]
                r.update(**{f"zone/alone/{z}": f["alone_pct"][z] for z in ("centre", "near", "far")},
                         **{"zone/energy_far": f["energy"]["far"]})
            if u in oc:
                r.update(**{"orient/mei_iso": oc[u]["mei"]["iso"], "orient/fac_iso": oc[u]["facilitatory"]["shares"]["iso"],
                            "orient/fac_effect_iso": oc[u]["facilitatory"]["effect_iso"]})
            for m, B in bud.items():  # 1x budget: MEI and surrounds re-optimised at RMS 0.05 on the paper model
                if u in B:
                    sfx = "" if m == "sib" else "/paper"
                    o = B[u]["outside"]["facilitatory"]
                    r[f"budget/full{sfx}"] = B[u]["facilitatory_pct"]
                    r[f"budget/slope{sfx}"] = o.get("slope", np.nan)
                    r[f"budget/slope_restored{sfx}"] = o.get("slope_restored", np.nan)
                    r[f"budget/alone_slope{sfx}"] = B[u].get("alone", {}).get("facilitatory", {}).get("alone_slope", np.nan)
            f = fits.get(u.lstrip("u"))
            if f:
                a, b = f["regions_data"]["d25"], f["regions_model"]["d25"]
                if f["reliability"] > 0.5 and a["ok"] and b["ok"] and not a["touches_border"] and not b["touches_border"]:
                    r.update(mrf_vivo=a["diameter"], mrf_model=b["diameter"], mrf_vivo_xy=(a["x"], a["y"]), mrf_model_xy=(b["x"], b["y"]))
            rows.append(r)
    return rows, done


# the natural-surround summaries (pipeline/mouse/surround_modulation.py: K, best)
K = "kept-total-energy"


def best(v, frac=0.1):
    v = np.sort(np.asarray(v, float))[::-1]
    return float(v[: max(1, int(round(frac * len(v))))].mean())
