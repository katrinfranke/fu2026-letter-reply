"""The slope rule's rate for the macaque, calibrated on simulated neurons.

    python analysis/6_macaque/slope_rate_calibration.py

The mouse rate (0.1% of the range per degree) is not scale-free: the same curve shape on a 15x smaller retinotopic
scale has a 15x steeper slope in %/deg. Anchor: the Letter's Model A neurons (linear Gabors, plus Model B) simulated
for both species' null twins, whose Gabor envelope sigma is known. For each simulated neuron the rule is applied to its
stored MEI-contrast size-tuning curve (ground truth; best phase; 41 radii, 0-35 deg mouse / 0-2.27 deg macaque, the same
grid in units of its extent, so one grid step of smoothing means the same in both) and the field is read in units of
sigma, k = field radius / sigma. Mouse at 0.1%/deg gives k_mouse; the macaque rate is the one at which the macaque
simulated neurons reach the same median k (log-interpolated over a rate sweep). The interpolation step of the rule
is scaled with the grid (0.05 deg x 2.27 / 35). For reference: the same on the twins' curves, and the rates implied
by scaling 0.1%/deg with the ratio of median sigma and of median MEI size.

Mouse null: results/null_fu/26865-5-17/<gauss|gauss_norm>/null_pipeline.json + models/null_fu/.../ground_truth.npz.
Macaque null: results/null_macaque/<model_a|model_b>/null_pipeline.json + models/null_macaque/.../ground_truth.npz.
Writes results/slope_rate_calibration.json.
"""
import json

import numpy as np

from fu2026_letter_reply.common.size_tuning import SLOPE_RATE, SLOPE_STEP, slope_field
from fu2026_letter_reply.paths import inputs, models, results

MOUSE = dict(deg_per_px=1.9375, radii=np.linspace(0, 35, 41), max_r=18 * 1.9375,
             fams={"A": "gauss", "B": "gauss_norm"})
MAC = dict(deg_per_px=2.67 / 93, radii=np.linspace(0, 2, 41) * 2.67 / 2.35, max_r=46.5 * 2.67 / 93,
           fams={"A": "model_a", "B": "model_b"})
RATES = np.logspace(-4, -0.5, 141)


def neurons(species, fam):
    """[(sigma_deg, truth curve, twin curve, MEI equal-area diameter or nan)] of one simulated family."""
    if species == "mouse":
        P = json.loads(inputs("null_fu", "26865-5-17", fam, "null_pipeline.json").read_text())["neurons"]
        z = np.load(models("null_fu", "26865-5-17", fam, "ground_truth.npz"))
        out = []
        for v in P.values():
            st = lambda p: (v.get(p) or {}).get("size_tuning", {}).get("mei", {}).get("curve")  # noqa: E731
            if st("protocol_truth") is None:
                continue
            out.append((z["param_sigma"][v["index"]] * MOUSE["deg_per_px"], st("protocol_truth"), st("protocol_twin"),
                        v.get("mei_equal_area_deg", np.nan)))
        return out
    P = json.loads(inputs("null_macaque", fam, "null_pipeline.json").read_text())["neurons"]
    z = np.load(models("null_macaque", fam, "ground_truth.npz"))
    return [(z["param_sigma"][v["index"]] * MAC["deg_per_px"], v["protocol_truth"]["curve"], v["protocol_twin"]["curve"],
             v.get("mei_equal_area_deg", np.nan)) for v in P.values() if "protocol_truth" in v]


def k_of(rows, S, rate, which):
    step = SLOPE_STEP * S["radii"][-1] / 35
    j = 1 if which == "truth" else 2
    k = [slope_field(S["radii"], r[j], S["max_r"], rate=rate, step=step)["diameter"] / 2 / r[0] for r in rows if r[j] is not None]
    return np.array(k, float)


def main():
    out = dict(mouse_rate=SLOPE_RATE, families={})
    for t in ("A", "B"):
        m, q = neurons("mouse", MOUSE["fams"][t]), neurons("macaque", MAC["fams"][t])
        e = dict(n_mouse=len(m), n_macaque=len(q), sigma_mouse=float(np.median([r[0] for r in m])),
                 sigma_macaque=float(np.median([r[0] for r in q])))
        for which in ("truth", "twin"):
            km = k_of(m, MOUSE, SLOPE_RATE, which)
            target = float(np.nanmedian(km))
            sweep = np.array([np.nanmedian(k_of(q, MAC, r, which)) for r in RATES])  # k falls as the rate rises
            ok = np.isfinite(sweep)
            rate = float(np.exp(np.interp(-target, -sweep[ok], np.log(RATES[ok]))))
            kq = k_of(q, MAC, rate, which)
            e[which] = dict(k_mouse=target, k_mouse_iqr=[float(np.nanpercentile(km, 25)), float(np.nanpercentile(km, 75))],
                            macaque_rate=rate, k_macaque_at_rate=float(np.nanmedian(kq)),
                            k_macaque_iqr=[float(np.nanpercentile(kq, 25)), float(np.nanpercentile(kq, 75))],
                            sweep=dict(rate=RATES[ok].tolist(), k=sweep[ok].tolist()))
            print(f"Model {t} {which:5s}: mouse k = {target:.2f} sigma [IQR {e[which]['k_mouse_iqr'][0]:.2f}-{e[which]['k_mouse_iqr'][1]:.2f}] "
                  f"at {100 * SLOPE_RATE:g}%/deg -> macaque rate {100 * rate:.2f}%/deg (k = {e[which]['k_macaque_at_rate']:.2f}, "
                  f"IQR {e[which]['k_macaque_iqr'][0]:.2f}-{e[which]['k_macaque_iqr'][1]:.2f}; ratio {rate / SLOPE_RATE:.1f}x)")
        e["rate_by_sigma_ratio"] = SLOPE_RATE * e["sigma_mouse"] / e["sigma_macaque"]
        mm, mq = np.nanmedian([r[3] for r in m]), np.nanmedian([r[3] for r in q])
        e["rate_by_null_mei_ratio"] = float(SLOPE_RATE * mm / mq) if np.isfinite(mm) and np.isfinite(mq) else None
        print(f"Model {t}: sigma median mouse {e['sigma_mouse']:.2f} deg, macaque {e['sigma_macaque']:.3f} deg -> sigma-ratio rate "
              f"{100 * e['rate_by_sigma_ratio']:.2f}%/deg; null-MEI-ratio rate "
              + (f"{100 * e['rate_by_null_mei_ratio']:.2f}%/deg" if e["rate_by_null_mei_ratio"] else "n/a"))
        out["families"][t] = e
    (results("slope_rate_calibration.json")).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
