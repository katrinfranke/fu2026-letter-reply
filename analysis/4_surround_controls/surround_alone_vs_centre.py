"""Surround alone against the same surround with the MEI, in the same units.

    python analysis/4_surround_controls/surround_alone_vs_centre.py

Inputs per scan (<scan>_fu_top75_n150_slope_mrf_gsf_seedsib): surround_alone.json (surround_alone.py: response to
gray, to the masked MEI, and to each optimized surround alone, whole and beyond the sRF_low disk, "slope") and
surround_outside_gsf.json (the same surrounds with the MEI, whole "x0" and with the part inside sRF_low set to gray,
"slope"). Both effects are expressed as a share of the MEI-evoked response above gray:
  alone = (R_surround - R_gray) / (R_MEI - R_gray);  with MEI = (R_MEI+surround - R_MEI) / (R_MEI - R_gray).
Medians over neurons that have all four conditions; "fold" = ratio of the two medians; "larger" = share of neurons in
which the effect with the MEI exceeds the effect alone (in the surround's direction).
Writes results/mouse/surround_alone_vs_centre.json.
"""
import argparse
import json

import numpy as np

from fu2026_letter_reply.paths import inputs, inputs_glob, results

DATASET = "*_fu_top75_n150_slope_mrf_gsf_seedsib"
CONDS = (("whole", "full", "x0"), ("beyond sRF_low", "slope", "slope"))


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rows = []
    for name in sorted({p.name for p in inputs_glob(DATASET, "mouse")}):  # read with the overlay, file by file
        fa, fo = inputs("mouse", name, "surround_alone.json"), inputs("mouse", name, "surround_outside_gsf.json")
        if not (fa.exists() and fo.exists()):
            continue
        A, O = json.loads(fa.read_text())["neurons"], json.loads(fo.read_text())["neurons"]
        for k, a in A.items():
            if k not in O or not a["centre"] > a["grey"]:
                continue
            o, r = O[k], dict(si=O[k].get("si100"))
            try:
                for kind in ("facilitatory", "suppressive"):
                    for lab, ca, co in CONDS:
                        r[kind, lab, "alone"] = a["alone"][kind][ca]["share"]
                        r[kind, lab, "with"] = o[kind][co]["modulation_pct"] / 100 * o["base"] / (a["centre"] - a["grey"])
            except KeyError:
                continue
            rows.append(r)
    si = np.array([np.nan if r["si"] is None else r["si"] for r in rows], float)
    num = dict(n=len(rows))
    for group, sel in (("all", np.ones(len(rows), bool)), ("SI >= 0.1", si >= 0.1), ("SI < 0.05", si < 0.05)):
        num[group] = dict(n=int(sel.sum()))
        for kind in ("facilitatory", "suppressive"):
            for lab, _, _ in CONDS:
                al = np.array([r[kind, lab, "alone"] for r in rows])[sel]
                wi = np.array([r[kind, lab, "with"] for r in rows])[sel]
                s = 1 if kind == "facilitatory" else -1
                q = lambda x: [float(np.percentile(x, 25)), float(np.percentile(x, 75))]  # noqa: E731
                e = dict(alone=float(np.median(al)), alone_iqr=q(al), with_mei=float(np.median(wi)), with_mei_iqr=q(wi),
                         fold=float(np.median(wi) / np.median(al)), larger_pct=float(np.mean(s * wi > s * al) * 100))
                num[group][f"{kind}, {lab}"] = e
                print(f"{group:10s} {kind[:3]} {lab:15s} alone {e['alone']:+.3f}  with MEI {e['with_mei']:+.3f}  fold {e['fold']:.1f}  "
                      f"with > alone in {e['larger_pct']:.0f}%")
    out = results("mouse", "surround_alone_vs_centre.json")
    out.write_text(json.dumps(num, indent=1))
    print(f"n {len(rows)} -> {out}")


if __name__ == "__main__":
    main()
