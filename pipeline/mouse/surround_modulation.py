"""Surround modulation beyond sRF_low by kind of surround (Methods, "Natural surrounds ... and surround modulation beyond
sRF_low"; the numbers the letter quotes without a panel).

    python pipeline/mouse/surround_modulation.py

Per neuron with a size-tuning peak (SI >= 0.05) and every set: the modulation of the neuron's own response by MEI +
surround relative to the MEI alone, 100 (R - R_MEI) / R_MEI, on the seed sibling, every surround confined to the region
of the facilitatory surround re-optimised beyond sRF_low and scaled to its contrast (natural_rsa.py, kept / total /
energy, --region-mode own):
- fac / sup: the facilitatory / suppressive surround re-optimised beyond sRF_low (mod_fac, mod_sup);
- nat_best / nat_mean / nat_worst: the neuron's 20 natural images with the most strongly driving centre (top20), mean
  of the best 2 (10%), of all 20, of the worst 2; random: mean over 20 random natural images (random20);
- scr_of_best: the phase scrambles of the 2 best natural images (paired; natural_top20_pscr.py, 3 per image);
  scr_best: best 10% of all 60 scrambles;
- grating_iso / grating_ortho: full-field gratings confined to the same region, mean of 4 phases.
Inputs per scan (<scan>_fu_top75_n150_slope_mrf_gsf_seedsib): natural_rsa_10k_kte+kre_reopt_outside_own_rand20{.json,
_images.npz}, outpaint_rsa_<d>_{nat_top20_pscr,gratings}_peak_kte_reopt_outside_own_images.npz (merge_peak_outpaint.py),
and the paper model's summation_rule.json (si100).

Moved from the figure code: ``load_natural`` is final_figure_surround_mod.load_natural (its fallback glob
to other pscr files, which matched superseded outputs, is cut), and the summary is the one final_figure_ab.row4 kept in
num["surround_modulation"] (neurons with scr_of_best and grating_iso; median, quartiles, share > 0). CPU only. Writes
results/mouse/surround_modulation.json (summary and rows).
"""
import argparse
import json

import numpy as np

from fu2026_letter_reply.config import PEAK_SI, eval_set, main_set
from fu2026_letter_reply.paths import inputs, inputs_glob, results

STEM = "reopt_outside_own"  # 1x sRF_low (final_figure_g.STEM)
K = "kept-total-energy"
SI_MIN = PEAK_SI  # peak = SI >= 0.05
KEYS = ("fac", "sup", "nat_best", "scr_of_best", "random", "grating_iso", "grating_ortho")


def best(v, frac=0.1):
    v = np.sort(np.asarray(v, float))[::-1]
    return float(v[: max(1, int(round(frac * len(v))))].mean())


def load_natural():
    """One row per neuron: natural sets, every scan with natural_rsa results (9 scans)."""
    rows = []
    for f in inputs_glob(f"*_seedsib/natural_rsa_10k_kte+kre_{STEM}_rand20.json", "mouse"):
        d = f.parent.name.replace("_seedsib", "")
        assert f.parent.name == eval_set(d.split("_")[0]) and d == main_set(d.split("_")[0]), f
        s = d.split("_")[0]
        si = json.loads(inputs("mouse", d, "summation_rule.json").read_text())["neurons"]
        nj = json.loads(f.read_text())["neurons"]
        nz = np.load(inputs("mouse", f.parent.name, f"natural_rsa_10k_kte+kre_{STEM}_rand20_images.npz"))
        pf = inputs("mouse", f.parent.name, f"outpaint_rsa_{d}_nat_top20_pscr_peak_kte_{STEM}_images.npz")
        pz = np.load(pf) if pf.exists() else None
        gf = inputs("mouse", f.parent.name, f"outpaint_rsa_{d}_gratings_peak_kte_{STEM}_images.npz")  # iso x4, ortho x4
        gz = np.load(gf) if gf.exists() else None
        gz_ids = set(str(x) for x in gz["neuron_ids"]) if gz is not None else set()
        pz_ids = set(str(x) for x in pz["neuron_ids"]) if pz is not None else set()
        for u, v in nj.items():
            c = v["conditions"]["kept/total/energy"]
            if not si.get(u, {}).get("si100", np.nan) >= SI_MIN or not c.get("top20") or not c.get("random20"):
                continue
            pos = {k: i for i, k in enumerate(nz[f"{u}__chosen"])}
            mod_n = nz[f"{u}__{K}__mod"]
            top = mod_n[[pos[k] for k in nz[f"{u}__top20"]]]
            rnd = mod_n[[pos[k] for k in nz[f"{u}__random20"]]]
            r_ = dict(key=f"{s}:{u}", si=si[u]["si100"], fac=c["mod_fac"], nat_best=best(top),
                      nat_mean=float(top.mean()), nat_worst=-best(-top), random=float(rnd.mean()), sup=c["mod_sup"])
            # phase-scrambled control (natural_top20_pscr.py): the same 20 images, then 3 scrambles of each
            if pz is not None and u in pz_ids:
                m_ = pz[f"{u}__{K}__mod"][:80]
                orig, scr = m_[:20], m_[20:80].reshape(20, 3)
                r_["check_orig_vs_top20"] = float(np.max(np.abs(np.sort(orig) - np.sort(top))))
                b2 = np.argsort(orig)[::-1][:2]
                r_["scr_of_best"] = float(scr[b2].mean())  # scrambles of the 2 best images (paired)
                r_["scr_best"] = best(scr.ravel())  # best 10% of all 60 scrambles (same selection as nat_best)
            if gz is not None and u in gz_ids:
                mg = gz[f"{u}__{K}__mod"][:8]
                r_["grating_iso"], r_["grating_ortho"] = float(mg[:4].mean()), float(mg[4:].mean())
            rows.append(r_)
    return rows


def summary(rows):
    """final_figure_ab.row4's num["surround_modulation"]: neurons with every set."""
    rows = [r for r in rows if "scr_of_best" in r and "grating_iso" in r]
    sm = dict(n=len(rows))
    for k_ in KEYS:
        v = np.array([r[k_] for r in rows], float)
        sm[k_] = dict(median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                      share_pos=float(np.mean(v > 0)))
    sm["check_orig_vs_top20_max"] = float(max(r["check_orig_vs_top20"] for r in rows)) if rows else float("nan")
    return sm


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rows = load_natural()
    sm = summary(rows)
    results("mouse", "surround_modulation.json").write_text(json.dumps(dict(summary=sm, rows=rows), indent=1))
    print(json.dumps(sm, indent=1))


if __name__ == "__main__":
    main()
