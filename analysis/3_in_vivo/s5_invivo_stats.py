"""Effect sizes of Fu et al.'s Suppl. Fig. S5 in vivo (from s5_invivo_extract.py): per target neuron x response scan,
mean response to its MEI, its full surround and its S5 "masked" (near-only) surround; modulation = full / MEI - 1 and
masked / MEI - 1 (%), and full - masked. Per mouse (loop) and pooled; the paper's set is the three loops with 560 pairs
(facilitatory: 26726, 26865, 26872; suppressive: 26728, 26865, 26872). Response = image_resps (the stored trial
response); --blank subtracts blank_resps. Medians of per-pair modulation; share of pairs with a significant per-pair
difference (one-sided Wilcoxon rank-sum over repeats, p < 0.05, as the S5 legend); Wilcoxon signed-rank over pairs.

    python analysis/3_in_vivo/s5_invivo_stats.py [--blank]
"""
import argparse
import json

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

from fu2026_letter_reply.paths import inputs_glob, results


def load(blank):
    out = []
    for js in inputs_glob("*.json", "mouse", "s5_invivo"):
        d = json.loads(js.read_text())
        z = np.load(js.with_suffix(".npz"))
        mouse = d["day1"]
        for key, n in d["neurons"].items():
            def r(cl):
                k = f"{key}/{cl}/image"
                if k not in z.files:
                    return None
                x = z[k]
                return x - z[f"{key}/{cl}/blank"] if blank else x
            row = dict(mouse=mouse, scan=d["scan"], key=key, unit=n["unit"], day1_unit=n["day1_unit"], neuron_id=n["neuron_id"],
                       group_id=n["group_id"], mei=r("mei_modified"))
            for kind, full, masked in (("fac", "exc_surround", "control_exc_surround"), ("sup", "inh_surround", "control_inh_surround")):
                row[f"{kind}_full"], row[f"{kind}_masked"] = r(full), r(masked)
            out.append(row)
    return out


def summarise(rows, kind, label, num):
    v = [r for r in rows if r["mei"] is not None and r[f"{kind}_full"] is not None and r[f"{kind}_masked"] is not None]
    v = [r for r in v if r["mei"].mean() > 0]
    if not v:
        return
    m = np.array([r["mei"].mean() for r in v])
    f = np.array([r[f"{kind}_full"].mean() for r in v])
    k = np.array([r[f"{kind}_masked"].mean() for r in v])
    mf, mk = 100 * (f / m - 1), 100 * (k / m - 1)
    alt = "greater" if kind == "fac" else "less"
    sig = lambda a, b: np.mean([mannwhitneyu(x, y, alternative=alt).pvalue < 0.05 for x, y in zip(a, b)]) * 100  # noqa: E731
    full_sig = sig([r[f"{kind}_full"] for r in v], [r["mei"] for r in v])
    mask_sig = sig([r[f"{kind}_masked"] for r in v], [r["mei"] for r in v])
    diff_sig = sig([r[f"{kind}_full"] for r in v], [r[f"{kind}_masked"] for r in v])
    p_diff = wilcoxon(f, k, alternative=alt).pvalue
    lost = (np.median(f - m) - np.median(k - m)) / np.median(f - m) * 100
    num[f"{kind} {label}"] = dict(n=len(v), full_pct=float(np.median(mf)), masked_pct=float(np.median(mk)),
                                  diff_pts=float(np.median(mf - mk)), lost_pct_of_full=float(lost), sig_full=full_sig,
                                  sig_masked=mask_sig, sig_diff=diff_sig, p_diff=float(p_diff),
                                  mean_full_pct=float(100 * (f.mean() / m.mean() - 1)), mean_masked_pct=float(100 * (k.mean() / m.mean() - 1)))
    e = num[f"{kind} {label}"]
    print(f"{kind} {label:28s} n {e['n']:4d}: full {e['full_pct']:+.1f}%  masked {e['masked_pct']:+.1f}%  full-masked {e['diff_pts']:+.1f} pts "
          f"(lost {e['lost_pct_of_full']:.0f}% of the full effect; pop-mean full {e['mean_full_pct']:+.1f}% masked {e['mean_masked_pct']:+.1f}%) | "
          f"sig cells: full {full_sig:.1f}%, masked {mask_sig:.1f}%, full vs masked {diff_sig:.1f}% | p {p_diff:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blank", action="store_true")
    args = ap.parse_args()
    rows = load(args.blank)
    num = {}
    for kind, paper in (("fac", ("26726-1-13", "26865-5-17", "26872-7-18")), ("sup", ("26728-1-15", "26865-5-17", "26872-7-18"))):
        for mouse in sorted({r["mouse"] for r in rows}):
            summarise([r for r in rows if r["mouse"] == mouse], kind, mouse, num)
        summarise([r for r in rows if r["mouse"] in paper], kind, "paper set (3 mice)", num)
        summarise(rows, kind, "all", num)
    results("mouse", f"s5_invivo_stats{'_blank' if args.blank else ''}.json").write_text(json.dumps(num, indent=1))


if __name__ == "__main__":
    main()
