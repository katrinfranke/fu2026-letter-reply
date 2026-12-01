"""In vivo modulation in target neurons whose MEI is larger than sRF_low.

    python analysis/3_in_vivo/s5_invivo_mei_larger.py

Fu et al.'s closed-loop scans with the whole and the cropped surround (their Suppl. Fig. S5; responses from
s5_invivo_extract.py, geometry and sRF_low from s5_invivo_faronly.py, --source s5). One subset serves two tests:
  (1) MEI vs MEI + whole surround (the comparison of Fu et al.'s Fig. 2E) in neurons whose MEI (equal-area diameter of
      Fu's mask) is larger than the sRF_low of the same neuron on the paper model;
  (2) whole vs cropped surround in the same neurons (the outer part removed).
Modulation = 100 * (mean response / mean response to the MEI - 1) per neuron; medians over neurons; one-sided Wilcoxon
signed-rank tests on the mean responses; significant cells = one-sided rank-sum over repeats, p < 0.05.
"All" = every target neuron with an sRF_low (26728-1-15 has no model and drops out of the suppressive set).
Also reported: neurons with at most 5% of the whole surround's contrast energy inside the sRF_low disk.
Writes results/mouse/s5_invivo_mei_larger.json. The letter's whole-surround numbers come from
invivo_whole_mei_larger.py (all closed-loop experiments); this file is the crop subset only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s5_invivo_faronly as F  # noqa: E402
from s5_invivo_stats import load  # noqa: E402
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.records import Dataset  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.paths import results  # noqa: E402

KINDS = (("fac", "facilitatory"), ("sup", "suppressive"))


def inside_share(row):
    """Share of each whole surround's contrast energy inside the sRF_low disk (on the size-tuning centre)."""
    g = row["geo"]
    ds = Dataset("mouse", F.SOURCES["s5"].format(day1=row["mouse"]))
    rec, a = ds.load(f"u{row['day1_unit']}")
    cx, cy = rec["grating"]["window_centre_px"]
    x0, y0 = G.px_to_deg(cx, cy, px_origin=0.5)
    disk = stimuli.disk(G, x0, y0, g["lo"] / 2) > 0.5
    for _, long in KINDS:
        e = (a[long] - a["mei"] * a["mask"]) ** 2
        g[f"{long}_inside"] = float((e * disk).sum() / max(e.sum(), 1e-12))


def summarise(rows, kind):
    v = [r for r in rows if r["mei"] is not None and r[f"{kind}_full"] is not None and r[f"{kind}_masked"] is not None
         and r["mei"].mean() > 0]
    if len(v) < 5:
        return dict(n=len(v))
    m = np.array([r["mei"].mean() for r in v])
    f = np.array([r[f"{kind}_full"].mean() for r in v])
    k = np.array([r[f"{kind}_masked"].mean() for r in v])
    mf, mk = 100 * (f / m - 1), 100 * (k / m - 1)
    alt = "greater" if kind == "fac" else "less"
    sig = lambda a, b: float(np.mean([mannwhitneyu(x, y, alternative=alt).pvalue < 0.05 for x, y in zip(a, b)]) * 100)  # noqa: E731
    q = lambda x: [float(np.percentile(x, 25)), float(np.percentile(x, 75))]  # noqa: E731
    return dict(
        n=len(v), scans={s: int(sum(r["mouse"] == s for r in v)) for s in sorted({r["mouse"] for r in v})},
        full_pct=float(np.median(mf)), full_iqr=q(mf), cropped_pct=float(np.median(mk)), cropped_iqr=q(mk),
        p_full_vs_mei=float(wilcoxon(f, m, alternative=alt).pvalue), p_full_vs_cropped=float(wilcoxon(f, k, alternative=alt).pvalue),
        right_sign_pct=float(np.mean(mf > 0 if kind == "fac" else mf < 0) * 100),
        sig_full=sig([r[f"{kind}_full"] for r in v], [r["mei"] for r in v]),
        sig_full_vs_cropped=sig([r[f"{kind}_full"] for r in v], [r[f"{kind}_masked"] for r in v]),
        drop_ratio_of_medians=float(1 - np.median(mk) / np.median(mf)), drop_pts_median_paired=float(np.median(mf - mk)),
        drop_response_units=float((np.median(f - m) - np.median(k - m)) / np.median(f - m)))


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    F.SOURCE = "s5"
    rows = load(False)
    for r in rows:
        r["geo"] = F.geometry(r["mouse"], r["day1_unit"])
    have = [r for r in rows if r["geo"] is not None and np.isfinite(r["geo"]["lo"])]
    for r in have:
        inside_share(r)
    big = [r for r in have if r["geo"]["mei_d"] > r["geo"]["lo"]]
    g = lambda v, k: float(np.nanmedian([r["geo"][k] for r in v]))  # noqa: E731
    num = dict(n_target=len(rows), n_with_srf_low=len(have), n_mei_larger=len(big),
               subset=dict(mei_deg=g(big, "mei_d"), srf_low_deg=g(big, "lo"), srf_high_deg=g(big, "hi"),
                           si_ge_0p1_pct=float(np.mean([r["geo"]["si"] >= 0.1 for r in big]) * 100),
                           si_lt_0p05_pct=float(np.mean([r["geo"]["si"] < 0.05 for r in big]) * 100)))
    for kind, long in KINDS:
        ri = np.array([r["geo"][f"{long}_removed_inside"] for r in big])
        num[long] = {
            "all with sRF_low": summarise(have, kind),
            "MEI > sRF_low": summarise(big, kind),
            "MEI > sRF_low, SI >= 0.1": summarise([r for r in big if r["geo"]["si"] >= 0.1], kind),
            "surround energy inside sRF_low <= 5%": summarise([r for r in have if r["geo"][f"{long}_inside"] <= 0.05], kind),
            "removed_inside_srf_low_in_subset": dict(median=float(np.median(ri)), le_1pct_share=float(np.mean(ri <= 0.01) * 100)),
        }
        for lab in ("all with sRF_low", "MEI > sRF_low", "MEI > sRF_low, SI >= 0.1", "surround energy inside sRF_low <= 5%"):
            e = num[long][lab]
            if e["n"] < 5:
                continue
            print(f"{long[:3]} {lab:38s} n {e['n']:4d}: whole {e['full_pct']:+.1f}% (p {e['p_full_vs_mei']:.1e}; sig {e['sig_full']:.1f}%)  "
                  f"cropped {e['cropped_pct']:+.1f}% (p {e['p_full_vs_cropped']:.1e})  drop {100 * e['drop_ratio_of_medians']:.0f}% "
                  f"of the medians, {e['drop_pts_median_paired']:+.1f} pts paired")
    out = results("mouse", "s5_invivo_mei_larger.json")
    out.write_text(json.dumps(num, indent=1))
    print(f"MEI > sRF_low: {len(big)} of {len(have)} target neurons with sRF_low -> {out}")


if __name__ == "__main__":
    main()
