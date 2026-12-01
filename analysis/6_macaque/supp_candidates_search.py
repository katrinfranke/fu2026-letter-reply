"""Search for better Fig. S1 examples: f, neurons whose outpaintings look like the facilitatory
surround; a, neurons with sRF_high ~ MEI whose facilitatory surround is larger and less iso-oriented.

    MACAQUE_DS=fu2026_v1_floor_mrf_gsf MACAQUE_TAG=_floor python analysis/6_macaque/supp_candidates_search.py

f: for each of the 228 neurons, Fu et al.'s 120 outpaintings presented as in panel f (macaque.outpaint.fu_style)
and their weighted Pearson r with the facilitatory surround in the facilitatory hull outside the MEI mask
(supp_figure_macaque.wcorr); kept: off-orientation share of surround energy >= 0.6 (k_ortho_candidates.json) and
facilitation by the facilitatory surround > 5% on the retrained model; ranked by the mean r of the three most similar.
a: the 43 neurons of the a rule (supp_figure_macaque, A_EXAMPLES note), ranked by the rank sum of the MEI + facilitatory
surround's size (85% energy hull) and the off-orientation share.
Writes results/macaque/supp_candidates_search.json.
"""
import json

import numpy as np

from fu2026_letter_reply.macaque import sets as M3  # noqa: E402
from fu2026_letter_reply.macaque.outpaint import fu_style  # noqa: E402
from fu2026_letter_reply.common.energy import energy_hull  # noqa: E402
from fu2026_letter_reply.paths import data, inputs, results  # noqa: E402


def wcorr(x, y, w):
    mx, my = (x * w).sum() / w.sum(), (y * w).sum() / w.sum()
    return float(((x - mx) * (y - my) * w).sum() / np.sqrt(((x - mx) ** 2 * w).sum() * ((y - my) ** 2 * w).sum()))


def main():
    D = M3.load()
    ex = json.loads(M3.ds_path("excluded.json").read_text())["neurons"]
    sib = json.loads(inputs("macaque", "reopt_outside_srf_macaque_floor_seedsib.json").read_text())["neurons"]
    off = {e["u"]: e for e in json.loads(inputs("macaque", "k_ortho_candidates.json").read_text())}
    chk = json.loads(inputs("macaque", "test_grating_screen_variants.json").read_text())["neurons"]
    zo = [np.load(data("fu_original", f"outpaint_full_{h}.npz")) for h in ("2c8602f3", "e99d7726")]
    imgs = np.concatenate([z["image"] for z in zo]).astype(np.float64)
    unit = np.concatenate([z["unit"] for z in zo])
    f_rows = []
    for u in D:
        if u in ex or u not in sib or u not in off:
            continue
        a = np.load(M3.ds_path("records", f"{u}.npz"))
        mask, fac = a["mask"], a["facilitatory"].astype(np.float64)
        centre = a["mei"] * mask
        hull = energy_hull(fac, mask)
        w = hull * (1 - mask)
        ops = imgs[unit == int(u[1:])]
        rs = np.array([wcorr((1 - mask) * fu_style(o, hull, mask, fac), fac - centre, w) for o in ops])
        top = np.sort(rs)[-3:]
        f_rows.append(dict(u=u, r_top3=float(top.mean()), r_top=[float(x) for x in top[::-1]], r_median=float(np.median(rs)),
                           off_share=off[u]["off_share"], ortho_share=off[u]["ortho_share"],
                           fac_retrained=sib[u]["seedsib"]["fac_original"], sup_retrained=sib[u]["seedsib"]["sup_original"],
                           si=D[u]["si"]))
    f_ok = [r for r in f_rows if r["off_share"] >= 0.6 and r["fac_retrained"] > 5]
    f_ok.sort(key=lambda r: -r["r_top3"])
    a_c = [u for u, p in D.items() if u not in ex and u in sib and abs(p["hi"] / p["mei"] - 1) <= 0.1
           and sib[u]["seedsib"]["fac_original"] > 5 and sib[u]["seedsib"]["fac_reopt"] > 0
           and chk[u]["floor"]["d_ori"] <= 15 and p["lo"] >= p["hi"] and u in off]
    size = {u: D[u]["fac"] for u in a_c}
    rk = lambda v: {u: i for i, u in enumerate(sorted(v, key=v.get, reverse=True))}  # noqa: E731
    r1, r2 = rk(size), rk({u: off[u]["off_share"] for u in a_c})
    a_rows = sorted([dict(u=u, fac_size=size[u], off_share=off[u]["off_share"], si=D[u]["si"],
                          fac_retrained=sib[u]["seedsib"]["fac_original"], fac_reopt=sib[u]["seedsib"]["fac_reopt"],
                          score=r1[u] + r2[u]) for u in a_c], key=lambda r: r["score"])
    out = dict(f=f_ok, f_all=len(f_rows), a=a_rows)
    results("macaque", "supp_candidates_search.json").write_text(json.dumps(out, indent=1))
    print(f"f: {len(f_ok)} of {len(f_rows)} pass; top 12:")
    for r in f_ok[:12]:
        print(f"  {r['u']} r_top3 {r['r_top3']:.2f} (median {r['r_median']:.2f}) off {r['off_share']:.2f} fac {r['fac_retrained']:+.0f}%")
    print(f"a: {len(a_rows)} candidates; top 10 (fac size deg, off share):")
    for r in a_rows[:10]:
        print(f"  {r['u']} size {r['fac_size']:.2f} off {r['off_share']:.2f} SI {r['si']:.2f} fac {r['fac_retrained']:+.0f}% reopt {r['fac_reopt']:+.0f}%")


if __name__ == "__main__":
    main()
