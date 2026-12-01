"""Macaque: is the preferred grating of the size tuning consistent with the MEI? ("the optimal
orientation looks off" on the panel a candidate sheets.)

    python analysis/6_macaque/check_preferred_orientation.py

Set fu2026_v1_slope_mrf_gsf (the size tuning of the reply). Per neuron, from the stored screening landscape
(grating_responses_100: 36 orientations x 21 SFs x 36 phases, 100% contrast, inside the MEI-sized disk on the RF centre):
  ori_pref    the stored preferred orientation (argmax of the landscape; checked against record "grating")
  ori_mei     the orientation of the grating that best matches the MEI (max over SF and phase of the dot product of
              the unit-amplitude grating with MEI x mask, on the same 36 x 21 x 36 grid and the same stimuli.gratings)
  d_ori       |ori_pref - ori_mei| modulo 180 deg
  r_mei       landscape response at ori_mei (best SF and phase) / the maximum: how much the model loses at the MEI's
              orientation
  tuning      orientation tuning (best SF and phase per orientation) / max: its circular variance and the width
Writes results/macaque/check_preferred_orientation.json and prints summary statistics.
"""
import json
import numpy as np

from fu2026_letter_reply.macaque import sets as M3  # noqa: E402
from fu2026_letter_reply.common.stimuli import gratings  # noqa: E402
from fu2026_letter_reply.macaque import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.paths import results  # noqa: E402


def main():
    D = M3.load()
    out, G_cache = {}, {}
    for u in D:
        r = json.loads(M3.ds_path("records", f"{u}.json").read_text())
        a = np.load(M3.ds_path("records", f"{u}.npz"))
        L = a["grating_responses_100"].astype(float)
        oris, sfs, phs = a["grating_oris_100"], a["grating_sfs_cpd_100"], a["grating_phases_100"]
        key = (oris.tobytes(), sfs.tobytes(), phs.tobytes())
        if key not in G_cache:
            G_cache[key] = gratings(G, oris, sfs, phs)
        g = G_cache[key]
        i, j, k = np.unravel_index(np.argmax(L), L.shape)
        assert abs(oris[i] - r["grating"]["ori"]) < 1e-6 and abs(sfs[j] - r["grating"]["sf_cpd"]) < 1e-6
        m = (a["mei"] * a["mask"]).astype(float)
        m = m - (m * a["mask"]).sum() / a["mask"].sum() * a["mask"]
        P = np.tensordot(g, m, axes=([3, 4], [0, 1]))  # (ori, sf, phase) projections
        im, jm, _ = np.unravel_index(np.argmax(P), P.shape)
        d = abs(np.degrees(oris[i] - oris[im])) % 180
        d = min(d, 180 - d)
        tun = L.max(axis=(1, 2)) / L.max()
        th = 2 * oris
        cv = 1 - abs((tun * np.exp(1j * th)).sum()) / tun.sum()
        out[u] = dict(ori_pref=float(np.degrees(oris[i])), sf_pref=float(sfs[j]), ori_mei=float(np.degrees(oris[im])),
                      sf_mei=float(sfs[jm]), d_ori=float(d), r_mei=float(L[im].max() / L.max()),
                      r_mei_ori=float(tun[im]), circ_var=float(cv), share_ori_above_90=float(np.mean(tun > 0.9)),
                      window=r["grating"]["window"])
    d = np.array([v["d_ori"] for v in out.values()])
    rm = np.array([v["r_mei_ori"] for v in out.values()])
    cv = np.array([v["circ_var"] for v in out.values()])
    s = dict(n=len(d), d_ori_median=float(np.median(d)), share_d_le_15=float(np.mean(d <= 15)),
             share_d_ge_45=float(np.mean(d >= 45)), r_mei_ori_median=float(np.median(rm)),
             share_r_mei_ori_ge_09=float(np.mean(rm >= 0.9)), circ_var_median=float(np.median(cv)),
             sf_ratio_median=float(np.median([v["sf_pref"] / v["sf_mei"] for v in out.values()])))
    results("macaque", "check_preferred_orientation.json").write_text(json.dumps(dict(summary=s, neurons=out), indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
