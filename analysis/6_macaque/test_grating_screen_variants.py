"""Macaque: test variants of the preferred-grating screen behind the size tuning. In the current
screen (100%, MEI-sized disk, log SF grid 0.37-5.9 cpd) 32% of neurons prefer <= 0.74 cpd, under 0.6 cycles per window,
i.e. nearly a luminance step (check_preferred_orientation.py).

    CUDA_VISIBLE_DEVICES=0 python -W ignore analysis/6_macaque/test_grating_screen_variants.py [--limit N]

Variants (all on the shipped twin, set fu2026_v1_slope_mrf_gsf, the 233 neurons with slope fields):
  base     the stored preferred grating; size tuning recomputed here (checks the read-out against the stored curves)
  floor    option 2: the stored 100% screening landscape restricted to SF >= 1 cycle per window (1 / window diameter)
  c56      a new screen at 56% Michelson (the pipeline's level nearest 50%), same window, same 36 x 21 x 36 grid
Each variant: the grating at its screening phase in disks on the 100% sparse-noise RF centre at 100% (sRF_high, SI) and
at the MEI's contrast (amplitude of mei_contrast.json, sRF_low), slope rule 5%/deg as the reply. Also per variant: the
preferred SF, |ori - MEI orientation| (as check_preferred_orientation.py), the 100% landscape response of the chosen
(ori, SF) relative to the unconstrained 100% optimum.
Writes results/macaque/test_grating_screen_variants.json (log: logs/test_grating_screen_variants.log on the share).
"""
import argparse
import json
import time

import numpy as np

from fu2026_letter_reply.macaque import sets as M3  # noqa: E402
from fu2026_letter_reply.common.energy import energy_diameter  # noqa: E402
from fu2026_letter_reply.common.size_tuning import (MICHELSON, preferred_grating, size_tuning_curves, slope_field,  # noqa: E402
                                               slope_kwargs, suppression_index)
from fu2026_letter_reply.common.stimuli import disk  # noqa: E402
from fu2026_letter_reply.macaque import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.macaque.twin import MacaqueTwin  # noqa: E402
from fu2026_letter_reply.paths import inputs, results  # noqa: E402


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    t0 = time.time()
    D = M3.load()
    chk = json.loads(inputs("macaque", "check_preferred_orientation.json").read_text())["neurons"]
    units = list(D)[: args.limit]
    twin = MacaqueTwin(role="shipped")
    amp100, amp56 = twin.units.amplitude(MICHELSON["100"]), twin.units.amplitude(MICHELSON["56"])
    amp_mei = json.loads(M3.ds_path("mei_contrast.json").read_text())["amplitude"]
    kw = slope_kwargs("macaque")
    mx = G.max_disk_radius_deg
    out = {}
    for n, u in enumerate(units):
        r = json.loads(M3.ds_path("records", f"{u}.json").read_text())
        a = np.load(M3.ds_path("records", f"{u}.npz"))
        idx = int(u[1:])
        L = a["grating_responses_100"].astype(float)
        oris, sfs, phs = a["grating_oris_100"], a["grating_sfs_cpd_100"], a["grating_phases_100"]
        cx, cy = r["grating"]["window_centre_px"]
        x0, y0 = G.px_to_deg(cx, cy, px_origin=twin.px_origin)
        diam = energy_diameter(a["mei"], G)
        win = disk(G, x0, y0, diam / 2)
        sel = {}
        i, j, k = np.unravel_index(np.argmax(L), L.shape)
        sel["base"] = (i, j, k)
        ok = sfs >= 1 / diam - 1e-9
        Lf = np.where(ok[None, :, None], L, -np.inf)
        sel["floor"] = np.unravel_index(np.argmax(Lf), L.shape)
        b56 = preferred_grating(twin, [idx], oris, sfs, phs, amp56, windows={idx: win}, keep_responses=False)[idx]
        sel["c56"] = (int(np.argmin(abs(oris - b56["ori"]))), int(np.argmin(abs(sfs - b56["sf_cpd"]))),
                      int(np.argmin(abs(phs - b56["phase"]))))
        radii = np.asarray(a["radii_deg"], float)
        e = dict(window_deg=float(diam), sf_floor=float(1 / diam), mei_ori=chk[u]["ori_mei"], si_stored=D[u]["si"],
                 hi_stored=D[u]["hi"], lo_stored=D[u]["lo"])
        for name, (i_, j_, k_) in sel.items():
            ori, sf, ph = float(oris[i_]), float(sfs[j_]), float(phs[k_])
            c100 = size_tuning_curves(twin, idx, r["rf"]["x"], r["rf"]["y"], ori, sf, amp100, radii, [ph])[:, 0]
            cmei = size_tuning_curves(twin, idx, r["rf"]["x"], r["rf"]["y"], ori, sf, amp_mei, radii, [ph])[:, 0]
            d = abs(np.degrees(ori) - chk[u]["ori_mei"]) % 180
            e[name] = dict(ori=float(np.degrees(ori)), sf=sf, phase=ph, d_ori=float(min(d, 180 - d)),
                           r100_rel=float(L[i_, j_].max() / L.max()),
                           hi=slope_field(radii, c100, mx, **kw)["diameter"], lo=slope_field(radii, cmei, mx, **kw)["diameter"],
                           si=suppression_index(radii, c100, mx))
            if name == "base":
                e[name]["curve_err"] = float(np.max(abs(c100 - a["curve_100"])) / np.ptp(a["curve_100"]))
        out[u] = e
        if n % 20 == 0:
            el = time.time() - t0
            log(f"{n + 1}/{len(units)} {u}: base sf {e['base']['sf']:.2f} hi {e['base']['hi']:.2f} lo {e['base']['lo']:.2f} | "
                f"floor sf {e['floor']['sf']:.2f} hi {e['floor']['hi']:.2f} lo {e['floor']['lo']:.2f} | c56 sf "
                f"{e['c56']['sf']:.2f} hi {e['c56']['hi']:.2f} lo {e['c56']['lo']:.2f}; {el:.0f} s, "
                f"eta {el / (n + 1) * (len(units) - n - 1) / 60:.1f} min")
    S = {}
    low = np.array([out[u]["base"]["sf"] <= 0.75 for u in out])
    for name in ("base", "floor", "c56"):
        V = lambda k: np.array([out[u][name][k] for u in out], float)  # noqa: E731
        hi, lo, si = V("hi"), V("lo"), V("si")
        mei = np.array([D[u]["mei"] for u in out])
        s = dict(sf_median=float(np.median(V("sf"))), share_sf_le_074=float(np.mean(V("sf") <= 0.75)),
                 d_ori_median=float(np.median(V("d_ori"))), share_d_ori_le_15=float(np.mean(V("d_ori") <= 15)),
                 r100_rel_median=float(np.median(V("r100_rel"))), hi_median=float(np.nanmedian(hi)),
                 lo_median=float(np.nanmedian(lo)), si_median=float(np.nanmedian(si)), share_si_ge_01=float(np.mean(si >= 0.1)),
                 share_lo_below_hi=float(np.mean(lo < hi)), mei_over_hi=float(np.nanmedian(mei / hi)),
                 mei_over_lo=float(np.nanmedian(mei / lo)))
        for m, lab in ((low, "base_lowSF"), (~low, "base_otherSF")):
            s[lab] = dict(n=int(m.sum()), hi=float(np.nanmedian(hi[m])), lo=float(np.nanmedian(lo[m])),
                          si=float(np.nanmedian(si[m])))
        S[name] = s
    S["base_curve_err_max"] = float(max(out[u]["base"]["curve_err"] for u in out))
    S["base_reproduces_stored_hi"] = float(np.median([abs(out[u]["base"]["hi"] - out[u]["hi_stored"]) for u in out]))
    p = results("macaque", "test_grating_screen_variants" + (f"_test{args.limit}" if args.limit else "") + ".json")
    p.write_text(json.dumps(dict(summary=S, neurons=out), indent=1))
    log(json.dumps(S, indent=1))
    log(f"RUN DONE {p} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
