"""In vivo size tuning and MRF of the same neurons (Matisse2 disk scans with interleaved dots).
Input: results/mouse/matisse_size/<scan>.npz (matisse_size_extract.py).

    python pipeline/mouse/matisse_size_analysis.py [scans ...] [--max-offset 5 10]

Units: deg = monitor-width fraction x 124.1 (0.05 width = 6.2 deg, the dot-map convention of dotmap_fits.py);
positions from the monitor centre, y down.

MRF (per unit, the dots of the same scan, the recipe of dotmap_fits.py on this scan's grid): per position and
polarity mean and SE^2 of post - pre; energy E = sum_p mean^2 - SE^2; amplitude sqrt(max(E, 0)); Gaussian smoothing
0.5 grid step, cubic upsampling to ~1 deg; region above 25% of the peak connected to it; d25 = equal-area diameter,
centre = response-weighted centroid; flags: region touches the grid border. Reliability: split-half correlation of the
amplitude map (10 random splits, Spearman-Brown).

Size tuning: disk trials (inner contrast > 0, outer 0); radius 0 = grey (baseline). Response = post. Preferred
direction chosen on one random half of the trials of every condition (largest mean over disk sizes), curve = means of
the other half at that direction; swapped and averaged (cross-validated: no selection bias in the curve). Diameter
D = 2 r. Measures on the curve minus grey: peak diameter (largest response), d95 (smallest diameter, linearly
interpolated, reaching 95% of the peak), SI = (peak - largest disk) / peak. Responsive: one-sided rank-sum of the
held-out trials at (preferred direction, peak size) against grey, p < 0.001 in both halves. Curve reliability:
correlation of the two halves' curves (each at its own other-half direction).

Selection (in order; counts per step printed): soma; response reliability >= 0.9 (split-half over the whole Matisse2
response matrix, response_reliability; independent of the size measures); responsive; MRF found and not touching the
grid border; map reliability >= 0.5; RF centre within --max-offset deg of the aperture centre (5 = main, 10 reported);
also curve reliability >= 0.7 (selected(); the counts printed per scan are without it).
Writes results/mouse/matisse_size/summary.json (per unit) and prints the population summary.

Known reproducibility issue (not changed in the port): every random split (response
reliability, cross-validated size tuning, map reliability) draws from ONE generator, ``rng = default_rng(0)`` in main(),
consumed in scan order (sorted file names) and unit order, and map_reliability only for candidate units. The split of a
neuron therefore depends on every unit processed before it; changing the scan list, the unit filter or a criterion
changes the curves of all later neurons (the plan records 0.85 instead of the letter's sRF_high / MRF median 0.81 for
a re-run). The letter's summary.json was made with the default call (all nine extracted scans).
"""
import argparse
import json

import numpy as np
from scipy import ndimage
from scipy.stats import mannwhitneyu

from fu2026_letter_reply.paths import inputs, inputs_glob, results

DEG_PER_WIDTH = 124.1
FAST = ("17601-7-4", "17604-5-8", "18799-4-18", "18979-2-5")
UP_DEG = 1.0


def dot_index(z):
    x, y, lv = np.round(z["d_x"], 4), np.round(z["d_y"], 4), z["d_level"]
    xs, ys, levels = np.unique(x), np.unique(y), np.unique(lv)
    idx = [[[np.where((x == xv) & (y == yv) & (lv == l_))[0] for yv in ys] for xv in xs] for l_ in levels]
    return idx, xs, ys


def amp_map(resp, idx):
    nx, ny = len(idx[0]), len(idx[0][0])
    E = np.zeros((nx, ny))
    for p in range(len(idx)):
        for i in range(nx):
            for j in range(ny):
                v = resp[idx[p][i][j]]
                v = v[np.isfinite(v)]
                if len(v) > 1:
                    E[i, j] += v.mean() ** 2 - v.var(ddof=1) / len(v)
    return np.sqrt(np.clip(E, 0, None))


def mrf(m, xs, ys):
    """m: (nx, ny) amplitude map -> d25 diameter, centroid (deg), border flag."""
    sx, sy = np.median(np.diff(xs)) * DEG_PER_WIDTH, np.median(np.diff(ys)) * DEG_PER_WIDTH
    sm = ndimage.gaussian_filter(m, 0.5, mode="constant")
    zx, zy = sx / UP_DEG, sy / UP_DEG
    up = np.clip(ndimage.zoom(sm, (zx, zy), order=3, mode="nearest", grid_mode=True), 0, None)
    if up.max() <= 0:
        return dict(ok=False)
    gx = (np.arange(up.shape[0]) + 0.5) / zx - 0.5
    gy = (np.arange(up.shape[1]) + 0.5) / zy - 0.5
    X = np.interp(gx, np.arange(len(xs)), xs) * DEG_PER_WIDTH
    Y = np.interp(gy, np.arange(len(ys)), ys) * DEG_PER_WIDTH
    pk = np.unravel_index(up.argmax(), up.shape)
    lab, _ = ndimage.label(up >= 0.25 * up.max())
    reg = lab == lab[pk]
    w = np.where(reg, up, 0.0)
    cx = float((w.sum(1) * X).sum() / w.sum())
    cy = float((w.sum(0) * Y).sum() / w.sum())
    border = bool(reg[0].any() or reg[-1].any() or reg[:, 0].any() or reg[:, -1].any())
    return dict(ok=True, d25=float(2 * np.sqrt(reg.sum() * UP_DEG ** 2 / np.pi)), x=cx, y=cy, border=border)


def map_reliability(resp, idx, rng, n=10):
    rs = []
    for _ in range(n):
        h = [[[[None] * len(idx[0][0]) for _ in idx[0]] for _ in idx] for _ in range(2)]
        for p in range(len(idx)):
            for i in range(len(idx[0])):
                for j in range(len(idx[0][0])):
                    t = rng.permutation(idx[p][i][j])
                    h[0][p][i][j], h[1][p][i][j] = t[::2], t[1::2]
        a, b = (amp_map(resp, hh).ravel() for hh in h)
        rs.append(np.corrcoef(a, b)[0, 1])
    r = float(np.nanmean(rs))
    return 2 * r / (1 + r)


def d95(D, c):
    pk = c.max()
    if pk <= 0:
        return np.nan
    i = int(np.argmax(c >= 0.95 * pk))
    if i == 0:
        return float(D[0])
    return float(np.interp(0.95 * pk, [c[i - 1], c[i]], [D[i - 1], D[i]]))


def response_reliability(post, z, rng, n=10):
    """Split-half reliability of the whole Matisse2 response matrix (every disk, annulus and grey condition x
    direction; trials of each condition split at random into halves), Spearman-Brown corrected, mean over n splits.
    Independent of any size measure, so a cut on it does not favour a curve shape."""
    keys = np.stack([z["m_inner"], z["m_outer"], z["m_r"], z["m_ori"]], 1)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    groups = [np.where(inv == g)[0] for g in range(inv.max() + 1)]
    groups = [g for g in groups if len(g) >= 4]
    rs = []
    for _ in range(n):
        a, b = [], []
        for g in groups:
            g = rng.permutation(g)
            a.append(post[g[::2]].mean())
            b.append(post[g[1::2]].mean())
        rs.append(np.corrcoef(a, b)[0, 1])
    r = float(np.nanmean(rs))
    return 2 * r / (1 + r)


def size_tuning(post, z, rng):
    disk = (z["m_inner"] > 0) & (z["m_outer"] == 0)
    grey = disk & (z["m_r"] == 0)
    radii = np.unique(z["m_r"][disk & (z["m_r"] > 0)])
    dirs = np.unique(z["m_ori"][disk])
    cells = {(r, d): np.where(disk & (z["m_r"] == r) & (z["m_ori"] == d))[0] for r in radii for d in dirs}
    ann = (z["m_inner"] == 0) & (z["m_outer"] > 0)
    aradii = np.unique(z["m_r"][ann])
    cells.update({("a", r, d): np.where(ann & (z["m_r"] == r) & (z["m_ori"] == d))[0] for r in aradii for d in dirs})
    gi = np.where(grey)[0]
    halves = [{}, {}]
    for k, v in cells.items():
        v = rng.permutation(v)
        halves[0][k], halves[1][k] = v[::2], v[1::2]
    g = rng.permutation(gi)
    gh = [g[::2], g[1::2]]
    curves, pvals, prefs, acurves = [], [], [], []
    for a, b in ((0, 1), (1, 0)):
        pref = max(dirs, key=lambda d: np.mean([post[halves[a][(r, d)]].mean() for r in radii]))
        base = post[gh[b]].mean()
        cur = np.array([post[halves[b][(r, pref)]].mean() for r in radii]) - base
        acurves.append(np.array([post[halves[b][("a", r, pref)]].mean() for r in aradii]) - base)
        ipk = int(np.argmax(cur))
        pvals.append(mannwhitneyu(post[halves[b][(radii[ipk], pref)]], post[gh[b]], alternative="greater").pvalue)
        curves.append(cur)
        prefs.append(float(pref))
    c = np.mean(curves, 0)
    D = 2 * radii * DEG_PER_WIDTH
    rel = float(np.corrcoef(*curves)[0, 1])
    pk = c.max()
    ac = np.mean(acurves, 0) if len(aradii) else np.array([])
    return dict(D=D.tolist(), curve=c.tolist(), halves=[x.tolist() for x in curves], pref=prefs, p=[float(p) for p in pvals],
                ann_D=(2 * aradii * DEG_PER_WIDTH).tolist(), ann_curve=ac.tolist(), ann_frac=(ac / pk if pk > 0 else ac * np.nan).tolist(),
                responsive=bool(max(pvals) < 1e-3), curve_rel=rel, peak=float(D[int(np.argmax(c))]), d95=d95(D, c),
                si=float((pk - c[-1]) / pk) if pk > 0 else np.nan)


MIN_CURVE_REL = 0.7  # the two halves' size curves must agree (r >= 0.7); applied at selection time


def selected(r, off, min_resp_rel=0.9, min_map_rel=0.5, min_curve_rel=MIN_CURVE_REL):
    """The selection, in order: soma (implicit), response reliability, responsive, curve reliability (correlation of
    the two cross-validation halves' size curves), MRF found and not at the grid border, map reliability, RF centre
    within ``off`` deg of the aperture centre."""
    m, s = r["mrf"], r["size"]
    return bool(r["resp_rel"] >= min_resp_rel and s["responsive"] and np.nan_to_num(s["curve_rel"], nan=-1) >= min_curve_rel
                and m["ok"] and not m["border"] and m["rel"] >= min_map_rel and m["offset"] <= off)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scans", nargs="*", default=None, help="default: every extracted scan")
    ap.add_argument("--max-offset", type=float, nargs="+", default=[5.0, 10.0])
    ap.add_argument("--min-map-rel", type=float, default=0.5)
    ap.add_argument("--min-resp-rel", type=float, default=0.9)
    ap.add_argument("--out", default="summary.json", help="output file in results/mouse/matisse_size (summary.json feeds Fig. 1b)")
    args = ap.parse_args()
    if not args.scans:
        args.scans = sorted(p.stem for p in inputs_glob("*.npz", "mouse", "matisse_size") if "_" not in p.stem)  # skip archived (_wrongonset)
    rng = np.random.default_rng(0)  # ONE generator for all scans and units (see the module docstring); kept as in the letter's run
    out = {}
    for scan in args.scans:
        p = inputs("mouse", "matisse_size", f"{scan}.npz")
        if not p.exists():
            print(f"{scan}: not extracted yet")
            continue
        with np.load(p) as f:  # load once: indexing a compressed npz decompresses the array on every access
            z = {k: f[k] for k in f.files}
        idx, xs, ys = dot_index(z)
        ax, ay = float(np.unique(z["m_x"])[0]) * DEG_PER_WIDTH, float(np.unique(z["m_y"])[0]) * DEG_PER_WIDTH
        dresp = z["d_post"] - z["d_pre"]
        rows = {}
        classified = bool((z["mask_type"] != "").any())  # 18799-2-21 has no soma / artifact classification: every unit
        protocol = "fast" if np.median(np.diff(np.sort(z["m_onset"]))) < 1.0 else "slow"
        steps = dict(soma=0, resp_rel=0, responsive=0, mrf_ok=0, map_rel=0, **{f"offset<={o:g}": 0 for o in args.max_offset})
        for k, u in enumerate(z["unit_ids"]):
            if classified and z["mask_type"][k] != "soma":
                continue
            steps["soma"] += 1
            rr = response_reliability(z["m_post"][k], z, rng)
            st = size_tuning(z["m_post"][k], z, rng)
            m = mrf(amp_map(dresp[k], idx), xs, ys)
            if m["ok"]:
                m["offset"] = float(np.hypot(m["x"] - ax, m["y"] - ay))
            # map reliability only where it can still matter (costly)
            cand = rr >= args.min_resp_rel and st["responsive"] and m["ok"] and not m["border"] and m["offset"] <= max(args.max_offset)
            m["rel"] = map_reliability(dresp[k], idx, rng) if cand else np.nan
            rows[int(u)] = dict(resp_rel=rr, mrf=m, size=st)
            if rr >= args.min_resp_rel:
                steps["resp_rel"] += 1
                if st["responsive"]:
                    steps["responsive"] += 1
                    if m["ok"] and not m["border"]:
                        steps["mrf_ok"] += 1
                        if cand and m["rel"] >= args.min_map_rel:
                            steps["map_rel"] += 1
                            for o in args.max_offset:
                                steps[f"offset<={o:g}"] += m["offset"] <= o
        out[scan] = dict(aperture_deg=[ax, ay], dot_step_deg=[float(np.median(np.diff(xs)) * DEG_PER_WIDTH), float(np.median(np.diff(ys)) * DEG_PER_WIDTH)],
                         dot_size_deg=float(np.unique(z["d_size"])[0] * DEG_PER_WIDTH), speed=float(np.unique(z["m_speed"])[0]),
                         classified=classified, protocol=protocol, steps=steps, units=rows)
        print(f"== {scan} ({protocol}{'' if classified else ', no soma classification: all units'}): aperture at ({ax:.1f}, {ay:.1f}) deg; dots {out[scan]['dot_size_deg']:.1f} deg every "
              f"{out[scan]['dot_step_deg'][0]:.1f} x {out[scan]['dot_step_deg'][1]:.1f} deg | " + ", ".join(f"{k} {v}" for k, v in steps.items()), flush=True)
    results("mouse", "matisse_size", args.out).write_text(json.dumps(dict(
        criteria=dict(min_resp_rel=args.min_resp_rel, min_map_rel=args.min_map_rel, max_offset=args.max_offset), scans=out)))
    allr = [(s, r) for s, d in out.items() for r in d["units"].values()]
    q = lambda x: f"{np.nanmedian(x):.1f} [{np.nanpercentile(x, 25):.1f}, {np.nanpercentile(x, 75):.1f}]"  # noqa: E731
    for off in args.max_offset:
        sel = [(s, r) for s, r in allr if selected(r, off, args.min_resp_rel, args.min_map_rel)]
        if not sel:
            continue
        g = lambda f: np.array([f(r) for _, r in sel], float)  # noqa: E731
        pk, dd, mr, si = g(lambda r: r["size"]["peak"]), g(lambda r: r["size"]["d95"]), g(lambda r: r["mrf"]["d25"]), g(lambda r: r["size"]["si"])
        print(f"RF centre within {off:g} deg of the aperture: n {len(sel)} ({', '.join(f'{s} {sum(1 for s2, _ in sel if s2 == s)}' for s in out)})")
        print(f"   MRF d25 {q(mr)} deg | peak diameter {q(pk)} | d95 {q(dd)} | SI {q(si)} | curve rel {q(g(lambda r: r['size']['curve_rel']))}")
        print(f"   peak / MRF {q(pk / mr)} | d95 / MRF {q(dd / mr)} | peaks {dict(zip(*np.unique(np.round(pk).astype(int), return_counts=True)))}")
        for prot in ("fast", "slow"):
            ss = [r for s_, r in sel if out[s_]["protocol"] == prot]
            if ss:
                g2 = lambda f: np.array([f(r) for r in ss], float)  # noqa: E731
                print(f"   {prot}: n {len(ss)} | d95 / MRF {q(g2(lambda r: r['size']['d95'] / r['mrf']['d25']))} | "
                      f"peak / MRF {q(g2(lambda r: r['size']['peak'] / r['mrf']['d25']))}")
        # surround alone: annulus response / disk peak at the smallest hole at least as large as the field (max of MRF and d95)
        af = []
        for _, r in sel:
            D, f = np.array(r["size"]["ann_D"]), np.array(r["size"]["ann_frac"])
            lim = max(r["mrf"]["d25"], r["size"]["d95"])
            if len(D) and (D >= lim).any():
                af.append((float(D[D >= lim][0]), float(f[D >= lim][0])))
        if af:
            af = np.array(af)
            print(f"   annulus (surround alone) at the first hole >= max(MRF, d95): n {len(af)}, hole {q(af[:, 0])} deg, "
                  f"response / disk peak {q(af[:, 1])}; > 0.1 in {np.mean(af[:, 1] > 0.1) * 100:.0f}%")


if __name__ == "__main__":
    main()
