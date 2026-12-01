"""RF location, size and reliability from the in vivo and model dot maps (polarity pooled).

    python analysis/3_in_vivo/dotmap_fits.py 26865-5-17 [--units 7606 3435 ...] [--boot 200] [--workers 24]

Inputs: invivo_dots/<scan>.npz (invivo_dot_responses.py) and <scan>_model_cnn.npz (model_dot_responses.py).

Map. Per position, E = sum over black and white dots of (mean^2 - SE^2), map = sqrt(max(E, 0)): the size of the
true response to both polarities, sqrt(black^2 + white^2). For the data, mean and SE over fixation trials of
post - pre (mean^2 - SE^2, SE^2 = sample variance / n, is the unbiased estimate of the squared mean, identical to
averaging x_i x_j over pairs of different trials); for the noise-free model SE = 0.

Smoothing and upsampling (the same linear operation on data and model, so independent of response scale):
Gaussian sigma = 0.5 grid step (zero outside the grid), then cubic zoom of the 9 x 9 grid to 59 x 59 (Jiakun Fu's
resolution). Grid step = 0.05 monitor widths = 3.2 px of the model input = 6.2 deg.

Fitted map (--map): "energy" (default) fits E itself, whose noise outside the RF has zero mean, and multiplies
the fitted SDs by sqrt(2) (for a Gaussian RF the squared map's SD is the amplitude SD / sqrt 2); "amp" fits
sqrt(max(E, 0)), whose clipped square root turns small noise into a positive floor that widens the fit (the
bootstrap intervals of noisy neurons then miss their own estimate). r_map correlates the fitted 9 x 9 maps.

Fit: fu2026_letter_reply.common.rf.fit_rf (the model-MRF fit: map / SD, clipped at 0, correlated 2-D Gaussian, no
offset; fit_err = MSE against the normalised map, good < 0.2). Positions in deg from the monitor centre (x right,
y down = increasing dot_y). Sizes: sigma_major (major-axis SD) and sigma_geo = sqrt(sigma_x sigma_y) (area-based),
in deg; *_dec subtracts the smoothing in quadrature (sqrt(sigma^2 - sigma_s^2), sigma_s = 3.1 deg). The dot
(7.4 deg) blurs data and model maps alike and is not removed.

Flags: fit ok (finite, fit_err < 0.2, sigma between 0.25 and 4 grid steps), centre inside the grid, edge (centre
within one grid step of the grid's border; the RF may be cut off).

Reliability (data only): split-half correlation of the pooled 9 x 9 map (each half pooled as above; 20 random
splits of the trials of every position and polarity, averaged), Spearman-Brown corrected. Bootstrap: trials
resampled with replacement within each position and polarity, ``--boot`` times, map rebuilt and refitted; 95%
intervals of centre, sigma_major and sigma_geo. The model's fitted centre counts as off the data's if its distance
from the data centre exceeds the 95th percentile of the bootstrap centres' distances from it; its size, if it lies
outside the data's 95% interval.

Threshold description (main measures; d25 describes the map best, keep d50 too): on the
amplitude map sqrt(max(E, 0)), smoothed and upsampled as above, the region above 25% / 50% of the peak that is
connected to the peak; size = equal-area diameter (d25, d50), location = response-weighted centroid; flags: region
touches the grid border (RF may be cut off), centroid within one grid step of the border. Bootstrap 95% intervals
of the in vivo d25/d50 and centroid radius as for the fit. Map reliability ("reliability") is computed on the
amplitude map; "reliability_energy" on E. The Gaussian fit on E is kept as a cross-check.

Writes ``FU26_ROOT/results/mouse/<--dir, default invivo_dots>/fits/<scan>[_<tag>].json``.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage

from fu2026_letter_reply.common.geometry import Geometry
from fu2026_letter_reply.common.rf import fit_rf
from fu2026_letter_reply.mouse import GEOMETRY as MODEL_GEOMETRY
from fu2026_letter_reply.paths import inputs, results

N, NUP, SMOOTH_STEPS = 9, 59, 0.5
STEP_DEG = 0.05 * MODEL_GEOMETRY.width * MODEL_GEOMETRY.deg_per_px  # 0.05 monitor widths = 3.2 px = 6.2 deg
UP = Geometry(NUP, NUP, STEP_DEG * N / NUP)  # upsampled map: 59 px over 9 grid steps
SIGMA_S_DEG = SMOOTH_STEPS * STEP_DEG


MAP = "energy"  # set from --map


def energy(mean, se2):
    """mean, se2: (2, 9, 9) per polarity -> (9, 9) E = sum_p mean^2 - se^2 (unbiased; zero-mean noise outside the RF)."""
    return (mean ** 2 - se2).sum(0)


def pooled(mean, se2):
    """The map that is smoothed and fitted: E itself ("energy") or sqrt(max(E, 0)) ("amp")."""
    e = energy(mean, se2)
    return e if MAP == "energy" else np.sqrt(np.clip(e, 0, None))


def smooth_up(m):
    return ndimage.zoom(ndimage.gaussian_filter(m, SMOOTH_STEPS, mode="constant"), NUP / N, order=3,
                        mode="nearest", grid_mode=True)


def px_to_deg(p):
    """Upsampled pixel index -> deg from the grid centre."""
    return ((p + 0.5) * N / NUP - 0.5 - (N - 1) / 2) * STEP_DEG


def fit(m9):
    """(9, 9) map indexed [x, y] -> fit summary in deg."""
    up = smooth_up(m9)
    f = fit_rf(up.T, UP, sigma0_px=NUP / N * 1.5)  # rows = y
    if not np.isfinite(f["fit_err"]) or f["sigma_x_px"] is None:
        return dict(ok=False, inside=False, edge=False, x=np.nan, y=np.nan, sigma_major=np.nan, sigma_geo=np.nan,
                    fit_err=float("inf"))
    k = np.sqrt(2) if MAP == "energy" else 1.0  # Gaussian RF: SD of the squared map = amplitude SD / sqrt(2)
    sg_fit = float(np.sqrt(f["sigma_x_px"] * f["sigma_y_px"]) * UP.deg_per_px)
    sm_fit = f["sigma_major_deg"]
    sg, sm = k * sg_fit, k * sm_fit
    x, y = px_to_deg(f["x"]), px_to_deg(f["y"])
    half = (N - 1) / 2 * STEP_DEG
    inside = bool(abs(x) <= half and abs(y) <= half)
    ok = bool(f["fit_err"] < 0.2 and 0.25 * STEP_DEG <= sm <= 4 * STEP_DEG)
    return dict(ok=ok, inside=inside, edge=bool(inside and max(abs(x), abs(y)) > half - STEP_DEG),
                x=float(x), y=float(y), sigma_major=float(sm), sigma_geo=sg, fit_err=float(f["fit_err"]),
                sigma_major_dec=float(k * np.sqrt(max(sm_fit ** 2 - SIGMA_S_DEG ** 2, 0))),
                sigma_geo_dec=float(k * np.sqrt(max(sg_fit ** 2 - SIGMA_S_DEG ** 2, 0))))


THRESHOLDS = (0.25, 0.5)


def amp_map(mean, se2):
    """sqrt(max(E, 0)): the polarity-pooled response amplitude whose region the thresholds describe."""
    return np.sqrt(np.clip(energy(mean, se2), 0, None))


def regions(m9):
    """Threshold description of a (9, 9) amplitude map [x, y]: per threshold t, the region of the smoothed,
    upsampled map above t x peak that is connected to the peak; equal-area diameter (deg), response-weighted
    centroid (deg from the grid centre), and whether the region touches the border of the grid."""
    up = np.clip(smooth_up(m9), 0, None).T  # rows = y
    if up.max() <= 0:
        return {f"d{int(100 * t)}": dict(ok=False) for t in THRESHOLDS}
    yy, xx = np.indices(up.shape)
    pk = np.unravel_index(up.argmax(), up.shape)
    out = {}
    for t in THRESHOLDS:
        lab, _ = ndimage.label(up >= t * up.max())
        reg = lab == lab[pk]
        w = np.where(reg, up, 0.0)
        cx, cy = px_to_deg((w * xx).sum() / w.sum()), px_to_deg((w * yy).sum() / w.sum())
        half = (N - 1) / 2 * STEP_DEG
        border = bool(reg[0].any() or reg[-1].any() or reg[:, 0].any() or reg[:, -1].any())
        out[f"d{int(100 * t)}"] = dict(ok=True, diameter=float(2 * np.sqrt(reg.sum() / np.pi) * UP.deg_per_px),
                                       x=float(cx), y=float(cy), touches_border=border,
                                       edge=bool(max(abs(cx), abs(cy)) > half - STEP_DEG))
    return out


def conditions(d):
    fx = d["fixed"]
    x, y, lv = (np.round(d[c][fx], 3) for c in ("dot_x", "dot_y", "dot_level"))
    xs, ys, levels = np.unique(x), np.unique(y), np.unique(lv)
    idx = [[[np.where((x == xv) & (y == yv) & (lv == l_))[0] for yv in ys] for xv in xs] for l_ in levels]
    return idx, xs, ys, levels


def stats(resp, idx):
    """resp: (trials,) -> mean, se2 (2, 9, 9)."""
    mean, se2 = np.zeros((2, N, N)), np.zeros((2, N, N))
    for p in range(2):
        for i in range(N):
            for j in range(N):
                v = resp[idx[p][i][j]]
                mean[p, i, j], se2[p, i, j] = v.mean(), v.var(ddof=1) / len(v)
    return mean, se2


def neuron(job):
    resp, idx, mean_m, n_boot, seed, job_map = job
    rng = np.random.default_rng(seed)
    global MAP
    MAP = job_map
    st = stats(resp, idx)
    dmap, mmap = pooled(*st), pooled(mean_m, 0.0)
    damp, mamp = amp_map(*st), amp_map(mean_m, 0.0)
    out = dict(data=fit(dmap), model=fit(mmap), r_map=float(np.corrcoef(damp.ravel(), mamp.ravel())[0, 1]),
               r_map_energy=float(np.corrcoef(dmap.ravel(), mmap.ravel())[0, 1]),
               regions_data=regions(damp), regions_model=regions(mamp))
    # split-half reliability of the pooled map
    rs, rs_e = [], []
    for _ in range(20):
        halves = [[[[None] * N for _ in range(N)] for _ in range(2)] for _ in range(2)]
        for p in range(2):
            for i in range(N):
                for j in range(N):
                    t = rng.permutation(idx[p][i][j])
                    halves[0][p][i][j], halves[1][p][i][j] = t[::2], t[1::2]
        sa, sb = stats(resp, halves[0]), stats(resp, halves[1])
        for lst, f in ((rs, amp_map), (rs_e, energy)):
            a, b = f(*sa).ravel(), f(*sb).ravel()
            lst.append(np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan)
    sb_ = lambda r: float(2 * r / (1 + r))  # noqa: E731  Spearman-Brown
    out["reliability"] = sb_(float(np.nanmean(rs)))  # amplitude map (what the thresholds describe)
    out["reliability_energy"] = sb_(float(np.nanmean(rs_e)))
    # bootstrap of the data fit
    bx, by, bsm, bsg = [], [], [], []
    breg = {k: dict(diameter=[], x=[], y=[]) for k in out["regions_data"]}
    for _ in range(n_boot):
        bi = [[[rng.choice(idx[p][i][j], len(idx[p][i][j])) for j in range(N)] for i in range(N)] for p in range(2)]
        bst = stats(resp, bi)
        for k, r in regions(amp_map(*bst)).items():
            if r["ok"]:
                for c in ("diameter", "x", "y"):
                    breg[k][c].append(r[c])
        f = fit(pooled(*bst))
        if np.isfinite(f["fit_err"]):
            bx.append(f["x"]); by.append(f["y"]); bsm.append(f["sigma_major"]); bsg.append(f["sigma_geo"])
    qq = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    out["compare_regions"] = {}
    for k, b in breg.items():
        rd, rm = out["regions_data"][k], out["regions_model"][k]
        if len(b["x"]) < 0.5 * n_boot or not (rd["ok"] and rm["ok"]):
            continue
        bd = np.hypot(np.array(b["x"]) - rd["x"], np.array(b["y"]) - rd["y"])
        ci = qq(b["diameter"])
        dist = float(np.hypot(rm["x"] - rd["x"], rm["y"] - rd["y"]))
        r95 = float(np.percentile(bd, 95))
        out["compare_regions"][k] = dict(
            boot_n=len(b["x"]), diameter_ci=ci, centroid_r95=r95, distance=dist, centroid_off=bool(dist > r95),
            ratio=rm["diameter"] / rd["diameter"], size_off=bool(not ci[0] <= rm["diameter"] <= ci[1]))
    D, M = out["data"], out["model"]
    if len(bx) >= 0.5 * n_boot and np.isfinite(D["x"]):
        bd = np.hypot(np.array(bx) - D["x"], np.array(by) - D["y"])
        q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
        out["boot"] = dict(n=len(bx), centre_r95=float(np.percentile(bd, 95)), x=q(bx), y=q(by),
                           sigma_major=q(bsm), sigma_geo=q(bsg))
        if np.isfinite(M["x"]):
            dist = float(np.hypot(M["x"] - D["x"], M["y"] - D["y"]))
            out["compare"] = dict(
                distance=dist, centre_off=bool(dist > out["boot"]["centre_r95"]),
                ratio_sigma_major=M["sigma_major"] / D["sigma_major"], ratio_sigma_geo=M["sigma_geo"] / D["sigma_geo"],
                size_off_major=bool(not q(bsm)[0] <= M["sigma_major"] <= q(bsm)[1]),
                size_off_geo=bool(not q(bsg)[0] <= M["sigma_geo"] <= q(bsg)[1]))
    else:
        out["boot"] = dict(n=len(bx))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("--units", type=int, nargs="*")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dir", default="invivo_dots", help="results/mouse/<dir>")
    ap.add_argument("--map", choices=("energy", "amp"), default="energy",
                    help="fit E = sum_p mean^2 - SE^2 (sizes x sqrt 2) or sqrt(max(E, 0))")
    args = ap.parse_args()
    d, m = np.load(inputs("mouse", args.dir, f"{args.scan}.npz")), np.load(inputs("mouse", args.dir, f"{args.scan}_model_cnn.npz"))
    assert np.array_equal(d["unit_ids"], m["unit_ids"])
    idx, xs, ys, levels = conditions(d)
    resp = (d["post"] - d["pre"])[:, d["fixed"]]
    mx, my, ml = (np.round(m[c], 3) for c in ("dot_x", "dot_y", "dot_level"))
    mean_m = np.zeros((len(d["unit_ids"]), 2, N, N))
    for c in range(len(mx)):
        mean_m[:, list(levels).index(ml[c]), list(xs).index(mx[c]), list(ys).index(my[c])] = m["responses"][:, c]
    ks = range(len(d["unit_ids"])) if not args.units else [int(np.where(d["unit_ids"] == u)[0][0]) for u in args.units]
    jobs = [(resp[k], idx, mean_m[k], args.boot, 1000 + int(d["unit_ids"][k]), args.map) for k in ks]
    res = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for n_done, (k, r) in enumerate(zip(ks, ex.map(neuron, jobs)), 1):
            res[str(int(d["unit_ids"][k]))] = r
            if n_done % 10 == 0 or n_done == len(jobs):
                print(f"  {args.scan}: {n_done}/{len(jobs)} neurons", flush=True)
    out = results("mouse", args.dir, "fits")
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(scan=args.scan, map=args.map, step_deg=STEP_DEG, smoothing_sigma_deg=SIGMA_S_DEG, n_boot=args.boot,
                grid_half_extent_deg=(N - 1) / 2 * STEP_DEG, dot_diameter_deg=0.06 / 0.05 * STEP_DEG)
    path = out / f"{args.scan}{'_' + args.tag if args.tag else ''}.json"
    path.write_text(json.dumps(dict(meta=meta, neurons=res), indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
