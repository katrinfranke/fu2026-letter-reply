"""Summation fields of the in vivo size-tuning curves (fast Matisse2 scans) from fitted curves.
Input: results/mouse/matisse_size/summary.json (matisse_size_analysis.py).

    PYTHONPATH=src .venv/bin/python scripts/mouse/matisse_size_fit.py [--offset 5 10] [--protocol fast]

Curve per neuron: the cross-validated best-direction disk curve minus grey (grey = diameter 0 = 0; disks 10-70 deg in
10 deg steps). Method (chosen after tests on 12 neurons):
  1. PCHIP interpolation of the measured points onto a 0.5-deg grid of radii (shape-preserving: no peak is invented
     between samples; a DoG fitted to the 8 points alone puts tall peaks at 1-2 deg for neurons peaking at 10 deg);
  2. difference of integrated Gaussians (common.fits.dog, Sceniak et al. 1999) fitted to the interpolated curve with
     R0 fixed at 0 (the grey response), bounded least squares from the pipeline's 9 starts (widths scaled to the
     35-deg largest radius). RoG is not used: with R0 = 0 it cannot follow curves that fall below grey.
Read-outs (diameters, deg): fitted peak (the largest response of the fit within 0-70; "no peak" when it lies at the
end of the range), the slope rule on the fit (common.size_tuning.slope_field, 0.1% of the range per deg, no smoothing),
R^2 of the fit to the 8 measured points. Stability: the same on each cross-validation half.
Writes results/mouse/matisse_size/fits.json and results/figs/matisse_size/fits_off<offset>.png / .pdf.
"""
# The docstring above is stored in fits.json ("method") and is kept verbatim from the original run, old paths included:
# run this as python pipeline/mouse/matisse_size_fit.py; the figure fits_off<offset>.png it mentions was cut (diagnostic).
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matisse_size_analysis as A  # noqa: E402
from fu2026_letter_reply.common import fits as FT  # noqa: E402
from fu2026_letter_reply.common.size_tuning import slope_field  # noqa: E402
from fu2026_letter_reply.paths import inputs, results  # noqa: E402

warnings.filterwarnings("ignore")
RMAX = 35.0
FINE = np.linspace(0, RMAX, 1401)
DENSE = np.arange(0, RMAX + 1e-9, 0.5)


def dog0(x, y):
    """common.fits.dog with R0 = 0, the pipeline's bounds and 9 starts (widths scaled to RMAX)."""
    s = RMAX / FT.MACAQUE_MAX_RADIUS
    span = max(y.max() - y[0], 1e-6)
    lo, hi = [0, 0.01 * s, 0, 0], [20 * span, 3 * s, 20 * span, 10 * s]
    best = None
    for w in (0.1 * s, 0.2 * s, 0.4 * s):
        for ratio in (0.5, 2, 5):
            sol = least_squares(lambda p: FT.dog(np.r_[0, p], x) - y, np.clip([1.5 * span, w, 0.5 * span, ratio * w], lo, hi),
                                bounds=(lo, hi))
            if best is None or sol.cost < best.cost:
                best = sol
    return np.r_[0, best.x]


def fit_curve(D, y):
    """D: disk diameters (deg, without 0); y: response - grey. -> read-outs."""
    R, yy = np.r_[0.0, np.asarray(D) / 2], np.r_[0.0, y]
    if np.asarray(D).max() < 2 * RMAX - 1:  # e.g. 17601-6-16 (to 60 deg) is not on this grid
        return None
    p = dog0(DENSE, PchipInterpolator(R, yy)(DENSE))
    yf = FT.dog(p, FINE)
    i = int(np.argmax(yf))
    r2 = float(1 - np.sum((FT.dog(p, R) - yy) ** 2) / np.sum((yy - yy.mean()) ** 2))
    return dict(params=p.tolist(), peak=float(2 * FINE[i]), peak_in_range=bool(i < len(FINE) - 21),
                slope=float(slope_field(FINE, yf, RMAX + 1e-6, sigma=0, step=0.05)["diameter"]), r2=r2, max_over_data=float(yf.max() / yy.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", type=float, nargs="+", default=[5.0, 10.0])
    ap.add_argument("--protocol", default="fast")
    args = ap.parse_args()
    S = json.loads(inputs("mouse", "matisse_size", "summary.json").read_text())
    c = S["criteria"]
    t0 = time.time()
    todo = [(s, u, r) for s, d in S["scans"].items() if d["protocol"] == args.protocol for u, r in d["units"].items()
            if A.selected(r, max(args.offset), c["min_resp_rel"], c["min_map_rel"])]
    rows = []
    for k, (s, u, r) in enumerate(todo):
        D = np.array(r["size"]["D"])
        f = fit_curve(D, np.array(r["size"]["curve"]))
        if f is None:
            continue
        hv = [fit_curve(D, np.array(h)) for h in r["size"]["halves"]]
        rows.append(dict(scan=s, unit=int(u), mrf=r["mrf"]["d25"], offset=r["mrf"]["offset"], peak_measured=r["size"]["peak"], fit=f,
                         halves=[dict(peak=h["peak"], slope=h["slope"]) for h in hv], D=D.tolist(), curve=r["size"]["curve"]))
        if k % 50 == 0:
            print(f"  {k + 1}/{len(todo)} neurons ({time.time() - t0:.0f} s)", flush=True)
    results("mouse", "matisse_size", "fits.json").write_text(json.dumps(dict(method=__doc__, protocol=args.protocol, rows=rows)))
    q = lambda x: f"{np.nanmedian(x):.2f} [{np.nanpercentile(x, 25):.2f}, {np.nanpercentile(x, 75):.2f}]"  # noqa: E731
    for off in args.offset:
        v = [r for r in rows if r["offset"] <= off]
        g = lambda f: np.array([f(r) for r in v], float)  # noqa: E731
        mr, pm = g(lambda r: r["mrf"]), g(lambda r: r["peak_measured"])
        pk, sl, r2 = g(lambda r: r["fit"]["peak"]), g(lambda r: r["fit"]["slope"]), g(lambda r: r["fit"]["r2"])
        nopk = g(lambda r: not r["fit"]["peak_in_range"]).astype(bool)
        good = r2 >= 0.8
        h = np.array([[x["peak"] for x in r["halves"]] for r in v], float)
        hs = np.array([[x["slope"] for x in r["halves"]] for r in v], float)
        print(f"===== {args.protocol} scans, RF within {off:g} deg: n {len(v)} (R^2 >= 0.8: {good.sum()})")
        print(f"  MRF {q(mr)} deg | measured peak {q(pm)} | fitted peak {q(pk)} (no peak in range {nopk.mean() * 100:.0f}%) | slope rule on fit {q(sl)}")
        for lab, x in (("measured peak", pm), ("fitted peak", pk), ("slope rule on fit", sl)):
            print(f"  {lab:18s} / MRF: all {q(x / mr)}, R^2 >= 0.8 {q((x / mr)[good])} | < 1x MRF {np.mean(x / mr < 1) * 100:.0f}%, "
                  f">= 2x {np.mean(x / mr >= 2) * 100:.0f}%, >= 3x {np.mean(x / mr >= 3) * 100:.0f}%")
        print(f"  fit R^2 to the points {q(r2)}; fitted max / data max {q(g(lambda r: r['fit']['max_over_data']))}")
        lr = lambda a: np.corrcoef(np.log(a[:, 0]), np.log(a[:, 1]))[0, 1]  # noqa: E731
        print(f"  halves: fitted peak r (log) {lr(h):.2f}, median |log2 A/B| {np.median(np.abs(np.log2(h[:, 0] / h[:, 1]))):.2f}; "
              f"slope rule r (log) {lr(hs):.2f}, median |log2 A/B| {np.median(np.abs(np.log2(hs[:, 0] / hs[:, 1]))):.2f}")


if __name__ == "__main__":
    main()
