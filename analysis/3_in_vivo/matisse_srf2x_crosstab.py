"""In vivo size tuning (fast Matisse2 scans): neurons whose sRF_high is at least twice the MRF, against the size-tuning
peak (letter, first Results section and Methods "Summation fields in vivo").

    PYTHONPATH=src .venv/bin/python analysis/3_in_vivo/matisse_srf2x_crosstab.py

Neurons: the selection of Fig. 1b (matisse_size_analysis.selected, RF within 10 deg, summary.json criteria; n 389).
No peak: SI < 0.05, SI = 1 - R(largest disk) / R(max), on the measured curve (grey subtracted) or on the fitted curve
within 0-70 deg (matisse_size_fit.py, fits.json). sRF_high: the measured peak disk or the peak of the fit.
Also the share of in silico neurons without a peak for the same noise disks and for their preferred grating
(matisse_model/optimal_cnn_<scan>.json, noise_si / grating_si).
Writes results/mouse/matisse_size/srf2x_crosstab.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matisse_size_analysis as MA  # noqa: E402
from fu2026_letter_reply.common import fits as FT  # noqa: E402
from fu2026_letter_reply.paths import inputs, inputs_glob, results  # noqa: E402

SI_MIN = 0.05
FINE = np.linspace(0, 35.0, 1401)  # radii of matisse_size_fit.FINE


def table(size, mrf, si):
    ratio, nopk = size / mrf, si < SI_MIN
    big = ratio >= 2
    return dict(n=int(len(size)), median_ratio=float(np.median(ratio)),
                n_2x=int(big.sum()), share_2x=float(big.mean()),
                n_no_peak=int(nopk.sum()), share_no_peak=float(nopk.mean()),
                n_2x_no_peak=int((big & nopk).sum()), share_of_2x_without_peak=float(nopk[big].mean()),
                share_of_no_peak_2x=float(big[nopk].mean()), share_of_peak_2x=float(big[~nopk].mean()),
                median_ratio_no_peak=float(np.median(ratio[nopk])), median_ratio_peak=float(np.median(ratio[~nopk])),
                median_mrf_no_peak=float(np.median(mrf[nopk])), median_mrf_peak=float(np.median(mrf[~nopk])),
                n_no_peak_at_largest_disk=int((nopk & (size >= 69)).sum()))


def main():
    S = json.loads(inputs("mouse", "matisse_size", "summary.json").read_text())
    c = S["criteria"]
    fast = [(s, u, r) for s, d in S["scans"].items() if d.get("protocol") == "fast" for u, r in d["units"].items()]
    sel = {(s, int(u)) for s, u, r in fast if MA.selected(r, 10.0, c["min_resp_rel"], c["min_map_rel"])}
    rows = [r for r in json.loads(inputs("mouse", "matisse_size", "fits.json").read_text())["rows"]
            if (r["scan"], r["unit"]) in sel]
    assert len(rows) == len(sel), (len(rows), len(sel))
    mrf = np.array([r["mrf"] for r in rows])
    si_meas = np.array([1 - r["curve"][-1] / np.max(r["curve"]) for r in rows])
    fit = [FT.dog(np.array(r["fit"]["params"]), FINE) for r in rows]
    si_fit = np.array([1 - y[-1] / y.max() for y in fit])
    out = dict(method=__doc__, si_min=SI_MIN,
               measured=table(np.array([r["peak_measured"] for r in rows]), mrf, si_meas),
               fitted=table(np.array([r["fit"]["peak"] for r in rows]), mrf, si_fit))

    ns, gs = [], []
    for f in sorted(inputs_glob("optimal_cnn_2*.json", "mouse", "matisse_model")):
        for x in json.loads(f.read_text())["neurons"].values():
            ns.append(np.nan if x["noise_si"] is None else x["noise_si"])
            gs.append(np.nan if x["grating_si"] is None else x["grating_si"])
    ns, gs = np.array(ns, float), np.array(gs, float)
    ok = np.isfinite(ns) & np.isfinite(gs)
    out["in_silico"] = dict(n=int(ok.sum()), share_no_peak_noise=float(np.mean(ns[ok] < SI_MIN)),
                            share_no_peak_grating=float(np.mean(gs[ok] < SI_MIN)))
    path = results("mouse", "matisse_size", "srf2x_crosstab.json")
    path.write_text(json.dumps(out, indent=1))
    for k in ("measured", "fitted", "in_silico"):
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in out[k].items()})
    print("wrote", path)


if __name__ == "__main__":
    main()
