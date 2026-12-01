"""Fu et al.'s Suppl. Fig. S5 in vivo, restricted to target neurons whose S5 cut lies beyond sRF_low (far surround only). Responses from s5_invivo_extract.py; statistics as s5_invivo_stats.py.

    python analysis/3_in_vivo/s5_invivo_faronly.py [--thr 0.01 0.05]

Per target neuron (day-1 unit u<unit>): Fu's stored MEI, mask and surrounds (the images shown in vivo) and the paper
model's size tuning, from one of two sources:
  --source s5 (default): <day1>_fu_n200_s5_mrf_gsf, every target neuron, current protocol (run_fu_s5_slope.sh:
      sparse-noise RF centre, MEI-window grating, fixed phase); sRF_low = the pipeline's slope field (summation_rule.json);
  --source old: <day1>_fu_n150_mrf_gsf, 150 per scan (first rerun: RF-centred, 30-deg grating window); sRF_low = the
      slope rule (common.size_tuning.slope_field, 0.1%/deg) recomputed on its MEI-contrast curve.
sRF_low is a disk on the size-tuning centre. S5 removes the surround energy outside Fu's extended mask
(common.masks.extended_mask); "far only" = at most --thr of that removed energy lies inside sRF_low (the in silico
definition used for the seed-sibling subset). 26728-1-15 (suppressive only) has no size tuning and drops out;
26614-7-12 is not in the paper's facilitatory set ("all" includes it).
Writes results/mouse/s5_invivo_faronly_s5.json (s5) or s5_invivo_faronly.json (old). Both are read by the letter's
number summary. The old source's datasets <day1>_fu_n150_mrf_gsf (first rerun) are not made by this repository
(superseded protocol); they are read from the baseline results (FU26_BASELINE).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s5_invivo_stats import load, summarise  # noqa: E402
from fu2026_letter_reply.common import stimuli  # noqa: E402
from fu2026_letter_reply.common.masks import extended_mask  # noqa: E402
from fu2026_letter_reply.common.records import Dataset  # noqa: E402
from fu2026_letter_reply.common.size_tuning import slope_field  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.paths import results  # noqa: E402  (writes only; records via Dataset, which reads the overlay)


SOURCES = {"old": "{day1}_fu_n150_mrf_gsf", "s5": "{day1}_fu_n200_s5_mrf_gsf"}
SOURCE = "s5"


def geometry(day1, unit, cache={}):
    key = (day1, unit)
    if key in cache:
        return cache[key]
    ds = Dataset("mouse", SOURCES[SOURCE].format(day1=day1))
    nid = f"u{unit}"
    if not ds.input("records", f"{nid}.json").exists():
        cache[key] = None
        return None
    r, a = ds.load(nid)
    if "curve_mei" not in a.files or "radii_deg" not in a.files:  # a few records lack the size tuning
        cache[key] = None
        return None
    rule = ds.read_json("summation_rule.json")["neurons"].get(nid, {})
    if SOURCE == "s5":  # the pipeline's slope rule on the current protocol (sparse-noise centre, MEI-window grating, fixed phase)
        lo, hi = rule.get("slope", np.nan), rule.get("slope100", np.nan)
        lo, hi = (np.nan if v is None else v for v in (lo, hi))
    else:
        lo = slope_field(a["radii_deg"], a["curve_mei"], G.max_disk_radius_deg)["diameter"]
        hi = slope_field(a["radii_deg"], a["curve_100"], G.max_disk_radius_deg)["diameter"]
    si = rule.get("si100", np.nan)
    cx, cy = r["grating"]["window_centre_px"]
    x0, y0 = G.px_to_deg(cx, cy, px_origin=0.5)
    ext = extended_mask(a["mask"])
    out = dict(lo=float(lo), hi=float(hi), si=float(si) if si is not None else np.nan,
               mei_d=G.equal_area_diameter(a["mask"]), ext_d=G.equal_area_diameter(ext))
    if np.isfinite(lo):
        disk = stimuli.disk(G, x0, y0, lo / 2) > 0.5
        for kind in ("facilitatory", "suppressive"):
            e = (a[kind] - a["mei"] * a["mask"]) ** 2
            removed = e * (1 - ext)
            far = e * ~disk
            out[f"{kind}_removed_inside"] = float((removed * disk).sum() / max(removed.sum(), 1e-12))
            out[f"{kind}_removed_share"] = float(removed.sum() / e.sum())
            out[f"{kind}_far_removed"] = float((far * (1 - ext)).sum() / max(far.sum(), 1e-12))
    cache[key] = out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, nargs="+", default=[0.01, 0.05])
    ap.add_argument("--source", choices=tuple(SOURCES), default="s5",
                    help="s5: <day1>_fu_n200_s5_mrf_gsf (all target neurons, current slope protocol; run_fu_s5_slope.sh); "
                         "old: <day1>_fu_n150_mrf_gsf (first rerun, 150 per scan, slope rule recomputed on its curves)")
    args = ap.parse_args()
    global SOURCE
    SOURCE = args.source
    rows = load(False)
    for r in rows:
        r["geo"] = geometry(r["mouse"], r["day1_unit"])
    num = {}
    paper = {"fac": ("26726-1-13", "26865-5-17", "26872-7-18"), "sup": ("26865-5-17", "26872-7-18")}
    for kind, long in (("fac", "facilitatory"), ("sup", "suppressive")):
        have = [r for r in rows if r["geo"] is not None and np.isfinite(r["geo"]["lo"])]
        g = lambda v, k: np.array([r["geo"][k] for r in v], float)  # noqa: E731
        print(f"===== {long}: pairs with size tuning {len(have)} of {len(rows)}; sRF_low {np.median(g(have, 'lo')):.1f} deg, "
              f"extended mask {np.median(g(have, 'ext_d')):.1f} deg, MEI {np.median(g(have, 'mei_d')):.1f} deg; "
              f"removed surround energy {100 * np.median(g(have, long + '_removed_share')):.0f}%, of the far surround "
              f"{100 * np.median(g(have, long + '_far_removed')):.0f}%")
        for lab, sel in (("paper set", lambda r: r["mouse"] in paper[kind]), ("all", lambda r: True)):
            v = [r for r in have if sel(r)]
            summarise(v, kind, f"{lab}, with sRF_low", num)
            for thr in args.thr:
                sub = [r for r in v if r["geo"][f"{long}_removed_inside"] <= thr]
                summarise(sub, kind, f"{lab}, far only <= {100 * thr:.0f}%", num)
                for si_lab, f in (("SI<0.05", lambda r: r["geo"]["si"] < 0.05), ("SI>=0.1", lambda r: r["geo"]["si"] >= 0.1)):
                    summarise([r for r in sub if f(r)], kind, f"{lab}, far only <= {100 * thr:.0f}%, {si_lab}", num)
    # old protocol -> s5_invivo_faronly.json (kept), current protocol -> s5_invivo_faronly_s5.json
    results("mouse", f"s5_invivo_faronly{'' if SOURCE == 'old' else '_s5'}.json").write_text(json.dumps(num, indent=1))


if __name__ == "__main__":
    main()
