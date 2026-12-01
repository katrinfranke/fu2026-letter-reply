"""Matisse2 noise as a size-tuning stimulus on the mouse model, done like the grating: find the
optimal static noise pattern and its phase (position) in the centre, then expand it in disks.

    CUDA_VISIBLE_DEVICES=1 python pipeline/mouse/matisse_model_optimal.py \
        [--keys 28340-2-18:u2438 ...] [--role cnn]

Patterns: the stored Matisse2 noise of scan 18023-5-5 (matisse_model_size.stimulus_parts: full-field movie per direction,
orientation-filtered noise, coherence 32, contrast gain 1.28, mostly clipped to black / white), frame 0 of each of the 8
directions, 3 x 3 block mean to the model grid (36 x 64, 1.94 deg / px as the screen), deviation from 128 mapped to input
units around the model grey (x = gray + (p - 128) / 255 x (pixel_max - pixel_min), clipped), i.e. the stimulus at its
in vivo contrast. Phase = spatial shift of the texture (np.roll, -8..8 model px in x and y, 289 positions; the drift
within a 0.5-s trial only moves it ~3 px). Optimal pattern = the (direction, shift) with the largest response inside a
hard disk of the neuron's grating summation field at 100% (record size_tuning['100'].gsf95, as the 'gsf' window of the
grating search), centred on the RF. Size tuning: that pattern in hard disks of 0-70 deg diameter (1-deg steps, grey
outside), as the grating curve (preferred grating of the record at 100%, its stored phase); both read out with the
reply's slope rule (size_tuning.slope_field, mouse rate / step, disks up to the largest unclipped one).
Writes results/mouse/matisse_model/optimal_<role>_<scan>.json per scan (--scans; the letter's n = 1,324 with finite
fields) or optimal_<role>.json (--keys, with the patterns). The original's example figure (plotted with the figure
module and the superseded final_figure_de.json) was cut.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matisse_model_size as MS  # noqa: E402
from fu2026_letter_reply.paths import inputs, inputs_glob  # noqa: E402

SHIFT = 8
DIAMS = np.arange(0, 71, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", nargs="*", default=MS.EX)
    ap.add_argument("--role", default="cnn", choices=("cnn", "seedsib"))
    ap.add_argument("--scans", nargs="*", default=None,
                    help="population mode: every record of these scans' datasets; one json per scan, no pattern stored")
    args = ap.parse_args()
    import torch
    from fu2026_letter_reply.common import stimuli
    from fu2026_letter_reply.common.size_tuning import slope_field, slope_kwargs
    from fu2026_letter_reply.mouse.fu_twin import FuTwin
    dirs, full, _, _, (H, W) = MS.stimulus_parts()
    tex = full[:, 0].reshape(len(dirs), H // 3, 3, W // 3, 3).mean((2, 4)) - 128  # (8, 36, 64), frame 0, around grey
    shifts = [(dy, dx) for dy in range(-SHIFT, SHIFT + 1) for dx in range(-SHIFT, SHIFT + 1)]
    cand = np.stack([np.roll(t, s, axis=(0, 1)) for t in tex for s in shifts])  # (8 * 289, 36, 64)
    out = dict(stimulus_scan=MS.SCAN_STIM, diameters=DIAMS.tolist(), neurons={})
    by_scan = {}
    if args.scans:
        for scan in args.scans:
            ds = f"{scan}_fu_top75_n150_slope_mrf_gsf" + ("_seedsib" if args.role == "seedsib" else "")
            by_scan[scan] = sorted(p.stem for p in inputs_glob("u*.json", "mouse", ds, "records"))
    else:
        for k in args.keys:
            by_scan.setdefault(k.split(":")[0], []).append(k.split(":")[1])
    import time
    t0 = time.time()
    for scan, us in by_scan.items():
        if args.scans:
            out = dict(stimulus_scan=MS.SCAN_STIM, diameters=DIAMS.tolist(), scan=scan, neurons={})
        twin = FuTwin(scan, device="cuda", role=args.role)
        g, un = twin.geometry, twin.units
        scale = (un.pixel_max - un.pixel_min) / 255.0
        ds = f"{scan}_fu_top75_n150_slope_mrf_gsf" + ("_seedsib" if args.role == "seedsib" else "")
        for nu, u in enumerate(us):
            r = json.loads(inputs("mouse", ds, "records", f"{u}.json").read_text())
            if "size_tuning" not in r or not np.isfinite(r["size_tuning"].get("100", {}).get("gsf95", np.nan)):
                print(f"skip {scan}:{u} (no grating size tuning in the record)", flush=True)
                continue
            idx = r["index"]
            x0, y0 = g.px_to_deg(r["rf"]["x"], r["rf"]["y"], px_origin=twin.px_origin)
            gr = r["size_tuning"]["100"]
            win = stimuli.disk(g, x0, y0, gr["gsf95"] / 2)
            clip = lambda x: np.clip(x, un.pixel_min, un.pixel_max).astype(np.float32)  # noqa: E731
            with torch.no_grad():
                Rc = np.asarray(twin.respond(clip(un.gray + cand * scale * win), [idx])[:, 0], float)
            b = int(np.argmax(Rc))
            pat = cand[b] * scale
            dk = np.stack([stimuli.disk(g, x0, y0, d / 2) for d in DIAMS])
            G_ = stimuli.grating(g, gr["ori"], gr["sf_cpd"], gr["phase"]) * gr["amplitude"]
            with torch.no_grad():
                Rn = np.asarray(twin.respond(clip(un.gray + dk * pat), [idx])[:, 0], float)
                Rg = np.asarray(twin.respond(clip(un.gray + dk * G_), [idx])[:, 0], float)
            maxr = g.max_disk_radius_deg
            fn = slope_field(DIAMS / 2, Rn, maxr, **slope_kwargs("mouse"))
            fg = slope_field(DIAMS / 2, Rg, maxr, **slope_kwargs("mouse"))
            keep = DIAMS / 2 <= maxr + 1e-9
            out["neurons"][f"{scan}:{u}"] = dict(
                direction=dirs[b // len(shifts)], shift_px=list(shifts[b % len(shifts)]), centre_response=float(Rc[b]),
                centre_response_median_candidate=float(np.median(Rc)), window_deg=gr["gsf95"],
                noise_curve=Rn.tolist(), grating_curve=Rg.tolist(),
                noise_field=fn["diameter"], grating_field=fg["diameter"],
                noise_peak=float(DIAMS[keep][np.argmax(Rn[keep])]), grating_peak=float(DIAMS[keep][np.argmax(Rg[keep])]),
                noise_si=float((Rn[keep].max() - Rn[keep][-1]) / (Rn[keep].max() - Rn[0])),
                grating_si=float((Rg[keep].max() - Rg[keep][-1]) / (Rg[keep].max() - Rg[0])),
                pattern=pat.tolist(), rf_deg=[float(x0), float(y0)], mei=r["sizes"]["mei"])
            v = out["neurons"][f"{scan}:{u}"]
            if args.scans:
                v.pop("pattern")
                if (nu + 1) % 25 == 0 or nu + 1 == len(us):
                    print(f"[{time.strftime('%H:%M:%S')}] {scan} {nu + 1}/{len(us)} ({time.time() - t0:.0f} s)", flush=True)
                continue
            print(f"{scan}:{u}: noise field {v['noise_field']:.0f} deg (peak {v['noise_peak']:.0f}, SI {v['noise_si']:.2f}; dir "
                  f"{v['direction']}, shift {v['shift_px']}) | grating field {v['grating_field']:.0f} deg (peak "
                  f"{v['grating_peak']:.0f}, SI {v['grating_si']:.2f}) | MEI {v['mei']:.0f}", flush=True)
        if args.scans:
            (MS.OUT / f"optimal_{args.role}_{scan}.json").write_text(json.dumps(out))
            print(f"[{time.strftime('%H:%M:%S')}] wrote {scan}", flush=True)
        del twin
        torch.cuda.empty_cache()
    if args.scans:
        print("ALL DONE", flush=True)
        return
    (MS.OUT / f"optimal_{args.role}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
