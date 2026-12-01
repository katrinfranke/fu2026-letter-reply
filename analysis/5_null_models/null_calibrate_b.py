"""How strong must Model B's normalization be for its ground truth to be as size-tuned as Fu's suppressed neurons?

    python analysis/5_null_models/null_calibrate_b.py [--scales 1 2 4 8 16 32] [--n 30]

The Model B ground truth (models/null_fu/26865-5-17/gauss_norm/ground_truth.npz: same filters and pool) with its pool
weight w multiplied by each scale (w was calibrated to Fu's natural-image modulation ratio 0.84; ground_truth.py),
through the null pipeline's own protocol (null_pipeline.protocol: 100% sparse-noise RF centre, preferred grating in a
30-deg disk, size tuning at the MEI contrast and 100%, best of 36 phases) on ``--n`` neurons of the 150. Reports the
suppression index at 100% and at the MEI contrast (common.size_tuning.suppression_index) and the slope field.
Writes results/mouse/null_calibrate_b.json; analysis/5_null_models/run.sh then picks the scale whose median SI at 100% is closest to 0.25
(null_strongb_summary.py --choose; the letter's stronger Model B = pool x2, tag gauss_norm_x2). GPU.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from null_pipeline import RADII, protocol  # noqa: E402
from fu2026_letter_reply.common.size_tuning import MICHELSON, slope_field, suppression_index  # noqa: E402
from fu2026_letter_reply.common.units import equal_rms_amplitude, mei_rms_contrast  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY as G  # noqa: E402
from fu2026_letter_reply.mouse.ground_truth import GroundTruthTwin  # noqa: E402
from fu2026_letter_reply.mouse.null import null_dirs, null_input, null_twin  # noqa: E402
from fu2026_letter_reply.paths import results  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", type=float, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    mdir, _ = null_dirs("26865-5-17", "gauss_norm", "fu")
    z = np.load(mdir / "ground_truth.npz")
    twin = null_twin("26865-5-17", mdir, len(z["filters"]), "fu")
    im = np.load(null_input("26865-5-17", "gauss_norm", "images.npz"))
    idx = [int(i) for i in im["index"]][:args.n]
    amp_mei = equal_rms_amplitude(float(np.median([mei_rms_contrast(m, k) for m, k in zip(im["mei"], im["mei_mask"])])))
    amps = {"mei": amp_mei, "100": twin.units.amplitude(MICHELSON["100"])}
    w0 = float(z["pool_w"])
    out = dict(pool_w=w0, neurons=idx, scales={})
    for k in args.scales:
        truth = GroundTruthTwin(z["filters"], twin.units, pool=z["pool"], w=w0 * k, d0=float(z["pool_d0"]))
        prot = protocol(truth, idx, amps)
        si = {c: [suppression_index(RADII, prot[i]["size_tuning"][c]["curve"], G.max_disk_radius_deg) for i in idx] for c in amps}
        fl = {c: [slope_field(RADII, prot[i]["size_tuning"][c]["curve"], G.max_disk_radius_deg)["diameter"] for i in idx] for c in amps}
        e = dict(w=w0 * k, **{f"si_{c}": dict(median=float(np.median(v)), q10=float(np.percentile(v, 10)), q90=float(np.percentile(v, 90)))
                              for c, v in si.items()},
                 **{f"field_{c}": float(np.nanmedian(v)) for c, v in fl.items()})
        out["scales"][str(k)] = e
        print(f"scale {k:g} (w {w0 * k:.3f}): SI 100% {e['si_100']['median']:.2f} [{e['si_100']['q10']:.2f}, {e['si_100']['q90']:.2f}], "
              f"SI MEI {e['si_mei']['median']:.2f}; slope field 100% {e['field_100']:.0f} deg, MEI {e['field_mei']:.0f} deg", flush=True)
        results("mouse", "null_calibrate_b.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
