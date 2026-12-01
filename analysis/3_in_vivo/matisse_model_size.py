"""The stored Matisse2 noise movies of scan 18023-5-5 and the measured aperture profile, the stimulus of the model
size tuning with in vivo noise (stage F). Library for matisse_model_optimal.py; run alone it only
fetches the movies (lab only, DataJoint).

    set -a; . ~/.dj_env; set +a; python analysis/3_in_vivo/matisse_model_size.py --fetch

Stimulus = the stored Matisse2 movies (pipeline_stimulus.matisse2 'movie', uint8, 108 x 192 x 30 frames = 0.5 s at
60 Hz, pattern 64 x 36 screen-width units; drifting orientation-filtered noise, coherence 32, contrast gain 1.28, noise
seed 1 for every condition) of scan 18023-5-5, fetched to results/mouse/matisse_model/movies_18023-5-5.npz and
disks_ori0_18023-5-5.npz (fetch()):
  full field   per direction (8), the largest disk (r 0.282) inside 0.25 screen widths of the aperture centre, the
               smallest annulus (r 0.2) outside (same texture, r 0.997 where both are on)
  aperture     the measured Matisse2 aperture profile: per disk radius, mean |pixel - 128| of the ori-0 disk movie
               over frames, binned by distance from the aperture centre, divided by the full-field value (soft edge
               about 0.1 screen width)

Cut in the port: the original main() also ran the soft-aperture disks on three example neurons
(examples_<role>.json, GPU) and plotted them with the figure module; the letter uses matisse_model_optimal.py only.
"""
import argparse
import os

import numpy as np

from fu2026_letter_reply.paths import inputs, results

OUT = results("mouse", "matisse_model")  # written here; read through inputs("mouse", "matisse_model", ...)
SCAN_STIM = "18023-5-5"
DEG_PER_WIDTH = 124.1
RADII = (0.0, 0.040, 0.081, 0.121, 0.161, 0.202, 0.242, 0.282)
EX = ["28340-2-18:u2438", "28543-3-18:u3544", "26865-5-17:u6572"]  # example neurons (matisse_model_optimal --keys default)


def fetch():
    """Movies of SCAN_STIM: per direction the r 0.282 disk and r 0.2 annulus, and every disk radius at ori 0."""
    import pymysql
    from datajoint import blob
    c = pymysql.connect(host=os.environ["DJ_HOST"], user=os.environ["DJ_USER"], password=os.environ["DJ_PASS"])
    cur = c.cursor()
    a, s, sc = SCAN_STIM.split("-")
    cur.execute("SELECT DISTINCT m.condition_hash, m.ori, m.aperture_r, m.inner_contrast, m.outer_contrast, m.aperture_x, "
                "m.aperture_y FROM pipeline_stimulus.matisse2 m JOIN pipeline_stimulus.trial t USING (condition_hash) "
                "WHERE t.animal_id=%s AND t.session=%s AND t.scan_idx=%s", (a, s, sc))
    mv, disks, meta = {}, {}, None
    for h, ori, r, ci, co, ax, ay in cur.fetchall():
        r, ci, co, ori = float(r), float(ci), float(co), float(ori)
        want = (r == 0.282 and ci > 0) or (r == 0.2 and co > 0) or (ori == 0 and ci > 0)
        if not want:
            continue
        cur.execute("SELECT movie FROM pipeline_stimulus.matisse2 WHERE condition_hash=%s", (h,))
        m = np.asarray(blob.unpack(cur.fetchone()[0]))
        if (r == 0.282 and ci > 0) or (r == 0.2 and co > 0):
            mv[f"{'disk' if ci > 0 else 'ann'}_{int(ori)}"] = m
        if ori == 0 and ci > 0:
            disks[f"r{r:.3f}"] = m
        meta = (float(ax), float(ay))
    np.savez_compressed(OUT / f"movies_{SCAN_STIM}.npz", **mv, meta=np.array(meta + (0.2,)))
    np.savez_compressed(OUT / f"disks_ori0_{SCAN_STIM}.npz", **disks)


def stimulus_parts():
    """Full-field movies (8, 30, 108, 192) and the aperture profile alpha(radius index, distance in widths)."""
    z = np.load(inputs("mouse", "matisse_model", f"movies_{SCAN_STIM}.npz"))
    zd = np.load(inputs("mouse", "matisse_model", f"disks_ori0_{SCAN_STIM}.npz"))
    ax, ay = float(z["meta"][0]), float(z["meta"][1])
    H, W = z["disk_0"].shape[:2]
    yy, xx = np.mgrid[:H, :W]
    rr = np.hypot(xx + 0.5 - (W / 2 + ax * W), yy + 0.5 - (H / 2 - ay * W)) / W
    dirs = sorted(int(k.split("_")[1]) for k in z.files if k.startswith("disk_"))
    full = np.stack([np.where((rr < 0.25)[..., None], z[f"disk_{d}"], z[f"ann_{d}"]) for d in dirs])  # (8, H, W, T)
    full = np.moveaxis(full, -1, 1).astype(np.float64)  # (8, T, H, W)
    ref = np.abs(full[dirs.index(0)] - 128).mean(0)  # full-field amplitude, ori 0
    bins = np.arange(0, 0.62, 0.005)
    prof = []
    for r in RADII:
        dm = np.abs(np.moveaxis(zd[f"r{r:.3f}"], -1, 0).astype(np.float64) - 128).mean(0)
        a = np.array([dm[(rr >= b) & (rr < b + 0.005)].sum() / max(ref[(rr >= b) & (rr < b + 0.005)].sum(), 1e-9)
                      if ((rr >= b) & (rr < b + 0.005)).any() else np.nan for b in bins])
        a = np.clip(np.nan_to_num(a, nan=0.0), 0, 1)
        a[bins + 0.0025 > 0.45] = 0.0  # beyond every edge (largest disk ends at ~0.37): grey
        prof.append(a)
    return dirs, full, bins + 0.0025, np.array(prof), (H, W)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="fetch the movies from DataJoint (lab only; needs ~/.dj_env)")
    args = ap.parse_args()
    if args.fetch:
        fetch()
        print("wrote", OUT / f"movies_{SCAN_STIM}.npz", OUT / f"disks_ori0_{SCAN_STIM}.npz")


if __name__ == "__main__":
    main()
