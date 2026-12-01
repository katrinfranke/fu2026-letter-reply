"""Lab only (DataJoint). In vivo size tuning (Jiakun Fu's Matisse2 disk / annulus scans, 2017-18) with the dot map of the same scan:
single-trial responses of every unit.

    set -a; . ~/.dj_env; set +a
    python analysis/lab_extraction/matisse_size_extract.py [18799-4-18 ...] [--max-units N]

Stimuli (pipeline_stimulus.matisse2, interleaved with stimulus.SingleDot in the same scan): drifting orientation-filtered
noise (coherence 32, 0.5 s) in a disk (inner contrast 1.28, outer 0) or an annulus (inner 0, outer 1.28) of radius
aperture_r on one aperture centre per scan, 8 directions, 100 trials per size x direction. Sizes and positions are in
fractions of the monitor width (as SingleDot; 0.05 width = 6.2 deg in our dot-map convention). In the "fast" scans
the gratings follow each other without grey (onsets 0.52 s apart); in the older ("slow") scans each has a ~1.5-1.7 s grey
pre-blank, opened by a "clear" flip: onset = the second flip there (the first extraction of the slow scans read
the response during the pre-blank).

Per trial the response is as in invivo_dot_responses.py (Jiakun's TrialResFast): the spike-inferred trace (here
pipeline_reso, segmentation 3, spike_method 5, the method of Jiakun's size tables) on the scan's frame times
(stimulus.Sync, every nfields-th frame, plus the unit's ms_delay), filtered with a Hamming window of
2 * int(0.25 // dframe) + 1 frames; ``post`` = filtered trace 0.25 s after onset, ``pre`` = 0.25 s before it. Trials
whose flips lie outside the recording are dropped. No fixation selection.

Writes FU26_ROOT/results/mouse/matisse_size/<scan>.npz: unit_ids, field, mask type (soma / artifact, Jiakun's mask
classification), position (um); per Matisse2 trial: trial_idx, ori, inner/outer contrast, aperture_r, aperture_x/y,
speed, transition, post, pre (units x trials, prefix m_); per dot trial: trial_idx, dot_x, dot_y, dot_level, size,
post, pre (prefix d_).
"""
import argparse
import os
import sys
import time

import datajoint as dj
import numpy as np
from datajoint import blob
from scipy import interpolate

from fu2026_letter_reply.paths import results

LATENCY = 0.25
FAST = ("17601-7-4", "17604-5-8", "18799-4-18", "18979-2-5")


def connect():
    for k in ("DJ_HOST", "DJ_USER", "DJ_PASS"):
        if k not in os.environ:
            sys.exit(f"set {k} in the environment (set -a; . ~/.dj_env; set +a)")
    dj.config["database.host"] = os.environ["DJ_HOST"]
    dj.config["database.user"] = os.environ["DJ_USER"]
    dj.config["database.password"] = os.environ["DJ_PASS"]
    return dj.conn()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scans", nargs="*", default=list(FAST))
    ap.add_argument("--max-units", type=int, default=0, help="first N units only (timing test)")
    args = ap.parse_args()
    c = connect()
    q = lambda s, a=None: list(c.query(s, args=a, as_dict=True).fetchall())  # noqa: E731
    U = lambda b: np.asarray(blob.unpack(b))  # noqa: E731
    W = "animal_id=%s AND session=%s AND scan_idx=%s"
    out_dir = results("mouse", "matisse_size")
    out_dir.mkdir(parents=True, exist_ok=True)
    for scan in args.scans:
        t0 = time.time()
        K = tuple(int(v) for v in scan.split("-"))
        nf = q(f"SELECT nfields FROM pipeline_reso.`_scan_info` WHERE {W}", K)[0]["nfields"]
        ft0 = U(q(f"SELECT frame_times FROM pipeline_stimulus.`_sync` WHERE {W}", K)[0]["frame_times"]).squeeze()[::nf]
        dframe = float(np.median(np.diff(ft0)))
        h = np.hamming(2 * int(LATENCY // dframe) + 1)
        units = q(f"SELECT u.unit_id, u.field, i.ms_delay, i.um_x, i.um_y, i.um_z, m.type FROM pipeline_reso.`__scan_set__unit` u "
                  "JOIN pipeline_reso.`__scan_set__unit_info` i USING (animal_id, session, scan_idx, pipe_version, segmentation_method, unit_id) "
                  "LEFT JOIN pipeline_reso.`__mask_classification__type` m USING (animal_id, session, scan_idx, pipe_version, field, channel, segmentation_method, mask_id) "
                  f"WHERE u.animal_id=%s AND u.session=%s AND u.scan_idx=%s AND u.segmentation_method=3 ORDER BY u.unit_id", K)
        seen, uniq = set(), []
        for u in units:  # one row per unit (several classification methods possible)
            if u["unit_id"] not in seen:
                seen.add(u["unit_id"])
                uniq.append(u)
        units = uniq[:args.max_units] if args.max_units else uniq
        dmax = max(u["ms_delay"] for u in units) / 1000
        mt = q("SELECT t.trial_idx, t.flip_times, m.ori, m.inner_contrast, m.outer_contrast, m.aperture_r, m.aperture_x, m.aperture_y, "
               "m.inner_speed, m.aperture_transition FROM pipeline_stimulus.trial t JOIN pipeline_stimulus.matisse2 m USING (condition_hash) "
               f"WHERE t.animal_id=%s AND t.session=%s AND t.scan_idx=%s ORDER BY t.trial_idx", K)
        dt = q("SELECT t.trial_idx, t.flip_times, d.dot_x, d.dot_y, d.dot_level, d.dot_xsize FROM pipeline_stimulus.trial t "
               f"JOIN pipeline_stimulus.single_dot d USING (condition_hash) WHERE t.animal_id=%s AND t.session=%s AND t.scan_idx=%s ORDER BY t.trial_idx", K)
        sets = {}
        for pfx, tr in (("m", mt), ("d", dt)):
            # stimulus onset: the first flip, or the second when the first is a "clear" flip before a grey pre-blank (slow
            # Matisse2 scans: first -> second flip = pre_blank_period ~1.5-1.7 s; as neuro_data's stimulus_onset)
            fl = [U(t["flip_times"]).ravel() for t in tr]
            on = np.array([f[1] if len(f) > 1 and f[1] - f[0] > 0.1 else f[0] for f in fl])
            last = np.array([U(t["flip_times"]).ravel()[-1] for t in tr])
            sets[pfx] = dict(tr=tr, on=on, last=last)
        log(f"{scan}: {len(units)} units ({nf} fields, dframe {dframe:.3f} s), {len(mt)} Matisse2 and {len(dt)} dot trials; "
            f"metadata in {time.time() - t0:.0f} s")
        resp = {p: dict(post=np.full((len(units), len(s["tr"])), np.nan, np.float32), pre=np.full((len(units), len(s["tr"])), np.nan, np.float32))
                for p, s in sets.items()}
        keep = {}
        for k, u in enumerate(units):
            tr = U(q(f"SELECT trace FROM pipeline_reso.`__activity__trace` WHERE {W} AND segmentation_method=3 AND spike_method=5 AND unit_id=%s",
                     (*K, int(u["unit_id"])))[0]["trace"]).squeeze().astype(float)
            m = min(len(ft0), len(tr))
            fr = ft0[:m] + u["ms_delay"] / 1000
            spik = interpolate.interp1d(fr, np.convolve(tr[:m], h, mode="same"))
            for p, s in sets.items():
                if p not in keep:  # Jiakun's valid flips, frame-time limits over all units
                    keep[p] = (s["on"] > ft0[0] - 1) & (s["last"] < ft0[m - 1] - dmax - LATENCY - 1.0) & (s["on"] - LATENCY > fr[0])
                kk = keep[p]
                resp[p]["post"][k, kk] = spik(s["on"][kk] + LATENCY)
                resp[p]["pre"][k, kk] = spik(s["on"][kk] - LATENCY)
            if k % 200 == 0:
                log(f"  {scan}: {k + 1}/{len(units)} units ({time.time() - t0:.0f} s)")
        f = lambda tr, key, kk: np.array([float(t[key]) for t in tr])[kk]  # noqa: E731
        km, kd = keep["m"], keep["d"]
        mtr, dtr = sets["m"]["tr"], sets["d"]["tr"]
        np.savez_compressed(
            out_dir / f"{scan}.npz", scan=scan, latency=LATENCY, dframe=dframe, nfields=nf,
            unit_ids=np.array([u["unit_id"] for u in units]), field=np.array([u["field"] for u in units]),
            mask_type=np.array([u["type"] or "" for u in units]), um=np.array([[u["um_x"], u["um_y"], u["um_z"]] for u in units], float),
            m_trial_idx=f(mtr, "trial_idx", km).astype(int), m_ori=f(mtr, "ori", km), m_inner=f(mtr, "inner_contrast", km),
            m_outer=f(mtr, "outer_contrast", km), m_r=f(mtr, "aperture_r", km), m_x=f(mtr, "aperture_x", km), m_y=f(mtr, "aperture_y", km),
            m_speed=f(mtr, "inner_speed", km), m_transition=f(mtr, "aperture_transition", km), m_onset=sets["m"]["on"][km],
            m_post=resp["m"]["post"][:, km], m_pre=resp["m"]["pre"][:, km],
            d_trial_idx=f(dtr, "trial_idx", kd).astype(int), d_x=f(dtr, "dot_x", kd), d_y=f(dtr, "dot_y", kd), d_level=f(dtr, "dot_level", kd),
            d_size=f(dtr, "dot_xsize", kd), d_onset=sets["d"]["on"][kd], d_post=resp["d"]["post"][:, kd], d_pre=resp["d"]["pre"][:, kd])
        log(f"{scan}: wrote {out_dir / (scan + '.npz')} ({km.sum()} Matisse2, {kd.sum()} dot trials kept; {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
