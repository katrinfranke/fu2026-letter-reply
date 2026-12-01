"""Lab only (DataJoint). In vivo dot-mapping responses (stimulus.SingleDot trials of the Zenodo scan) for the neurons of a records dataset.

    set -a; . ~/.dj_env; set +a
    python analysis/lab_extraction/invivo_dot_responses.py 26865-5-17 --dataset 26865-5-17_fu_top75_n150_mrfc_mrf_gsf

Each Zenodo training scan holds 2,592 SingleDot trials (two runs of 1,296 at its start and end): a 9 x 9 grid of
oval dots (x, y in -0.2..0.2 in steps of 0.05, diameter 0.06; fractions of the monitor width), black (0) or white
(255) on grey 128, 0.23 s on, about 50 ms of grey, the next dot 0.28 s after the last one, in random order.

Per trial the response follows Jiakun Fu's ``jiakun_staticanalyses_RF.TrialResFast`` (staticnet_mei
static_analyses/rf_analyses.py), which we reproduce exactly (checked on four units of 26865-5-17): the
spike-inferred trace (pipeline_meso, spike_method 5, segmentation 6) on the scan's frame times
(stimulus.Sync, every ndepth-th frame, plus the unit's ms_delay), filtered with a Hamming window of
2 * int(0.25 // dframe) + 1 frames; ``post`` = filtered trace 0.25 s after the dot's onset, ``pre`` = 0.25 s
before it. Because dots follow each other with only ~50 ms of grey, ``pre`` falls on the previous dot's
presentation; its position is random, so ``pre`` is not tied to the current dot's position.

Trials whose flips lie outside the recording are dropped as in Jiakun's code.

Fixation (``fixed``): Jiakun's rule (rf_analyses.py EyeParam.find_roi + TrialEyeContour), recomputed here from
pipeline_eye for every scan with one ``--n-sd`` (default 1.4; he chose 1.2-2.0 by hand per scan, and his tables
exist only for a few scans): pupil centres of all frames with a circle fit (FittedPupil.Circle, tracking_method 2);
centre = their median, radius = n_sd x |std over frames (x, y)|; eye times mapped from the behaviour clock
(BehaviorSync) to the stimulus clock (Sync); a trial is fixed if the median pupil centre over the frames between
its first and last flip lies within the radius (trials without eye frames are not fixed). ``fixed_jiakun`` keeps
his stored FixedTrial set where it exists; ``--check-jiakun`` recomputes with his n_sd and reports the agreement.

Writes ``FU26_ROOT/results/mouse/invivo_dots/<scan>.npz``: unit_ids, model index (from the records), per trial
(trial_idx, dot_x, dot_y, dot_level, fixed, fixed_jiakun, run) and responses post/pre (units x trials).

Only unit_id and index are read from the records. The letter's files were made with --dataset
<scan>_fu_top75_n150_mrfc_mrf_gsf (sparse-noise-centred variant of the main sample); the main set
<scan>_fu_top75_n150_slope_mrf_gsf holds the same 150 neurons in the same order (checked on all nine
scans), so either gives the same arrays (only the stored ``dataset`` string differs).
"""
import argparse
import json
import os
import sys

import datajoint as dj
import numpy as np
from datajoint import blob
from scipy import interpolate

from fu2026_letter_reply.paths import inputs_glob, results

LATENCY = 0.25


def connect():
    for k in ("DJ_HOST", "DJ_USER", "DJ_PASS"):
        if k not in os.environ:
            sys.exit(f"set {k} in the environment (set -a; . ~/.dj_env; set +a)")
    dj.config["database.host"] = os.environ["DJ_HOST"]
    dj.config["database.user"] = os.environ["DJ_USER"]
    dj.config["database.password"] = os.environ["DJ_PASS"]
    return dj.conn()


def fixation(q, U, K, n_sd):
    """Jiakun's fixation rule for all trials of scan K: {trial_idx: fixed}, plus centre and radius (pupil px)."""
    W = "animal_id=%s AND session=%s AND scan_idx=%s"
    rows = q(f"SELECT frame_id, center FROM pipeline_eye.`__fitted_pupil__circle` WHERE {W} AND tracking_method=2 "
             f"ORDER BY frame_id", K)
    ix = np.array([r["center"] is not None for r in rows])
    pos = np.vstack([U(r["center"]).ravel()[:2] for r in rows if r["center"] is not None])
    centre = np.median(pos, 0)
    radius = n_sd * np.linalg.norm(np.std(pos, 0))
    beh = U(q(f"SELECT frame_times FROM pipeline_stimulus.`__behavior_sync` WHERE {W}", K)[0]["frame_times"]).squeeze()
    ft = U(q(f"SELECT frame_times FROM pipeline_stimulus.`_sync` WHERE {W}", K)[0]["frame_times"]).squeeze()
    eye_time = U(q(f"SELECT eye_time FROM pipeline_eye.`_eye` WHERE {W}", K)[0]["eye_time"]).squeeze()[ix]
    m = min(len(ft), len(beh))
    ft, beh = ft[:m], beh[:m]
    eye_time = interpolate.interp1d(beh, ft, fill_value="extrapolate")(eye_time)
    out = {}
    for t in q(f"SELECT trial_idx, flip_times FROM pipeline_stimulus.trial WHERE {W}", K):
        f = U(t["flip_times"]).squeeze()
        if not (f.min() > ft.min() and f.max() < ft.max()):
            continue
        e = pos[(f[0] < eye_time) & (eye_time < f[-1])]
        out[t["trial_idx"]] = bool(len(e) and np.linalg.norm(np.median(e, 0) - centre) < radius)
    return out, centre, radius


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("--dataset", required=True, help="records dataset whose neurons to read (results/mouse/<dataset>)")
    ap.add_argument("--out-dir", default="invivo_dots", help="directory under results/mouse")
    ap.add_argument("--n-sd", type=float, default=1.4, help="fixation radius in SDs of pupil position (Jiakun's rule)")
    ap.add_argument("--check-jiakun", action="store_true",
                    help="only compare the fixation rule with Jiakun's stored tables (his n_sd) and exit")
    args = ap.parse_args()
    K = tuple(int(v) for v in args.scan.split("-"))
    W = "animal_id=%s AND session=%s AND scan_idx=%s"
    c = connect()
    q = lambda s, a=None: list(c.query(s, args=a, as_dict=True).fetchall())  # noqa: E731
    U = lambda b: np.asarray(blob.unpack(b))  # noqa: E731

    if args.check_jiakun:
        ep = q(f"SELECT center, sd, n_sd FROM jiakun_staticanalyses_RF.eye_param WHERE {W}", K)
        if not ep:
            sys.exit(f"{args.scan}: no EyeParam row")
        ep = ep[0]
        fx, centre, radius = fixation(q, U, K, ep["n_sd"])
        his = {r["trial_idx"] for r in q(f"SELECT trial_idx FROM jiakun_staticanalyses_RF.`__trial_eye_contour__fixed_trial` "
                                          f"WHERE {W}", K)}
        ours = {t for t, v in fx.items() if v}
        print(f"{args.scan}: n_sd {ep['n_sd']}; centre ours {np.round(centre, 3)} his {np.round(U(ep['center']).ravel(), 3)}; "
              f"radius ours {radius:.4f} his {ep['sd']:.4f}; fixed trials ours {len(ours)} his {len(his)}, "
              f"both {len(ours & his)}, only ours {len(ours - his)}, only his {len(his - ours)} (of {len(fx)} trials)")
        return

    recs = [json.loads(p.read_text()) for p in inputs_glob("*.json", "mouse", args.dataset, "records")]
    units = np.array([r["unit_id"] for r in recs])
    index = np.array([r["index"] for r in recs])
    print(f"{args.scan}: {len(units)} neurons from {args.dataset}", flush=True)

    ndepth = q(f"SELECT COUNT(DISTINCT z) n FROM pipeline_meso.`_scan_info__field` WHERE {W}", K)[0]["n"]
    ft0 = U(q(f"SELECT frame_times FROM pipeline_stimulus.`_sync` WHERE {W}", K)[0]["frame_times"]).squeeze()[::ndepth]
    dframe = np.median(np.diff(ft0))
    d = q(f"SELECT MIN(ms_delay) lo, MAX(ms_delay) hi FROM pipeline_meso.`__scan_set__unit_info` "
          f"WHERE {W} AND segmentation_method=6", K)[0]
    dmin, dmax = d["lo"] / 1000, d["hi"] / 1000
    h = np.hamming(2 * int(LATENCY // dframe) + 1)

    trials = q("SELECT t.trial_idx, t.flip_times, d.dot_x, d.dot_y, d.dot_level FROM pipeline_stimulus.trial t "
               "JOIN pipeline_stimulus.single_dot d USING(condition_hash) "
               "WHERE t.animal_id=%s AND t.session=%s AND t.scan_idx=%s ORDER BY t.trial_idx", K)
    onset = np.array([U(t["flip_times"]).ravel()[0] for t in trials])
    last = np.array([U(t["flip_times"]).ravel()[-1] for t in trials])
    tidx = np.array([t["trial_idx"] for t in trials])
    run = np.concatenate([[0], np.cumsum(np.diff(tidx) > 1)])
    fixed_rows = q(f"SELECT trial_idx FROM jiakun_staticanalyses_RF.`__trial_eye_contour__fixed_trial` WHERE {W}", K)
    has_fix = len(fixed_rows) > 0
    fixed_jiakun = np.isin(tidx, [r["trial_idx"] for r in fixed_rows]) if has_fix else np.zeros(len(tidx), bool)
    fx, eye_centre, eye_radius = fixation(q, U, K, args.n_sd)
    fixed = np.array([fx.get(int(t), False) for t in tidx])
    print(f"  fixation (n_sd {args.n_sd}): {fixed.sum()}/{len(tidx)} dot trials"
          + (f"; Jiakun's table {fixed_jiakun.sum()}, both {(fixed & fixed_jiakun).sum()}" if has_fix else ""), flush=True)
    assert not q(f"SELECT 1 FROM jiakun_staticanalyses_RF.trial_ignored WHERE {W}", K), "TrialIgnored not handled"

    post = np.full((len(units), len(trials)), np.nan)
    pre = np.full_like(post, np.nan)
    keep = None
    for k, u in enumerate(units):
        r = q("SELECT t.trace, i.ms_delay FROM pipeline_meso.`__activity__trace` t "
              "JOIN pipeline_meso.`__scan_set__unit_info` i "
              "USING(animal_id, session, scan_idx, pipe_version, segmentation_method, unit_id) "
              "WHERE t.animal_id=%s AND t.session=%s AND t.scan_idx=%s AND t.spike_method=5 "
              "AND t.segmentation_method=6 AND t.unit_id=%s", (*K, int(u)))[0]
        tr = U(r["trace"]).squeeze().astype(float)
        m = min(len(ft0), len(tr))
        fr, tr = ft0[:m] + r["ms_delay"] / 1000, tr[:m]
        if keep is None:  # Jiakun's valid_flips_and_keys, with frame-time limits over all units
            lo, hi = ft0[0] + dmin, ft0[m - 1] + dmax
            keep = (onset > lo - 1) & (last < hi - dmax - LATENCY - 1.0)
        spik = interpolate.interp1d(fr, np.convolve(tr, h, mode="same"))
        post[k, keep] = spik(onset[keep] + LATENCY)
        pre[k, keep] = spik(onset[keep] - LATENCY)
        if k % 25 == 0:
            print(f"  {k + 1}/{len(units)} units", flush=True)

    out = results("mouse", args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sel = keep
    np.savez(out / f"{args.scan}.npz", unit_ids=units, index=index, dataset=args.dataset, trial_idx=tidx[sel],
             dot_x=np.array([t["dot_x"] for t in trials])[sel], dot_y=np.array([t["dot_y"] for t in trials])[sel],
             dot_level=np.array([t["dot_level"] for t in trials])[sel], fixed=fixed[sel], has_fixation_table=has_fix,
             fixed_jiakun=fixed_jiakun[sel], n_sd=args.n_sd, eye_centre=eye_centre, eye_radius=eye_radius,
             run=run[sel], post=post[:, sel], pre=pre[:, sel], latency=LATENCY, dframe=dframe, ndepth=ndepth)
    print(f"wrote {out / (args.scan + '.npz')}: {sel.sum()} valid trials ({fixed[sel].sum()} fixation; "
          f"fixation table {'yes' if has_fix else 'no'})", flush=True)


if __name__ == "__main__":
    main()
