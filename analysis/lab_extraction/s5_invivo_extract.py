"""Lab only (DataJoint). In vivo responses behind Fu et al.'s Suppl. Fig. S5 (full vs "masked" = near-only surround), reconstructed from
Jiakun Fu's DataJoint tables.

    set -a; . ~/.dj_env; set +a; python analysis/lab_extraction/s5_invivo_extract.py [--scans 26865-6-12 ...]

Chain per closed-loop response scan (jiakun_static_mod_closeloop.closed_loop_scan, stim_type 'surround mask exc
control', 'surround mask inh control', 'surround contrast control'):
  trial (row) -> condition_hash (__responses__trial) -> image_class, image_id (__scan__frame)
  image -> target model neuron (group_id, neuron_id) (pipeline_stimulus.static_image__<class>)
  model neuron -> day-1 unit (jiakun_staticanalyses_modulation_base.__dataset__unit, mask 2)
  day-1 unit -> matched unit on the response scan (__best_proximity_cell_match, src = the loop's day-1 scan)
  unit -> column of image_resps / blank_resps (__responses__unit; arrays trials x units, __responses)
Per target neuron and response scan, keeps the trial responses (image_resps and blank_resps) of its matched cell to
its own images: mei_modified (MEI), exc_surround / inh_surround (full surround), control_exc_surround /
control_inh_surround (S5 "masked" surround), norm_mei, mei_modified_inh (loop 14: the MEI matched to the suppressive
composite). Writes FU26_ROOT/results/mouse/s5_invivo/<scan>.npz + .json.

Whole-surround experiments without crops (Fu's Fig. 2E type), loops with a model of the day-1 scan:
    ... s5_invivo_extract.py --types "surround new" "surround exc control" "diffusion surround" "diffusion surround noInh" \
        --loop-groups 14 17 40 --out-dir s5_invivo_whole
    ... s5_invivo_extract.py --types "natural surround minmax" --loop-groups 30 31 32 --out-dir s5_invivo_whole
"""
import argparse
import json
import os
import time

import numpy as np
import pymysql
from datajoint import blob

from fu2026_letter_reply.paths import results

S = "jiakun_static_mod_closeloop"
TYPES = ("surround mask exc control", "surround mask inh control", "surround contrast control")
CLASS_TABLE = {"mei_modified": "static_image__m_e_i_modified", "exc_surround": "static_image__surround_exc",
               "inh_surround": "static_image__surround_inh", "control_exc_surround": "static_image__control_surround_exc",
               "control_inh_surround": "static_image__control_surround_inh", "norm_mei": "static_image__norm_m_e_i",
               "mei_modified_inh": "static_image__m_e_i_modified_inh",
               # natural-surround experiments (loops 30-32): Fu's comparison copies of the optimised surrounds (r 0.8-0.98
               # with the stored facilitatory / suppressive surrounds of the same neuron)
               "compare_exc": "static_image__compare_exc", "compare_inh": "static_image__compare_inh"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def q(cur, sql, args=()):
    cur.execute(sql, args)
    return cur.fetchall()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", nargs="*", default=None, help="animal-session-scan of response scans (default: all S5 scans)")
    ap.add_argument("--types", nargs="+", default=list(TYPES), help="closed_loop_scan stim types (default: the S5 crop experiments)")
    ap.add_argument("--loop-groups", type=int, nargs="*", default=None, help="restrict to these loop groups")
    ap.add_argument("--out-dir", default="s5_invivo", help="directory under results/mouse")
    args = ap.parse_args()
    c = pymysql.connect(host=os.environ["DJ_HOST"], user=os.environ["DJ_USER"], password=os.environ["DJ_PASS"])
    cur = c.cursor()
    loops = q(cur, f"SELECT animal_id, session, scan_idx, loop_group, day, stim_type FROM `{S}`.closed_loop_scan")
    day1 = {lg: (a, se, sc) for a, se, sc, lg, d, st in loops if d == 1 and st == "mask imagenet"}
    resp_scans = [(a, se, sc, lg, st) for a, se, sc, lg, d, st in loops if st in args.types
                  and (not args.loop_groups or lg in args.loop_groups)]
    if args.scans:
        keep = {tuple(int(x) for x in s.split("-")) for s in args.scans}
        resp_scans = [r for r in resp_scans if r[:3] in keep]
    out_dir = results("mouse", args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for a, se, sc, lg, st in resp_scans:
        name = f"{a}-{se}-{sc}"
        if (out_dir / f"{name}.json").exists():
            log(f"{name}: done before, skipped")
            continue
        t0 = time.time()
        a1, se1, sc1 = day1[lg]
        frames = {h: (cl, iid) for h, cl, iid in q(cur, f"SELECT condition_hash, image_class, image_id FROM `{S}`.`__scan__frame` "
                                                       "WHERE animal_id=%s AND session=%s AND scan_idx=%s", (a, se, sc))}
        trials = sorted(q(cur, f"SELECT row_id, condition_hash FROM `{S}`.`__responses__trial` WHERE animal_id=%s AND session=%s "
                               "AND scan_idx=%s", (a, se, sc)))
        cols = dict(q(cur, f"SELECT unit_id, col_id FROM `{S}`.`__responses__unit` WHERE animal_id=%s AND session=%s AND scan_idx=%s",
                      (a, se, sc)))
        # image -> target model neuron
        target = {}
        for cl in {v[0] for v in frames.values()}:
            if cl not in CLASS_TABLE:
                continue
            for iid, gid, nid in q(cur, f"SELECT image_id, group_id, neuron_id FROM `pipeline_stimulus`.`{CLASS_TABLE[cl]}` "
                                        "WHERE image_class=%s", (cl,)):
                target[(cl, iid)] = (gid, nid)
        groups = {g for g, _ in target.values()}
        n2u = {}
        for g in groups:
            for nid, uid, a_, se_, sc_ in q(cur, "SELECT neuron_id, unit_id, animal_id, session, scan_idx FROM "
                                                 "`jiakun_staticanalyses_modulation_base`.`__dataset__unit` WHERE mask=2 AND group_id=%s", (g,)):
                if (a_, se_, sc_) == (a1, se1, sc1):
                    n2u[(g, nid)] = uid
        match = dict(q(cur, f"SELECT src_unit_id, unit_id FROM `{S}`.`__best_proximity_cell_match` WHERE animal_id=%s AND "
                            "src_session=%s AND src_scan_idx=%s AND session=%s AND scan_idx=%s", (a, se1, sc1, se, sc)))
        ir, br = q(cur, f"SELECT image_resps, blank_resps FROM `{S}`.`__responses` WHERE animal_id=%s AND session=%s AND scan_idx=%s",
                   (a, se, sc))[0]
        ir, br = blob.unpack(ir), blob.unpack(br)
        log(f"{name} ({st}, loop {lg}, day-1 {a1}-{se1}-{sc1}): {ir.shape[0]} trials x {ir.shape[1]} units, "
            f"{len(target)} target images, {len(match)} matches, fetched in {time.time() - t0:.0f} s")
        rows = {}
        arrays = {}
        for r, h in trials:
            cl, iid = frames[h]
            tg = target.get((cl, iid))
            if tg is None:
                continue
            u1 = n2u.get(tg)
            u2 = match.get(u1) if u1 is not None else None
            if u2 is None or u2 not in cols:
                continue
            key = f"{tg[0]}_{tg[1]}"
            rows.setdefault(key, dict(group_id=tg[0], neuron_id=tg[1], day1_unit=u1, unit=u2, trials={}))
            rows[key]["trials"].setdefault(cl, []).append(int(r))
            arrays.setdefault(f"{key}/{cl}/image", []).append(float(ir[r, cols[u2]]))
            arrays.setdefault(f"{key}/{cl}/blank", []).append(float(br[r, cols[u2]]))
        np.savez_compressed(out_dir / f"{name}.npz", **{k: np.array(v, np.float32) for k, v in arrays.items()})
        (out_dir / f"{name}.json").write_text(json.dumps(dict(scan=name, stim_type=st, loop_group=lg, day1=f"{a1}-{se1}-{sc1}",
                                                              n_trials=int(ir.shape[0]), n_units=int(ir.shape[1]), neurons=rows)))
        log(f"{name}: {len(rows)} target neurons matched ({time.time() - t0:.0f} s)")
        del ir, br


if __name__ == "__main__":
    main()
