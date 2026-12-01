"""Fetch Fu et al.'s original mouse MEIs, masks and surrounds from Jiakun's DataJoint schemas.

    DJ_HOST=<host> DJ_USER=... DJ_PASS=... python analysis/lab_extraction/fetch_fu_originals.py [SCAN ...] \
        [--out DIR] [--manifest [--store /dj-stor01/neuro-static]]

Lab only. Credentials come only from the environment (datajoint 2.x, ``uv sync --group extract``); the legacy blobs
are read with raw SQL and ``datajoint.blob.unpack``, so none of the original table classes are needed.

Source: ``jiakun_staticanalyses_modulation_base`` (code: github.com/jiakunf/staticnet_mei,
static_analyses/modulation_base.py). Parameters fixed to the paper's: mei_params 6 (RMS 0.05, step 10, 1000
iterations, blur 1), mask_params 1 (z 1.5, closing 2, sigma 1), surround_param 2 (surround SD 0.1, centre
unchanged), selection_id 2 (rank only), ranking_params 1, ssid 1.

Each scan has MEIs for one CNN configuration (gaussian_laplace core; 087c0776... or 97451602...) and, on six
scans, for the stacked-linear control (08e854f3...). The CNN is checked against Fu et al.'s ``best_model`` rule
(highest mean val_corr over seeds; the max is recorded too) and both are fetched, roles "cnn" and "linear".

The sibling CNN (the other configuration with gamma_hidden 0.1, gamma_input 50 vs 100) is recorded as role
"sibling" (configuration and seeds only): the held-out evaluator.

Writes ``<scan>_<role>.npz`` (one row per neuron with an MEI) and ``<scan>.json`` (configs, rule check, ensemble
metrics summary, training statistics) to ``--out`` (default ``FU26_ROOT/data/fu_original``). The other stages read
them from ``FU26_DATA/data/fu_original`` (read-only): point FU26_DATA at the folder holding this ``data/``, or copy.

``--manifest`` (the original ``models/fu_original/MANIFEST.tsv`` was written outside the
analysis code, so this step has not been run in this form): also lists the weight blob of every seed of the roles
cnn, linear and sibling (``jiakun_staticmodels.__model.model``, the external-store file name) with its size on the
store (``--store``) in ``<out>/MANIFEST.tsv``, the input of convert_fu_weights.py. Tab-separated: path under the
store, bytes, scan, role, net_hash, seed<seed>. Copy the listed blobs next to the manifest (or pass the store to
convert_fu_weights.py --blobs).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import datajoint as dj
import numpy as np
from datajoint import blob

from fu2026_letter_reply.paths import ROOT

B = "jiakun_staticanalyses_modulation_base"
M = "jiakun_staticmodels"
C = "jiakun_staticnet_configs"
LINEAR = "08e854f36fa397db489c66a31f670204"
SIBLING = {"087c0776cfd15adda09d847782687fb9": "97451602eb93bb43b06a577eeac65f16",
           "97451602eb93bb43b06a577eeac65f16": "087c0776cfd15adda09d847782687fb9"}
FIXED = dict(mei_params=6, mask_params=1, surround_param=2, selection_id=2, ranking_params=1, ssid=1)
SCANS = {  # Zenodo scan -> group_id of its mask-2 (preproc0-2) group
    "26426-11-19": 142, "26614-4-11": 145, "26614-7-12": 148, "26726-1-13": 151, "26865-5-17": 157,
    "26872-7-18": 160, "28340-2-18": 202, "28543-3-18": 205, "28447-2-12": 208, "30746-2-11": 262,
}


def connect():
    for k in ("DJ_HOST", "DJ_USER", "DJ_PASS"):
        if k not in os.environ:
            sys.exit(f"set {k} in the environment")
    dj.config["database.host"] = os.environ["DJ_HOST"]
    dj.config["database.user"] = os.environ["DJ_USER"]
    dj.config["database.password"] = os.environ["DJ_PASS"]
    return dj.conn()


def rows(c, sql, args=None):
    cur = c.query(sql, args=args, as_dict=True)
    return list(cur.fetchall())


def unpack(b):
    return None if b is None else np.asarray(blob.unpack(b))


def table(c, name, g, h, cols, extra=""):
    """{neuron_id: row} for one table at the fixed parameters (only the key columns the table has)."""
    have = {r["Field"] for r in rows(c, f"show columns from {B}.`{name}`")}
    where = " and ".join(f"{k}={v}" for k, v in FIXED.items() if k in have)
    sql = (f"select neuron_id, {', '.join(cols)} from {B}.`{name}` "
           f"where group_id=%s and net_hash=%s and {where} {extra}")
    return {r["neuron_id"]: r for r in rows(c, sql, (g, h))}


def config_of(c, h):
    net = rows(c, f"select * from {C}.`#network_config__core_plus_readout` where net_hash=%s", (h,))[0]
    out = {"net_hash": h}
    for key, prefix in [("core_hash", "#core_config"), ("ro_hash", "#readout_config"),
                        ("shift_hash", "#shifter_config"), ("mod_hash", "#modulator_config"),
                        ("train_hash", "#train_config")]:
        parts = rows(c, "select table_name from information_schema.tables where table_schema=%s and table_name like %s",
                     (C, prefix + "\\_\\_%"))
        for p in parts:
            r = rows(c, f"select * from {C}.`{p['table_name']}` where {key}=%s", (net[key],))
            if r:
                d = {k: (unpack(v).tolist() if isinstance(v, bytes) else v) for k, v in r[0].items() if k != key}
                out[prefix.strip("#").replace("_config", "")] = {"type": p["table_name"].split("__")[-1], **d}
    return out


def fetch_role(c, g, h):
    mei = table(c, "__m_e_i", g, h, ["readout_key", "mei", "activation"])
    ids = sorted(mei)
    mask = table(c, "__m_e_i_mask", g, h, ["mei_mask", "mask_x", "mask_y", "mask_mean", "mask_std"])
    fac = table(c, "__surround_m_e_i", g, h, ["surround_mei", "activation", "masked_surround_mei"])
    sup = table(c, "__surround_l_e_i", g, h, ["surround_lei", "activation", "masked_surround_lei"])
    facm = table(c, "__surround_m_e_i_mask", g, h, ["sur_mask"])
    supm = table(c, "__surround_l_e_i_mask", g, h, ["sur_mask"])
    norm = table(c, "__norm_m_e_i", g, h, ["target_std", "norm_mei", "activation"])
    readout_key = mei[ids[0]]["readout_key"]
    units = {r["neuron_id"]: r for r in rows(
        c, f"select neuron_id, unit_id, brain_area, layer from {B}.__dataset__unit where group_id=%s and readout_key=%s",
        (g, readout_key))}
    rank = {r["neuron_id"]: r["rank_value"] for r in rows(
        c, f"select neuron_id, rank_value from {B}.__unit_selection__unit where group_id=%s and net_hash=%s "
           f"and selection_id=2 and ranking_params=1 and ssid=1", (g, h))}
    ev = {r["neuron_id"]: r for r in rows(
        c, f"select neuron_id, unit_avg_corr, unit_score, oracle_score from {B}.__ensemble_eval__unit "
           f"where group_id=%s and net_hash=%s and ssid=1", (g, h))}
    ccn = {r["neuron_id"]: r["cc_norm"] for r in rows(
        c, f"select neuron_id, cc_norm from {B}.__new_eval__unit where group_id=%s and net_hash=%s and ssid=1", (g, h))}

    nan_img = np.full((36, 64), np.nan, np.float32)

    def img(d, n, col):
        return unpack(d[n][col]).astype(np.float32) if n in d and d[n][col] is not None else nan_img

    def val(d, n, col):
        return float(d[n][col]) if n in d and d[n][col] is not None else np.nan

    out = dict(
        neuron_id=np.array(ids), unit_id=np.array([units[n]["unit_id"] for n in ids]),
        rank_value=np.array([rank.get(n, -1) for n in ids]),
        corr_to_average=np.array([val(ev, n, "unit_avg_corr") for n in ids]),
        single_trial_corr=np.array([val(ev, n, "unit_score") for n in ids]),
        oracle=np.array([val(ev, n, "oracle_score") for n in ids]),
        ccnorm=np.array([ccn.get(n, np.nan) for n in ids]),
        mei=np.stack([img(mei, n, "mei") for n in ids]), mei_activation=np.array([val(mei, n, "activation") for n in ids]),
        mei_mask=np.stack([img(mask, n, "mei_mask") for n in ids]),
        mask_x=np.array([val(mask, n, "mask_x") for n in ids]), mask_y=np.array([val(mask, n, "mask_y") for n in ids]),
        mask_std=np.array([val(mask, n, "mask_std") for n in ids]),
        facilitatory=np.stack([img(fac, n, "surround_mei") for n in ids]),
        facilitatory_activation=np.array([val(fac, n, "activation") for n in ids]),
        facilitatory_surround=np.stack([img(fac, n, "masked_surround_mei") for n in ids]),
        facilitatory_mask=np.stack([img(facm, n, "sur_mask") for n in ids]),
        suppressive=np.stack([img(sup, n, "surround_lei") for n in ids]),
        suppressive_activation=np.array([val(sup, n, "activation") for n in ids]),
        suppressive_surround=np.stack([img(sup, n, "masked_surround_lei") for n in ids]),
        suppressive_mask=np.stack([img(supm, n, "sur_mask") for n in ids]),
        norm_mei=np.stack([img(norm, n, "norm_mei") for n in ids]),
        norm_mei_target_std=np.array([val(norm, n, "target_std") for n in ids]),
        norm_mei_activation=np.array([val(norm, n, "activation") for n in ids]),
    )
    counts = {k: len(d) for k, d in [("mei", mei), ("mei_mask", mask), ("facilitatory", fac), ("suppressive", sup),
                                     ("facilitatory_mask", facm), ("suppressive_mask", supm), ("norm_mei", norm)]}
    return out, readout_key, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scans", nargs="*", default=list(SCANS))
    ap.add_argument("--out", default=str(ROOT / "data" / "fu_original"))
    ap.add_argument("--manifest", action="store_true", help="also write MANIFEST.tsv of the weight blobs")
    ap.add_argument("--store", default="/dj-stor01/neuro-static", help="external store holding jiakun_staticmodels/")
    args = ap.parse_args()
    c = connect()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for scan in args.scans:
        g = SCANS[scan]
        hashes = [r["net_hash"] for r in rows(
            c, f"select distinct net_hash from {B}.__m_e_i where group_id=%s and mei_params=6", (g,))]
        cnn = [h for h in hashes if h != LINEAR]
        assert len(cnn) == 1, (scan, hashes)
        vc = rows(c, f"select net_hash, max(val_corr) as mx, avg(val_corr) as mean, count(*) as n "
                     f"from {M}.__model where group_id=%s group by net_hash", (g,))
        best = max(vc, key=lambda r: r["mean"])  # Fu_et_al_2026 analysis/utils.py best_model: AVG over seeds
        best_max = max(vc, key=lambda r: r["mx"])
        meta = dict(scan=scan, group_id=g, mask=2, fixed=FIXED, roles={},
                    best_model_rule=dict(winner=best["net_hash"], cnn_with_meis=cnn[0],
                                         agrees=best["net_hash"] == cnn[0],
                                         winner_by_max=best_max["net_hash"],
                                         val_corr={r["net_hash"]: dict(max=r["mx"], mean=r["mean"], n_seeds=r["n"])
                                                   for r in vc}))
        seeds = rows(c, f"select seed, val_corr, model from {M}.__model where group_id=%s and net_hash=%s order by seed",
                     (g, cnn[0]))
        for role, h in [("cnn", cnn[0])] + ([("linear", LINEAR)] if LINEAR in hashes else []):
            arr, rk, counts = fetch_role(c, g, h)
            np.savez_compressed(outdir / f"{scan}_{role}.npz", **arr)
            ens = rows(c, f"select n_models, test_score, avg_corr, fraction_oracle from {B}.__ensemble_eval "
                          f"where group_id=%s and net_hash=%s and ssid=1", (g, h))
            meta["roles"][role] = dict(net_hash=h, readout_key=rk, counts=counts, config=config_of(c, h),
                                       ensemble_eval=ens[0] if ens else None,
                                       median_mei_activation=float(np.nanmedian(arr["mei_activation"])))
            print(f"{scan} {role} {h[:8]}: {counts}", flush=True)
        meta["cnn_seeds"] = [dict(seed=s["seed"], val_corr=s["val_corr"], external_hash=s["model"]) for s in seeds]
        # the sibling CNN: the other gamma_hidden-0.1 configuration (gamma_input 50 vs 100), trained on the same data and
        # not used for MEIs; the held-out evaluator (no MEIs or surrounds of its own)
        sib = SIBLING[cnn[0]]
        sib_seeds = rows(c, f"select seed, val_corr, model from {M}.__model where group_id=%s and net_hash=%s order by seed",
                         (g, sib))
        meta["roles"]["sibling"] = dict(net_hash=sib, readout_key=meta["roles"]["cnn"]["readout_key"],
                                        config=config_of(c, sib), evaluator_only=True)
        meta["sibling_seeds"] = [dict(seed=s["seed"], val_corr=s["val_corr"], external_hash=s["model"]) for s in sib_seeds]
        ts = rows(c, f"select * from {B}.__dataset__train_stats where group_id=%s", (g,))[0]
        meta["train_stats"] = {k: (unpack(v).tolist() if isinstance(v, bytes) and k in
                                   ("mean_eyepos", "std_eyepos", "mean_behavior", "std_behavior") else v)
                               for k, v in ts.items() if k not in ("mean_responses", "std_responses", "data_hash")}
        (outdir / f"{scan}.json").write_text(json.dumps(meta, indent=1, default=str))
        if args.manifest:  # reconstructed, see the module docstring
            for role, r in meta["roles"].items():
                for s in rows(c, f"select seed, model from {M}.__model where group_id=%s and net_hash=%s order by seed",
                              (g, r["net_hash"])):
                    path = f"jiakun_staticmodels/{s['model']}"
                    f = Path(args.store) / path
                    manifest.append("\t".join([path, str(f.stat().st_size) if f.exists() else "-1", scan, role,
                                               r["net_hash"], f"seed{s['seed']}"]))
    if args.manifest:
        head = "# path under the external-static store location (/external/neuro-static/)\tbytes\tscan\trole\tnet_hash\tseed"
        (outdir / "MANIFEST.tsv").write_text("\n".join([head] + manifest) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
