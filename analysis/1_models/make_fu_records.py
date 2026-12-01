"""Per-neuron records (fu2026_letter_reply.common.records) from Fu et al.'s own MEIs and surrounds, on their models.

    python analysis/1_models/make_fu_records.py [SCAN ...] [--cap 200]

Source: data/fu_original/<scan>_cnn.npz (analysis/lab_extraction/fetch_fu_originals.py; Fu's MEI, MEIMask, SurroundMEI,
SurroundLEI, their masks, NormMEI and evaluation tables). Neurons: those with an MEI, the ``--cap`` best by Fu's
rank (``rank_value``, lowest first; docs/fu_models_plan.md). Writes dataset ``<scan>_fu``.

Stimuli are Fu's stored images, unchanged. Responses are recomputed on Fu's ensemble (fu2026_letter_reply.mouse.fu_twin;
the stored activations are kept alongside): full MEI, MEI x mask (the base of the modulation, as for our twins),
both composites, and the contrast-matched MEI. That MEI is Fu's NormMEI where their table has it and is otherwise
re-optimised with the same recipe (mei_batched.contrast_matched_meis). ``equal_area_deg`` is the paper's z-score
mask size, kept for reference; reported sizes are 95%-energy diameters (analysis/2_field_sizes/energy_sizes.py).
"""
import argparse
import json
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import fu2026_letter_reply.mouse  # noqa: F401,E402
from fu2026_letter_reply.common.records import Dataset  # noqa: E402
from fu2026_letter_reply.mouse import FU_CAP, FU_SCANS, GEOMETRY, fu_dataset_name  # noqa: E402
from fu2026_letter_reply.mouse.fu_model import scan_meta  # noqa: E402
from fu2026_letter_reply.mouse.fu_twin import FuTwin  # noqa: E402
from fu2026_letter_reply.mouse.mei_batched import contrast_matched_meis  # noqa: E402
from fu2026_letter_reply.paths import data  # noqa: E402

KINDS = ("facilitatory", "suppressive")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scans", nargs="*", default=list(FU_SCANS))
    ap.add_argument("--cap", type=int, default=FU_CAP)
    ap.add_argument("--suffix", default="", help="dataset name suffix, e.g. _test4 for a check (<scan>_fu_test4)")
    ap.add_argument("--units", default=None, help="text file of unit ids (one per line): only these neurons, no cap "
                    "(e.g. closed-loop targets, results/mouse/s5_invivo_whole/targets_<scan>.txt; suffix _cl)")
    args = ap.parse_args()
    for scan in args.scans:
        t0 = time.time()
        d = dict(np.load(data("fu_original", f"{scan}_cnn.npz")))
        if args.units:
            want = {int(x) for x in open(args.units).read().split()}
            rows = np.flatnonzero(np.isin(d["unit_id"], list(want)))
            print(f"{scan}: {len(rows)} of {len(want)} listed units have an MEI in Fu's table", flush=True)
        else:
            rows = np.argsort(d["rank_value"], kind="stable")[: args.cap]
        rows = rows[np.argsort(d["unit_id"][rows])]  # stable order by unit id
        twin = FuTwin(scan)
        idx = [int(d["neuron_id"][k]) for k in rows]
        diag = np.arange(len(idx))

        def own(images):
            return twin.respond(np.asarray(images, np.float32), idx)[diag, diag]

        r_full = own(d["mei"][rows])
        r_masked = own(d["mei"][rows] * d["mei_mask"][rows])
        r_comp = {k: own(d[k][rows]) for k in KINDS}
        have_norm = np.isfinite(d["norm_mei"][rows]).all(axis=(1, 2))
        cm = d["norm_mei"][rows].copy()
        if (~have_norm).any():
            miss = np.flatnonzero(~have_norm)
            imgs, _ = contrast_matched_meis(twin.models, twin.data_key, [idx[i] for i in miss], twin.eye, twin.beh,
                                            [d["facilitatory"][rows[i]] for i in miss])
            cm[miss] = imgs
        r_cm = own(cm)

        ds = Dataset("mouse", fu_dataset_name(scan) + args.suffix)
        for j, k in enumerate(rows):
            base = float(r_masked[j])
            surrounds = {kind: dict(composite=float(r_comp[kind][j]), modulation=float(r_comp[kind][j]) - base,
                                    modulation_pct=100 * (float(r_comp[kind][j]) / base - 1),
                                    stored_activation=float(d[f"{kind}_activation"][k]),
                                    equal_area_deg=GEOMETRY.equal_area_diameter(d[f"{kind}_mask"][k]))
                         for kind in KINDS}
            rec = dict(
                id=f"u{int(d['unit_id'][k])}", species="mouse", dataset=ds.name, index=idx[j],
                unit_id=int(d["unit_id"][k]), source="fu_original",
                fu=dict(rank_value=int(d["rank_value"][k]), neuron_id=idx[j]),
                model=dict(corr_to_average=float(d["corr_to_average"][k]), ccnorm=float(d["ccnorm"][k]),
                           reliability=float(d["oracle"][k]), single_trial_corr=float(d["single_trial_corr"][k])),
                mei=dict(activation=float(r_full[j]), stored_activation=float(d["mei_activation"][k]),
                         equal_area_deg=GEOMETRY.equal_area_diameter(d["mei_mask"][k]),
                         mask_x=float(d["mask_x"][k]) + GEOMETRY.width / 2 - 0.5,  # Fu: centroid + 0.5 - W/2
                         mask_y=float(d["mask_y"][k]) + GEOMETRY.height / 2 - 0.5,
                         full_response=float(r_full[j]), masked_response=base,
                         contrast_matched_response=float(r_cm[j]),
                         contrast_matched_source="fu_table" if have_norm[j] else "reoptimised"),
                surrounds=surrounds, mei_params=dict(step_size=10.0))
            ds.save(rec, dict(mei=d["mei"][k], mask=d["mei_mask"][k], facilitatory=d["facilitatory"][k],
                              suppressive=d["suppressive"][k], facilitatory_mask=d["facilitatory_mask"][k],
                              suppressive_mask=d["suppressive_mask"][k], contrast_matched_mei=cm[j]))
        meta = scan_meta(scan)
        rel = np.abs(r_full - d["mei_activation"][rows]) / d["mei_activation"][rows]
        ds.write_json("frontend.json", dict(
            scan=scan, source="fu_original", net_hash=meta["roles"]["cnn"]["net_hash"], seeds=twin.seeds,
            cap=args.cap, n_with_mei=int(len(d["neuron_id"])), n=len(rows),
            contrast_matched_reoptimised=int((~have_norm).sum()),
            stored_vs_recomputed_mei_activation=dict(median_rel_err=float(np.median(rel)), max_rel_err=float(rel.max()))))
        print(f"{ds.name}: {len(rows)} records ({int((~have_norm).sum())} contrast-matched MEIs re-optimised; "
              f"MEI activation rel. err. median {np.median(rel):.1e}) in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
