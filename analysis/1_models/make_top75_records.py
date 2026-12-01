"""Records for the neurons of Fu et al.'s less stringent selection (top 75% by averaged reliability and test-correlation
rank, then at random; analysis/1_models/si_criterion_sample.py), with MEIs and surrounds made by Fu's recipe.

    CUDA_VISIBLE_DEVICES=5 python analysis/1_models/make_top75_records.py SCAN [SCAN ...]

Neurons: the union of results/mouse/si_criterion_sample_<scan>.json (50) and ..._add100.json (100). These have no
MEI in Fu's tables, so MEI, Fu's MEI mask (and its centroid), facilitatory and suppressive surrounds are optimised on
Fu's paper model with Fu's recipe in one batch (fu2026_letter_reply.mouse.mei_batched.batched_images: MEI RMS 0.05,
step 10, 1,000 iterations, blur 1; surround SD 0.1), exactly as the per-neuron functions. Responses as in
make_fu_records.py. Writes dataset <scan>_fu_top75 (same record format as <scan>_fu).
"""
import argparse
import json
import time
import warnings

import h5py
import numpy as np
import torch

warnings.filterwarnings("ignore")
import fu2026_letter_reply.mouse  # noqa: F401,E402
from fu2026_letter_reply.common.records import Dataset  # noqa: E402
from fu2026_letter_reply.mouse import GEOMETRY  # noqa: E402
from fu2026_letter_reply.mouse.fu_twin import FuTwin  # noqa: E402
from fu2026_letter_reply.mouse.mei_batched import batched_images  # noqa: E402
from fu2026_letter_reply.paths import inputs, mouse_scan_file  # noqa: E402

KINDS = ("facilitatory", "suppressive")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scans", nargs="+")
    ap.add_argument("--tags", nargs="+", default=["", "_add100"], help="sample files si_criterion_sample_<scan><tag>.json")
    ap.add_argument("--set", default="_top75", help="dataset <scan>_fu<set>")
    args = ap.parse_args()
    for scan in args.scans:
        t0 = time.time()
        samp = {}
        for tag in args.tags:
            samp.update(json.loads(inputs("mouse", f"si_criterion_sample_{scan}{tag}.json").read_text())["neurons"])
        idx = sorted(int(i) for i in samp)
        with h5py.File(mouse_scan_file(scan), "r") as f:
            unit_ids = f["neurons/unit_ids"][:]
        twin = FuTwin(scan)
        for attempt in range(20):  # the GPU memory cap is shared by the whole container: wait and retry
            try:
                out = batched_images(twin.models, twin.data_key, idx, twin.eye, twin.beh, steps=("mei",) + KINDS)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"{scan}: out of GPU memory, retry {attempt + 1} in 60 s", flush=True)
                time.sleep(60)
        else:
            raise SystemExit(f"{scan}: out of GPU memory after 20 tries")
        diag = np.arange(len(idx))

        def own(images):
            return twin.respond(np.asarray(images, np.float32), idx)[diag, diag]
        r_full = own([o["mei"] for o in out])
        r_masked = own([o["mei"] * o["mei_mask"] for o in out])
        r_comp = {k: own([o[k] for o in out]) for k in KINDS}
        ds = Dataset("mouse", f"{scan}_fu{args.set}")
        for j, i in enumerate(idx):
            o, s, base = out[j], samp[str(i)], float(r_masked[j])
            surrounds = {k: dict(composite=float(r_comp[k][j]), modulation=float(r_comp[k][j]) - base,
                                 modulation_pct=100 * (float(r_comp[k][j]) / base - 1),
                                 equal_area_deg=GEOMETRY.equal_area_diameter(o[f"{k}_mask"])) for k in KINDS}
            rec = dict(id=f"u{int(unit_ids[i])}", species="mouse", dataset=ds.name, index=i, unit_id=int(unit_ids[i]),
                       source="fu_recipe_top75", selection=dict(score_rank=s["score_rank"], in_fu_table=s["in_fu_table"],
                                                                si100_sparse_noise_centre=s["si100"]),
                       model=dict(corr_to_average=s["test_corr"], reliability=s["reliability"]),
                       mei=dict(activation=float(r_full[j]), optimised_activation=o["act_mei_optimised"],
                                equal_area_deg=o["mei_equal_area_deg"],
                                mask_x=float(o["mask_x"]) + GEOMETRY.width / 2 - 0.5,  # Fu: centroid + 0.5 - W/2
                                mask_y=float(o["mask_y"]) + GEOMETRY.height / 2 - 0.5,
                                full_response=float(r_full[j]), masked_response=base),
                       surrounds=surrounds, mei_params=dict(step_size=10.0))
            ds.save(rec, dict(mei=o["mei"], mask=o["mei_mask"], facilitatory=o["facilitatory"], suppressive=o["suppressive"],
                              facilitatory_mask=o["facilitatory_mask"], suppressive_mask=o["suppressive_mask"]))
        ds.write_json("frontend.json", dict(scan=scan, source="fu_recipe_top75", n=len(idx), seeds=twin.seeds))
        print(f"{ds.name}: {len(idx)} records in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
