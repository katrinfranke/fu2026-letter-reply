"""Fu et al.'s full-field (unmasked) diffusion outpaintings from pipeline_rendered_images.

    DJ_HOST=<host> DJ_USER=... DJ_PASS=... python analysis/lab_extraction/fetch_fu_fullfield_outpaintings.py [--out DIR]

Lab only (datajoint 2.x, ``uv sync --group extract``; credentials from the environment only, as fetch_fu_originals.py).

Pointer from the Fu side: "OutPainting in dj.schema('pipeline_rendered_images'); OutPainting() &
dict(dataset_hash='7d40c4d467982bf0418dca76989509c2') gives the latest images". Table __out_painting (dataset_fn,
dataset_hash, generator_fn, unit, seed -> outpainted longblob, generation_ts); per-image config in
out_painting_base__config (unit, seed, num_steps, model / MEI / mask paths; no energy scale). Three datasets:
  7d40c4d4... mouse 36 x 64, 128 steps, 221 units, Oct 2025 (Nikos, outpainting.scripts.main)
  2c8602f3... macaque 93 x 93, 100 steps, 252 units x 40 seeds, Nov 2024 (renderstim notebooks/MAIS)
  e99d7726... macaque 93 x 93, 100 steps, 252 units x 80 seeds, Nov 2024 (renderstim notebooks/dais)
`unit` indexes the generator's own MEI file; analysis/6_macaque/match_fu_outpaintings.py maps it to our neurons.
Writes ``--out`` (default FU26_ROOT/data/fu_original; the other stages read FU26_DATA/data/fu_original)/outpaint_full_<hash[:8]>.npz: unit (N,), seed (N,), image (N, H, W) float32, generation_ts (N,)
str, num_steps, dataset_hash, dataset_fn, generator_fn, comment.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import datajoint as dj
import numpy as np
from datajoint import blob

from fu2026_letter_reply.paths import ROOT

DB = "pipeline_rendered_images"
CHUNK = 20  # units per query


def connect():
    for k in ("DJ_HOST", "DJ_USER", "DJ_PASS"):
        if k not in os.environ:
            sys.exit(f"set {k} in the environment")
    dj.config["database.host"] = os.environ["DJ_HOST"]
    dj.config["database.user"] = os.environ["DJ_USER"]
    dj.config["database.password"] = os.environ["DJ_PASS"]
    return dj.conn()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data" / "fu_original"))
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    conn = connect()
    q = lambda s: conn.query(s.replace("%", "%%")).fetchall()  # noqa: E731
    bases = q(f"SELECT dataset_hash, dataset_fn, generator_fn, dataset_config, dataset_comment FROM {DB}.out_painting_base")
    for h, fn, gen, cfg, comment in sorted(bases, key=lambda r: r[0] != "7d40c4d467982bf0418dca76989509c2"):
        t0 = time.time()
        cfg = blob.unpack(cfg)
        units = [r[0] for r in q(f"SELECT DISTINCT unit FROM {DB}.__out_painting WHERE dataset_hash='{h}' ORDER BY unit")]
        U, S, I, T = [], [], [], []
        for k in range(0, len(units), CHUNK):
            lo, hi = units[k], units[min(k + CHUNK, len(units)) - 1]
            for u, s, im, ts in q(f"SELECT unit, seed, outpainted, generation_ts FROM {DB}.__out_painting WHERE "
                                  f"dataset_hash='{h}' AND unit BETWEEN {lo} AND {hi} ORDER BY unit, seed"):
                U.append(u); S.append(s); I.append(np.asarray(blob.unpack(im), np.float32)); T.append(str(ts))
            print(f"[{time.strftime('%H:%M:%S')}] {h[:8]}: units {k + CHUNK if k + CHUNK < len(units) else len(units)}"
                  f"/{len(units)}, images {len(I)}", flush=True)
        img = np.stack(I)
        p = Path(args.out) / f"outpaint_full_{h[:8]}.npz"
        np.savez(p, unit=np.array(U), seed=np.array(S, np.int64), image=img, generation_ts=np.array(T),
                 num_steps=int(cfg["num_steps"]), dataset_hash=h, dataset_fn=fn, generator_fn=gen, comment=comment)
        print(f"{h[:8]} ({comment}): {len(units)} units, {len(I)} images {img.shape[1:]}, steps {cfg['num_steps']}, "
              f"nan {int(np.isnan(img).sum())}, {time.time() - t0:.0f} s -> {p}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
