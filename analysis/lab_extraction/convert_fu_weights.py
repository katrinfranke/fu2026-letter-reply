"""Convert Fu et al.'s model weights (legacy DataJoint external blobs) to plain PyTorch state dicts.

    python analysis/lab_extraction/convert_fu_weights.py [--manifest M] [--blobs DIR]

Lab only (needs datajoint's blob decoder, ``uv sync --group extract``). Reads ``MANIFEST.tsv`` (default
``FU26_DATA/models/fu_original/MANIFEST.tsv``; see fetch_fu_originals.py --manifest) and the blobs it lists, relative
to ``--blobs`` (default the manifest's folder, which holds copies of /dj-stor01/neuro-static/jiakun_staticmodels/; the
store itself works too), and writes ``FU26_ROOT/models/fu_original/state_dicts/<scan>_<role>_seed<seed>.pt`` with the
tensors exactly as ``Model.load_network`` builds them (``state_dict[k][0]``). fu2026_letter_reply.mouse.fu_model loads
the .pt files (``paths.models``: FU26_ROOT if converted here, else FU26_DATA).
"""
import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from datajoint import blob

from fu2026_letter_reply.paths import DATA, models_out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(DATA / "models" / "fu_original" / "MANIFEST.tsv"))
    ap.add_argument("--blobs", default=None, help="folder the manifest's paths are relative to (default: the manifest's)")
    args = ap.parse_args()
    manifest = Path(args.manifest)
    root = Path(args.blobs) if args.blobs else manifest.parent
    out = models_out("fu_original", "state_dicts")
    out.mkdir(parents=True, exist_ok=True)
    for line in manifest.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        path, size, scan, role, net_hash, seed = line.split("\t")
        dst = out / f"{scan}_{role}_{seed}.pt"
        if dst.exists():
            continue
        src = root / path
        assert src.stat().st_size == int(size), src
        sd = blob.unpack(src.read_bytes())
        sd = OrderedDict((k, torch.as_tensor(np.array(sd[k][0]).copy())) for k in sd.dtype.names)
        torch.save(dict(state_dict=sd, net_hash=net_hash, source=path), dst)
        print(dst.name, len(sd), flush=True)


if __name__ == "__main__":
    main()
