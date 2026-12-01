"""Re-cut summary.json at another map-reliability threshold without re-running matisse_size_analysis.py
(map rel > 0.2 instead of >= 0.5). Exact: the analysis computes the map reliability for every candidate
independent of the threshold (``cand`` does not use min_map_rel), so only ``criteria`` and the per-scan ``steps``
counts change. The previous summary is kept under --archive.

    PYTHONPATH=src .venv/bin/python analysis/3_in_vivo/matisse_size_recut.py --min-map-rel 0.2 --archive summary_maprel05_20261130.json
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fu2026_letter_reply.paths import inputs, results  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--min-map-rel", type=float, required=True)
ap.add_argument("--archive", required=True)
args = ap.parse_args()
src = inputs("mouse", "matisse_size", "summary.json")
p = results("mouse", "matisse_size", "summary.json")
a = results("mouse", "matisse_size", args.archive)
if not a.exists():
    shutil.copy2(src, a)
S = json.loads(src.read_text())
c = S["criteria"]
c["min_map_rel"] = args.min_map_rel
for d in S["scans"].values():
    st = d["steps"]
    st["map_rel"] = 0
    for o in c["max_offset"]:
        st[f"offset<={o:g}"] = 0
    for r in d["units"].values():
        m = r["mrf"]
        cand = (r["resp_rel"] >= c["min_resp_rel"] and r["size"]["responsive"] and m["ok"] and not m["border"]
                and m["offset"] <= max(c["max_offset"]))
        if cand and np.nan_to_num(m["rel"], nan=-np.inf) >= args.min_map_rel:
            st["map_rel"] += 1
            for o in c["max_offset"]:
                st[f"offset<={o:g}"] += m["offset"] <= o
p.write_text(json.dumps(S))
print(f"{p}: min_map_rel {args.min_map_rel} (previous kept as {a.name})")
