"""How the choice of direction shapes the in vivo size tuning (fast Matisse2 scans).

    python analysis/3_in_vivo/matisse_size_direction.py [--offset 5 10]

Neurons: matisse_size_analysis.selected on summary.json (fast scans only). Per neuron, three disk curves (minus grey,
grey = radius 0 condition), field = peak diameter:
  - best direction: cross-validated (direction chosen on one random half of every condition's trials, curve from the
    other half, swapped and averaged; as summary.json);
  - preferred orientation: the same, with each direction pooled with its opposite (d, d + 180);
  - mean over all 8 directions: every disk trial of that size, no selection.
Writes results/mouse/matisse_size/direction.json and prints the summary per offset (the original's diagnostic figure
direction_off<offset>.png was cut; it drew from the same generator only after direction.json was written).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matisse_size_analysis as A  # noqa: E402
from fu2026_letter_reply.paths import inputs, results  # noqa: E402

KINDS = ("best direction", "preferred orientation", "mean over directions")


def curves(post, z, rng):
    disk = (z["m_inner"] > 0) & (z["m_outer"] == 0)
    radii = np.unique(z["m_r"][disk & (z["m_r"] > 0)])
    dirs = np.unique(z["m_ori"][disk])
    grey = np.where(disk & (z["m_r"] == 0))[0]
    base = post[grey].mean()
    out = {"mean over directions": np.array([post[disk & (z["m_r"] == r)].mean() for r in radii]) - base}
    cells = {(r, d): rng.permutation(np.where(disk & (z["m_r"] == r) & (z["m_ori"] == d))[0]) for r in radii for d in dirs}
    h = [{k: v[::2] for k, v in cells.items()}, {k: v[1::2] for k, v in cells.items()}]
    g = rng.permutation(grey)
    gh = [g[::2], g[1::2]]
    for kind, groups in (("best direction", [[d] for d in dirs]), ("preferred orientation", [[d, (d + 180) % 360] for d in dirs if d < 180])):
        cs = []
        for a, b in ((0, 1), (1, 0)):
            pick = max(groups, key=lambda G: np.mean([np.concatenate([post[h[a][(r, d)]] for d in G]).mean() for r in radii]))
            cs.append(np.array([np.concatenate([post[h[b][(r, d)]] for d in pick]).mean() for r in radii]) - post[gh[b]].mean())
        out[kind] = np.mean(cs, 0)
    return 2 * radii * A.DEG_PER_WIDTH, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", type=float, nargs="+", default=[5.0, 10.0])
    args = ap.parse_args()
    S = json.loads(inputs("mouse", "matisse_size", "summary.json").read_text())
    c = S["criteria"]
    rng = np.random.default_rng(0)
    off_max = max(args.offset)
    rows = []
    for scan, d in S["scans"].items():
        if d["protocol"] != "fast":
            continue
        units = {int(u): r for u, r in d["units"].items() if A.selected(r, off_max, c["min_resp_rel"], c["min_map_rel"])}
        if not units:
            continue
        with np.load(inputs("mouse", "matisse_size", f"{scan}.npz")) as f:
            z = {k: f[k] for k in ("unit_ids", "m_post", "m_inner", "m_outer", "m_r", "m_ori")}
        idx = {int(u): k for k, u in enumerate(z["unit_ids"])}
        for u, r in units.items():
            D, cv = curves(z["m_post"][idx[u]].astype(float), z, rng)
            rows.append(dict(scan=scan, unit=u, mrf=r["mrf"]["d25"], offset=r["mrf"]["offset"], D=D.tolist(),
                             **{k: v.tolist() for k, v in cv.items()}))
        print(f"{scan}: {len(units)} neurons", flush=True)
    results("mouse", "matisse_size", "direction.json").write_text(json.dumps(rows))
    q = lambda x: f"{np.median(x):.2f} [{np.percentile(x, 25):.2f}, {np.percentile(x, 75):.2f}]"  # noqa: E731
    for off in args.offset:
        v = [r for r in rows if r["offset"] <= off]
        D = np.array(v[0]["D"])
        mr = np.array([r["mrf"] for r in v])
        print(f"===== fast scans, RF within {off:g} deg: n {len(v)}")
        for j, kind in enumerate(KINDS):
            C = np.array([r[kind] for r in v])
            pk = D[np.argmax(C, 1)]
            si = (C.max(1) - C[:, -1]) / C.max(1)
            amp = C.max(1)
            print(f"  {kind:22s}: peak {q(pk)} deg | peak / MRF {q(pk / mr)} | >= 2x MRF {np.mean(pk / mr >= 2) * 100:.0f}% | peak at 10 deg "
                  f"{np.mean(pk <= 11) * 100:.0f}%, at 70 {np.mean(pk >= 69) * 100:.0f}% | SI {q(si)} | peak response {q(amp)}")
            if j:
                pk0 = D[np.argmax(np.array([r["best direction"] for r in v]), 1)]
                print(f"     same peak as best direction in {np.mean(pk == pk0) * 100:.0f}%; larger {np.mean(pk > pk0) * 100:.0f}%, smaller {np.mean(pk < pk0) * 100:.0f}%")

if __name__ == "__main__":
    main()
