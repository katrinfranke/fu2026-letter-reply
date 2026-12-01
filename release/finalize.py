"""Add the derived parts of the release: numbers.csv, figure1_source_data/, figureS1_source_data/, MANIFEST.tsv and README.md.

    .venv/bin/python release/finalize.py --release <release folder> --root <FU26_ROOT of a release_check run (--keep)>

numbers.csv: every number of the letter (numbers.json of a run from this release). figure1_source_data/, figureS1_source_data/:
the values figure1.json / figS1.json of that run record for each panel group (what the figure's statistics and examples are drawn
from), one CSV per group, long format (key, value). Per-neuron / per-curve data of the panels are in tables/ and arrays/ (data_dictionary.csv).
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

README = """# Data release: mouse and macaque sides of the reply to Coen-Cagli et al. (Neuron, 2026)

Version 4 ({date}; as version 3, plus what Figure S1 needs to be rebuilt from this folder: the model MRF dot maps, the size-tuning gratings,
the scores of Fu et al.'s 120 outpaintings of the two Fig. S1f neurons and the four outpaintings the figure shows. Mouse side at map reliability >= 0.2 (n 389)). Accompanies github.com/katrinfranke/fu2026-letter-reply (code). Licence: CC BY 4.0 (`LICENSE.md`).

## What is here

- `data_dictionary.csv`: every table column and array dataset: unit, definition, analysis stage, place in the letter.
- `tables/`: CSV, one row per neuron (`mouse_neurons.csv`: 1,330 in silico neurons of Fu et al.'s nine mouse models, key `scan` + `unit_id`,
  the unit ids of Fu et al.'s Zenodo deposit 10.5281/zenodo.18156776) or per scan / experiment; the in vivo size-tuning dataset
  (`invivo_size_tuning.csv`, 5 mice, summaries only), closed-loop experiments (`closed_loop.csv`, per-neuron means), simulated populations
  (`null_*.csv`), replication sample, per-scan checks.
- `arrays/`: HDF5. `mouse_*.h5` have axis 0 = `neuron_index` of `tables/mouse_neurons.csv` (MEIs, masks, surrounds, size-tuning curves,
  blanking profiles, re-optimised surrounds); `examples.h5` holds what the example panels draw; `null_*.h5` the simulated neurons.
- macaque: `tables/macaque_neurons.csv` (252 neurons of Fu et al.'s macaque model, key `unit`; 228 analysed, flags for the SF floor and exclusions),
  `macaque_null_models`, `macaque_gabor`, `macaque_outpaint` (the outpaintings Fig. S1f shows), `macaque_outpaint_scores` (all 120 per neuron), `macaque_setup`;
  `arrays/macaque_*.h5` (axis 0 = `neuron_index` of `macaque_neurons.csv`; `macaque_outpaint.h5`: the four shown outpaintings, `<unit>/<outpaint_idx>`).
- `numbers.csv`: every number of the letter (key, value, printed, text in the letter, source, sentence).
- `figure1_source_data/`, `figureS1_source_data/`: the values the statistics and example panels of Figure 1 and Figure S1 record (long format).

## Not here

Trial-level in vivo responses (not public; per-neuron summaries only); Fu et al.'s outpaintings other than the four Fig. S1f shows;
model weights, Zenodo scans and everything else a full re-run needs (see DATA.md of the code repository).

## Check

With the code repository (github.com/katrinfranke/fu2026-letter-reply): `bash run/quickstart.sh <this folder>` verifies the files against
`MANIFEST.tsv`, rebuilds Figure 1, Figure S1 and `numbers.json` from this folder alone and compares them with the original run (figures
pixel-identical, numbers equal; Fig. 1j and the macaque numbers included). CPU, a minute or two.

Notes: sizes are diameters in degrees; modulations in % of the response to the masked MEI; images are in the model's input units
(z-scored, grey = 0; mean / SD per scan in `tables/mouse_scans.csv`). The `source` column of `numbers.csv` names the origin of a value in the
original results tree; the released table behind it is read by `src/fu2026_letter_reply/numbers.py`.
"""


def flat(prefix, v, out):
    if isinstance(v, dict):
        for k, x in v.items():
            flat(f"{prefix}/{k}" if prefix else str(k), x, out)
    elif isinstance(v, list):
        for i, x in enumerate(v):
            flat(f"{prefix}[{i}]", x, out)
    else:
        out[prefix] = v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    a = ap.parse_args()
    rel, res = a.release, a.root / "results"
    nums = json.loads((res / "numbers.json").read_text())
    pd.DataFrame([dict(key=k, kind=v["kind"], value=v["value"], printed=v["printed"], letter=v["letter"], match=v["match"],
                       source=v["source"], sentence=v["sentence"], note="; ".join(x for x in (v.get("note"), v.get("not_printed")) if x)) for k, v in nums.items()]).to_csv(rel / "numbers.csv", index=False)
    for fname, dname in (("figure1.json", "figure1_source_data"), ("figS1.json", "figureS1_source_data")):  # Fig. S1 only if built in this root
        if not (res / "figures" / fname).exists():
            continue
        fig = json.loads((res / "figures" / fname).read_text())
        d = rel / dname
        d.mkdir(exist_ok=True)
        for top, v in fig.items():
            groups = {top: v} if not (isinstance(v, dict) and top.startswith("row")) else {f"{top}_{k}": x for k, x in v.items()}
            for name, x in groups.items():
                out = {}
                flat("", x, out)
                pd.DataFrame(dict(key=list(out), value=[json.dumps(o) if not isinstance(o, (int, float, str, bool, type(None))) else o for o in out.values()])).to_csv(
                    d / f"{name}.csv", index=False)
    (rel / "README.md").write_text(README.format(date=__import__("time").strftime("%Y-%m-%d")))
    rows = []
    for p in sorted(rel.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.tsv":
            rows.append((p.relative_to(rel).as_posix(), p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()))
    (rel / "MANIFEST.tsv").write_text("path\tsize\tsha256\n" + "".join(f"{r[0]}\t{r[1]}\t{r[2]}\n" for r in rows))
    print(f"{len(nums)} numbers, {len(list(rel.glob('figure*_source_data/*')))} source-data files, {len(rows)} files, {sum(r[1] for r in rows) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
