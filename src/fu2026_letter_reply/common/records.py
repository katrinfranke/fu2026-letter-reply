"""Per-neuron records, the same for both species, and the datasets that hold them.

A dataset is one set of model neurons with MEIs and surrounds: the macaque twin (``macaque/fu2026_v1``) or
one mouse scan with one MEI step size (``mouse/28447-2-12_step10``). It lives under
``<FU26_ROOT>/results/<species>/<dataset>/`` (read with the baseline overlay, see ``Dataset``):

    records/<id>.json, <id>.npz   one per neuron (below)
    frontend/                     raw outputs of the species pipeline the records were made from
    size_tuning_fits.json, surround_zones.json, restricted/, orientation_content.json, summary.json

Record (json); sizes are diameters in degrees, positions pixel coordinates, contrasts keyed by rounded
Michelson percent ("11", "28", "56", "100"):

    id, species, dataset, index            index = the neuron's model output
    model                                  prediction quality (macaque: corr; mouse: corr_to_average, ccnorm, reliability)
    rf          x, y, fit_err, good, sigma_major_deg, diameter_deg          (common.rf)
    grating     ori, sf_cpd, phase, amplitude, window                       (common.size_tuning)
    size_tuning {contrast: amplitude, michelson, gsf95_grid, gsf95, peak, monotonic, suppression_index}
    mei         activation, equal_area_deg, mask_x, mask_y, gray_response, full_response, masked_response
    surrounds   {facilitatory | suppressive: composite, modulation, modulation_pct, surround_alone, ...}

Arrays (npz): mei, mask, facilitatory, suppressive (composites), <kind>_composite_mask (sizes.py),
dot_map[_<contrast>], grating_responses with grating_oris / grating_sfs_cpd / grating_phases (every grating
searched), radii_deg, curve_<contrast> (best phase), curve_phases_<contrast> with size_tuning_phases.
"""
import json

import numpy as np

from fu2026_letter_reply.paths import BASELINE, results


class Dataset:
    """One dataset's records. Copy-on-write over the baseline tree: reads prefer FU26_ROOT/results/<species>/<name>,
    then FU26_BASELINE/<species>/<name> (each file on its own, so a record whose json was updated here keeps its
    baseline npz until arrays are written); every write goes to FU26_ROOT."""

    def __init__(self, species, name):
        self.species, self.name = species, name
        self.root = results(species, name)
        self.root.mkdir(parents=True, exist_ok=True)  # explicit: names like "..._step0.1" look like file suffixes
        self.records = self.root / "records"
        self.base = BASELINE / species / name if BASELINE is not None else None

    def path(self, *parts):
        """Write path inside the dataset (FU26_ROOT); ``input`` reads."""
        p = self.root.joinpath(*parts)
        (p if not p.suffix else p.parent).mkdir(parents=True, exist_ok=True)
        return p

    def input(self, *parts):
        """Read path inside the dataset: FU26_ROOT if the file is there, else the baseline tree."""
        p = self.root.joinpath(*parts)
        if p.exists() or self.base is None:
            return p
        q = self.base.joinpath(*parts)
        return q if q.exists() else p

    def ids(self):
        out = set()
        for root in (self.records, self.base / "records" if self.base is not None else None):
            if root is not None and root.exists():
                out.update(p.stem for p in root.glob("*.json"))
        return sorted(out)

    def load(self, nid, arrays=True):
        rec = json.loads(self.input("records", f"{nid}.json").read_text())
        return (rec, np.load(self.input("records", f"{nid}.npz"))) if arrays else rec

    def save(self, rec, arrays=None):
        """Write the record json, and its npz when ``arrays`` is given. A record taken over from the baseline gets
        its baseline npz copied along, so FU26_ROOT always holds json and npz of one state."""
        self.records.mkdir(parents=True, exist_ok=True)
        npz = self.records / f"{rec['id']}.npz"
        if arrays is None and not npz.exists():
            src = self.input("records", f"{rec['id']}.npz")
            if src != npz and src.exists():
                arrays = dict(np.load(src))
        if arrays is not None:
            np.savez_compressed(npz, **arrays)
        (self.records / f"{rec['id']}.json").write_text(json.dumps(rec, indent=1))

    def update(self, nid, fields=None, arrays=None):
        """Merge ``fields`` into the record and add ``arrays`` to its npz."""
        rec = self.load(nid, arrays=False)
        rec.update(fields or {})
        if arrays:
            old = dict(np.load(self.input("records", f"{nid}.npz")))
            old.update(arrays)
            arrays = old
        self.save(rec, arrays)

    def read_json(self, name, default=None):
        p = self.input(name)
        return json.loads(p.read_text()) if p.exists() else default

    def write_json(self, name, obj):
        self.path(name).write_text(json.dumps(obj, indent=1))
