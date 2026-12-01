# Lab-only extraction

These scripts read the lab's DataJoint database and storage and cannot run elsewhere. They are here to show how each extract was
made. Their outputs are inputs of the stages (`DATA.md` says which are public); per-neuron summaries of them are in the data
release. Install with `uv sync --group extract`; credentials through `DJ_HOST`, `DJ_USER`, `DJ_PASS`.

| Script | Extracts | Used by |
|---|---|---|
| `fetch_fu_originals.py` | Fu et al.'s stored MEIs, masks, surrounds, tables and model configurations | `1_models` (A) |
| `convert_fu_weights.py` | Fu et al.'s model weights as PyTorch state dicts | `1_models` (A) |
| `invivo_dot_responses.py` | in vivo dot-mapping responses of the analysed neurons | `3_in_vivo` (D) |
| `matisse_size_extract.py` | the in vivo size-tuning dataset with the dot map of the same scan | `3_in_vivo` (E) |
| `s5_invivo_extract.py` | closed-loop responses (whole and cropped surrounds) | `3_in_vivo` (N) |
| `fetch_fu_fullfield_outpaintings.py` | Fu et al.'s full-field outpaintings for the macaque model | `6_macaque` (T) |

Verified: imports and `--help` only.
