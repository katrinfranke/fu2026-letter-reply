# Third-party code

| Folder | Source | Licence | What is here |
|---|---|---|---|
| `staticnet/` | cajal/static-networks @ `8fbc02b4334b98af643f04eeff9a634eb7ab3941` (private repository) | MIT (`staticnet/LICENSE`) | `staticnet/{__init__,base,cores,modulators,readouts,shifters}.py`, unchanged: the model classes Fu et al.'s networks are built from (`fu2026_letter_reply.mouse.fu_model`) |
| `attorch/` | atlab/attorch @ `886ba942938fc875718c0831544af12a0eaf02a9` | MIT (`attorch/LICENSE`) | `module.py`, `regularizers.py`, `layers.py`, `constraints.py`, `utils/hermite.py` unchanged; `utils/__init__.py` replaced by an empty module (the original imports graphviz for plotting helpers that are never used) |
| `Fu_et_al_2026/` | git submodule, jiakunf/Fu_et_al_2026 @ `428707a966b488235f5161aab8e34ff7861ed07a` | see the repository | Fu et al.'s analysis code and the `featurevis` copy with `ops.ChangeSurroundStd` (MEIs, surrounds) |
| `fu_v1_twin/` | dualneuron @ `969b823` (`dualneuron/twins/V1GrayTaskDriven/`), the V1 digital twin of Fu et al. (Fig. 4), also used by Karantzas et al.; weights are public | see dualneuron | `v1_convnext_{1..5}.pth.tar` (5-member ensemble), `correlations.npy`, `mask.npy`, `SHA256SUMS`; a git install of dualneuron does not ship them, `fu2026_letter_reply.macaque.twin` reads them from here |

Both vendored folders are put on `sys.path` by `fu2026_letter_reply.mouse.fu_model`; nothing is pip-installed.

Submodule `center-surround/`: lucabaroni/center-surround (stimulus generation for the macaque model; see the repository for its licence).
