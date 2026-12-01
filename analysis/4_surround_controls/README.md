# 4. Surround controls (stages G–K)

Driver: `GPU=0 bash analysis/4_surround_controls/run.sh` (steps `blanking profile reopt alone gratings natural pooled`). Needs
`2_field_sizes`. Every stimulus is scored on the evaluator (`<scan>_fu_top75_n150_slope_mrf_gsf_seedsib`) unless stated.

## G. Blanking and distance profile

**In the reply.** Fig. 1d, f; the example neuron without a size-tuning peak of Fig. 1k: the surround's effect with everything inside
a disk of growing size set to grey.

**Scripts.** `surround_outside_gsf.py` (GPU; blanking inside each field, as optimised and with the contrast restored, `--rescale`),
`distance_profile.py` (GPU; profiles in units of sRF_low, facilitatory and suppressive; also used by `5_null_models`).

**Outputs.** `surround_outside_gsf[_rescaled].json` per set,
`results/mouse/distance_profile_top75_slope_seedsib[_sup]_<scan>.json`.

**Verified.** GPU, not re-run.

## H. Re-optimisation beyond sRF_low

**In the reply.** Fig. 1g and Methods: surrounds re-optimised with the inside of sRF_low kept grey, for neurons with and without a
size-tuning peak.

**Script.** `reopt_outside_srf.py` (GPU; `--scans <scan> --scale 1` and `--scale 1.25`).

**Outputs.** `results/mouse/reopt_outside_srf[_x1.25]_<scan>.{json,npz}`.

**Verified.** GPU, not re-run.

## I. Surround alone

**In the reply.** Methods "Surround alone" (n 1,323).

**Scripts.** `surround_alone.py` (GPU), `surround_alone_vs_centre.py` (CPU, pooled over scans).

**Outputs.** `<set>_seedsib/surround_alone.json`, `results/mouse/surround_alone_vs_centre.json`.

**Verified.** `surround_alone_vs_centre.py`: re-run, byte-identical. `surround_alone.py`: GPU, not re-run.

## J. Grating control

**In the reply.** Fig. 1h and Methods: the MEI with an iso-oriented grating at the centre's phase or an orthogonal grating in the
surround; phase shifts; a grating centre with an iso ring.

**Scripts.** All GPU: `grating_surrounds.py` (grating centre + grating surrounds), `mei_grating_surrounds.py` (`--region fu`: in Fu et
al.'s surround mask; `--region hull85`: in the 85% energy hull, the orthogonal grating of Fig. 1h), `orientation_content.py`,
`grating_centre_footprint.py` (the optimal grating in the MEI mask continued into the hull), `mei_grating_centre_phase.py` (the iso
grating of Fig. 1h; needs the footprint's centre phase).

**Outputs.** In `<set>_seedsib/`: `grating_surrounds.json`, `mei_grating_surrounds[_hull85[_centrephase]].json`,
`grating_centre_footprint_hull85.json`, `orientation_content.json`.

**Verified.** GPU, not re-run.

## K. Natural surrounds

**In the reply.** Fig. 1i: similarity of natural surrounds of the optimal centre to the re-optimised facilitatory and suppressive
surrounds (n 858), the example tiles, and the modulation by each kind of surround beyond sRF_low (best natural, phase-scrambled,
random natural, gratings).

**Scripts.**

| Script | What |
|---|---|
| `natural_rsa.py` (GPU) | population similarity of natural surrounds, each re-optimised surround in its own region (`--region-mode own`) |
| `natural_top20_pscr.py` (CPU) | image sets: the best natural surrounds with their phase scrambles, and full-field gratings (`--gratings`) |
| `merge_peak_outpaint.py` (CPU) | merges the two SI ranges into the files of the peak group |
| `surround_modulation.py` (CPU) | modulation by each kind of surround → `surround_modulation.json` |
| `natural_surround_example.py` | the example neuron of Fig. 1i (`--key 28340-2-18:u6393 --pick mod --n-show 2`) |

**Driver.** Step `natural` per scan: `natural_rsa.py --pool all --conditions kept/total/energy kept/region/energy --random 20
--outside-srf --srf-scale 1 --surrounds-from reopt_outside_srf --region-mode own`. Step `pooled`: `natural_top20_pscr.py` for SI ≥ 0.1
and for 0.05 ≤ SI < 0.1 (each also with `--gratings`), each set scored by `natural_rsa.py --outpaint-from <set>`, then
`merge_peak_outpaint.py`, `surround_modulation.py`, `natural_surround_example.py`.

**Outputs.** `<set>_seedsib/natural_rsa_10k_kte+kre_reopt_outside_own_rand20{.json,_images.npz}`,
`results/mouse/image_sets/<set>_{nat_top20_pscr,gratings}[_si050].npz`,
`<set>_seedsib/outpaint_rsa_<set>_{nat_top20_pscr,gratings}[_si050|_peak]_kte_reopt_outside_own*`,
`results/mouse/surround_modulation.json`, `results/mouse/final_figure_j_examples.{json,npz}` (the example neuron).

**Verified.** Image sets (36 files): re-run, identical. `merge_peak_outpaint.py` (9 scans × 2): npz identical, json identical except
the stored output path. `surround_modulation.py`: summary identical to the original figure's values (n 858).
`natural_surround_example.py`: json and npz identical. `natural_rsa.py`: GPU, not re-run.

**Note.** The two SI ranges are scored in separate runs: the "other neuron" control of `natural_rsa.py` draws among the neurons of
one file, so a single run over SI ≥ 0.05 would not reproduce the merged files.
