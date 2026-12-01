#!/usr/bin/env bash
# Macaque stages O-T, docs/stages_O-T.md: the commands and arguments that produced the letter's macaque files, in their
# original order (reconstructed from the original logs).
#
#   GPU=0 setsid nohup bash run/macaque.sh [O] [P] [Q] [R] [S] [T] > /dev/null 2>&1 &    # default: all
#   EXTRACT=1 ...                                                                         # also the LAB-ONLY DataJoint extraction (T; needs ~/.dj_env)
#   bash run/macaque.sh checks                                                            # CPU checks only
#
# Interpreter: .venv-macaque/bin/python (PY= overrides). FU26_* roots from .env. Every step reads upstream results through
# paths.inputs (FU26_ROOT, else FU26_BASELINE). Weights: the shipped V1 twin (third_party/fu_v1_twin) and its seed sibling
# (paths.models("macaque_seedsib"), five members, seeds 11-15); training them needs dualneuron-blocks (private) and is not part of
# this driver (R documents the command). GPU steps ran on one GPU; times in brackets are from the original logs.
#
#   O  front end (published pipeline of Luca Baroni per neuron) -> fu2026_v1/frontend, records
#   P  slope-rule set fu2026_v1_slope_mrf_gsf (sRF_high / sRF_low, 5 %/deg) and the SF-floored set fu2026_v1_floor_mrf_gsf
#   Q  null models A / B of the macaque (slope rate 5 %/deg; re-optimisation beyond sRF_low, Fig. S1d)
#   R  seed sibling (held-out twin) and its validation
#   S  re-optimisation beyond sRF_low, specificity (the 1x budget is not ported: not used by the letter)
#   T  outpaintings of Fu et al., Gabor comparison, candidate searches
main() {
  set -uo pipefail
  cd "$(dirname "$0")/.."
  if [ -z "${PY:-}" ]; then PY=python; [ -x .venv-macaque/bin/python ] && PY=.venv-macaque/bin/python; fi
  export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH} HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export CUDA_VISIBLE_DEVICES=${GPU:-0}
  STAGES=${*:-O P Q R S T}
  [ "${1:-}" = checks ] && export FU26_ROOT=${CHECK_ROOT:-$PWD/work/checks/macaque}
  EXTRACT=${EXTRACT:-0}
  lab() { if [ "$EXTRACT" = 1 ]; then run "$@"; else say "SKIP (lab only; EXTRACT=1 to run) $*"; fi; }
  if [ "$EXTRACT" = 1 ]; then set -a; . ~/.dj_env; set +a; fi
  log=$($PY -c 'from fu2026_letter_reply.paths import logs; print(logs())')/macaque_$(date +%Y%m%d_%H%M).log
  say() { echo "[$(date '+%F %T')] $*" | tee -a "$log"; }
  run() { local t=$(date +%s); say "START $*"; "$@" 2>&1 | grep -v -i -E "warn|Loading weights|HAMI|Ignoring|^Iter|HF Hub" >> "$log"; local rc=${PIPESTATUS[0]}; say "END rc=$rc ($(( $(date +%s) - t )) s) $1 ${2:-} ${3:-}"; return $rc; }
  say "stages: $STAGES; GPU $CUDA_VISIBLE_DEVICES"
  for st in $STAGES; do
    case $st in
      O) stage_o ;;
      P) stage_p ;;
      Q) stage_q ;;
      R) stage_r ;;
      S) stage_s ;;
      T) stage_t ;;
      checks) checks ;;
      *) say "unknown stage $st"; return 1 ;;
    esac
  done
  say "ALL DONE"
}

stage_o() {
  # Luca's pipeline on the shipped twin for the 252 well-predicted neurons (r > 0.75): dot-map RF, preferred grating,
  # size tuning at 11 / 28 / 56 %, MEI, mask, surrounds. WORKERS processes share one GPU (~4 min per neuron per worker).
  # The 100 % curves of fu2026_v1 (frontend/posthoc_c1.7876) were made by the original's posthoc_contrast.py (not ported; read
  # as data from the baseline tree); the letter's sets recompute their 100 % size tuning in stage P.
  local W=${WORKERS:-4} i
  for i in $(seq 0 $((W - 1))); do CHUNK=$i/$W run $PY pipeline/macaque/run_published.py 252 0 & done
  wait
  run $PY pipeline/macaque/make_records.py
}

stage_p() {
  # Protocol (run_macaque_slope.sh): preferred grating screened inside a disk of the MEI's 95%-energy size
  # on the 100 % sparse-noise RF centre (GRATING_WINDOW=mei, log SF grid 0.37-5.9 cpd), scaled to the MEI contrast for the
  # MEI-contrast curve (MEI_GRATING=scaled), size tuning at the screening phase (ST_PHASE=fixed), slope rule at 5 % of the
  # range per degree (common.size_tuning.SLOPE_RATES["macaque"], calibrated in stage Q). Then the SF floor
  # (run_macaque_floor.sh): grating restricted to SF >= 1 cycle per MEI window; the letter's Fig. 1j / S1 use this set.
  export GRATING_WINDOW=mei ST_PHASE=fixed MEI_GRATING=scaled RF_CENTRE=sparse
  local SRC=fu2026_v1_slope DS=fu2026_v1_slope_mrf_gsf
  # the 252 neurons of fu2026_v1, all fields kept (seed 0 as in the original call)
  run $PY pipeline/shared/subset_dataset.py --species macaque --dataset fu2026_v1 --to $SRC || { say "FAILED subset"; return 1; }
  MACAQUE_PY=$PY run bash pipeline/shared/run_mrf_gsf.sh macaque $SRC || { say "FAILED MRF/GSF"; return 1; }   # [34-60 min]
  run $PY -c "from fu2026_letter_reply.common.records import Dataset; from fu2026_letter_reply.common.hybrid import dataset_rule; import fu2026_letter_reply.macaque as m; print(len(dataset_rule(Dataset('macaque','$DS'), m.GEOMETRY, refresh=True)), 'neurons')"
  run $PY pipeline/shared/energy_sizes.py --species macaque --dataset $DS
  # blanking inside the summation field, as optimised and restored to the original RMS
  run $PY pipeline/shared/surround_outside_gsf.py --species macaque --dataset $DS
  run $PY pipeline/shared/surround_outside_gsf.py --species macaque --dataset $DS --rescale
  run $PY pipeline/shared/surround_alone.py --species macaque --dataset $DS
  run $PY pipeline/shared/grating_surrounds.py --species macaque --dataset $DS
  run $PY pipeline/shared/mei_grating_surrounds.py --species macaque --dataset $DS
  run $PY pipeline/shared/orientation_content.py --species macaque --dataset $DS
  # (not ported, see docs/stages_O-T.md: 1x budget, zones and zone summaries)
  run $PY pipeline/macaque/distance_profile_macaque.py --dataset $DS --field slope --out distance_profile_macaque_slope

  # SF floor. The two checks that motivated it read the slope set (macaque.sets: MACAQUE_DS / MACAQUE_TAG).
  local F=fu2026_v1_floor_mrf_gsf A=(--species macaque --dataset fu2026_v1_floor_mrf_gsf)
  MACAQUE_DS=$DS MACAQUE_TAG= run $PY pipeline/macaque/check_preferred_orientation.py   # preferred orientation vs the MEI's
  MACAQUE_DS=$DS MACAQUE_TAG= run $PY -W ignore pipeline/macaque/test_grating_screen_variants.py   # GPU: base / floor / c56 variants
  if [ ! -d "$($PY -c 'from fu2026_letter_reply.paths import results; print(results("macaque"))')/$F/records" ]; then
    run $PY pipeline/macaque/set_floor_grating.py --to $F || { say "FAILED set"; return 1; }
  fi
  run $PY pipeline/shared/size_tuning.py "${A[@]}" --good-mrf --contrasts mei 100 --grating record --redo --phase fixed || { say "FAILED size tuning"; return 1; }
  run $PY pipeline/shared/fit_size_tuning.py "${A[@]}" --good-mrf
  run $PY pipeline/shared/size_comparison.py "${A[@]}" --good-mrf
  run $PY -c "from fu2026_letter_reply.common.records import Dataset; from fu2026_letter_reply.common.hybrid import dataset_rule; import fu2026_letter_reply.macaque as m; print(len(dataset_rule(Dataset('macaque','$F'), m.GEOMETRY, refresh=True)), 'neurons')"
  run $PY pipeline/macaque/check_floor_set.py || { say "FAILED check against the test"; return 1; }   # slope fields = the test's "floor" variant
  run $PY pipeline/shared/energy_sizes.py "${A[@]}"
  run $PY pipeline/macaque/distance_profile_macaque.py --dataset $F --field slope --out distance_profile_macaque_slope_floor
}

stage_q() {
  # Null models A (Gabor filters, linear) and B (+ divisive normalisation) of the macaque: the real V1 sessions trial for trial
  # with Poisson responses from a ground truth; a twin trained on them (dualneuron v1/convnext, 5 members, ~15 min
  # each on the GPU); Luca's pipeline on the twin, validated on the ground truth; the slope rate calibrated on A / B;
  # surrounds re-optimised beyond the twin's sRF_low (Fig. S1d).
  # TRAIN=1 retrains the twins (writes FU26_ROOT/models/null_macaque/<tag>/trained; the dualneuron training code, see
  # pipeline/macaque/null_train.sh); by default the letter's twins are loaded from FU26_DATA/models (paths.models).
  local T
  for T in model_a model_b; do
    if [ "${NEW_SESSIONS:-0}" = 1 ]; then
      run $PY pipeline/macaque/null_sessions.py --model "$(echo ${T#model_} | tr a-z A-Z)" || { say "FAILED sessions $T"; continue; }
    fi
    [ "${TRAIN:-0}" = 1 ] && { run bash pipeline/macaque/null_train.sh $T || { say "FAILED training $T"; continue; }; }
    run $PY -W ignore pipeline/macaque/null_pipeline.py --stage validate --model $T || { say "FAILED validate $T"; continue; }   # [~10 min]
    run $PY -W ignore pipeline/macaque/null_pipeline.py --stage protocol --model $T || { say "FAILED protocol $T"; continue; }   # [~30 min]
  done
  run $PY pipeline/shared/slope_rate_calibration.py       # CPU: 5 %/deg (common.size_tuning.SLOPE_RATES) from A / B truth: 5.5 / 6.5
  run $PY -W ignore pipeline/macaque/null_reopt_macaque.py --tags model_a model_b   # GPU: null_macaque/<tag>/reopt_slope.{json,npz}
}

stage_r() {
  # The seed sibling: the shipped V1 architecture retrained on the real recordings with seeds 11-15
  # (train_v1_real.sh, TRAIN=1; GPU, hours), compared with the shipped twin (validate_macaque_seeds.py -> models/macaque_seedsib/
  # validation.json: agreement 0.947 vs 0.971 among shipped members), then the slope set's stimuli scored on it (<set>_seedsib: the shipped twin's fields and records copied;
  # blanking as optimised and restored, surround alone, grating controls, orientation content), the distance profile in units of
  # the slope field. Original: run_macaque_seedsib.sh.
  local SRC=fu2026_v1_slope_mrf_gsf DS=fu2026_v1_slope_mrf_gsf_seedsib R
  R=$($PY -c 'from fu2026_letter_reply.paths import ROOT; print(ROOT)')
  local A=(--species macaque --dataset $DS) RES
  RES=$($PY -c 'from fu2026_letter_reply.paths import results; print(results("macaque"))')
  if [ "${TRAIN:-0}" = 1 ]; then
    TRAINED_DIR=$R/models/macaque_seedsib/trained run bash pipeline/macaque/train_v1_real.sh convnext 11,12,13,14,15 || { say "FAILED training"; return 1; }
  fi
  EXPERIMENT_DIR=${MACAQUE_REAL_EXPERIMENT:-$HOME/.cache/fu2026_letter_reply/macaque_real} FEATURES_DIR=$R/data/macaque_real/features \
    TRAINED_MODELS_DIR=$R/models/macaque_seedsib/trained LOGS_DIR=$R/logs/macaque_real ANALYSIS_DIR=$R/results/macaque_real/dualneuron \
    run $PY -W ignore pipeline/macaque/validate_macaque_seeds.py --dataset $SRC || { say "FAILED validation run"; return 1; }
  run $PY pipeline/shared/subset_dataset.py --species macaque --dataset $SRC --to $DS || { say "FAILED copy"; return 1; }
  local f
  for f in size_comparison size_tuning_fits summation_rule energy_sizes; do cp "$($PY -c "from fu2026_letter_reply.common.records import Dataset; print(Dataset('macaque', '$SRC').input('$f.json'))")" "$RES/$DS/"; done
  run $PY pipeline/shared/surround_outside_gsf.py "${A[@]}"
  run $PY pipeline/shared/surround_outside_gsf.py "${A[@]}" --rescale
  run $PY pipeline/shared/surround_alone.py "${A[@]}"
  run $PY pipeline/shared/grating_surrounds.py "${A[@]}"
  run $PY pipeline/shared/mei_grating_surrounds.py "${A[@]}"
  run $PY pipeline/shared/orientation_content.py "${A[@]}"
  run $PY pipeline/macaque/distance_profile_macaque.py --dataset $SRC --field slope --twin seedsib --out distance_profile_macaque_slope_seedsib
}

stage_s() {
  # Surrounds re-optimised beyond sRF_low and their specificity on the floor set. GPU, about 8 + 1 + 1 min (original
  # log macaque_floor_20261124). The 1x budget (budget_surrounds.py) is not ported: the letter does not use it (docs/stages_O-T.md).
  local SRC=fu2026_v1_slope_mrf_gsf F=fu2026_v1_floor_mrf_gsf
  # specificity of the sibling's slope-rule stimuli (the per-neuron table of the release; not read by the figure)
  run $PY pipeline/shared/surround_specificity.py --species macaque --dataset ${SRC}_seedsib --rule slope
  # re-optimisation outside sRF_low on the floor set (Fig. 1j / S1), scored on the sibling, specificity of the re-optimised surrounds
  export MACAQUE_DS=$F MACAQUE_TAG=_floor
  run $PY -W ignore pipeline/macaque/reopt_outside_srf_macaque.py || { say "FAILED reopt"; return 1; }
  run $PY -W ignore pipeline/macaque/reopt_outside_srf_macaque_score.py --role seedsib --device cuda
  run $PY -W ignore pipeline/macaque/reopt_specificity_macaque.py --device cuda
}

stage_t() {
  # Fu et al.'s own outpaintings and the Gabor comparison (Fig. 1j, S1f / S1k).
  local SRC=fu2026_v1_slope_mrf_gsf F=fu2026_v1_floor_mrf_gsf
  # the full-field outpaintings of pipeline_rendered_images (hashes 2c8602f3 = macaque 40 seeds, e99d7726 = macaque 80 seeds, 7d40c4d4 = mouse)
  # (writes FU26_ROOT/data/fu_original; the stages below read FU26_DATA/data/fu_original: copy the three files there, as for fetch_fu_originals.py)
  lab $PY pipeline/extract/fetch_fu_fullfield_outpaintings.py
  run $PY pipeline/shared/match_fu_outpaintings.py       # unit k of the outpaintings = neuron n<k> of the 252 (shipped twin index order)
  # panel k / Fig. 1j: orientation content of the surrounds, Gabor comparison (both files are read by the figure), outpainting scores
  MACAQUE_DS=$SRC MACAQUE_TAG= run $PY pipeline/macaque/k_ortho_candidates.py
  MACAQUE_DS=$SRC MACAQUE_TAG= run $PY -W ignore pipeline/macaque/k_gabor_comparison.py --twin                      # k_gabor_comparison.{json,npz}
  MACAQUE_DS=$F MACAQUE_TAG=_floor run $PY -W ignore pipeline/macaque/k_gabor_comparison.py --twin --centre gabor --neurons n003 n185 n089 --tag _gaborcentre   # floor set
  run $PY -W ignore pipeline/macaque/supp_k_outpaint_scores.py                                                      # n003 n122 n185 n089
  # Fig. S1f candidates (search on the floor set; scores of the 16 + 8 best by outpainting similarity; merged: n342)
  MACAQUE_DS=$F MACAQUE_TAG=_floor run $PY pipeline/macaque/supp_candidates_search.py
  run $PY -W ignore pipeline/macaque/supp_k_outpaint_scores.py --out supp_f_candidate_scores --units n173 n314 n122 n216 n022 n174 n313 n089 n383 n372 n204 n062 n178 n411 n348 n095
  run $PY -W ignore pipeline/macaque/supp_k_outpaint_scores.py --out supp_f_candidate_scores2 --units n342 n178 n062 n410 n348 n251 n182 n340
  run $PY pipeline/macaque/merge_supp_f_scores.py
}

checks() {
  # Every CPU step that works on existing data, re-run into a separate root (CHECK_ROOT) with the baseline overlay (FU26_BASELINE must
  # be set in .env or the environment): the stage doc lists what each output is compared with (docs/stages_O-T.md).
  export FU26_ROOT=${CHECK_ROOT:-$PWD/work/checks/macaque} CUDA_VISIBLE_DEVICES=
  local SL="MACAQUE_DS=fu2026_v1_slope_mrf_gsf MACAQUE_TAG=" FL="MACAQUE_DS=fu2026_v1_floor_mrf_gsf MACAQUE_TAG=_floor"
  say "checks into $FU26_ROOT"
  run $PY pipeline/macaque/make_records.py                                                     # O
  run env $SL $PY pipeline/macaque/check_preferred_orientation.py                                   # P
  run $PY pipeline/macaque/set_floor_grating.py --to fu2026_v1_floor_mrf_gsf
  run $PY pipeline/macaque/check_floor_set.py
  run $PY pipeline/shared/slope_rate_calibration.py                                            # Q
  run env $FL $PY pipeline/macaque/reopt_outside_srf_macaque_score.py --role seedsib --device cpu   # S
  run env $FL $PY pipeline/macaque/reopt_specificity_macaque.py --device cpu
  run env $SL $PY pipeline/macaque/k_ortho_candidates.py                                            # T
  run env $FL $PY pipeline/macaque/supp_candidates_search.py
  run env $SL $PY pipeline/macaque/k_gabor_comparison.py --twin --device cpu
  run env $FL $PY pipeline/macaque/k_gabor_comparison.py --twin --device cpu --centre gabor --neurons n003 n185 n089 --tag _gaborcentre
  run $PY pipeline/macaque/merge_supp_f_scores.py
  run $PY pipeline/shared/match_fu_outpaintings.py
}
main "$@"
exit $?
