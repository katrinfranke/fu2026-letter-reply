#!/usr/bin/env bash
# Stage C (size protocol) for the letter's main sample, docs/stages_A-C_G-K.md. Reconstructed from the
# original run_fu_slope.sh -> run_fu_tier1.sh -> scripts/shared/run_mrf_gsf.sh and
# run_fu_seedsib.sh -> run_fu_sibling.sh (SIB=seedsib, the evaluator copies); the steps and arguments that made
# <scan>_fu_top75_n150_slope_mrf_gsf and <scan>_fu_top75_n150_slope_mrf_gsf_seedsib.
#
#   GPU=0 [SCANS="..."] [STEPS="..."] setsid nohup bash run/mouse_sizes.sh > /dev/null 2>&1 &
#
# Per scan (needs <scan>_fu_top75 from run/mouse_models.sh):
#   subset    <scan>_fu_top75 -> <scan>_fu_top75_n150_slope (the 150 neurons, seed 0; front-end fields only)
#   mrf_gsf   pipeline/shared/run_mrf_gsf.sh with RF_CENTRE=sparse (size tuning on the 100% sparse-noise RF centre),
#             MEI_GRATING=scaled (the 100% preferred grating scaled to the MEI's contrast), GRATING_WINDOW=mei (grating
#             screened in a disk of the MEI's 95%-energy size), ST_PHASE=fixed (screening phase at every size):
#             sizes, MEI contrast, sparse-noise MRF at 100% and MEI contrast, preferred grating, size tuning at both
#             contrasts, DoG / RoG fits, size comparison -> <scan>_fu_top75_n150_slope_mrf_gsf
#   rule      summation_rule.json: slope rule (sRF_low, sRF_high), SI; CPU
#   energy    energy_sizes.json: 95%-energy and z-score sizes of MEI and composites; CPU
#   evaluator the copy scored on the seed sibling: <dataset>_seedsib, with the paper model's size_comparison,
#             size_tuning_fits, summation_rule and energy_sizes (sizes and fields stay the paper model's)
# Default STEPS="subset mrf_gsf rule energy evaluator". Cut from the original chain (not used by the letter): zones and zone
# summaries, surround specificity, the 1x budget (their outputs are still read by the original final_summary.py; see
# docs/stages_A-C_G-K.md), the configuration-sibling copies (_sib).
# Log: $FU26_ROOT/logs/mouse_sizes_<date>.log ("SCAN DONE <scan>", "ALL DONE").
main() {
  set -uo pipefail
  cd "$(dirname "$0")/.."
  if [ -z "${PY:-}" ]; then PY=python; [ -x .venv/bin/python ] && PY=.venv/bin/python; fi
  export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH} HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export CUDA_VISIBLE_DEVICES=${GPU:-0}
  SCANS=${SCANS:-$($PY -c 'from fu2026_letter_reply.config import FU_SCANS; print(" ".join(FU_SCANS))')}
  STEPS=${STEPS:-"subset mrf_gsf rule energy evaluator"}
  N=150
  log=$($PY -c 'from fu2026_letter_reply.paths import logs; print(logs())')/mouse_sizes_$(date +%Y%m%d_%H%M).log
  say() { echo "[$(date '+%F %T')] $*" >> "$log"; }
  run() { local t=$(date +%s); say "START $*"; "$@" >> "$log" 2>&1; local rc=$?; say "END rc=$rc ($(( $(date +%s) - t )) s) $1 ${2:-} ${3:-}"; return $rc; }
  has() { [[ " $STEPS " == *" $1 "* ]]; }
  say "GPU $CUDA_VISIBLE_DEVICES; scans: $SCANS; steps: $STEPS"
  for S in $SCANS; do
    B=${S}_fu_top75; BN=${B}_n${N}_slope; DS=${BN}_mrf_gsf; A=(--species mouse --dataset "$DS")
    if has subset; then
      avail=$($PY -c "from fu2026_letter_reply.common.records import Dataset; print(len(Dataset('mouse', '$B').ids()))")
      SUB=(--species mouse --dataset "$B" --to "$BN" --seed 0 --fresh); [ "$avail" -gt "$N" ] && SUB+=(--n "$N")
      run $PY pipeline/shared/subset_dataset.py "${SUB[@]}" || { say "FAILED subset $S"; continue; }
    fi
    if has mrf_gsf; then
      run env RF_CENTRE=sparse MEI_GRATING=scaled GRATING_WINDOW=mei ST_PHASE=fixed MOUSE_PY=$PY \
        bash pipeline/shared/run_mrf_gsf.sh mouse "$BN" || { say "FAILED MRF/GSF $S"; continue; }
    fi
    has rule && { run $PY pipeline/shared/summation_rule.py "${A[@]}" || { say "FAILED rule $S"; continue; }; }
    has energy && { run $PY pipeline/shared/energy_sizes.py --dataset "$DS" || say "FAILED energy sizes $S"; }
    if has evaluator; then
      run $PY pipeline/shared/subset_dataset.py "${A[@]}" --to "${DS}_seedsib" --copy-files mei_contrast.json \
        size_comparison.json size_tuning_fits.json summation_rule.json energy_sizes.json || { say "FAILED evaluator copy $S"; continue; }
    fi
    say "SCAN DONE $S"
  done
  say "ALL DONE"
}
main "$@"
exit $?
