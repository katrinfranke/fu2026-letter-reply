#!/usr/bin/env bash
# Stages A (mouse models) and B (neuron selection), docs/stages_A-C_G-K.md. Reconstructed from the original
# run_fu_seedsib.sh, run_fu_top75.sh / run_fu_replication.sh (the sample and record steps), the logs and the scripts'
# docstrings; the same arguments as the letter's run.
#
#   GPU=0 [SCANS="..."] [STEPS="..."] setsid nohup bash run/mouse_models.sh > /dev/null 2>&1 &
#
# Steps (default "records check sample top75 train"; GPU except extract and performance):
#   extract      lab only (DataJoint, /dj-stor01): Fu et al.'s MEIs, surrounds, tables and configs
#                (pipeline/extract/fetch_fu_originals.py, all ten scans) and their weights as PyTorch state dicts
#                (convert_fu_weights.py). Their outputs are FU26_DATA inputs (data/fu_original, models/fu_original).
#   records      <scan>_fu: Fu's own MEIs and surrounds on their rebuilt models, the 200 best by Fu's rank
#                (make_fu_records.py; frontend.json holds the conversion check, stored vs recomputed MEI activation).
#                Not used by the main sample; the S5 / closed-loop sets of stage N start from it.
#   check        re-optimised vs stored MEIs, four neurons (fu_mei_check.py).
#   sample       stage B: top 75% by averaged reliability and test-correlation rank, 50 at random (seed 0), then 100 more
#                (seed 1, excluding the first 50): si_criterion_sample_<scan>[_add100].json.
#   top75        <scan>_fu_top75: MEIs and surrounds with Fu's recipe on Fu's paper model for those 150 neurons.
#   train        the seed sibling (evaluator): the paper configuration, four new seeds (train_fu_seeds.py). Writes
#                FU26_ROOT/models/fu_seedsib/<scan>; without this step the evaluator is read from FU26_DATA.
#   validate     after run/mouse_sizes.sh (needs the main set): the evaluator against Fu's ensemble, the gate
#                (validate_fu_seeds.py; all nine scans passed in the original run).
#   performance  after run/mouse_controls.sh (needs the evaluator's blanking): model performance of the 1,330 analysed
#                neurons (pipeline/shared/model_performance.py, CPU).
# Order of a full run: mouse_models.sh, mouse_sizes.sh, mouse_controls.sh, STEPS="validate performance" mouse_models.sh.
# Log: $FU26_ROOT/logs/mouse_models_<date>.log ("SCAN DONE <scan>", "ALL DONE").
main() {
  set -uo pipefail
  cd "$(dirname "$0")/.."
  if [ -z "${PY:-}" ]; then PY=python; [ -x .venv/bin/python ] && PY=.venv/bin/python; fi
  export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH} HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export CUDA_VISIBLE_DEVICES=${GPU:-0}
  SCANS=${SCANS:-$($PY -c 'from fu2026_letter_reply.config import FU_SCANS; print(" ".join(FU_SCANS))')}
  STEPS=${STEPS:-"records check sample top75 train"}
  log=$($PY -c 'from fu2026_letter_reply.paths import logs; print(logs())')/mouse_models_$(date +%Y%m%d_%H%M).log
  say() { echo "[$(date '+%F %T')] $*" >> "$log"; }
  run() { local t=$(date +%s); say "START $*"; "$@" >> "$log" 2>&1; local rc=$?; say "END rc=$rc ($(( $(date +%s) - t )) s) $1 ${2:-} ${3:-}"; return $rc; }
  has() { [[ " $STEPS " == *" $1 "* ]]; }
  say "GPU $CUDA_VISIBLE_DEVICES; scans: $SCANS; steps: $STEPS"
  if has extract; then
    run $PY pipeline/extract/fetch_fu_originals.py --manifest || say "FAILED fetch"
    run $PY pipeline/extract/convert_fu_weights.py || say "FAILED convert"
  fi
  has records && { run $PY -W ignore pipeline/mouse/make_fu_records.py $SCANS || say "FAILED records"; }
  has check && { run $PY -W ignore pipeline/mouse/fu_mei_check.py || say "FAILED MEI check"; }
  for S in $SCANS; do
    if has sample; then
      run $PY -W ignore pipeline/mouse/si_criterion_sample.py --scan "$S" --n 50 --seed 0 || { say "FAILED sample $S"; continue; }
      run $PY -W ignore pipeline/mouse/si_criterion_sample.py --scan "$S" --exclude --seed 1 --tag _add100 --n 100 \
        || { say "FAILED sample _add100 $S"; continue; }
    fi
    has top75 && { run $PY -W ignore pipeline/mouse/make_top75_records.py "$S" || { say "FAILED top75 records $S"; continue; }; }
    has train && { run $PY -W ignore pipeline/mouse/train_fu_seeds.py --scan "$S" || { say "FAILED training $S"; continue; }; }
    if has validate; then
      DS=$($PY -c "from fu2026_letter_reply.config import main_set; print(main_set('$S'))")
      run $PY -W ignore pipeline/mouse/validate_fu_seeds.py --scan "$S" --dataset "$DS" || { say "FAILED validation $S"; continue; }
      ok=$($PY -c "import json; from fu2026_letter_reply.mouse.fu_twin import seedsib_validation as v; print(json.load(open(v('$S')))['pass']['ok'])")
      [ "$ok" = True ] || say "GATE FAILED $S (validation.json pass.ok = $ok)"
    fi
    say "SCAN DONE $S"
  done
  has performance && { run $PY pipeline/shared/model_performance.py || say "FAILED performance"; }
  say "ALL DONE"
}
main "$@"
exit $?
