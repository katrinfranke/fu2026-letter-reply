#!/usr/bin/env bash
# Retrain the macaque V1 twin architecture (dualneuron, v1/convnext: ConvNeXtV2-atto fine-tuned + Gaussian readout) on the REAL recordings;
# the letter's seed sibling is five members, seeds 11-15, trained with TRAINED_DIR=<FU26_ROOT>/models/macaque_seedsib/trained:
#
#   GPU=4 TRAINED_DIR=$FU26_ROOT/models/macaque_seedsib/trained pipeline/macaque/train_v1_real.sh convnext 11,12,13,14,15
#
# (The original also trained `convnext_full`, the whole 233-px frame, with branch v1-full-frame of the private dualneuron-blocks; that
# control is not part of the letter and not ported.) The recipe is the shipped twin's (readout 20 epochs, then everything up to 200
# with plateau decay and early stopping). Smoke-tested only (`--help`): the training needs the lab's recordings and GPUs.
#
# Inputs: $MACAQUE_REAL_EXPERIMENT/v1/{images,trials} (default ~/.cache/fu2026_letter_reply/macaque_real; links to the lab's V1 recordings export,
# not public). Outputs: models/macaque_real/trained/v1/<backbone>/ (or $TRAINED_DIR/v1/<backbone>),
# logs in $FU26_ROOT/logs/macaque_real/ (+ a run log there). The seed-sibling members are then validated by validate_macaque_seeds.py.
set -uo pipefail
BB=$1; SEEDS=${2:-1}
cd "$(dirname "$0")/../.."
PY=${PY:-.venv-macaque/bin/python}
P=$($PY -c 'from fu2026_letter_reply.paths import ROOT; print(ROOT)')
export PYTHONPATH=src:$PWD/pipeline/macaque/numpy_shim${DUALNEURON_BLOCKS:+:$DUALNEURON_BLOCKS}${PYTHONPATH:+:$PYTHONPATH}
export EXPERIMENT_DIR=${MACAQUE_REAL_EXPERIMENT:-$HOME/.cache/fu2026_letter_reply/macaque_real}
export FEATURES_DIR=$P/data/macaque_real/features TRAINED_MODELS_DIR=${TRAINED_DIR:-$P/models/macaque_real/trained}  # TRAINED_DIR: e.g. the seed sibling
export LOGS_DIR=$P/logs/macaque_real ANALYSIS_DIR=$P/results/macaque_real/dualneuron
export HDF5_USE_FILE_LOCKING=FALSE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=${GPU:-4}
mkdir -p "$FEATURES_DIR" "$TRAINED_MODELS_DIR" "$LOGS_DIR"
RUN=$LOGS_DIR/run_${BB}_seeds${SEEDS//,/-}_$(date +%Y%m%d_%H%M).log
echo "[$(date '+%F %T')] START v1/$BB seeds $SEEDS on GPU $CUDA_VISIBLE_DEVICES -> $TRAINED_MODELS_DIR/v1/$BB" >> "$RUN"
t=$(date +%s)
$PY -m dualneuron.training.run --area v1 --backbone "$BB" --seeds "$SEEDS" >> "$RUN" 2>&1
echo "[$(date '+%F %T')] END rc=$? ($(( $(date +%s) - t )) s) v1/$BB" >> "$RUN"
