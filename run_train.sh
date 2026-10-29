#!/usr/bin/env bash

set -euo pipefail

DATASET_DIR="${DATASET_DIR:-$(dirname "$0")/dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-Output/train_42}"
LOG_FILE="${LOG_FILE:-log_train_42.txt}"

nohup python -u "$(dirname "$0")/train_FastKAN.py" \
  --seed 42 \
  --no-test-mode \
  --finetune \
  --num-epochs 300 \
  --finetune-epochs 50 \
  --use-compensated-re-im \
  --remove-layer-norm first \
  --patience 50 \
  --hidden-layers 32,16 \
  --grid-min -3.0 \
  --grid-max 3.0 \
  --num-grids 6 \
  --use-base-update \
  --spline-weight-init-scale 0.03 \
  --batch-size 128 \
  --learning-rate 5e-4 \
  --weight-decay 1e-5 \
  --adam-beta1 0.9 \
  --adam-beta2 0.999 \
  --gradient-clip-value 0.5 \
  --gradient-skip-threshold 100.0 \
  --plateau-factor 0.5 \
  --plateau-patience 30 \
  --min-learning-rate 1e-6 \
  --finetune-max-learning-rate 5e-4 \
  --finetune-pct-start 0.1 \
  --finetune-div-factor 10.0 \
  --finetune-final-div-factor 100.0 \
  --train-json "$DATASET_DIR/train_dataset20.json" \
  --val-json "$DATASET_DIR/valid_dataset20.json" \
  --test-json "$DATASET_DIR/test_dataset20.json" \
  --output-dir "$OUTPUT_DIR" \
  "$@" > "$LOG_FILE" 2>&1 &

PID=$!
echo "Training started in background (PID: $PID)"
echo "Log: $LOG_FILE"
