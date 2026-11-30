#!/usr/bin/env bash

set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-Output/MLP_REIM_capacity_total_sep_std_del_42}"
LOG_FILE="${LOG_FILE:-log_train_MLP_capacity_total_sep_std_del_42.txt}"

nohup python -u train_MLPREIMraw_capacityINPUTseqNOfreqCHDCHtotalSepStd.py \
  --seed 42 \
  --no-test-mode \
  --finetune \
  --num-epochs 300 \
  --finetune-epochs 50 \
  --use-compensated-re-im \
  --del-feature-indices 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,36,39,40,41,42,45,48,51,54,57,60,63,66,69,72,75,78,81,84,89 \
  --patience 50 \
  --hidden-layers 256,128,64 \
  --dropout 0.1 \
  --activation tanh \
  --batch-size 256 \
  --learning-rate 3e-3 \
  --weight-decay 1e-6 \
  --adam-beta1 0.9 \
  --adam-beta2 0.999 \
  --gradient-clip-value 0.5 \
  --gradient-skip-threshold 100.0 \
  --plateau-factor 0.6 \
  --plateau-patience 30 \
  --min-learning-rate 1e-6 \
  --finetune-max-learning-rate 5e-4 \
  --finetune-pct-start 0.1 \
  --finetune-div-factor 10.0 \
  --finetune-final-div-factor 100.0 \
  --battery-analysis \
  --output-dir "$OUTPUT_DIR" \
  "$@" > "$LOG_FILE" 2>&1 &

PID=$!
echo "Training avviato in background (PID: $PID)"
echo "Log: $LOG_FILE"
