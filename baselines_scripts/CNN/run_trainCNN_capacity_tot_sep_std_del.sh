#!/usr/bin/env bash

set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-Output/CNN_REIM_capacity_total_sep_std_del_42}"
LOG_FILE="${LOG_FILE:-log_train_CNN_capacity_total_sep_std_del_42.txt}"

nohup python -u train_CNNREIMraw_capacityINPUTseqNOfreqCHDCHtotalSepStd.py \
  --seed 42 \
  --no-test-mode \
  --finetune \
  --num-epochs 300 \
  --finetune-epochs 50 \
  --use-compensated-re-im \
  --del-freq-indices 0,1,2,3,4,5,6,7,8,9,10,13 \
  --no-freq \
  --del-global cyc \
  --patience 50 \
  --hidden-size 128 \
  --num-layers 3 \
  --kernel-size 9 \
  --mlp-layers 2 \
  --dropout 0.1 \
  --batch-size 256 \
  --learning-rate 5e-4 \
  --weight-decay 1e-3 \
  --adam-beta1 0.9 \
  --adam-beta2 0.999 \
  --gradient-clip-value 0.25 \
  --gradient-skip-threshold 100.0 \
  --plateau-factor 0.5 \
  --plateau-patience 20 \
  --min-learning-rate 1e-6 \
  --finetune-max-learning-rate 5e-4 \
  --finetune-pct-start 0.1 \
  --finetune-div-factor 10.0 \
  --finetune-final-div-factor 100.0 \
  --output-dir "$OUTPUT_DIR" \
  "$@" > "$LOG_FILE" 2>&1 &

PID=$!
echo "Training avviato in background (PID: $PID)"
echo "Log: $LOG_FILE"
