#!/usr/bin/env bash

set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-Output/XGBoost_REIM_capacity_total_sep_std_del1010}"
LOG_FILE="${LOG_FILE:-log_train_XG_capacity_total_sep_std_del1010.txt}"

nohup python -u train_XGREIMraw_capacityINPUTseqNOfreqCHDCHtotalSepStd.py \
  --seed 1010 \
  --no-test-mode \
  --use-compensated-re-im \
  --del-feature-indices 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,36,39,40,41,42,45,48,51,54,57,60,63,66,69,72,75,78,81,84,89 \
  --n-estimators 500 \
  --max-depth 7 \
  --learning-rate 0.05 \
  --subsample 0.8 \
  --colsample-bytree 0.6 \
  --min-child-weight 7.0 \
  --reg-lambda 0.501 \
  --early-stopping-rounds 50 \
  --output-dir "$OUTPUT_DIR" \
  "$@" > "$LOG_FILE" 2>&1 &

PID=$!
echo "Training avviato in background (PID: $PID)"
echo "Log: $LOG_FILE"
