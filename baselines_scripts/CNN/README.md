# CNN Baseline

The CNN baseline estimates discharge capacity from sequential EIS features. Training uses the KIT train split, validation metrics are used during model selection, and the final evaluation includes the test split.

## Training and Evaluation

From the repository root:

```bash
cd baselines_scripts/CNN
bash run_trainCNN_capacity_tot_sep_std_del.sh
```

The launcher runs in the background. By default, model outputs are written to `Output/CNN_REIM_capacity_total_sep_std_del_42` and the log to `log_train_CNN_capacity_total_sep_std_del_42.txt`.

## Bayesian Optimization

The Optuna script searches hyperparameters and minimizes the mean validation RMSE over the requested seeds. Example command:

```bash
cd baselines_scripts/CNN
nohup python bayesian_hyperparameter_optimization_CNN_mean_sep_std.py \
  --n-trials 100 \
  --n-jobs 5 \
  --seeds 42,123,232,789 \
  --run-script run_trainCNN_capacity_tot_sep_std_del.sh \
  --output-root ./Output/bayesian_optimization_meanCNN \
  --num-epochs 300 \
  > log_bayesian_mean_CNN.txt 2>&1 &
```