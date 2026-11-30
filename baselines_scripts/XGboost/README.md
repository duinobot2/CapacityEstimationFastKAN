# XGBoost Baseline

The XGBoost baseline estimates discharge capacity with a gradient-boosted tree regressor. Training uses the KIT train split, validation metrics are used for model selection and early stopping, and the final evaluation includes the test split.

## Training and Evaluation

From the repository root:

```bash
cd baselines_scripts/XGboost
bash run_trainXG_capacity_tot_sep_std_del.sh
```

The launcher runs in the background. By default, model outputs are written to `Output/XGBoost_REIM_capacity_total_sep_std_del1010` and the log to `log_train_XG_capacity_total_sep_std_del1010.txt`.

## Bayesian Optimization

The Optuna script searches XGBoost hyperparameters and minimizes the mean validation RMSE over the requested seeds. Example command:

```bash
cd baselines_scripts/XGboost
nohup python bayesian_hyperparameter_optimization_XG_mean_sep_std.py \
  --n-trials 100 \
  --n-jobs 5 \
  --seeds 42,123,232,789 \
  --run-script run_trainXG_capacity_tot_sep_std_del.sh \
  --output-root ./Output/bayesian_optimization_meanXG \
  > log_bayesian_mean_XG.txt 2>&1 &
```