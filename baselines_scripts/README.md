# Baseline Scripts

This folder contains the training and validation scripts for the baseline models compared with FastKAN: LSTM, MLP, CNN, and XGBoost. Each model folder includes its trainer, a shell launcher, a Bayesian hyperparameter optimization script, and a model-specific README.

The scripts use the shared KIT dataset splits in [`../dataset/`](../dataset/README.md). Training runs use the training split, use the validation split for model selection and hyperparameter tuning, and report final metrics on the test split.

## Models

| Model | Documentation |
| --- | --- |
| LSTM | [LSTM/README.md](LSTM/README.md) |
| MLP | [MLP/README.md](MLP/README.md) |
| CNN | [CNN/README.md](CNN/README.md) |
| XGBoost | [XGboost/README.md](XGboost/README.md) |

## Running the Scripts

Run each model's commands from its subfolder. The launchers expect that working directory and start training in the background. Their default output and log locations are described in the corresponding model README.

Bayesian optimization is implemented with Optuna and minimizes validation RMSE (`val_rmse`). Install Optuna to run the optimization scripts; XGBoost also requires the `xgboost` package. Each model-specific README provides example training and optimization commands.