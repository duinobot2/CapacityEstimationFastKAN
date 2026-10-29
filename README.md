# Capacity Estimation with FastKAN

Battery discharge-capacity estimation from electrochemical impedance spectroscopy (EIS) spectra using a [FastKAN](https://github.com/ZiyaoLi/fast-kan) network.

## Model Input and Target Variable

The scripts in this repository train the models using two sets of input features:
1. **EIS features**: the real part, the imaginary part, and the frequency of each point in the Electrochemical Impedance Spectroscopy (EIS) spectrum.
2. **Global features**: the temperature, the State of Charge (SoC), and the "cycle" flag (indicating whether the EIS was acquired during the stepwise charging or discharging phase).

The training scripts estimate the **discharge remaining capacity** of the cell (in Ah). This choice is motivated by the fact that the discharge capacity is the standard reference for computing the State of Health (SoH), which the scripts derive as the ratio between the current discharge capacity and the nominal capacity:

$$
\mathrm{SoH} = \frac{C_{\mathrm{discharge, current}}}{C_{\mathrm{nominal}}} \times 100\%
$$

## Dataset and state of health (SoH)

The battery aging data used in this project comes from the Karlsruhe Institute of Technology (KIT) **Comprehensive battery aging dataset: capacity and impedance fade measurements of a lithium-ion NMC/C-SiO cell**. The dataset includes electrochemical impedance spectroscopy (EIS), capacity and impedance measurements collected during battery aging. See the [KIT dataset record](https://doi.org/10.35097/1947) and its open-access description in *Scientific Data*, [doi:10.1038/s41597-024-03831-x](https://doi.org/10.1038/s41597-024-03831-x).

## Repository layout

| File | Purpose |
| --- | --- |
| `train_FastKAN.py` | Data loading, preprocessing, training, fine-tuning and evaluation. |
| `run_train_capacity_tot_sep_std_noln1_del.sh` | Launcher with the hyperparameters of the reported configuration. |
| `bayesian_hyperparameter_optimization.py` | Optuna (TPE) hyperparameter search that runs the launcher. |
| `interpretability_script.py` | Feature-importance ranking of a trained model. |
| `dataset/` | `train_dataset20.json`, `valid_dataset20.json`, `test_dataset20.json`. |

## Requirements

Python 3 with:

```bash
pip install torch numpy scikit-learn matplotlib fastkan
# only for the hyperparameter search
pip install optuna
```

## Dataset format

Each JSON file is a list of parameter sets (`par_id`), containing batteries (`bat_id`), each with a list of check-ups (`check_id`) holding:

- `data_cap`: capacity measurements. The target is `capacity_total` of the entry with `ch_dch_id == 5` (discharge). Check-ups without it are skipped.
- `data_eis`: EIS spectra grouped by cycle, then by nominal SOC, then by measurement. Each measurement has the average temperature `t_avg_degC` and a list of points (`freq_Hz`, `z_amp_mOhm`, `z_ph_deg`, `z_re_comp_mOhm`, `z_im_comp_mOhm`).

Spectra with more than 10 missing points are discarded. Missing values are excluded from the standardization statistics and set to zero after scaling.

## Model input

For every spectrum the input vector is the flattened sequence `[frequency, Re(Z), Im(Z)]` for each frequency point (zero-padded to the longest spectrum), followed by three global features: temperature, SOC and the charge-cycle index.

- Re/Im are computed from amplitude and phase by default, or taken from the compensated columns with `--use-compensated-re-im`.
- All inputs and the target are standardized with scalers fitted on the training split only.
- Input features can be removed with `--del-feature-indices` (0-based indices on the flattened vector, the three global features being the last ones).

## Training

```bash
bash run_train.sh
```

The launcher runs `train_FastKAN.py` in the background and writes the log to `$LOG_FILE`. It reads the following environment variables:

| Variable | Default |
| --- | --- |
| `DATASET_DIR` | `dataset/` next to the script |
| `OUTPUT_DIR` | `Output/fastkanMOD_REIM_capacity_total_sep_std_best_noln1_del_42` |
| `LOG_FILE` | `log_train_capacity_total_sep_std_best_noln1_del_42.txt` |

Extra arguments given to the launcher are forwarded to `train_FastKAN.py`. Note that the launcher passes `--test-mode`, which skips training and evaluates an existing `best_model.pth` in the output directory; remove that flag to train from scratch.

Run `python train_FastKAN.py --help` for the full list of options (network size, grid, optimizer, schedulers, gradient clipping, LayerNorm removal, ...).

### Procedure

1. Main training with AdamW, MSE loss, `ReduceLROnPlateau` on the validation RMSE and early stopping (`--patience`).
2. Optional fine-tuning (`--finetune`, `--finetune-epochs`) starting from the best checkpoint with a one-cycle learning-rate schedule.
3. Evaluation of the best model (lowest validation RMSE) on train, validation and test splits.

### Outputs (in `--output-dir`)

- `best_model.pth`, `best_optimizer.pth`: best checkpoint.
- `metrics.json`: loss, RMSE and MAE (in Ah) for each split, test inference time per batch, sample counts and padded sequence length.
- `training_history.png`: train and validation loss evolution.
- `predictions.png`, `predictions.pdf`: predicted vs. ground-truth capacity on the test set.

## Hyperparameter optimization

```bash
python bayesian_hyperparameter_optimization.py --n-trials 20 --seeds 42,43,44
```

Each trial runs the launcher once per seed and minimizes the mean of `--metric` (default `val_rmse`, read from `metrics.json`). Useful options: `--run-script`, `--output-root`, `--storage` (e.g. `sqlite:///Output/optimization.db` to resume a study), `--num-epochs`, `--finetune-epochs`, `--no-finetune`. Results are saved to `best_trial.json` and `trials.csv` in the output root.

For a long-running search, it is recommended to run the process in the background with `nohup`, so it can continue after closing the terminal:

```bash
nohup python Train_script/bayesian_hyperparameter_optimization.py --n-trials 150 --n-jobs 5 --seeds 42,123,232,789 --run-script Train_script/run_train.sh --output-root ./Output/bayesian_optimization --num-epochs 300 > log_byesian.txt &
```

## Interpretability

```bash
python interpretability_script.py \
    --model Output/my_run/best_model.pth \
    --run-config run_train_capacity_tot_sep_std_noln1_del.sh \
    --train-json dataset/train_dataset20.json \
    --val-json dataset/valid_dataset20.json \
    --test-json dataset/test_dataset20.json \
    --output Output/my_run/feature_ranking.txt
```

The model hyperparameters are read from the launcher script given in `--run-config`. Feature importance is computed by propagating the per-edge activation scale through all FastKAN layers (a FastKAN counterpart of `KAN.attribute()` in pykan). Outputs:

- `feature_ranking.txt`: ranking of frequency/real-imag groups and of single features, plus the loaded configuration.
- `*_re_im_frequency.png`: aggregated importance per frequency and global feature, with cutoff lines.
- `*_spectrum_importance.png` and `.txt`: Nyquist plot of one spectrum coloured by importance (`--spectrum-index`).

Use `--split` to choose the split used for the ranking and `--min-importance-threshold` to list the groups below a given importance (in %) together with the corresponding `--del-feature-indices` string.
