"""Train a FastKAN model to estimate battery capacity from EIS spectra.

Each sample is a single EIS spectrum (frequency, Re(Z), Im(Z)) flattened and
concatenated with global features (temperature, SOC, charge-cycle flag).
The script saves the best model, metrics, the loss history and the
predicted vs. ground-truth capacity plot for the test set.
"""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from fastkan import FastKAN
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

# Discharge capacity entry in the dataset.
TARGET_CH_DCH_ID = 5
# Spectra with more missing points than this are discarded.
MAX_MISSING_POINTS = 10
# Global features: temperature, SOC, charge-cycle flag.
NUM_GLOBAL_FEATURES = 3


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Seed all random number generators for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------------
# Data loading and preprocessing
# ----------------------------------------------------------------------------

class EISDataset(Dataset):
    """EIS/capacity dataset with flattened spectra for FastKAN.

    Global features (temperature, SOC, charge cycle) are appended once at the end
    of the input vector instead of being repeated for every frequency point.
    """

    def __init__(
        self,
        eis_features: np.ndarray,
        capacities: np.ndarray,
        global_features: Optional[np.ndarray] = None,
        feature_indices: Optional[List[int]] = None,
    ):
        # [num_samples, seq_len, features] -> [num_samples, seq_len * features]
        features = eis_features.reshape(eis_features.shape[0], -1)
        if global_features is not None:
            features = np.concatenate((features, global_features), axis=1)
        if feature_indices is not None:
            features = np.delete(features, feature_indices, axis=1)
        self.eis_features = torch.FloatTensor(features)
        self.capacities = torch.FloatTensor(capacities).unsqueeze(1)

    def __len__(self):
        return len(self.eis_features)

    def __getitem__(self, idx):
        return self.eis_features[idx], self.capacities[idx]


def _parse_spectrum(
    eis: dict, use_compensated_re_im: bool
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Convert one raw EIS entry to (spectrum, missing_mask, num_missing_points).

    Spectrum columns are [frequency, Re(Z), Im(Z)]; mask columns are the
    corresponding "value is missing" flags.
    """
    points = []
    missing_flags = []
    num_missing = 0

    for point in eis.get('data', []):
        freq = point.get('freq_Hz')
        freq_missing = freq is None
        freq = 0 if freq is None else freq

        if use_compensated_re_im:
            z_re = point.get('z_re_comp_mOhm')
            z_im = point.get('z_im_comp_mOhm')
            z_real = 0 if z_re is None else z_re
            z_imag = 0 if z_im is None else z_im
            flags = [freq_missing, z_re is None, z_im is None]
        else:
            z_amp = point.get('z_amp_mOhm')
            z_ph = point.get('z_ph_deg')
            if z_amp is None or z_ph is None:
                z_real = z_imag = 0
                flags = [freq_missing, True, True]
            else:
                z_ph_rad = np.radians(z_ph)
                z_real = z_amp * np.cos(z_ph_rad)
                z_imag = z_amp * np.sin(z_ph_rad)
                flags = [freq_missing, False, False]

        if any(flags):
            num_missing += 1
        points.append([freq, z_real, z_imag])
        missing_flags.append(flags)

    return np.array(points), np.array(missing_flags, dtype=bool), num_missing


def extract_eis_and_capacity_data(
    json_path: str,
    use_compensated_re_im: bool = False,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], List[Dict]]:
    """Extract EIS spectra and capacity targets from a pre-split JSON file.

    One sample is created for every single EIS spectrum. The target is
    `capacity_total` of the discharge entry (ch_dch_id=5) of the check-up.

    Returns:
        spectra, missing-value masks, capacities and per-sample metadata.
    """
    eis_data, eis_missing_masks, capacity_data, metadata = [], [], [], []

    with open(json_path, 'r') as f:
        data = json.load(f)

    skipped_checkups = 0

    for par_entry in data:
        par_id = par_entry.get('par_id')
        for bat_entry in par_entry.get('data', []):
            bat_id = bat_entry.get('bat_id')
            for check_entry in bat_entry.get('data', []):
                check_id = check_entry.get('check_id')

                target_capacity = None
                for cap_data in check_entry.get('data_cap', []):
                    if cap_data.get('ch_dch_id') == TARGET_CH_DCH_ID:
                        target_capacity = cap_data.get('capacity_total')
                        break
                if target_capacity is None:
                    skipped_checkups += 1
                    continue

                for cyc_idx, cyc in enumerate(check_entry.get('data_eis', [])):
                    for soc_entry in cyc.get('data', []):
                        soc_nom = soc_entry.get('soc_nom', 0)
                        for eis in soc_entry.get('data', []):
                            temp = eis.get('t_avg_degC')
                            temp = 0 if temp is None else temp

                            spectrum, missing, num_missing = _parse_spectrum(
                                eis, use_compensated_re_im
                            )
                            if num_missing > MAX_MISSING_POINTS or len(spectrum) == 0:
                                continue

                            eis_data.append(np.nan_to_num(spectrum))
                            eis_missing_masks.append(missing)
                            capacity_data.append(target_capacity)
                            metadata.append({
                                'par_id': par_id,
                                'bat_id': bat_id,
                                'check_id': check_id,
                                'cyc_charged': cyc_idx,
                                'soc': float(soc_nom),
                                'temp': float(temp),
                                'seq_len': len(spectrum),
                            })

    print(f"  Extracted samples (single EIS spectra): {len(eis_data)}, "
          f"skipped check-ups: {skipped_checkups}")

    return eis_data, eis_missing_masks, capacity_data, metadata


def pad_sequences(
    sequences: List[np.ndarray],
    metadata: Optional[List[Dict]] = None,
    max_len: Optional[int] = None,
) -> np.ndarray:
    """Zero-pad EIS spectra to a fixed length."""
    if max_len is None:
        max_len = max(len(seq) for seq in sequences)

    num_padded = sum(len(seq) < max_len for seq in sequences)
    print(f"  Sequences padded: {num_padded}/{len(sequences)}")

    padded = np.zeros((len(sequences), max_len, sequences[0].shape[1]))
    for i, seq in enumerate(sequences):
        padded[i, :len(seq), :] = seq
    return padded


def pad_missing_masks(masks: List[np.ndarray], max_len: int) -> np.ndarray:
    """Pad missing-value masks to the padded spectrum length (padding counts as missing)."""
    padded = np.ones((len(masks), max_len, masks[0].shape[1]), dtype=bool)
    for index, mask in enumerate(masks):
        padded[index, :len(mask), :] = mask
    return padded


def standardize_eis(
    train: Tuple[np.ndarray, np.ndarray],
    others: List[Tuple[np.ndarray, np.ndarray]],
) -> List[np.ndarray]:
    """Fit a StandardScaler on the valid train points and apply it to all splits.

    Each element is a (padded_spectra, missing_mask) pair. Missing points are
    excluded from the fit and set to zero after scaling.
    """
    train_eis, train_missing = train
    num_channels = train_eis.shape[-1]
    train_flat = train_eis.reshape(-1, num_channels).astype(np.float64, copy=True)
    train_flat[train_missing.reshape(-1, num_channels)] = np.nan

    scaler = StandardScaler().fit(train_flat)

    def transform(eis, missing):
        normalized = scaler.transform(eis.reshape(-1, num_channels))
        normalized[missing.reshape(-1, num_channels)] = 0.0
        return normalized.reshape(eis.shape)

    return [transform(train_eis, train_missing)] + [transform(e, m) for e, m in others]


def global_features(metadata: List[Dict]) -> np.ndarray:
    """Per-sample global features: temperature, SOC and charge-cycle flag."""
    return np.array(
        [[m['temp'], m['soc'], m['cyc_charged']] for m in metadata], dtype=np.float32
    )


# ----------------------------------------------------------------------------
# Training and evaluation
# ----------------------------------------------------------------------------

def train_epoch(
    model,
    train_loader,
    optimizer,
    criterion,
    device,
    scheduler=None,
    gradient_clip_value=0.5,
    gradient_skip_threshold=100.0,
):
    """Train for one epoch and return the mean batch loss."""
    model.train()
    total_loss = 0
    batch_count = 0

    for batch_index, (eis_batch, cap_batch) in enumerate(train_loader):
        eis_batch = eis_batch.to(device)
        cap_batch = cap_batch.to(device)

        optimizer.zero_grad()
        loss = criterion(model(eis_batch), cap_batch)

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"    Batch {batch_index}: invalid loss ({loss}), skipping...")
            continue

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_value)

        if grad_norm > gradient_skip_threshold:
            print(f"    Batch {batch_index}: gradient norm too high ({grad_norm:.2f}), skipping...")
            continue

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        batch_count += 1

    if batch_count == 0:
        return float('nan')
    return total_loss / batch_count


def validate(model, val_loader, criterion, device, scaler=None):
    """Evaluate the model. Returns (loss, predictions, targets, RMSE).

    The RMSE is expressed in the original capacity units when a scaler is given.
    """
    model.eval()
    total_loss = 0
    predictions_list = []
    targets_list = []

    with torch.no_grad():
        for eis_batch, cap_batch in val_loader:
            eis_batch = eis_batch.to(device)
            cap_batch = cap_batch.to(device)

            predictions = model(eis_batch)
            total_loss += criterion(predictions, cap_batch).item()

            predictions_list.append(predictions.cpu().numpy())
            targets_list.append(cap_batch.cpu().numpy())

    preds = np.concatenate(predictions_list)
    targets = np.concatenate(targets_list)

    if scaler is not None:
        preds_denorm = scaler.inverse_transform(preds)
        targets_denorm = scaler.inverse_transform(targets)
        rmse = np.sqrt(np.mean((preds_denorm - targets_denorm) ** 2))
    else:
        rmse = np.sqrt(np.mean((preds - targets) ** 2))

    return total_loss / len(val_loader), preds, targets, rmse


def regression_metrics(pred: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    """Return (RMSE, MAE)."""
    error = pred - target
    return float(np.sqrt(np.mean(error ** 2))), float(np.mean(np.abs(error)))


def measure_inference_time(model, loader, device) -> float:
    """Mean forward-pass time per batch, in seconds."""
    model.eval()
    total_time = 0.0
    with torch.no_grad():
        for eis_batch, _ in loader:
            eis_batch = eis_batch.to(device)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            model(eis_batch)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            total_time += time.perf_counter() - start_time
    return total_time / len(loader)


def analyze_model(model: torch.nn.Module, dummy_input: Optional[torch.Tensor] = None) -> dict:
    """Print parameter count, dtypes, weight size and inference FLOPs of a model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params

    all_dtypes = {p.dtype for p in model.parameters()} | {b.dtype for b in model.buffers()}
    dtypes_str = ", ".join(str(dt).replace("torch.", "") for dt in all_dtypes)

    total_bytes = (
        sum(p.numel() * p.element_size() for p in model.parameters())
        + sum(b.numel() * b.element_size() for b in model.buffers())
    )
    size_kb = total_bytes / 1024

    flops_str = "N/A (pass 'dummy_input' to compute them)"
    kflops = None
    if dummy_input is not None:
        try:
            from torch.utils.flop_counter import FlopCounterMode

            dummy_input = dummy_input.to(next(model.parameters()).device)
            flop_counter = FlopCounterMode(display=False)
            model.eval()
            with flop_counter:
                if isinstance(dummy_input, (tuple, list)):
                    model(*dummy_input)
                else:
                    model(dummy_input)
            total_flops = flop_counter.get_total_flops()
            kflops = total_flops / 1e3
            flops_str = f"{kflops:.2f} K FLOPs ({total_flops:,} FLOPs)"
        except Exception as e:
            flops_str = f"Not available ({e})"

    print("=" * 55)
    print("                 MODEL SUMMARY                 ")
    print("=" * 55)
    print(f"- Total parameters:       {total_params:,} ({total_params / 1e3:.2f} K)")
    print(f"- Trainable parameters:   {trainable_params:,} ({trainable_params / 1e3:.2f} K)")
    print(f"- Frozen parameters:      {non_trainable_params:,} ({non_trainable_params / 1e3:.2f} K)")
    print(f"- Data types:             {dtypes_str}")
    print(f"- Weight size:            {size_kb:.2f} KB")
    print(f"- FLOPs (inference):      {flops_str}")
    print("=" * 55)

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "size_kb": size_kb,
        "kflops": kflops,
        "dtypes": list(all_dtypes),
    }


def run_training(
    model, train_loader, val_loader, criterion, device, scaler_cap, args, output_dir
) -> Tuple[List[float], List[float]]:
    """Main training with early stopping, followed by optional OneCycleLR fine-tuning.

    The best model (lowest validation RMSE) is saved to `best_model.pth`.
    Returns the per-epoch train and validation losses.
    """
    best_model_path = f"{output_dir}/best_model.pth"
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(args.adam_beta1, args.adam_beta2),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=args.plateau_factor,
        patience=args.plateau_patience,
        min_lr=args.min_learning_rate,
    )

    best_val_rmse = float('inf')
    patience_counter = 0
    train_losses, val_losses = [], []

    for epoch in range(args.num_epochs):
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device,
            gradient_clip_value=args.gradient_clip_value,
            gradient_skip_threshold=args.gradient_skip_threshold,
        )
        val_loss, _, _, val_rmse = validate(model, val_loader, criterion, device, scaler_cap)
        scheduler.step(val_rmse)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch + 1}/{args.num_epochs} - LR: {current_lr:.2e} - "
              f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, Val RMSE: {val_rmse:.4f}")

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            patience_counter = 0
            print(f"   New best model, Val RMSE: {best_val_rmse:.4f} Ah")
            torch.save(model.state_dict(), best_model_path)
            torch.save(optimizer.state_dict(), f"{output_dir}/best_optimizer.pth")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch + 1} "
                      f"(no improvement for {args.patience} epochs)")
                break

    if args.finetune:
        print(f"\nFine-tuning for {args.finetune_epochs} epochs with OneCycleLR...")
        model.load_state_dict(torch.load(best_model_path))

        ft_optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.finetune_max_learning_rate / args.finetune_div_factor,
            weight_decay=args.weight_decay,
            betas=(args.adam_beta1, args.adam_beta2),
        )
        ft_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            ft_optimizer,
            max_lr=args.finetune_max_learning_rate,
            epochs=args.finetune_epochs,
            steps_per_epoch=len(train_loader),
            pct_start=args.finetune_pct_start,
            div_factor=args.finetune_div_factor,
            final_div_factor=args.finetune_final_div_factor,
        )

        for epoch in range(args.finetune_epochs):
            train_loss = train_epoch(
                model, train_loader, ft_optimizer, criterion, device, ft_scheduler,
                gradient_clip_value=args.gradient_clip_value,
                gradient_skip_threshold=args.gradient_skip_threshold,
            )
            val_loss, _, _, val_rmse = validate(model, val_loader, criterion, device, scaler_cap)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            current_lr = ft_optimizer.param_groups[0]['lr']
            print(f"Fine-tune Epoch {epoch + 1}/{args.finetune_epochs} - LR: {current_lr:.2e} - "
                  f"Train Loss: {train_loss:.6f}, Val RMSE: {val_rmse:.4f} Ah")

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                print(f"   New best model during fine-tuning: {best_val_rmse:.4f} Ah")
                torch.save(model.state_dict(), best_model_path)

    return train_losses, val_losses


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

def plot_loss_history(train_losses: List[float], val_losses: List[float], output_dir: str) -> None:
    """Save the train/validation loss evolution."""
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.title('Training History')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{output_dir}/training_history.png", dpi=150)
    plt.close()


def plot_predictions(target: np.ndarray, pred: np.ndarray, output_dir: str) -> None:
    """Save the predicted vs. ground-truth capacity scatter plot (PNG and PDF)."""
    target = target.ravel()
    pred = pred.ravel()

    fig, ax = plt.subplots(figsize=(8.4 / 2.54, 6.0 / 2.54))
    ax.scatter(target, pred, alpha=0.6, s=20, color='gray')
    ax.plot([target.min(), target.max()], [target.min(), target.max()], 'r--', lw=1.5)
    ax.set_xlabel('Ground Truth Capacity [Ah]', fontsize=7, fontweight='bold')
    ax.set_ylabel('Predicted Capacity [Ah]', fontsize=7, fontweight='bold')
    ax.tick_params(axis='both', labelsize=6)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/predictions.png", dpi=300, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(f"{output_dir}/predictions.pdf", bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Command line interface
# ----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train FastKAN to estimate capacity from EIS data.')
    parser.add_argument('--seed', type=int, default=42,
                        help='seed for initialization, shuffling and random generators (default: 42)')
    parser.add_argument('--del-feature-indices', default=None,
                        help='comma-separated 0-based indices of the input features to remove')
    parser.add_argument('--remove-layer-norm', choices=('none', 'first', 'all'), default='none',
                        help='LayerNorm removal level: none, first or all (default: none)')
    parser.add_argument('--use-compensated-re-im', action=argparse.BooleanOptionalAction, default=False,
                        help='use z_re_comp_mOhm and z_im_comp_mOhm instead of deriving Re/Im from amplitude and phase')
    parser.add_argument('--test-mode', action=argparse.BooleanOptionalAction, default=False,
                        help='skip training and only evaluate the saved best model (default: disabled)')
    parser.add_argument('--finetune', action=argparse.BooleanOptionalAction, default=True,
                        help='run fine-tuning after the main training (default: enabled)')
    parser.add_argument('--num-epochs', type=int, default=200,
                        help='epochs of the main training (default: 200)')
    parser.add_argument('--finetune-epochs', type=int, default=50,
                        help='epochs of the fine-tuning (default: 50)')
    parser.add_argument('--patience', type=int, default=50,
                        help='epochs without improvement before early stopping (default: 50)')
    parser.add_argument('--hidden-layers', default='32,16,8,4',
                        help='comma-separated FastKAN hidden layer sizes (default: 32,16,8,4)')
    parser.add_argument('--grid-min', type=float, default=-4.0,
                        help='lower bound of the FastKAN grid (default: -4.0)')
    parser.add_argument('--grid-max', type=float, default=4.0,
                        help='upper bound of the FastKAN grid (default: 4.0)')
    parser.add_argument('--num-grids', type=int, default=8,
                        help='number of FastKAN grid points (default: 8)')
    parser.add_argument('--use-base-update', action=argparse.BooleanOptionalAction, default=True,
                        help='enable the FastKAN base update (default: enabled)')
    parser.add_argument('--spline-weight-init-scale', type=float, default=0.1,
                        help='initial scale of the spline weights (default: 0.1)')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='batch size (default: 128)')
    parser.add_argument('--learning-rate', type=float, default=1e-3,
                        help='learning rate of the main training (default: 0.001)')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                        help='weight decay of the optimizers (default: 0.0001)')
    parser.add_argument('--adam-beta1', type=float, default=0.9,
                        help='first AdamW beta (default: 0.9)')
    parser.add_argument('--adam-beta2', type=float, default=0.999,
                        help='second AdamW beta (default: 0.999)')
    parser.add_argument('--gradient-clip-value', type=float, default=0.5,
                        help='gradient norm clipping value (default: 0.5)')
    parser.add_argument('--gradient-skip-threshold', type=float, default=100.0,
                        help='gradient norm above which the batch is skipped (default: 100.0)')
    parser.add_argument('--plateau-factor', type=float, default=0.5,
                        help='ReduceLROnPlateau factor (default: 0.5)')
    parser.add_argument('--plateau-patience', type=int, default=15,
                        help='ReduceLROnPlateau patience (default: 15)')
    parser.add_argument('--min-learning-rate', type=float, default=1e-6,
                        help='ReduceLROnPlateau minimum learning rate (default: 1e-6)')
    parser.add_argument('--finetune-max-learning-rate', type=float, default=7e-5,
                        help='OneCycleLR maximum learning rate (default: 7e-5)')
    parser.add_argument('--finetune-pct-start', type=float, default=0.1,
                        help='OneCycleLR warm-up fraction (default: 0.1)')
    parser.add_argument('--finetune-div-factor', type=float, default=10.0,
                        help='OneCycleLR div factor (default: 10.0)')
    parser.add_argument('--finetune-final-div-factor', type=float, default=100.0,
                        help='OneCycleLR final div factor (default: 100.0)')
    parser.add_argument('--train-json', required=True, help='path of the training dataset')
    parser.add_argument('--val-json', required=True, help='path of the validation dataset')
    parser.add_argument('--test-json', required=True, help='path of the test dataset')
    parser.add_argument('--output-dir', default=None,
                        help='results directory (default: Output/defaultOutput)')
    args = parser.parse_args()

    if args.seed < 0:
        parser.error('--seed must be >= 0')
    try:
        args.hidden_layers = [int(s.strip()) for s in args.hidden_layers.split(',') if s.strip()]
    except ValueError as error:
        parser.error(f'invalid --hidden-layers: {error}')
    if (
        args.num_epochs < 1 or args.finetune_epochs < 1 or args.patience < 1
        or not args.hidden_layers or any(s < 1 for s in args.hidden_layers)
        or args.num_grids < 1 or args.batch_size < 1
        or args.grid_min >= args.grid_max
        or args.learning_rate <= 0 or args.weight_decay < 0
        or not 0 <= args.adam_beta1 < 1 or not 0 <= args.adam_beta2 < 1
        or args.gradient_clip_value <= 0 or args.gradient_skip_threshold <= 0
        or not 0 < args.plateau_factor < 1 or args.plateau_patience < 1
        or args.min_learning_rate <= 0
        or args.finetune_max_learning_rate <= 0 or not 0 < args.finetune_pct_start < 1
        or args.finetune_div_factor <= 0 or args.finetune_final_div_factor <= 0
    ):
        parser.error('invalid training/network parameters: check positive values and the stated bounds')

    feature_indices = None
    if args.del_feature_indices is not None:
        try:
            feature_indices = [
                int(i.strip()) for i in args.del_feature_indices.split(',') if i.strip()
            ]
        except ValueError as error:
            parser.error(f'invalid --del-feature-indices: {error}')
        if not feature_indices or any(i < 0 for i in feature_indices):
            parser.error('--del-feature-indices must contain integer indices >= 0')
        if len(set(feature_indices)) != len(feature_indices):
            parser.error('--del-feature-indices must not contain duplicates')
    args.del_feature_indices = feature_indices

    return args


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    output_dir = args.output_dir or 'Output/defaultOutput'
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print('Input features: frequency, real, imag, temperature, soc, cyc_charged')

    # --- Data extraction ---------------------------------------------------
    extraction_args = {'use_compensated_re_im': args.use_compensated_re_im}
    splits = {}
    for name, path in [('train', args.train_json), ('val', args.val_json), ('test', args.test_json)]:
        print(f"Extracting data from {path}...")
        splits[name] = extract_eis_and_capacity_data(path, **extraction_args)

    if any(len(splits[name][0]) == 0 for name in splits):
        print("Error: no data found!")
        return

    print("\nExtracted data:")
    for name, (eis, _, _, _) in splits.items():
        print(f"  {name}: {len(eis)} samples")

    # --- Padding -----------------------------------------------------------
    print("\nPadding sequences...")
    max_len = max(len(e) for eis, _, _, _ in splits.values() for e in eis)
    padded = {
        name: (pad_sequences(eis, meta, max_len), pad_missing_masks(missing, max_len))
        for name, (eis, missing, _, meta) in splits.items()
    }
    metas = {name: splits[name][3] for name in splits}
    caps = {name: np.array(splits[name][2]) for name in splits}

    # --- Normalization (scalers are fitted on the train split only) --------
    print("Normalizing data...")
    train_eis_norm, val_eis_norm, test_eis_norm = standardize_eis(
        padded['train'], [padded['val'], padded['test']]
    )

    scaler_global = StandardScaler()
    train_global_norm = scaler_global.fit_transform(global_features(metas['train']))
    val_global_norm = scaler_global.transform(global_features(metas['val']))
    test_global_norm = scaler_global.transform(global_features(metas['test']))

    scaler_cap = StandardScaler()
    train_cap_norm = scaler_cap.fit_transform(caps['train'].reshape(-1, 1)).squeeze()
    val_cap_norm = scaler_cap.transform(caps['val'].reshape(-1, 1)).squeeze()
    test_cap_norm = scaler_cap.transform(caps['test'].reshape(-1, 1)).squeeze()

    # --- Datasets and loaders ----------------------------------------------
    num_local_features = padded['train'][0].shape[-1]
    feature_count = max_len * num_local_features + NUM_GLOBAL_FEATURES
    feature_indices = args.del_feature_indices
    if feature_indices is not None:
        if any(i >= feature_count for i in feature_indices):
            raise SystemExit(
                f'--del-feature-indices out of range: use values between 0 and {feature_count - 1}'
            )
        if len(feature_indices) == feature_count:
            raise SystemExit('--del-feature-indices cannot remove all the features')

    train_dataset = EISDataset(train_eis_norm, train_cap_norm, train_global_norm, feature_indices)
    val_dataset = EISDataset(val_eis_norm, val_cap_norm, val_global_norm, feature_indices)
    test_dataset = EISDataset(test_eis_norm, test_cap_norm, test_global_norm, feature_indices)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # --- Model -------------------------------------------------------------
    print("\nCreating FastKAN model...")
    input_dim = feature_count - (len(feature_indices) if feature_indices is not None else 0)
    model = FastKAN(
        layers_hidden=[input_dim, *args.hidden_layers, 1],
        grid_min=args.grid_min,
        grid_max=args.grid_max,
        num_grids=args.num_grids,
        use_base_update=args.use_base_update,
        spline_weight_init_scale=args.spline_weight_init_scale,
    ).to(device)
    if args.remove_layer_norm == 'first':
        model.layers[0].layernorm = None
    elif args.remove_layer_norm == 'all':
        for layer in model.layers:
            layer.layernorm = None
    print(model)
    print(f"Input dimension: {input_dim} (max_len={max_len}, local_features={num_local_features}, "
          f"global_features={NUM_GLOBAL_FEATURES})")
    print(f"Train batches: {len(train_loader)}")

    criterion = nn.MSELoss()

    # --- Training ----------------------------------------------------------
    if not args.test_mode:
        print("\nTraining...")
        train_losses, val_losses = run_training(
            model, train_loader, val_loader, criterion, device, scaler_cap, args, output_dir
        )
        plot_loss_history(train_losses, val_losses, output_dir)

    # --- Evaluation --------------------------------------------------------
    print("\nEvaluating best model...")
    model.load_state_dict(torch.load(f"{output_dir}/best_model.pth"))
    analyze_model(model, torch.randn(1, input_dim, device=device))

    infer_batch_time = measure_inference_time(model, test_loader, device)

    results = {}
    for name, loader in [('train', train_loader), ('val', val_loader), ('test', test_loader)]:
        loss, pred, target, _ = validate(model, loader, criterion, device, scaler_cap)
        pred = scaler_cap.inverse_transform(pred)
        target = scaler_cap.inverse_transform(target)
        rmse, mae = regression_metrics(pred, target)
        results[name] = {'loss': float(loss), 'rmse': rmse, 'mae': mae, 'pred': pred, 'target': target}
        print(f"{name.capitalize()} Loss: {loss:.6f}")
        print(f"{name.capitalize()} RMSE: {rmse:.6f} Ah")
        print(f"{name.capitalize()} MAE: {mae:.6f} Ah")
    print(f"Test batch inference time: {infer_batch_time:.4f} s")

    metrics = {'seed': args.seed}
    for name in ('test', 'val', 'train'):
        for key in ('loss', 'rmse', 'mae'):
            metrics[f'{name}_{key}'] = results[name][key]
        if name == 'test':
            metrics['test_batch_infer_time'] = float(infer_batch_time)
    metrics.update({
        'num_train_samples': len(splits['train'][0]),
        'num_val_samples': len(splits['val'][0]),
        'num_test_samples': len(splits['test'][0]),
        'max_sequence_length': int(max_len),
    })
    with open(f"{output_dir}/metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)

    plot_predictions(results['test']['target'], results['test']['pred'], output_dir)

    print(f"\nResults saved in {output_dir}/")


if __name__ == "__main__":
    main()
