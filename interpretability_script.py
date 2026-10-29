"""Compute feature-importance rankings for an already trained FastKAN model.

Example:
    python interpretability_script.py \
        --model Output/my_run/best_model.pth \
        --run-config run_train_capacity_tot_sep_std_noln1_del.sh \
        --train-json dataset/train_dataset20.json \
        --val-json dataset/valid_dataset20.json \
        --test-json dataset/test_dataset20.json \
        --output Output/my_run/feature_ranking.txt
"""

import argparse
import importlib.util
import json
import shlex
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator
from sklearn.preprocessing import StandardScaler


SCRIPT_DIR = Path(__file__).resolve().parent
TRAINING_SCRIPT = SCRIPT_DIR / "train_FastKAN.py"


def load_training_module():
    spec = importlib.util.spec_from_file_location("fastkan_training", TRAINING_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {TRAINING_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_run_config(path):
    """Extract the flags passed to the training script without running the shell."""
    tokens = shlex.split(Path(path).read_text(encoding="utf-8"))
    config = {}
    boolean_names = {
        "test-mode", "finetune", "use-base-update", "use-compensated-re-im",
    }
    value_names = {
        "seed", "del-feature-indices", "remove-layer-norm", "hidden-layers", "grid-min", "grid-max",
        "num-grids", "spline-weight-init-scale", "batch-size", "learning-rate",
        "weight-decay", "adam-beta1", "adam-beta2", "gradient-clip-value",
        "gradient-skip-threshold", "plateau-factor", "plateau-patience",
        "min-learning-rate", "finetune-max-learning-rate",
        "finetune-pct-start", "finetune-div-factor", "finetune-final-div-factor",
        "output-dir",
    }
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            index += 1
            continue
        name, separator, inline_value = token[2:].partition("=")
        if name in boolean_names:
            config[name] = True
            index += 1
        elif name.startswith("no-") and name[3:] in boolean_names:
            config[name[3:]] = False
            index += 1
        elif name in value_names:
            if separator:
                config[name] = inline_value
                index += 1
            elif index + 1 < len(tokens):
                config[name] = tokens[index + 1]
                index += 2
            else:
                raise ValueError(f"Missing value for --{name}")
        else:
            index += 1
    defaults = {
        "hidden-layers": "32,16,8,4", "grid-min": "-4.0", "grid-max": "4.0",
        "num-grids": "8", "use-base-update": True,
        "use-compensated-re-im": False,
        "remove-layer-norm": "none",
        "spline-weight-init-scale": "0.1", "del-feature-indices": None,
    }
    defaults.update(config)
    return defaults


def as_bool(config, name):
    return bool(config[name])


def feature_names(config, sequence_length, sequence_features):
    names = []
    local_names = ["frequency", "real", "imag"]
    for point in range(sequence_length):
        names.extend(f"{name}[{point}]" for name in local_names)
    names.extend(("temperature", "soc", "cycle"))
    if len(names) != sequence_length * sequence_features + 3:
        raise RuntimeError("The number of feature names does not match the model input")
    indices = config.get("del-feature-indices")
    if indices not in (None, ""):
        removed_indices = {int(value) for value in indices.split(",")}
        names = [name for index, name in enumerate(names) if index not in removed_indices]
    return names


def build_input(config, training, split, train_json, val_json, test_json):
    train_eis, train_missing, _, train_meta = training.extract_eis_and_capacity_data(
        train_json,
        use_compensated_re_im=as_bool(config, "use-compensated-re-im"),
    )
    val_eis, val_missing, _, val_meta = training.extract_eis_and_capacity_data(
        val_json,
        use_compensated_re_im=as_bool(config, "use-compensated-re-im"),
    )
    test_eis, test_missing, _, test_meta = training.extract_eis_and_capacity_data(
        test_json,
        use_compensated_re_im=as_bool(config, "use-compensated-re-im"),
    )
    if not train_eis or not val_eis or not test_eis:
        raise RuntimeError("One of the train/valid/test datasets contains no samples")
    max_len = max(max(map(len, train_eis)), max(map(len, val_eis)), max(map(len, test_eis)))
    train_padded = training.pad_sequences(train_eis, train_meta, max_len)
    val_padded = training.pad_sequences(val_eis, val_meta, max_len)
    test_padded = training.pad_sequences(test_eis, test_meta, max_len)
    train_missing_padded = training.pad_missing_masks(train_missing, max_len)
    val_missing_padded = training.pad_missing_masks(val_missing, max_len)
    test_missing_padded = training.pad_missing_masks(test_missing, max_len)
    train_flat = train_padded.reshape(-1, train_padded.shape[-1])
    train_missing_flat = train_missing_padded.reshape(-1, train_missing_padded.shape[-1])
    train_for_scaler = train_flat.astype(np.float64, copy=True)
    train_for_scaler[train_missing_flat] = np.nan
    eis_scaler = StandardScaler().fit(train_for_scaler)

    def normalize_eis(eis_padded, missing_padded):
        eis_flat = eis_padded.reshape(-1, eis_padded.shape[-1])
        missing_flat = missing_padded.reshape(-1, missing_padded.shape[-1])
        normalized = eis_scaler.transform(eis_flat)
        normalized[missing_flat] = 0.0
        return normalized.reshape(eis_padded.shape)

    train_norm = normalize_eis(train_padded, train_missing_padded)
    val_norm = normalize_eis(val_padded, val_missing_padded)
    test_norm = normalize_eis(test_padded, test_missing_padded)
    global_indices = [0, 1, 2]
    if global_indices:
        train_global = np.array([[m["temp"], m["soc"], m["cyc_charged"]] for m in train_meta])[:, global_indices]
        val_global = np.array([[m["temp"], m["soc"], m["cyc_charged"]] for m in val_meta])[:, global_indices]
        test_global = np.array([[m["temp"], m["soc"], m["cyc_charged"]] for m in test_meta])[:, global_indices]
        global_scaler = StandardScaler().fit(train_global)
        train_global_norm = global_scaler.transform(train_global)
        val_global_norm = global_scaler.transform(val_global)
        test_global_norm = global_scaler.transform(test_global)
    else:
        train_global_norm = val_global_norm = test_global_norm = None
    normalized_inputs = {
        "train": (train_norm, train_global_norm),
        "validation": (val_norm, val_global_norm),
        "test": (test_norm, test_global_norm),
    }
    raw_spectra = {"train": train_eis, "validation": val_eis, "test": test_eis}
    raw_missing_masks = {
        "train": train_missing, "validation": val_missing, "test": test_missing,
    }
    spectrum_metadata = {"train": train_meta, "validation": val_meta, "test": test_meta}
    selected_eis, selected_global = normalized_inputs[split]
    selected_input = selected_eis.reshape(len(selected_eis), -1)
    if selected_global is not None:
        selected_input = np.concatenate((selected_input, selected_global), axis=1)
    indices = config.get("del-feature-indices")
    if indices not in (None, ""):
        feature_indices = [int(value) for value in indices.split(",")]
        if any(index < 0 or index >= selected_input.shape[1] for index in feature_indices):
            raise ValueError("del-feature-indices contains an index outside the normalized input")
        selected_input = np.delete(selected_input, feature_indices, axis=1)
    frequency_values = train_padded[:, :, 0].astype(np.float64)
    frequency_values[train_missing_padded[:, :, 0] | (frequency_values <= 0)] = np.nan
    point_frequencies = np.nanmedian(frequency_values, axis=0)
    return (
        torch.as_tensor(selected_input, dtype=torch.float32), max_len, train_padded.shape[-1],
        point_frequencies, raw_spectra[split], raw_missing_masks[split], spectrum_metadata[split],
    )


@torch.no_grad()
def get_features_importance(
    fastkan_model,
    X_val,
    normalize=True,
    return_per_output=False,
    eps=1e-4,
    check=False,
):
    """
    FastKAN feature importance computation.

    Args:
        fastkan_model      : FastKAN model (with `.layers`)
        X_val              : tensor [N, in_dim]
        normalize          : if True returns percentages (sum = 100); if False returns the raw
                             scores, identical to `model.node_scores[0]` of KAN
        return_per_output  : if True returns [n_out, in_dim] (= `node_scores_all[0]` of KAN),
                             otherwise the mean over the outputs (= `node_scores[0]`)
        eps                : numerical stabilizer (1e-4 as in the original)
        check              : if True checks that the sum of the edges + bias reproduces the layer output

    Returns:
        Tensor [in_dim] (or [n_out, in_dim] if return_per_output=True)
    """
    fastkan_model.eval()
    layers = list(fastkan_model.layers)

    # Input of each layer
    layer_inputs = []
    x_current = X_val
    for layer in layers:
        layer_inputs.append(x_current)
        x_current = layer(x_current)

    # Normalized matrices W_l [out, in] for each layer
    W_list = []
    for layer, h_in in zip(layers, layer_inputs):
        n_samples, in_dim = h_in.shape
        out_dim = layer.spline_linear.out_features
        grid_count = layer.rbf(h_in[:, :1]).shape[-1]
        device = h_in.device

        # FastKAN applies LayerNorm only to the RBF branch (not the base branch).
        # Computing it on the whole vector and then taking column i
        # keeps the per-edge decomposition exact.
        ln = getattr(layer, "layernorm", None)
        x_spline = ln(h_in) if ln is not None else h_in
        use_base = getattr(layer, "use_base_update", True)

        edge_actscale = torch.zeros(out_dim, in_dim, device=device)
        y_sum = torch.zeros(n_samples, out_dim, device=device)

        for i in range(in_dim):
            # RBF (spline) branch
            rbf_act = layer.rbf(x_spline[:, i:i + 1]).squeeze(1)              # [N, G]
            spline_w = layer.spline_linear.weight[:, i * grid_count:(i + 1) * grid_count]  # [out, G]
            y_total = torch.einsum("bg,og->bo", rbf_act, spline_w)            # [N, out]

            # base branch (activated residual)
            if use_base:
                x_i = h_in[:, i:i + 1]
                y_total = y_total + layer.base_activation(x_i) * layer.base_linear.weight[:, i].unsqueeze(0)

            edge_actscale[:, i] = y_total.std(dim=0)
            y_sum += y_total

        if check:
            bias = layer.base_linear.bias if use_base and layer.base_linear.bias is not None else 0.0
            assert torch.allclose(y_sum + bias, layer(h_in), atol=1e-4), "inconsistent per-edge decomposition"

        subnode_actscale = y_sum.std(dim=0)                                   # [out]
        W_list.append(edge_actscale / (subnode_actscale.unsqueeze(1) + eps))

    # Score back-propagation, starting from the identity on the outputs
    n_out = W_list[-1].shape[0]
    node_score = torch.eye(n_out, device=X_val.device)                        # [K, K]
    for W in reversed(W_list):
        node_score = node_score @ W                                           # [K, nodes of the previous layer]

    scores = node_score if return_per_output else node_score.mean(dim=0)

    if normalize:
        total = scores.sum(dim=-1, keepdim=True)
        scores = torch.where(
            total > 0,
            scores / total.clamp_min(1e-12) * 100,
            torch.zeros_like(scores),
        )
    return scores


def save_re_im_frequency_chart(
    names,
    scores,
    input_to_full_indices,
    output_path,
    min_importance_threshold=None,
    point_frequencies=None,
):
    """Aggregate importance by frequency and global features, and save the ranking chart."""
    def frequency_text(point_index):
        value = point_frequencies[point_index] if point_frequencies is not None else np.nan
        return f"{value:g} Hz" if np.isfinite(value) else f"[{point_index}]"

    groups = {}
    for input_index, name in enumerate(names):
        if name.startswith(("frequency[", "real[", "imag[")):
            point_index = int(name.split("[", 1)[1].rstrip("]"))
            if name.startswith("frequency["):
                group_key = ("frequency", point_index)
                label = f"frequency {frequency_text(point_index)}"
            else:
                group_key = ("real-imag", point_index)
                label = f"Real + Imag {frequency_text(point_index)}"
        else:
            group_key = ("global", name)
            label = name
        group = groups.setdefault(group_key, {"label": label, "score": 0.0, "indices": set()})
        group["score"] += float(scores[input_index])
        
        group["indices"].add(input_to_full_indices[input_index])

    ranking = sorted(groups.values(), key=lambda group: group["score"], reverse=True)
    total_score = sum(group["score"] for group in ranking)
    below_groups = []
    if min_importance_threshold is not None and total_score > 0:
        below_groups = [
            group for group in ranking
            if group["score"] / total_score * 100 < min_importance_threshold
        ]
    below_indices = sorted(index for group in below_groups for index in group["indices"])

    labels = [group["label"] for group in ranking]
    values = [group["score"] * 100 for group in ranking]
    figure, axis = plt.subplots(figsize=(18 / 2.54, 8 / 2.54))
    positions = np.arange(len(labels))
    axis.bar(positions, values, color="tab:purple")
    axis.set_xticks(positions, labels, rotation=90, fontsize=6)
    axis.yaxis.set_major_locator(MultipleLocator(0.5))
    axis.tick_params(axis="y", labelsize=6)
    axis.set_ylabel("Aggregated importance [%]", fontweight="bold", fontsize=7)
    axis.grid(axis="y", alpha=0.3)
    cut_colors = plt.cm.viridis(np.linspace(0, 0.9, 7))
    for cut_percent, color in zip((1, 2, 3, 3.5, 4, 4.5), cut_colors):
        kept = int(np.sum(np.array(values) >= cut_percent))
        axis.axvline(kept - 0.5, color=color, linestyle="--", linewidth=1,
                     label=f"{cut_percent:g}%")
    axis.set_xlim(-0.5, len(labels) - 0.5)
    axis.legend(title="Cutoff", fontsize=6, title_fontsize=7)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return (
        ranking,
        below_groups,
        ",".join(str(index) for index in below_indices),
    )


def save_spectrum_importance_plot(
    spectrum, missing_mask, names, scores, output_path, spectrum_index, metadata
):
    point_importance = np.zeros(len(spectrum), dtype=np.float64)
    score_values = scores.detach().cpu().numpy()
    for input_index, name in enumerate(names):
        if name.startswith(("real[", "imag[")):
            point_index = int(name.split("[", 1)[1].rstrip("]"))
            point_importance[point_index] += score_values[input_index]

    valid = (
        ~np.any(missing_mask, axis=1)
        & np.isfinite(spectrum).all(axis=1)
        & (spectrum[:, 0] > 0)
    )
    figure = plt.figure(figsize=(12 / 2.54, 8 / 2.54))
    grid = figure.add_gridspec(1, 3, width_ratios=(1, 0.05, 0.45), wspace=0.28)
    axis = figure.add_subplot(grid[0, 0])
    colorbar_axis = figure.add_subplot(grid[0, 1])
    legend_axis = figure.add_subplot(grid[0, 2])
    legend_axis.axis("off")
    axis.plot(spectrum[valid, 1], spectrum[valid, 2], color="0.7", linewidth=1, zorder=1)
    valid_indices = np.flatnonzero(valid)
    frequency_order = valid_indices[np.argsort(spectrum[valid_indices, 0])[::-1]]
    importance_values = point_importance[valid_indices] * 100
    importance_norm = Normalize(vmin=importance_values.min(), vmax=importance_values.max())
    selected_positions = [0, *range(4, len(frequency_order), 5)]
    selected_indices = frequency_order[selected_positions]
    circle_indices = np.setdiff1d(valid_indices, selected_indices, assume_unique=True)
    points = axis.scatter(
        spectrum[circle_indices, 1], spectrum[circle_indices, 2],
        c=point_importance[circle_indices] * 100, cmap="spring", norm=importance_norm, s=24,
        marker="o", edgecolors="black", linewidths=0.35, zorder=2,
    )
    for position in selected_positions:
        point_index = frequency_order[position]
        frequency = spectrum[point_index, 0]
        axis.scatter(
            spectrum[point_index, 1], spectrum[point_index, 2],
            c=[point_importance[point_index] * 100], cmap="spring", norm=importance_norm,
            s=24, marker="s", edgecolors="black",
            linewidths=0.35, zorder=3,
            label=f"{frequency:g} Hz",
        )
    axis.set_xlabel("Real part [mΩ]", fontweight="bold", fontsize=7)
    axis.set_ylabel("- Imaginary part [mΩ]", fontweight="bold", fontsize=7)
    axis.xaxis.set_major_locator(MultipleLocator(5))
    axis.yaxis.set_major_locator(MultipleLocator(5))
    axis.tick_params(axis="both", labelsize=6)
    axis.grid(alpha=0.25)
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_box_aspect(1)
    colorbar = figure.colorbar(points, cax=colorbar_axis)
    colorbar.set_label("Real + Imag importance [%]", fontsize=6)
    colorbar.ax.tick_params(labelsize=6)
    handles, labels = axis.get_legend_handles_labels()
    legend_axis.legend(
        handles, labels, title="Marked frequencies", loc="center left", bbox_to_anchor=(0.1, 0.5),
        fontsize=7, title_fontproperties={"weight": "bold", "size": 7}, ncol=1, framealpha=0.9,
        borderpad=0.5, labelspacing=0.4, handletextpad=0.5,
    )
    details_path = Path(output_path).with_suffix(".txt")
    details_path.write_text(
        "Spectrum plot details\n"
        f"Spectrum index: {spectrum_index}\n"
        f"Par ID: {metadata['par_id']}\n"
        f"Bat ID: {metadata['bat_id']}\n"
        f"Temperature [°C]: {metadata['temp']:g}\n"
        f"SOC [%]: {metadata['soc']:g}\n"
        f"Cycle: {metadata['cyc_charged']}\n"
        f"Plotted points: {int(valid.sum())}\n"
        "Color: Real + Imag importance (%)\n",
        encoding="utf-8",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Explainability ranking for a FastKAN model")
    parser.add_argument("--model", required=True, help="FastKAN model .pth checkpoint")
    parser.add_argument("--run-config", required=True, help="run_train_capacity*.sh script used by the model")
    parser.add_argument("--output", default=None, help="output TXT file")
    parser.add_argument("--spectrum-index", type=int, default=1, help="sample index for the spectrum plot")
    parser.add_argument(
        "--min-importance-threshold", type=float, default=None,
        help="importance threshold (0-100, in percent) per real+imag/frequency/global group: "
             "groups below the threshold are listed as to be removed",
    )
    parser.add_argument("--train-json", required=True, help="path of the training dataset")
    parser.add_argument("--val-json", required=True, help="path of the validation dataset")
    parser.add_argument("--test-json", required=True, help="path of the test dataset")
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="validation",
        help="split used to compute the ranking (default: validation)",
    )
    args = parser.parse_args()
    if args.min_importance_threshold is not None and not 0 <= args.min_importance_threshold <= 100:
        parser.error("--min-importance-threshold must be between 0 and 100")
    if args.spectrum_index < 0:
        parser.error("--spectrum-index must be non-negative")

    model_path = Path(args.model).resolve()
    config_path = Path(args.run_config).resolve()
    config = read_run_config(config_path)
    training = load_training_module()
    (
        inputs, sequence_length, sequence_features, point_frequencies,
        spectra, spectrum_missing_masks, spectrum_metadata,
    ) = build_input(
        config, training, args.split, args.train_json, args.val_json, args.test_json
    )
    if args.spectrum_index >= len(spectra):
        parser.error(f"--spectrum-index must be less than {len(spectra)} for split {args.split}")
    hidden_layers = [int(value) for value in config["hidden-layers"].split(",") if value.strip()]
    model = training.FastKAN(
        layers_hidden=[inputs.shape[1], *hidden_layers, 1],
        grid_min=float(config["grid-min"]), grid_max=float(config["grid-max"]),
        num_grids=int(config["num-grids"]), use_base_update=as_bool(config, "use-base-update"),
        spline_weight_init_scale=float(config["spline-weight-init-scale"]),
    )
    checkpoint = torch.load(model_path, map_location="cpu")
    if "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    # Rebuild the LayerNorm layout from the checkpoint, also for runs
    # that predate the unified remove-layer-norm option.
    for layer_index, layer in enumerate(model.layers):
        norm_key = f"layers.{layer_index}.layernorm.weight"
        if norm_key not in checkpoint:
            layer.layernorm = None

    model.load_state_dict(checkpoint)
    model.eval()
    names = feature_names(config, sequence_length, sequence_features)
    multilayer2_scores = get_features_importance(model, inputs) / 100
    output_path = Path(args.output).resolve() if args.output else model_path.with_name("feature_ranking.txt")
    re_im_frequency_path = output_path.with_name(f"{output_path.stem}_re_im_frequency.png")
    spectrum_importance_path = output_path.with_name(f"{output_path.stem}_spectrum_importance.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    removed_indices = config.get("del-feature-indices")
    already_removed = (
        set() if removed_indices in (None, "")
        else {int(value) for value in removed_indices.split(",")}
    )
    full_feature_count = sequence_length * sequence_features + 3
    input_to_full_indices = [
        index for index in range(full_feature_count) if index not in already_removed
    ]
    (
        frequency_ranking,
        below_groups, below_del_feature_indices_string,
    ) = save_re_im_frequency_chart(
        names,
        multilayer2_scores,
        input_to_full_indices,
        re_im_frequency_path,
        args.min_importance_threshold,
        point_frequencies,
    )
    save_spectrum_importance_plot(
        spectra[args.spectrum_index], spectrum_missing_masks[args.spectrum_index],
        names, multilayer2_scores, spectrum_importance_path,
        args.spectrum_index, spectrum_metadata[args.spectrum_index],
    )
    ranking_lines = [
        "FASTKAN FEATURE IMPORTANCE RANKING",
        "=================================",
        "USED INPUT",
        f"Model: {model_path}",
        f"Run configuration: {config_path}",
        f"Datasets: {args.train_json}, {args.val_json}, {args.test_json} (split={args.split})",
        f"Evaluated samples: {len(inputs)}",
        f"Input dimension: {inputs.shape[1]}",
        f"Real+imag importance by frequency plot: {re_im_frequency_path}",
        f"Spectrum importance plot: {spectrum_importance_path}",
        "",
    ]
    if args.min_importance_threshold is not None:
        ranking_lines[-1:] = [
            f"Minimum group importance threshold: {args.min_importance_threshold:.2f}%",
            f"Real+imag groups below threshold: {len(below_groups)}",
            f"Groups below threshold: {', '.join(group['label'] for group in below_groups)}",
            f"del-feature-indices real+imag below threshold: {below_del_feature_indices_string}",
            "",
        ]
    ranking_lines.extend(["REAL + IMAG RANKING BY FREQUENCY", "-" * 48])
    for rank, group in enumerate(frequency_ranking, 1):
        ranking_lines.append(
            f"{rank:4d}. {group['label']} score={group['score']:.8f} "
            f"indices={','.join(str(index) for index in sorted(group['indices']))}"
        )
    ranking_lines.append("")
    title = "NORMALIZED MULTILAYER IMPORTANCE (PER FEATURE)"
    ranking_lines.extend([title, "-" * len(title)])
    for rank, index in enumerate(torch.argsort(multilayer2_scores, descending=True).tolist(), 1):
        ranking_lines.append(f"{rank:4d}. {names[index]:24s} score={multilayer2_scores[index].item():.8f}")
    ranking_lines.append("")
    ranking_lines.extend(["LOADED CONFIGURATION", json.dumps(config, indent=2, sort_keys=True)])
    output_path.write_text("\n".join(ranking_lines) + "\n", encoding="utf-8")
    print(f"Ranking saved to: {output_path}")
    print(f"Real+imag by frequency plot saved to: {re_im_frequency_path}")
    print(f"Spectrum importance plot saved to: {spectrum_importance_path}")
    if args.min_importance_threshold is not None:
        print(
            f"Groups below {args.min_importance_threshold:.2f}%: {len(below_groups)} "
            f"({', '.join(group['label'] for group in below_groups)})"
        )
        print(f"--del-feature-indices real+imag below threshold string: {below_del_feature_indices_string}")


if __name__ == "__main__":
    sys.path.insert(0, str(TRAINING_SCRIPT.parent))
    main()
