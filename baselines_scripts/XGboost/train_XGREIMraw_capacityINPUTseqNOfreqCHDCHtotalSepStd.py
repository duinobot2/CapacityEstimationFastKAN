import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import cupy as cp
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


def set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)


def extract_eis_and_capacity_data(
	json_path: str,
	use_compensated_re_im: bool = False,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], List[Dict]]:
	"""Estrae gli spettri EIS e la capacità di scarica associata."""
	eis_data = []
	eis_missing_masks = []
	capacity_data = []
	metadata = []

	with open(json_path, 'r') as dataset_file:
		data = json.load(dataset_file)

	sample_count = 0
	skip_count = 0
	for par_entry in data:
		for bat_entry in par_entry.get('data', []):
			for check_entry in bat_entry.get('data', []):
				target_capacity = next(
					(
						cap_data.get('capacity_total')
						for cap_data in check_entry.get('data_cap', [])
						if cap_data.get('ch_dch_id') == 5
					),
					None,
				)
				if target_capacity is None:
					skip_count += 1
					continue

				cyc_idx = 0
				for cycle in check_entry.get('data_eis', []):
					for soc_entry in cycle.get('data', []):
						for eis in soc_entry.get('data', []):
							temp = eis.get('t_avg_degC') or 0
							freq_points = []
							missing_points = []
							missing_count = 0
							for point in eis.get('data', []):
								freq = point.get('freq_Hz')
								z_re = point.get('z_re_comp_mOhm')
								z_im = point.get('z_im_comp_mOhm')
								z_amp = point.get('z_amp_mOhm')
								z_ph = point.get('z_ph_deg')
								freq_missing = freq is None
								if use_compensated_re_im:
									z_real = 0 if z_re is None else z_re
									z_imag = 0 if z_im is None else z_im
									missing_components = [freq_missing, z_re is None, z_im is None]
								elif z_amp is None or z_ph is None:
									z_real = z_imag = 0
									missing_components = [freq_missing, True, True]
								else:
									phase_rad = np.radians(z_ph)
									z_real = z_amp * np.cos(phase_rad)
									z_imag = z_amp * np.sin(phase_rad)
									missing_components = [freq_missing, False, False]

								missing_count += any(missing_components)
								freq_points.append([0 if freq is None else freq, z_real, z_imag])
								missing_points.append(missing_components)

							if missing_count > 10 or not freq_points:
								continue
							eis_data.append(np.nan_to_num(np.asarray(freq_points, dtype=np.float64)))
							eis_missing_masks.append(np.asarray(missing_points, dtype=bool))
							capacity_data.append(float(target_capacity))
							metadata.append({
								'par_id': par_entry.get('par_id'),
								'bat_id': bat_entry.get('bat_id'),
								'check_id': check_entry.get('check_id'),
								'cyc_charged': cyc_idx,
								'soc': float(soc_entry.get('soc_nom') or 0),
								'temp': float(temp),
								'seq_len': len(freq_points),
							})
							sample_count += 1
					cyc_idx += 1

	print(f"  Campioni estratti (singoli EIS): {sample_count}, Checkup saltati: {skip_count}")
	return eis_data, eis_missing_masks, capacity_data, metadata


def pad_sequences(sequences: List[np.ndarray], max_len: int) -> np.ndarray:
	padded = np.zeros((len(sequences), max_len, sequences[0].shape[1]), dtype=np.float64)
	for index, sequence in enumerate(sequences):
		padded[index, :len(sequence)] = sequence
	return padded


def pad_missing_masks(masks: List[np.ndarray], max_len: int) -> np.ndarray:
	padded = np.ones((len(masks), max_len, masks[0].shape[1]), dtype=bool)
	for index, mask in enumerate(masks):
		padded[index, :len(mask)] = mask
	return padded


def flatten_features(
	eis_features: np.ndarray,
	global_features: np.ndarray,
	feature_indices: List[int] | None,
) -> np.ndarray:
	features = np.concatenate(
		(eis_features.reshape(eis_features.shape[0], -1), global_features),
		axis=1,
	)
	if feature_indices:
		features = np.delete(features, feature_indices, axis=1)
	return features


def main() -> None:
	parser = argparse.ArgumentParser(
		description='Addestra un regressore XGBoost per predire la capacità da dati EIS.'
	)
	parser.add_argument('--seed', type=int, default=42)
	parser.add_argument('--del-feature-indices', default=None,
						help='indici 0-based delle feature da eliminare, separati da virgola')
	parser.add_argument('--use-compensated-re-im', action=argparse.BooleanOptionalAction, default=False)
	parser.add_argument('--test-mode', action=argparse.BooleanOptionalAction, default=False,
						help='calcola anche dimensione del modello (RAM e GPU) e tempo di inferenza per campione')
	parser.add_argument('--n-estimators', type=int, default=1500,
						help='numero massimo di alberi')
	parser.add_argument('--max-depth', type=int, default=6)
	parser.add_argument('--learning-rate', type=float, default=0.03)
	parser.add_argument('--subsample', type=float, default=0.8)
	parser.add_argument('--colsample-bytree', type=float, default=0.8)
	parser.add_argument('--min-child-weight', type=float, default=1.0)
	parser.add_argument('--reg-lambda', type=float, default=1.0)
	parser.add_argument('--early-stopping-rounds', type=int, default=50)
	parser.add_argument('--n-jobs', type=int, default=-1)
	parser.add_argument('--output-dir', default='Output/XGBoost_REIM_capacity_total_sep_std')
	args = parser.parse_args()

	if args.seed < 0:
		parser.error('--seed deve essere >= 0')
	if (
		args.n_estimators < 1 or args.max_depth < 1 or args.learning_rate <= 0
		or not 0 < args.subsample <= 1 or not 0 < args.colsample_bytree <= 1
		or args.min_child_weight < 0 or args.reg_lambda < 0
		or args.early_stopping_rounds < 1 or args.n_jobs == 0
	):
		parser.error('parametri XGBoost non validi')
	try:
		feature_indices = None if args.del_feature_indices is None else [
			int(index.strip()) for index in args.del_feature_indices.split(',') if index.strip()
		]
	except ValueError as error:
		parser.error(f'--del-feature-indices non valido: {error}')
	if feature_indices is not None and (
		not feature_indices or any(index < 0 for index in feature_indices)
		or len(set(feature_indices)) != len(feature_indices)
	):
		parser.error('--del-feature-indices deve contenere indici univoci >= 0')

	set_seed(args.seed)
	output_dir = Path(args.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	dataset_paths = {
		'train': '../../dataset/train_dataset20.json',
		'validation': '../../dataset/valid_dataset20.json',
		'test': '../../dataset/test_dataset20.json',
	}

	splits = {}
	extraction_args = {'use_compensated_re_im': args.use_compensated_re_im}
	for split_name, dataset_path in dataset_paths.items():
		print(f"Estrazione dati: {dataset_path}")
		splits[split_name] = extract_eis_and_capacity_data(dataset_path, **extraction_args)
	if any(not splits[name][0] for name in splits):
		raise ValueError('Uno dei dataset train/validation/test non contiene campioni EIS validi.')

	max_len = max(len(sequence) for split in splits.values() for sequence in split[0])
	prepared = {}
	for split_name, (eis, missing, capacities, metadata) in splits.items():
		prepared[split_name] = {
			'eis': pad_sequences(eis, max_len),
			'missing': pad_missing_masks(missing, max_len),
			'capacity': np.asarray(capacities, dtype=np.float64),
			'metadata': metadata,
			'global': np.asarray(
				[[item['temp'], item['soc'], item['cyc_charged']] for item in metadata],
				dtype=np.float64,
			),
		}

	train = prepared['train']
	scaler_eis = StandardScaler()
	train_flat = train['eis'].reshape(-1, train['eis'].shape[-1]).copy()
	train_missing_flat = train['missing'].reshape(-1, train['missing'].shape[-1])
	train_flat[train_missing_flat] = np.nan
	scaler_eis.fit(train_flat)

	for split in prepared.values():
		shape = split['eis'].shape
		normalized = scaler_eis.transform(split['eis'].reshape(-1, shape[-1]))
		normalized[split['missing'].reshape(-1, shape[-1])] = 0.0
		split['eis'] = normalized.reshape(shape)

	scaler_global = StandardScaler()
	scaler_global.fit(train['global'])
	for split in prepared.values():
		split['global'] = scaler_global.transform(split['global'])

	max_features = max_len * train['eis'].shape[-1] + train['global'].shape[-1]
	if feature_indices is not None:
		if any(index >= max_features for index in feature_indices):
			parser.error(f'gli indici delle feature devono essere compresi tra 0 e {max_features - 1}')
		if len(feature_indices) >= max_features:
			parser.error('non è possibile eliminare tutte le feature')

	for split in prepared.values():
		split['features'] = flatten_features(
			split['eis'], split['global'], feature_indices
		)

	print(
		f"Campioni: train={len(train['capacity'])}, "
		f"validation={len(prepared['validation']['capacity'])}, "
		f"test={len(prepared['test']['capacity'])}; "
		f"feature per campione={train['features'].shape[1]}"
	)
	for split in prepared.values():
		split['features_gpu'] = cp.asarray(split['features'], dtype=cp.float32)
		split['capacity_gpu'] = cp.asarray(split['capacity'], dtype=cp.float32)

	print(f"Dispositivo di training: CUDA GPU {cp.cuda.runtime.getDevice()}")
	model = XGBRegressor(
		objective='reg:squarederror',
		eval_metric='rmse',
		tree_method='hist',
		device='cuda',
		n_estimators=args.n_estimators,
		max_depth=args.max_depth,
		learning_rate=args.learning_rate,
		subsample=args.subsample,
		colsample_bytree=args.colsample_bytree,
		min_child_weight=args.min_child_weight,
		reg_lambda=args.reg_lambda,
		early_stopping_rounds=args.early_stopping_rounds,
		random_state=args.seed,
		n_jobs=args.n_jobs,
	)

	print('\nAddestramento XGBoost...')
	start_time = time.perf_counter()
	model.fit(
		train['features_gpu'],
		train['capacity_gpu'],
		eval_set=[(train['features_gpu'], train['capacity_gpu']),
				  (prepared['validation']['features_gpu'], prepared['validation']['capacity_gpu'])],
		verbose=False,
	)
	training_time = time.perf_counter() - start_time

	eval_results = model.evals_result()
	train_rmse_history = eval_results['validation_0']['rmse']
	val_rmse_history = eval_results['validation_1']['rmse']
	best_iteration = getattr(model, 'best_iteration', len(val_rmse_history) - 1)

	# Con l'early stopping il booster contiene anche gli alberi successivi alla miglior
	# iterazione: li escludo da modello salvato e misure di dimensione/inferenza.
	booster = model.get_booster()[:best_iteration + 1]
	booster.save_model(output_dir / 'best_model.json')
	booster.save_model(output_dir / 'best_model.ubj')
	print(
		f"Training completato in {training_time:.2f} s; "
		f"miglior iterazione: {best_iteration + 1}, "
		f"validation RMSE: {min(val_rmse_history):.6f} Ah"
	)

	fig, ax = plt.subplots(figsize=(8, 4))
	ax.plot(train_rmse_history, label='Train RMSE')
	ax.plot(val_rmse_history, label='Validation RMSE')
	ax.set_xlabel('Boosting round')
	ax.set_ylabel('RMSE [Ah]')
	ax.grid(True, alpha=0.3)
	ax.legend()
	fig.tight_layout()
	fig.savefig(output_dir / 'training_history.png', dpi=150)
	plt.close(fig)

	predictions = {}
	predictions['test'] = cp.asnumpy(booster.inplace_predict(prepared['test']['features_gpu']))
	predictions['train'] = cp.asnumpy(booster.inplace_predict(train['features_gpu']))
	predictions['validation'] = cp.asnumpy(
		booster.inplace_predict(prepared['validation']['features_gpu'])
	)

	metrics = {'seed': args.seed, 'best_iteration': int(best_iteration),
			   'training_time_seconds': training_time,
			   'max_sequence_length': int(max_len)}

	# Dimensione del modello e tempo di inferenza solo in test mode.
	if args.test_mode:
		tree_dumps = booster.get_dump()
		num_trees = len(tree_dumps)
		num_nodes = sum(dump.count('\n') for dump in tree_dumps)
		num_leaves = sum(dump.count('leaf=') for dump in tree_dumps)
		num_splits = num_nodes - num_leaves
		# Split: indice feature int32 + soglia float32 + offset figlio int32 (direzione default nel segno); foglia: float32.
		theoretical_model_bytes = num_splits * 12 + num_leaves * 4
		print(
			f"Dimensione teorica del modello: {theoretical_model_bytes / 1024:.2f} KB "
			f"({num_splits} split x 12 B + {num_leaves} foglie x 4 B); alberi: {num_trees}, nodi: {num_nodes}"
		)
		test_features_gpu = prepared['test']['features_gpu']
		metrics.update({
			'num_trees': int(num_trees),
			'num_nodes': int(num_nodes),
			'num_leaves': int(num_leaves),
			'num_splits': int(num_splits),
			'theoretical_model_bytes': int(theoretical_model_bytes),
			'theoretical_model_kb': theoretical_model_bytes / 1024,
		})

		# FIL (cuML): foresta residente in GPU, tempo di solo calcolo tra eventi CUDA su un campione.
		try:
			from cuml import ForestInference
		except ImportError:
			print('cuML non disponibile: misura FIL saltata')
		else:
			fil_model = ForestInference.load(
				str(output_dir / 'best_model.ubj'), model_type='xgboost_ubj', is_classifier=False
			)
			fil_full = np.asarray(cp.asnumpy(cp.asarray(fil_model.predict(test_features_gpu)))).reshape(-1)
			fil_max_diff = float(np.max(np.abs(fil_full - predictions['test'].reshape(-1))))
			for index in range(min(20, len(test_features_gpu))):
				fil_model.predict(test_features_gpu[index:index + 1])
			fil_compute_times = []
			fil_start_event = cp.cuda.Event()
			fil_end_event = cp.cuda.Event()
			for index in range(len(test_features_gpu)):
				sample = test_features_gpu[index:index + 1]
				cp.cuda.Stream.null.synchronize()
				fil_start_event.record()
				_ = fil_model.predict(sample)
				fil_end_event.record()
				fil_end_event.synchronize()
				fil_compute_times.append(cp.cuda.get_elapsed_time(fil_start_event, fil_end_event) / 1000.0)
			fil_compute_s = np.asarray(fil_compute_times)
			print(
				f"Tempo FIL di solo calcolo GPU per singolo campione (eventi CUDA, {len(fil_compute_s)} campioni): "
				f"media {fil_compute_s.mean():.7f} s, mediana {np.median(fil_compute_s):.4f} s, "
				f"std {fil_compute_s.std():.4f} s; max |FIL - XGBoost| = {fil_max_diff:.2e} Ah"
			)

			metrics.update({
				'fil_max_abs_diff_vs_xgboost': fil_max_diff,
				'fil_compute_time_per_sample_s_mean': round(float(fil_compute_s.mean()), 4),
				'fil_compute_time_per_sample_s_median': round(float(np.median(fil_compute_s)), 4),
				'fil_compute_time_per_sample_s_std': round(float(fil_compute_s.std()), 4),
				'num_infer_time_samples': int(len(fil_compute_s)),
			})
			for split_name, target in (
				('train', train['capacity']),
				('validation', prepared['validation']['capacity']),
				('test', prepared['test']['capacity']),
			):
				fil_pred = cp.asnumpy(cp.asarray(fil_model.predict(prepared[split_name]['features_gpu']))).reshape(-1)
				fil_rmse = float(np.sqrt(mean_squared_error(target, fil_pred)))
				fil_mae = float(mean_absolute_error(target, fil_pred))
				metrics[f'fil_{split_name}_rmse'] = fil_rmse
				metrics[f'fil_{split_name}_mae'] = fil_mae
				print(f"FIL {split_name.capitalize()} RMSE: {fil_rmse:.6f} Ah; MAE: {fil_mae:.6f} Ah")
	for split_name, target in (
		('train', train['capacity']),
		('validation', prepared['validation']['capacity']),
		('test', prepared['test']['capacity']),
	):
		prediction = predictions[split_name]
		rmse = float(np.sqrt(mean_squared_error(target, prediction)))
		mae = float(mean_absolute_error(target, prediction))
		metrics.update({
			f'{split_name}_rmse': rmse,
			f'{split_name}_mae': mae,
			f'{split_name}_loss': rmse,
			f'num_{split_name}_samples': len(target),
		})
		if split_name == 'validation':
			metrics['val_rmse'] = rmse
			metrics['val_mae'] = mae
			metrics['val_loss'] = rmse
		print(f"{split_name.capitalize()} RMSE: {rmse:.6f} Ah; MAE: {mae:.6f} Ah")

	with (output_dir / 'metrics.json').open('w') as metrics_file:
		json.dump(metrics, metrics_file, indent=2)

	test_target = prepared['test']['capacity']
	test_prediction = predictions['test']
	fig, ax = plt.subplots(figsize=(8.4 / 2.54, 6 / 2.54))
	ax.scatter(test_target, test_prediction, alpha=0.6, s=20)
	limits = [
		min(test_target.min(), test_prediction.min()),
		max(test_target.max(), test_prediction.max()),
	]
	ax.plot(limits, limits, 'r--', linewidth=1.5)
	ax.set_xlabel('Ground Truth Capacity [Ah]')
	ax.set_ylabel('Predicted Capacity [Ah]')
	ax.grid(True, alpha=0.3)
	fig.tight_layout()
	fig.savefig(output_dir / 'predictions.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
	fig.savefig(output_dir / 'predictions.pdf', bbox_inches='tight', pad_inches=0.02)
	plt.close(fig)
	print(f"\nModello e risultati salvati in {output_dir}/")


if __name__ == '__main__':
	main()
