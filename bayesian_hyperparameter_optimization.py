#!/usr/bin/env python3
"""Bayesian hyperparameter optimization (Optuna) driven by the training shell script."""

import argparse
import csv
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any
import optuna


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description='Optimize hyperparameters by launching the training shell script.'
	)
	parser.add_argument('--n-trials', type=int, default=20,
						help='number of trials (default: 20)')
	parser.add_argument('--n-jobs', type=int, default=1,
						help='number of concurrent Optuna trials (default: 1)')
	parser.add_argument('--timeout', type=int, default=None,
						help='maximum total optimization time in seconds')
	parser.add_argument('--trial-timeout', type=int, default=86400,
						help='maximum time of a single trial in seconds (default: 86400)')
	parser.add_argument('--poll-interval', type=float, default=5.0,
						help='seconds between two checks for metrics.json (default: 5)')
	parser.add_argument('--metric', default='val_rmse',
						help='metric to minimize in metrics.json (default: val_rmse)')
	parser.add_argument('--seeds', default='42,43,44',
						help='comma-separated network seeds; the number of runs equals the number of seeds')
	parser.add_argument('--run-script', default='run_train_capacity_tot_sep_std_noln1_del.sh',
						help='Bash script to launch, relative to this directory')
	parser.add_argument('--output-root', default='Output/bayesian_optimization',
						help='directory for trials and results (default: Output/bayesian_optimization)')
	parser.add_argument('--study-name', default='fastkan_capacity',
						help='Optuna study name')
	parser.add_argument('--storage', default=None,
						help='Optuna storage, e.g. sqlite:///Output/optimization.db')
	parser.add_argument('--sampler-seed', type=int, default=42,
						help='TPE sampler seed (default: 42)')
	parser.add_argument('--num-epochs', type=int, default=None,
						help='override --num-epochs of the shell script for every trial')
	parser.add_argument('--finetune-epochs', type=int, default=None,
						help='override --finetune-epochs of the shell script for every trial')
	parser.add_argument('--no-finetune', action='store_true',
						help='disable fine-tuning during the optimization')
	args = parser.parse_args()
	try:
		seeds = [int(seed.strip()) for seed in args.seeds.split(',') if seed.strip()]
	except ValueError as error:
		parser.error(f'invalid --seeds: {error}')
	if not seeds or any(seed < 0 for seed in seeds):
		parser.error('--seeds must contain at least one comma-separated integer >= 0')
	if len(set(seeds)) != len(seeds):
		parser.error('--seeds must not contain duplicates')
	if args.n_trials < 1 or args.n_jobs < 1 or args.trial_timeout < 1 or args.poll_interval <= 0:
		parser.error('--n-trials, --n-jobs and --trial-timeout must be >= 1; --poll-interval must be > 0')
	if args.num_epochs is not None and args.num_epochs < 1:
		parser.error('--num-epochs must be >= 1')
	if args.finetune_epochs is not None and args.finetune_epochs < 1:
		parser.error('--finetune-epochs must be >= 1')
	args.seeds = seeds
	return args


def suggest_parameters(trial: Any) -> dict[str, Any]:
	"""Define the search space of the network and of the training."""
	grid_min, grid_max = trial.suggest_categorical(
		'grid_range', [(-2.0, 2.0), (-3.0, 3.0), (-4.0, 4.0), (-2.0, 6.0)]
	)
	return {
		'hidden_layers': trial.suggest_categorical(
			'hidden_layers', ['32,16,8,4', '32,16,8', '16,8,4', '32,16']
		),
		'grid_min': grid_min,
		'grid_max': grid_max,
		'num_grids': trial.suggest_int('num_grids', 6, 12, step=2),
		'use_base_update': trial.suggest_categorical('use_base_update', [True, False]),
		'spline_weight_init_scale': trial.suggest_categorical(
			'spline_weight_init_scale', [0.03, 0.05, 0.1, 0.2, 0.3]
		),
		'batch_size': trial.suggest_categorical('batch_size', [64, 128, 256]),
		'learning_rate': trial.suggest_categorical(
			'learning_rate', [1e-4, 5e-4, 1e-3, 2e-3, 3e-3]
		),
		'weight_decay': trial.suggest_categorical(
			'weight_decay', [1e-6, 1e-5, 1e-4, 3e-4, 1e-3]
		),
		#'gradient_clip_value': trial.suggest_float('gradient_clip_value', 0.1, 1.0),
		'plateau_factor': trial.suggest_categorical(
			'plateau_factor', [0.3, 0.4, 0.5, 0.6]
		),
		'plateau_patience': trial.suggest_categorical(
			'plateau_patience', [10, 15, 20, 25, 30]
		),
		'finetune_max_learning_rate': trial.suggest_categorical(
			'finetune_max_learning_rate', [5e-4, 1e-5, 5e-5]
		),
		
	}


def parameter_arguments(parameters: dict[str, Any]) -> list[str]:
	"""Convert Optuna parameters to command-line arguments for the Bash script."""
	arguments = []
	for name, value in parameters.items():
		option = f'--{name.replace("_", "-")}'
		if isinstance(value, bool):
			arguments.append(option if value else f'--no-{name.replace("_", "-")}')
		else:
			arguments.extend([option, str(value)])
	return arguments


def wait_for_metrics(metrics_path: Path, log_path: Path, timeout: int, poll_interval: float) -> dict[str, Any]:
	"""Wait for the training to finish, detected by the presence of the metrics file."""
	deadline = time.monotonic() + timeout
	while time.monotonic() < deadline:
		if metrics_path.exists():
			with metrics_path.open() as metrics_file:
				return json.load(metrics_file)
		time.sleep(poll_interval)

	log_tail = ''
	if log_path.exists():
		log_tail = '\n'.join(log_path.read_text(errors='replace').splitlines()[-20:])
	raise TimeoutError(f'Timed out waiting for {metrics_path}. Last log lines:\n{log_tail}')


def save_trials_csv(study: Any, output_path: Path) -> None:
	"""Save a summary of the trials without requiring pandas."""
	parameter_names = sorted({name for trial in study.trials for name in trial.params})
	fieldnames = [
		'number', 'state', 'value', 'metric_mean', 'metric_values',
		*parameter_names,
	]
	with output_path.open('w', newline='') as trials_file:
		writer = csv.DictWriter(trials_file, fieldnames=fieldnames)
		writer.writeheader()
		for trial in study.trials:
			row = {
				'number': trial.number,
				'state': trial.state.name,
				'value': trial.value,
				'metric_mean': trial.user_attrs.get('metric_mean'),
				'metric_values': trial.user_attrs.get('metric_values'),
				**trial.params,
			}
			writer.writerow(row)


def main() -> None:
	args = parse_args()

	repo_dir = Path(__file__).resolve().parent
	run_script = (repo_dir / args.run_script).resolve()
	if not run_script.is_file():
		raise SystemExit(f'Bash script not found: {run_script}')

	output_root = (repo_dir / args.output_root).resolve()
	output_root.mkdir(parents=True, exist_ok=True)
	sampler = optuna.samplers.TPESampler(seed=args.sampler_seed)
	study = optuna.create_study(
		study_name=args.study_name,
		direction='minimize',
		sampler=sampler,
		storage=args.storage,
		load_if_exists=args.storage is not None,
	)

	def objective(trial: Any) -> float:
		parameters = suggest_parameters(trial)
		trial_dir = output_root / f'trial_{trial.number:04d}'
		trial_dir.mkdir(parents=True, exist_ok=True)
		command_arguments = parameter_arguments(parameters)
		if args.num_epochs is not None:
			command_arguments.extend(['--num-epochs', str(args.num_epochs)])
		if args.finetune_epochs is not None:
			command_arguments.extend(['--finetune-epochs', str(args.finetune_epochs)])
		if args.no_finetune:
			command_arguments.append('--no-finetune')
		values = []
		print(f'\nTrial {trial.number}: {parameters}')
		for run_number, network_seed in enumerate(args.seeds, start=1):
			run_dir = trial_dir / f'run_{run_number:02d}'
			run_dir.mkdir(parents=True, exist_ok=True)
			metrics_path = run_dir / 'metrics.json'
			log_path = run_dir / 'train.log'
			command = [
				'bash', str(run_script), '--output-dir', str(run_dir),
				'--seed', str(network_seed),
			] + command_arguments
			environment = os.environ.copy()
			environment['OUTPUT_DIR'] = str(run_dir)
			environment['LOG_FILE'] = str(log_path)
			print(f'  Run {run_number}/{len(args.seeds)} (network seed={network_seed})')
			subprocess.run(command, cwd=repo_dir, env=environment, check=True)
			metrics = wait_for_metrics(metrics_path, log_path, args.trial_timeout, args.poll_interval)
			if args.metric not in metrics:
				raise KeyError(f'Metric {args.metric!r} missing in {metrics_path}')
			value = float(metrics[args.metric])
			if not value == value:
				raise ValueError(f'Invalid metric: {args.metric}={value}')
			values.append(value)

		mean_value = statistics.mean(values)
		score = mean_value
		trial.set_user_attr('metrics_paths', [str(trial_dir / f'run_{n:02d}' / 'metrics.json') for n in range(1, len(args.seeds) + 1)])
		trial.set_user_attr('seeds', args.seeds)
		trial.set_user_attr('parameters', parameters)
		trial.set_user_attr('metric_values', values)
		trial.set_user_attr('metric_mean', mean_value)
		trial.set_user_attr('score', score)
		return score

	study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout, n_jobs=args.n_jobs)
	best = {
		'trial_number': study.best_trial.number,
		'value': study.best_value,
		'score': study.best_value,
		'metric_values': study.best_trial.user_attrs['metric_values'],
		'metric_mean': study.best_trial.user_attrs['metric_mean'],
		'seeds': args.seeds,
		'params': study.best_params,
		'metric': args.metric,
		'n_runs': len(args.seeds),
	}
	with (output_root / 'best_trial.json').open('w') as best_file:
		json.dump(best, best_file, indent=2)
	save_trials_csv(study, output_root / 'trials.csv')
	print(f'\nBest trial: {best["trial_number"]}')
	print(f'{args.metric} mean: {best["metric_mean"]}')
	print(f'Score: {best["score"]}')
	print(f'Network seeds: {best["seeds"]}')
	print(f'Parameters: {best["params"]}')
	print(f'Results: {output_root}')


if __name__ == '__main__':
	main()
