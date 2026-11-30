#!/usr/bin/env python3
"""Ottimizzazione bayesiana degli iperparametri del modello CNN."""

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
		description='Ottimizza gli iperparametri CNN lanciando il relativo script Bash.'
	)
	parser.add_argument('--n-trials', type=int, default=20,
						help='numero di prove (default: 20)')
	parser.add_argument('--n-jobs', type=int, default=1,
						help='numero di prove Optuna concorrenti (default: 1)')
	parser.add_argument('--timeout', type=int, default=None,
						help='tempo massimo totale dell ottimizzazione in secondi')
	parser.add_argument('--trial-timeout', type=int, default=86400,
						help='tempo massimo di una prova in secondi (default: 86400)')
	parser.add_argument('--poll-interval', type=float, default=5.0,
						help='secondi tra due controlli di metrics.json (default: 5)')
	parser.add_argument('--metric', default='val_rmse',
						help='metrica da minimizzare nel metrics.json (default: val_rmse)')
	parser.add_argument('--seeds', default='42,43,44',
						help='seed statici della rete, separati da virgola; il numero di run coincide con il numero di seed')
	parser.add_argument('--run-script', default='run_trainCNN_capacity_tot_sep_std_del.sh',
						help='script Bash CNN da lanciare')
	parser.add_argument('--output-root', default='Output/bayesian_optimization_CNN',
						help='cartella per prove e risultati (default: Output/bayesian_optimization)')
	parser.add_argument('--study-name', default='cnn_capacity',
						help='nome dello studio Optuna')
	parser.add_argument('--storage', default=None,
						help='storage Optuna, ad esempio sqlite:///Output/optimization.db')
	parser.add_argument('--sampler-seed', type=int, default=42,
						help='seed del sampler TPE (default: 42)')
	parser.add_argument('--num-epochs', type=int, default=None,
						help='sovrascrive --num-epochs del file sh per ogni prova')
	parser.add_argument('--finetune-epochs', type=int, default=None,
						help='sovrascrive --finetune-epochs del file sh per ogni prova')
	parser.add_argument('--no-finetune', action='store_true',
						help='disabilita il fine-tuning durante l ottimizzazione')
	args = parser.parse_args()
	try:
		seeds = [int(seed.strip()) for seed in args.seeds.split(',') if seed.strip()]
	except ValueError as error:
		parser.error(f'--seeds non valido: {error}')
	if not seeds or any(seed < 0 for seed in seeds):
		parser.error('--seeds deve contenere almeno un intero >= 0, separato da virgole')
	if len(set(seeds)) != len(seeds):
		parser.error('--seeds non deve contenere duplicati')
	if args.n_trials < 1 or args.n_jobs < 1 or args.trial_timeout < 1 or args.poll_interval <= 0:
		parser.error('--n-trials, --n-jobs e --trial-timeout devono essere >= 1; --poll-interval > 0')
	if args.num_epochs is not None and args.num_epochs < 1:
		parser.error('--num-epochs deve essere >= 1')
	if args.finetune_epochs is not None and args.finetune_epochs < 1:
		parser.error('--finetune-epochs deve essere >= 1')
	args.seeds = seeds
	return args


def suggest_parameters(trial: Any) -> dict[str, Any]:
	"""Definisce lo spazio di ricerca CNN e della testa MLP."""
	return {
		'hidden_size': trial.suggest_categorical('hidden_size', [32, 64, 128]),
		'num_layers': trial.suggest_int('num_layers', 1, 3),
		'kernel_size': trial.suggest_categorical('kernel_size', [3, 5, 7, 9]),
		'mlp_layers': trial.suggest_int('mlp_layers', 1, 3),
		'dropout': trial.suggest_float('dropout', 0.1, 0.5, step=0.1),
		'batch_size': trial.suggest_categorical('batch_size', [64, 128, 256]),
		'learning_rate': trial.suggest_categorical(
			'learning_rate', [1e-4, 5e-4, 1e-3, 2e-3, 3e-3]
		),
		'weight_decay': trial.suggest_categorical(
			'weight_decay', [1e-6, 1e-5, 1e-4, 3e-4, 1e-3]
		),
		'gradient_clip_value': trial.suggest_categorical(
			'gradient_clip_value', [0.25, 0.5, 1.0]
		),
		'plateau_factor': trial.suggest_categorical(
			'plateau_factor', [0.3, 0.4, 0.5, 0.6]
		),
		'plateau_patience': trial.suggest_categorical(
			'plateau_patience', [10, 15, 20, 25, 30]
		),
		'finetune_max_learning_rate': trial.suggest_categorical(
			'finetune_max_learning_rate', [1e-5, 5e-5, 7e-5, 5e-4]
		),
	}


def parameter_arguments(parameters: dict[str, Any]) -> list[str]:
	"""Converte i parametri Optuna in argomenti per lo script Bash."""
	arguments = []
	for name, value in parameters.items():
		option = f'--{name.replace("_", "-")}'
		if isinstance(value, bool):
			arguments.append(option if value else f'--no-{name.replace("_", "-")}')
		else:
			arguments.extend([option, str(value)])
	return arguments


def wait_for_metrics(metrics_path: Path, log_path: Path, timeout: int, poll_interval: float) -> dict[str, Any]:
	"""Attende il completamento del training, riconoscendolo dalla presenza delle metriche."""
	deadline = time.monotonic() + timeout
	while time.monotonic() < deadline:
		if metrics_path.exists():
			with metrics_path.open() as metrics_file:
				return json.load(metrics_file)
		time.sleep(poll_interval)

	log_tail = ''
	if log_path.exists():
		log_tail = '\n'.join(log_path.read_text(errors='replace').splitlines()[-20:])
	raise TimeoutError(f'Timeout in attesa di {metrics_path}. Ultime righe del log:\n{log_tail}')


def save_trials_csv(study: Any, output_path: Path) -> None:
	"""Salva un riepilogo delle prove senza richiedere pandas."""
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
		raise SystemExit(f'Script Bash non trovato: {run_script}')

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
			print(f'\nAvvio trial {trial.number}', flush=True)
			print(
				f'Avvio run {run_number}/{len(args.seeds)}',
				flush=True,
			)
			subprocess.run(command, cwd=repo_dir, env=environment, check=True)
			metrics = wait_for_metrics(metrics_path, log_path, args.trial_timeout, args.poll_interval)
			if args.metric not in metrics:
				raise KeyError(f'Metrica {args.metric!r} assente in {metrics_path}')
			value = float(metrics[args.metric])
			if not value == value:
				raise ValueError(f'Metrica non valida: {args.metric}={value}')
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
	print(f'{args.metric} media: {best["metric_mean"]}')
	print(f'Score: {best["score"]}')
	print(f'Seed rete: {best["seeds"]}')
	print(f'Parametri: {best["params"]}')
	print(f'Risultati: {output_root}')


if __name__ == '__main__':
	main()
