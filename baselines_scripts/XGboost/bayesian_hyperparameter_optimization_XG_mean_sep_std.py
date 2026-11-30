#!/usr/bin/env python3
"""Ottimizzazione bayesiana degli iperparametri del regressore XGBoost."""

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
		description='Ottimizza XGBoost lanciando il relativo script Bash.'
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
	parser.add_argument('--run-script', default='run_trainXG_capacity_tot_sep_std_del.sh',
						help='script Bash XGBoost da lanciare')
	parser.add_argument('--output-root', default='Output/bayesian_optimization_XGBoost',
						help='cartella per prove e risultati (default: Output/bayesian_optimization)')
	parser.add_argument('--study-name', default='xgboost_capacity',
						help='nome dello studio Optuna')
	parser.add_argument('--storage', default=None,
						help='storage Optuna, ad esempio sqlite:///Output/optimization.db')
	parser.add_argument('--sampler-seed', type=int, default=42,
						help='seed del sampler TPE (default: 42)')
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
	args.seeds = seeds
	return args


def suggest_parameters(trial: Any) -> dict[str, Any]:
	"""Definisce lo spazio di ricerca degli iperparametri XGBoost."""
	return {
		'n_estimators': trial.suggest_categorical('n_estimators', [100, 300, 500]),
		'max_depth': trial.suggest_int('max_depth', 3, 7),
		'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, step=0.02),
		'subsample': trial.suggest_float('subsample', 0.6, 1.0, step=0.1),
		'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0, step=0.1),
		'min_child_weight': trial.suggest_float('min_child_weight', 1.0, 10.0, step=0.5),
		'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, step=0.1),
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
