import json
import argparse
import random
import numpy as np
import torch
import time
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple, Dict


class CNNCapacityModel(nn.Module):
	"""Modello CNN 1D con testa MLP configurabile."""
	def __init__(
		self,
		seq_features: int,
		global_features: int,
		hidden_size: int = 128,
		num_layers: int = 2,
		mlp_layers: int = 2,
		dropout: float = 0.2,
		kernel_size: int = 3,
	):
		super().__init__()
		
		# La CNN elabora SOLO le feature sequenziali; i canali sono le feature EIS.
		conv_layers = []
		in_channels = seq_features
		for _ in range(num_layers):
			conv_layers.extend([
				nn.Conv1d(in_channels, hidden_size, kernel_size, padding=kernel_size // 2),
				nn.BatchNorm1d(hidden_size),
				nn.ReLU(),
			])
			in_channels = hidden_size
		self.conv = nn.Sequential(*conv_layers)
		
		# La testa MLP prende l'output del pooling globale e le feature globali.
		head_layers = []
		input_size = hidden_size + global_features
		for layer_index in range(mlp_layers):
			layer_size = max(1, hidden_size // (2 ** layer_index))
			head_layers.extend([
				nn.Linear(input_size, layer_size),
				nn.ReLU(),
				nn.Dropout(dropout),
			])
			input_size = layer_size
		head_layers.append(nn.Linear(input_size, 1))
		self.head = nn.Sequential(*head_layers)
	
	def forward(self, seq_x, glob_x):
		# seq_x: [batch, seq_len, seq_features]
		# glob_x: [batch, global_features]
		
		# Conv1d richiede [batch, canali, seq_len]
		conv_out = self.conv(seq_x.transpose(1, 2))  # [batch, hidden_size, seq_len]
		
		# Global average pooling sulla sequenza
		pooled = conv_out.mean(dim=2)  # [batch, hidden_size]
		
		# Concatena con feature globali
		if glob_x is not None and glob_x.size(1) > 0:
			x = torch.cat([pooled, glob_x], dim=1)
		else:
			x = pooled
		
		# Predizione capacità
		x = self.head(x)  # [batch, 1]
		
		return x


def set_seed(seed: int) -> None:
	"""Imposta i generatori casuali per rendere riproducibile l'esperimento."""
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = False


class EISDataset(Dataset):
	"""Dataset per dati EIS e capacità per CNN.
	Le feature globali (temp, SOC e ciclo di carica) vengono fornite separatamente
	per essere concatenate dopo il pooling della CNN, senza essere ripetute.
	La selezione delle colonne (no_freq) e dei timestep (del_freq_indices) avviene
	internamente dopo che i dati sono stati normalizzati.
	"""
	def __init__(
		self,
		eis_features: np.ndarray,
		capacities: np.ndarray,
		global_features: np.ndarray = None,
		no_freq: bool = False,
		del_freq_indices: List[int] = None,
	):
		features = eis_features  # shape: [n, seq_len, 3] (freq, real, imag)
		
		# Elimina i timestep specificati per posizione
		if del_freq_indices is not None:
			features = np.delete(features, del_freq_indices, axis=1)
		
		# Rimuovi la colonna frequenza (colonna 0) se richiesto
		if no_freq:
			features = features[:, :, 1:]  # mantieni solo real (1) e imag (2)
		
		self.eis_features = torch.FloatTensor(features)
		self.global_features = torch.FloatTensor(global_features) if global_features is not None else torch.zeros((len(features), 0))
		self.capacities = torch.FloatTensor(capacities).unsqueeze(1)
	
	def __len__(self):
		return len(self.eis_features)
	
	def __getitem__(self, idx):
		return (self.eis_features[idx], self.global_features[idx]), self.capacities[idx]


def extract_eis_and_capacity_data(
	json_path: str,
	use_compensated_re_im: bool = False,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], List[Dict]]:
	"""
	Estrae dati EIS e capacità dal JSON (pre-splittato).
	Crea un campione per ogni singolo spettro EIS.
	Input: (freq_Hz, z_amp_mOhm, z_ph_deg, temperatura, soc), con selezione delle
	feature sequenziali tramite gli argomenti include_*.
	Output: capacity_total con ch_dch_id=5 (discharge)
	Ritorna anche i metadati per identificare ogni sequenza
	"""
	eis_data = []
	eis_missing_masks = []
	capacity_data = []
	metadata = []
	
	with open(json_path, 'r') as f:
		data = json.load(f)
	
	sample_count = 0
	skip_count = 0
	
	for par_entry in data:
		par_id = par_entry.get('par_id')
		
		for bat_entry in par_entry.get('data', []):
			bat_id = bat_entry.get('bat_id')
			
			for check_entry in bat_entry.get('data', []):
				check_id = check_entry.get('check_id')
				
				# Trova capacity_total per ch_dch_id=5 (discharge)
				target_capacity = None
				for cap_data in check_entry.get('data_cap', []):
					if cap_data.get('ch_dch_id') == 5:
						target_capacity = cap_data.get('capacity_total')
						break
				
				if target_capacity is None:
					skip_count += 1
					continue
				
				# Estrai ogni singolo spettro EIS come campione separato
				cyc_idx = 0
				for cyc in check_entry.get('data_eis', []):
					for soc_entry in cyc.get('data', []):
						soc_nom = soc_entry.get('soc_nom', 0)
						
						for eis in soc_entry.get('data', []):
							# Estrai temperatura
							temp = eis.get('t_avg_degC', 0)
							if temp is None:
								temp = 0
							
							# Le feature EIS selezionate vengono mantenute in quest'ordine.
							feature_names = ['frequency', 'real', 'imag']
							# Temp, SOC e ciclo restano feature globali e vengono aggiunte una sola volta.
							none_count = 0	
							freq_points = []
							missing_points = []
							for fp in eis.get('data', [])[:]:
								freq = fp.get('freq_Hz')
								z_re = fp.get('z_re_comp_mOhm')
								z_im = fp.get('z_im_comp_mOhm')
								z_amp = fp.get('z_amp_mOhm')
								z_ph = fp.get('z_ph_deg')
								
								missing_value = freq is None

								freq = 0 if freq is None else freq
        
								if use_compensated_re_im:
									z_real = 0 if z_re is None else z_re
									z_imag = 0 if z_im is None else z_im
									missing_components = [
										missing_value, z_re is None, z_im is None,
									]
									missing_value = any(missing_components)
								else:
									if z_amp is None or z_ph is None:
										z_real = z_imag = 0
										missing_components = [missing_value, True, True]
									else:
										z_ph_rad = np.radians(z_ph)
										z_real = z_amp * np.cos(z_ph_rad)
										z_imag = z_amp * np.sin(z_ph_rad)
										missing_components = [missing_value, False, False]
									missing_value = any(missing_components)
								if missing_value:
									none_count += 1
								freq_points.append([freq, z_real, z_imag])
								missing_points.append(missing_components)
							if none_count > 10:
								continue
							if freq_points:
								spectrum = np.array(freq_points)
								spectrum = np.nan_to_num(spectrum)
								
								eis_data.append(spectrum)
								eis_missing_masks.append(np.array(missing_points, dtype=bool))
								capacity_data.append(target_capacity)
								metadata.append({
									'par_id': par_id,
									'bat_id': bat_id,
									'check_id': check_id,
									'cyc_charged': cyc_idx,
									'soc': float(soc_nom),
									'temp': float(temp),
									'seq_len': len(spectrum)
								})
								sample_count += 1
					cyc_idx += 1
	
	print(f"  Campioni estratti (singoli EIS): {sample_count}, Checkup saltati: {skip_count}")
	
	return eis_data, eis_missing_masks, capacity_data, metadata


def pad_sequences(sequences: List[np.ndarray], metadata: List[Dict] = None, max_len: int = None) -> np.ndarray:
	"""Padda le sequenze EIS a lunghezza fissa"""
	if max_len is None:
		max_len = max(len(seq) for seq in sequences)
	
	# Conta sequenze che necessitano di padding
	padded_indices = [i for i, seq in enumerate(sequences) if len(seq) < max_len]
	
	print(f"  Sequenze con padding aggiunto: {len(padded_indices)}/{len(sequences)}")
	
	if metadata and padded_indices:
		print(f"\n  Sequenze con padding (par_id, bat_id, check_id, cyc, soc, seq_len → {max_len}):")
		for idx in padded_indices[:20]:  # Mostra prime 20
			m = metadata[idx]
			print(f"    {m['par_id']}, {m['bat_id']}, {m['check_id']}, {m['cyc_charged']}, {m['soc']} : {m['seq_len']} → {max_len}")
		if len(padded_indices) > 20:
			print(f"    ... e altri {len(padded_indices) - 20}")
	
	padded = np.zeros((len(sequences), max_len, sequences[0].shape[1]))
	for i, seq in enumerate(sequences):
		padded[i, :len(seq), :] = seq
	
	return padded


def pad_missing_masks(masks: List[np.ndarray], max_len: int) -> np.ndarray:
	"""Allinea le maschere dei valori mancanti alla lunghezza padded degli spettri."""
	padded = np.ones((len(masks), max_len, masks[0].shape[1]), dtype=bool)
	for index, mask in enumerate(masks):
		padded[index, :len(mask), :] = mask
	return padded


def save_standardized_spectra(
	train_eis_norm: np.ndarray,
	train_missing_masks: np.ndarray,
	train_meta: List[Dict],
	output_dir: str,
) -> None:
	"""Salva i plot dei primi due spettri EIS dopo la standardizzazione."""
	standardized_spectra_dir = Path(output_dir) / 'standardized_spectra'
	standardized_spectra_dir.mkdir(exist_ok=True)
	saved_count = 0

	for spectrum_index in range(min(2, len(train_eis_norm))):
		sequence_length = train_meta[spectrum_index]['seq_len']
		real_index = 1
		standardized_spectrum = train_eis_norm[spectrum_index, :sequence_length][:, [real_index, real_index + 1]]
		missing_spectrum = train_missing_masks[spectrum_index, :sequence_length][:, [real_index, real_index + 1]]
		valid_points = ~missing_spectrum.any(axis=1)
		standardized_spectrum = standardized_spectrum[valid_points]
		print(f'  Spettro {spectrum_index + 1}: {len(standardized_spectrum)} punti validi su {sequence_length}')
		if len(standardized_spectrum) == 0:
			continue

		fig, ax = plt.subplots(figsize=(6, 6))
		ax.plot(standardized_spectrum[:, 0], standardized_spectrum[:, 1], '-', linewidth=1)
		ax.scatter(standardized_spectrum[:, 0], standardized_spectrum[:, 1], s=18, zorder=2)
		ax.set_xlabel('Z real standardizzato')
		ax.set_ylabel('-Z imag standardizzato')
		ax.set_title(f'Diagramma di Nyquist standardizzato {spectrum_index + 1}')
		ax.margins(0.05)
		ax.grid(True, alpha=0.3)
		ax.set_aspect('equal')
		fig.tight_layout()
		fig.savefig(standardized_spectra_dir / f'nyquist_spectrum_{spectrum_index + 1}.png', dpi=150)
		plt.close(fig)
		saved_count += 1

	print(f"Salvati {saved_count} plot di spettri standardizzati in {standardized_spectra_dir}")


def print_data_percentile_summary(
	train_eis_norm: np.ndarray,
	val_eis_norm: np.ndarray,
	test_eis_norm: np.ndarray,
	train_global_norm: np.ndarray,
	val_global_norm: np.ndarray,
	test_global_norm: np.ndarray,
	train_cap_norm: np.ndarray,
	val_cap_norm: np.ndarray,
	test_cap_norm: np.ndarray,
	train_cap_array: np.ndarray,
	val_cap_array: np.ndarray,
	test_cap_array: np.ndarray,
) -> None:
	"""Stampa i percentili dei dati scalati e delle capacità nella scala reale."""
	def percentile_summary(values):
		percentiles = np.percentile(values, [1, 25, 50, 75, 99])
		return (
			f"min={values.min():.4f}, max={values.max():.4f}, "
			f"P1={percentiles[0]:.4f}, P25={percentiles[1]:.4f}, "
			f"P50={percentiles[2]:.4f}, P75={percentiles[3]:.4f}, "
			f"P99={percentiles[4]:.4f}"
		)

	for split, eis_norm, global_norm, cap_norm in [
		("Train", train_eis_norm, train_global_norm, train_cap_norm),
		("Validation", val_eis_norm, val_global_norm, val_cap_norm),
		("Test", test_eis_norm, test_global_norm, test_cap_norm),
	]:
		print(f"\n  {split} dati scalati:")
		print(f"    EIS:      {percentile_summary(eis_norm)}")
		if global_norm is not None:
			print(f"    Globali:  {percentile_summary(global_norm)}")
		print(f"    Capacità: {percentile_summary(cap_norm)}")

	print("\nPercentili capacità nella scala reale [Ah]:")
	for split, capacities in [
		("Train", train_cap_array),
		("Validation", val_cap_array),
		("Test", test_cap_array),
	]:
		print(f"  {split}: {percentile_summary(capacities)}")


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
	"""Allena per un'epoca"""
	model.train()
	total_loss = 0
	batch_count = 0
	
	for (eis_batch, glob_batch), cap_batch in train_loader:
		eis_batch = eis_batch.to(device)
		glob_batch = glob_batch.to(device)
		cap_batch = cap_batch.to(device)
		
		optimizer.zero_grad()
		predictions = model(eis_batch, glob_batch)
		
		# Loss con smoothing per stabilità
		loss = criterion(predictions, cap_batch)
		
		# Verifica per NaN/Inf
		if torch.isnan(loss) or torch.isinf(loss):
			print(f"    Batch {batch_count}: Loss invalido ({loss}), skipping...")
			continue
		
		loss.backward()
		
		# Gradient clipping più aggressivo
		grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_value)
		
		# Se gradient è troppo grande, non aggiornare
		if grad_norm > gradient_skip_threshold:
			print(f"    Batch {batch_count}: Gradient norm troppo alto ({grad_norm:.2f}), skipping...")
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
	"""Valida il modello e calcola RMSE"""
	model.eval()
	total_loss = 0
	predictions_list = []
	targets_list = []
	
	with torch.no_grad():
		for (eis_batch, glob_batch), cap_batch in val_loader:
			eis_batch = eis_batch.to(device)
			glob_batch = glob_batch.to(device)
			cap_batch = cap_batch.to(device)
			
			predictions = model(eis_batch, glob_batch)
			loss = criterion(predictions, cap_batch)
			total_loss += loss.item()
			
			predictions_list.append(predictions.cpu().numpy())
			targets_list.append(cap_batch.cpu().numpy())
	
	preds = np.concatenate(predictions_list)
	targets = np.concatenate(targets_list)
	
	# Calcola RMSE (normalizzato)
	rmse_norm = np.sqrt(np.mean((preds - targets) ** 2))
	
	# Calcola RMSE reale se scaler è fornito
	if scaler is not None:
		preds_denorm = scaler.inverse_transform(preds)
		targets_denorm = scaler.inverse_transform(targets)
		rmse_real = np.sqrt(np.mean((preds_denorm - targets_denorm) ** 2))
		mean_capacity = np.mean(targets_denorm)
	else:
		rmse_real = rmse_norm
	
	return total_loss / len(val_loader), preds, targets, rmse_real


def analyze_model(model: torch.nn.Module, dummy_input: torch.Tensor = None) -> dict:
	"""Analizza un modello PyTorch mostrando parametri, dtypes, dimensione e FLOPs.

	Args:
		model: Il modello PyTorch da analizzare.
		dummy_input: Input di prova con la forma usata nell'inferenza (es.
			torch.randn(1, 3, 224, 224)).
	"""
	# 1. Numero di Parametri
	total_params = sum(p.numel() for p in model.parameters())
	trainable_params = sum(
		p.numel() for p in model.parameters() if p.requires_grad
	)
	non_trainable_params = total_params - trainable_params

	# 2. Tipi di dati (dtypes) presenti nel modello
	param_dtypes = {p.dtype for p in model.parameters()}
	buffer_dtypes = {b.dtype for b in model.buffers()}
	all_dtypes = param_dtypes.union(buffer_dtypes)
	dtypes_str = ", ".join([str(dt).replace("torch.", "") for dt in all_dtypes])

	# 3. Dimensione del Modello (Pesi + Buffer)
	param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
	buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
	total_bytes = param_bytes + buffer_bytes
	size_kb = total_bytes / 1024

	# 4. Calcolo FLOPs (usando il contatore nativo di PyTorch 2.x)
	flops_str = "N/A (Passa 'dummy_input' per calcolarli)"
	kflops = None

	if dummy_input is not None:
		try:
			from torch.utils.flop_counter import FlopCounterMode

			device = next(model.parameters()).device
			if isinstance(dummy_input, (tuple, list)):
				dummy_input = tuple(input_tensor.to(device) for input_tensor in dummy_input)
			else:
				dummy_input = dummy_input.to(device)

			# Usa il profiler nativo di PyTorch per contare i FLOPs
			flop_counter = FlopCounterMode(display=False)
			model_eval = model.eval()

			with flop_counter:
				# Se l'input è una tupla/lista di argomenti
				if isinstance(dummy_input, (tuple, list)):
					_ = model_eval(*dummy_input)
				else:
					_ = model_eval(dummy_input)

			total_flops = flop_counter.get_total_flops()
			flops_k = total_flops / 1e3
			kflops = flops_k
			flops_str = f"{flops_k:.2f} K FLOPs ({total_flops:,} FLOPs)"
		except Exception as e:
			flops_str = f"Non disponibile ({e})"

	# Stampa formattata
	print("=" * 55)
	print("           SOMMARIO METRICHE DEL MODELLO          ")
	print("=" * 55)
	print(f"• Parametri Totali:       {total_params:,} ({total_params/1e3:.2f} K)")
	print(
		f"• Parametri Addestrabili: {trainable_params:,}"
		f" ({trainable_params/1e3:.2f} K)"
	)
	print(
		f"• Parametri Fissi (Freezed): {non_trainable_params:,}"
		f" ({non_trainable_params/1e3:.2f} K)"
	)
	print(f"• Tipi di dati (dtypes):  {dtypes_str}")
	print(f"• Dimensione Pesi:        {size_kb:.2f} KB")
	print(f"• FLOPs (Inference):      {flops_str}")
	print("=" * 55)

	return {
		"total_params": total_params,
		"trainable_params": trainable_params,
		"size_kb": size_kb,
		"kflops": kflops,
		"dtypes": list(all_dtypes),
	}


def main():
	parser = argparse.ArgumentParser(description='Addestra CNN sulla capacità da dati EIS.')
	parser.add_argument('--seed', type=int, default=42,
						help='seed per inizializzazione, shuffle e generatori casuali (default: 42)')
	parser.add_argument('--del-freq-indices', default=None,
						help='indici 0-based dei punti di frequenza (timestep) da eliminare dallo spettro, separati da virgola (es. 0,1,2 per rimuovere i primi 3 punti)')
	parser.add_argument('--del-global', default=None,
						help='feature globali da eliminare, separate da virgola tra: temp, soc, cyc (es. cyc)')
	parser.add_argument('--no-freq', action=argparse.BooleanOptionalAction, default=False,
						help='esclude la colonna frequenza dall input CNN, mantenendo solo parte reale e immaginaria (default: disattivato)')
	parser.add_argument('--use-compensated-re-im', action=argparse.BooleanOptionalAction, default=False,
						help='usa z_re_comp_mOhm e z_im_comp_mOhm invece di calcolare real/imag da ampiezza e fase')
	parser.add_argument('--test-mode', action=argparse.BooleanOptionalAction, default=False,
						help='esegui solo caricamento/preprocessing dati (default: disattivato)')
	parser.add_argument('--finetune', action=argparse.BooleanOptionalAction, default=True,
						help='esegui il fine-tuning dopo il training principale (default: attivato)')
	parser.add_argument('--num-epochs', type=int, default=200,
						help='numero di epoche del training principale (default: 200)')
	parser.add_argument('--finetune-epochs', type=int, default=50,
						help='numero di epoche del fine-tuning (default: 50)')
	parser.add_argument('--patience', type=int, default=50,
						help='epoche senza miglioramenti prima dell early stopping (default: 50)')
	parser.add_argument('--hidden-size', type=int, default=128,
						help='numero di canali dei layer convoluzionali (default: 128)')
	parser.add_argument('--num-layers', type=int, default=2,
						help='numero di layer convoluzionali (default: 2)')
	parser.add_argument('--kernel-size', type=int, default=3,
						help='dimensione del kernel convoluzionale, dispari (default: 3)')
	parser.add_argument('--mlp-layers', type=int, default=2,
						help='numero di layer nascosti nella testa MLP; 0 = solo output lineare (default: 2)')
	parser.add_argument('--dropout', type=float, default=0.2,
						help='dropout della testa MLP (default: 0.2)')
	parser.add_argument('--batch-size', type=int, default=128,
						help='dimensione dei batch (default: 128)')
	parser.add_argument('--learning-rate', type=float, default=1e-3,
						help='learning rate del training principale (default: 0.001)')
	parser.add_argument('--weight-decay', type=float, default=1e-4,
						help='weight decay degli ottimizzatori (default: 0.0001)')
	parser.add_argument('--adam-beta1', type=float, default=0.9,
						help='primo beta di AdamW (default: 0.9)')
	parser.add_argument('--adam-beta2', type=float, default=0.999,
						help='secondo beta di AdamW (default: 0.999)')
	parser.add_argument('--gradient-clip-value', type=float, default=0.5,
						help='valore di clipping della norma del gradiente (default: 0.5)')
	parser.add_argument('--gradient-skip-threshold', type=float, default=100.0,
						help='norma oltre la quale saltare il batch (default: 100.0)')
	parser.add_argument('--plateau-factor', type=float, default=0.5,
						help='fattore del ReduceLROnPlateau (default: 0.5)')
	parser.add_argument('--plateau-patience', type=int, default=15,
						help='patience del ReduceLROnPlateau (default: 15)')
	parser.add_argument('--min-learning-rate', type=float, default=1e-6,
						help='learning rate minimo del ReduceLROnPlateau (default: 1e-6)')
	parser.add_argument('--finetune-max-learning-rate', type=float, default=7e-5,
						help='learning rate massimo del OneCycleLR (default: 7e-5)')
	parser.add_argument('--finetune-pct-start', type=float, default=0.1,
						help='frazione iniziale del OneCycleLR (default: 0.1)')
	parser.add_argument('--finetune-div-factor', type=float, default=10.0,
						help='div factor del OneCycleLR (default: 10.0)')
	parser.add_argument('--finetune-final-div-factor', type=float, default=100.0,
						help='final div factor del OneCycleLR (default: 100.0)')
	parser.add_argument('--output-dir', default=None,
						help='cartella risultati (default: cartella esistente dello script)')
	args = parser.parse_args()
	if args.seed < 0:
		parser.error('--seed deve essere >= 0')
	set_seed(args.seed)
	if (
		args.num_epochs < 1 or args.finetune_epochs < 1 or args.patience < 1
		or args.hidden_size < 1 or args.num_layers < 1 or args.mlp_layers < 0
		or args.kernel_size < 1 or args.kernel_size % 2 == 0
		or args.batch_size < 1
		or not 0 <= args.dropout < 1
		or args.learning_rate <= 0 or args.weight_decay < 0
		or not 0 <= args.adam_beta1 < 1 or not 0 <= args.adam_beta2 < 1
		or args.gradient_clip_value <= 0 or args.gradient_skip_threshold <= 0
		or not 0 < args.plateau_factor < 1 or args.plateau_patience < 1
		or args.min_learning_rate <= 0
		or args.finetune_max_learning_rate <= 0 or not 0 < args.finetune_pct_start < 1
		or args.finetune_div_factor <= 0 or args.finetune_final_div_factor <= 0
	):
		parser.error('parametri di training/rete non validi: controllare i valori positivi e i limiti indicati')
	try:
		del_freq_indices = None if args.del_freq_indices is None else [
			int(index.strip()) for index in args.del_freq_indices.split(',') if index.strip()
		]
	except ValueError as error:
		parser.error(f'--del-freq-indices non valido: {error}')
	if del_freq_indices is not None and (not del_freq_indices or any(index < 0 for index in del_freq_indices)):
		parser.error('--del-freq-indices deve contenere indici interi >= 0')
	if del_freq_indices is not None and len(set(del_freq_indices)) != len(del_freq_indices):
		parser.error('--del-freq-indices non deve contenere duplicati')

	TEST_MODE = args.test_mode
	FINETUNE = args.finetune
 
	# Configurazione
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	print(f"Device: {device}")
	
	# Percorsi dataset
	train_json_path = '../../dataset/train_dataset20.json'
	val_json_path = '../../dataset/valid_dataset20.json'
	test_json_path = '../../dataset/test_dataset20.json'
	output_dir = args.output_dir or 'Output/defaultOutput'
	Path(output_dir).mkdir(exist_ok=True)
	print('Feature input EIS: frequency, real, imag')
	if args.del_global:
		print(f'  -> feature globali eliminate: {args.del_global} (--del-global)')
	if args.no_freq:
		print('  -> frequenza esclusa dall input (--no-freq attivo)')
	if del_freq_indices:
		print(f'  -> timestep eliminati: {del_freq_indices} (--del-freq-indices)')
	
	# Estrai dati dai dataset pre-splittati
	print("\nEstraendo dati da train_dataset.json...")
	extraction_args = {'use_compensated_re_im': args.use_compensated_re_im}
	train_eis, train_missing, train_cap, train_meta = extract_eis_and_capacity_data(train_json_path, **extraction_args)
	
	print("Estraendo dati da valid_dataset.json...")
	val_eis, val_missing, val_cap, val_meta = extract_eis_and_capacity_data(val_json_path, **extraction_args)
	
	print("Estraendo dati da test_dataset.json...")
	test_eis, test_missing, test_cap, test_meta = extract_eis_and_capacity_data(test_json_path, **extraction_args)
	
	if len(train_eis) == 0 or len(val_eis) == 0 or len(test_eis) == 0:
		print("Errore: nessun dato trovato!")
		return
	
	print(f"\nDati estratti:")
	print(f"  Train: {len(train_eis)} campioni")
	print(f"  Val: {len(val_eis)} campioni")
	print(f"  Test: {len(test_eis)} campioni")
	
	# Padda le sequenze
	print("\nPaddando sequenze...")
	max_len = max(
		max(len(e) for e in train_eis),
		max(len(e) for e in val_eis),
		max(len(e) for e in test_eis)
	)
	
	train_eis_padded = pad_sequences(train_eis, train_meta, max_len)
	val_eis_padded = pad_sequences(val_eis, val_meta, max_len)
	test_eis_padded = pad_sequences(test_eis, test_meta, max_len)
	train_missing_padded = pad_missing_masks(train_missing, max_len)
	val_missing_padded = pad_missing_masks(val_missing, max_len)
	test_missing_padded = pad_missing_masks(test_missing, max_len)
	
	# (nessuna modifica ai dati prima del padding: del_freq_indices e no_freq
	#  vengono applicati dentro EISDataset, dopo la normalizzazione)

	train_cap_array = np.array(train_cap)
	val_cap_array = np.array(val_cap)
	test_cap_array = np.array(test_cap)
	
	# Normalizzazione
	print("Normalizzando dati...")
	
	train_global = np.array([[m['temp'], m['soc'], m['cyc_charged']] for m in train_meta], dtype=np.float32)
	val_global = np.array([[m['temp'], m['soc'], m['cyc_charged']] for m in val_meta], dtype=np.float32)
	test_global = np.array([[m['temp'], m['soc'], m['cyc_charged']] for m in test_meta], dtype=np.float32)
	
	# Scaler EIS su train
	train_eis_flat = train_eis_padded.reshape(-1, train_eis_padded.shape[-1])
	train_missing_flat = train_missing_padded.reshape(-1, train_missing_padded.shape[-1])
	print(f"  EIS shape prima della normalizzazione: {train_eis_flat.shape}")
	if train_eis_padded.shape[-1] > 0:
		scaler_eis = StandardScaler()
		train_eis_for_scaler = train_eis_flat.astype(np.float64, copy=True)
		train_eis_for_scaler[train_missing_flat] = np.nan
		scaler_eis.fit(train_eis_for_scaler)

		def normalize_eis(eis_padded, missing_padded):
			eis_flat = eis_padded.reshape(-1, eis_padded.shape[-1])
			missing_flat = missing_padded.reshape(-1, missing_padded.shape[-1])
			normalized = scaler_eis.transform(eis_flat)
			normalized[missing_flat] = 0.0
			return normalized.reshape(eis_padded.shape)

		train_eis_norm = normalize_eis(train_eis_padded, train_missing_padded)
		val_eis_norm = normalize_eis(val_eis_padded, val_missing_padded)
		test_eis_norm = normalize_eis(test_eis_padded, test_missing_padded)
	else:
		train_eis_norm, val_eis_norm, test_eis_norm = train_eis_padded, val_eis_padded, test_eis_padded

	# Salva due spettri dopo la standardizzazione, escludendo il padding finale.
	save_standardized_spectra(
		train_eis_norm,
		train_missing_padded,
		train_meta,
		output_dir,
	)
	
	# Scaler per le feature globali selezionate.
	global_names = ['temp', 'soc', 'cyc']
	del_global = [g.strip() for g in args.del_global.split(',') if g.strip()] if args.del_global else []
	invalid = [g for g in del_global if g not in global_names]
	if invalid:
		raise ValueError(f'--del-global: valori non validi {invalid}, ammessi {global_names}')
	global_indices = [i for i, n in enumerate(global_names) if n not in del_global]
	if global_indices:
		train_global = train_global[:, global_indices]
		val_global = val_global[:, global_indices]
		test_global = test_global[:, global_indices]
		scaler_global = StandardScaler()
		train_global_norm = scaler_global.fit_transform(train_global)
		val_global_norm = scaler_global.transform(val_global)
		test_global_norm = scaler_global.transform(test_global)
	else:
		train_global_norm = val_global_norm = test_global_norm = None
	
	# Scaler capacità su train
	scaler_cap = StandardScaler()
	train_cap_norm = scaler_cap.fit_transform(train_cap_array.reshape(-1, 1)).squeeze()
	val_cap_norm = scaler_cap.transform(val_cap_array.reshape(-1, 1)).squeeze()
	test_cap_norm = scaler_cap.transform(test_cap_array.reshape(-1, 1)).squeeze()

	print("\nMin/max dati scalati:")
	print_data_percentile_summary(
		train_eis_norm,
		val_eis_norm,
		test_eis_norm,
		train_global_norm,
		val_global_norm,
		test_global_norm,
		train_cap_norm,
		val_cap_norm,
		test_cap_norm,
		train_cap_array,
		val_cap_array,
		test_cap_array,
	)
	
	# Rimuovi la colonna frequenza se richiesto (dopo la normalizzazione, prima del Dataset)
	if args.no_freq:
		print("  Colonna frequenza verra' rimossa dall'input CNN dentro EISDataset.")
	if del_freq_indices:
		print(f"  Timestep da eliminare dentro EISDataset: {del_freq_indices}")

	# Dataset e DataLoader: del_freq_indices e no_freq applicati internamente
	local_feature_count = train_eis_norm.shape[-1]  # sempre 3 (freq, real, imag) prima del Dataset
	seq_features_after = (local_feature_count - (1 if args.no_freq else 0))

	dataset_kwargs = dict(no_freq=args.no_freq, del_freq_indices=del_freq_indices)
	train_dataset = EISDataset(train_eis_norm, train_cap_norm, train_global_norm, **dataset_kwargs)
	val_dataset = EISDataset(val_eis_norm, val_cap_norm, val_global_norm, **dataset_kwargs)
	test_dataset = EISDataset(test_eis_norm, test_cap_norm, test_global_norm, **dataset_kwargs)
	
	train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
	val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
	test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
	
	# Modello CNN
	print(f"\nCreando modello CNN...")
	seq_features = seq_features_after
	glob_features_count = len(global_indices)
	
	model = CNNCapacityModel(
		seq_features=seq_features,
		global_features=glob_features_count,
		hidden_size=args.hidden_size,
		num_layers=args.num_layers,
		mlp_layers=args.mlp_layers,
		dropout=args.dropout,
		kernel_size=args.kernel_size,
	).to(device)
	print(model)
	print(
		f"Input dimension: CNN={seq_features} canali, kernel={args.kernel_size}, "
		f"MLP={args.mlp_layers} layer nascosti, "
		f"globali={glob_features_count}, dropout={args.dropout}"
	)
	
	# Numero di parametri
	total_params = sum(p.numel() for p in model.parameters())
	trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
	print(f"Parametri totali: {total_params:,}")
	print(f"Parametri trainabili: {trainable_params:,}")
 
	#model.load_state_dict(torch.load(f"{output_dir}/best_model.pth"))
	num_epochs = args.num_epochs
	
	# Loss function
	criterion = nn.MSELoss()
	
	# Questi verranno ridefiniti nel training loop per migliore convergenza
	optimizer = None
	scheduler = None
	print(f"Train batches: {len(train_loader)}")
	
	if not TEST_MODE:	
		
		print("\nAddestramento...")
		
		# Setup optimizer con learning rate piú conservativo
		optimizer = torch.optim.AdamW(
			model.parameters(),
			lr=args.learning_rate,
			weight_decay=args.weight_decay,
			betas=(args.adam_beta1, args.adam_beta2),
		)
		
		# Scheduler ReduceLROnPlateau
		scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
			optimizer,
			mode='min',
			factor=args.plateau_factor,
			patience=args.plateau_patience,
			#verbose=True,
			min_lr=args.min_learning_rate,
		)
		
		# Early stopping migliorato
		best_val_rmse = float('inf')
		patience = args.patience
		patience_counter = 0
		
		train_losses = []
		val_losses = []
		val_rmses = []
		
		for epoch in range(num_epochs):
			train_loss = train_epoch(
				model, train_loader, optimizer, criterion, device,
				gradient_clip_value=args.gradient_clip_value,
				gradient_skip_threshold=args.gradient_skip_threshold,
			)

			val_loss, _, _, val_rmse = validate(model, val_loader, criterion, device, scaler_cap)

			# Step dello scheduler
			scheduler.step(val_rmse)
			
			train_losses.append(train_loss)
			val_losses.append(val_loss)
			val_rmses.append(val_rmse)
			
			current_lr = optimizer.param_groups[0]['lr']
			
			print(f"Epoch {epoch+1}/{num_epochs} - LR: {current_lr:.2e} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, Val RMSE: {val_rmse:.4f}")
			
			# Salva ogni volta che migliora
			if val_rmse < best_val_rmse:
				best_val_rmse = val_rmse
				patience_counter = 0 
				print(f"   Nuovo miglior modello con Val RMSE: {best_val_rmse:.4f} Ah")
				torch.save(model.state_dict(), f"{output_dir}/best_model.pth")
				torch.save(optimizer.state_dict(), f"{output_dir}/best_optimizer.pth")
			else:
				patience_counter += 1
				
				if patience_counter >= patience:
					print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
					break
		
		if FINETUNE:
			# Fine-tuning con OneCycleLR
			print("\nAvvio fine-tuning per 50 epoche con OneCycleLR...")
			model.load_state_dict(torch.load(f"{output_dir}/best_model.pth"))
			
			fine_tune_epochs = args.finetune_epochs
			ft_optimizer = torch.optim.AdamW(
				model.parameters(),
				lr=args.finetune_max_learning_rate / args.finetune_div_factor,
				weight_decay=args.weight_decay,
				betas=(args.adam_beta1, args.adam_beta2),
			) # Max LR basso
   
			ft_scheduler = torch.optim.lr_scheduler.OneCycleLR(
				ft_optimizer, 
				max_lr=args.finetune_max_learning_rate,
				epochs=fine_tune_epochs, 
				steps_per_epoch=len(train_loader),
				pct_start=args.finetune_pct_start,
				div_factor=args.finetune_div_factor,
				final_div_factor=args.finetune_final_div_factor,
			)
			
			for epoch in range(fine_tune_epochs):
				train_loss = train_epoch(
					model, train_loader, ft_optimizer, criterion, device, ft_scheduler,
					gradient_clip_value=args.gradient_clip_value,
					gradient_skip_threshold=args.gradient_skip_threshold,
				)
				val_loss, _, _, val_rmse = validate(model, val_loader, criterion, device, scaler_cap)
				
				train_losses.append(train_loss)
				val_losses.append(val_loss)
				
				current_lr = ft_optimizer.param_groups[0]['lr']
				
				print(f"Fine-tune Epoch {epoch+1}/{fine_tune_epochs} - LR: {current_lr:.2e} - Train Loss: {train_loss:.6f}, Val RMSE: {val_rmse:.4f} Ah")
				
				if val_rmse < best_val_rmse:
					best_val_rmse = val_rmse
					print(f"   Nuovo miglior modello durante fine-tuning: {best_val_rmse:.4f} Ah")
					torch.save(model.state_dict(), f"{output_dir}/best_model.pth")
     
		# Plot loss curve
		plt.figure(figsize=(10, 5))
		plt.plot(train_losses, label='Train Loss')
		plt.plot(val_losses, label='Val Loss')
		plt.xlabel('Epoch')
		plt.ylabel('Loss (RMSE)')
		plt.title('Training History')
		plt.legend()
		plt.grid(True, alpha=0.3)
		plt.savefig(f"{output_dir}/training_history.png", dpi=150)
		plt.close()

			
    ## FASE DI VALIDAZIONE
	
	# Carica miglior modello e testa
	print("\nValutazione su test set...")
	model.load_state_dict(torch.load(f"{output_dir}/best_model.pth"))
	analyze_model(
		model,
		(
			torch.randn(1, test_dataset.eis_features.shape[1], seq_features, device=device),
			torch.randn(1, glob_features_count, device=device),
		),
	)
 
	train_loss, train_pred, train_target, _ = validate(model, train_loader, criterion, device, scaler_cap)
	val_loss, val_pred, val_target, _ = validate(model, val_loader, criterion, device, scaler_cap)

	# Calcolo del tempo totale dei forward sul test set.
	model.eval()
	infer_time = 0.0
	with torch.no_grad():
		for (eis_batch, glob_batch), _ in test_loader:
			eis_batch = eis_batch.to(device)
			glob_batch = glob_batch.to(device)
			if device.type == 'cuda':
				torch.cuda.synchronize()
			start_time = time.perf_counter()
			_ = model(eis_batch, glob_batch)
			if device.type == 'cuda':
				torch.cuda.synchronize()
			infer_time += time.perf_counter() - start_time
	infer_batch_time = infer_time / len(test_loader)
	

	test_loss, test_pred, test_target, _ = validate(model, test_loader, criterion, device, scaler_cap)

	# Denormalizza
	test_pred_denorm = scaler_cap.inverse_transform(test_pred)
	test_target_denorm = scaler_cap.inverse_transform(test_target)
	train_pred_denorm = scaler_cap.inverse_transform(train_pred)
	train_target_denorm = scaler_cap.inverse_transform(train_target)
	val_pred_denorm = scaler_cap.inverse_transform(val_pred)
	val_target_denorm = scaler_cap.inverse_transform(val_target)
 
	# Metriche train
	train_mse = np.mean((train_pred_denorm - train_target_denorm) ** 2)
	train_mae = np.mean(np.abs(train_pred_denorm - train_target_denorm))
	train_rmse = np.sqrt(train_mse)
 
	print(f"Train Loss: {train_loss:.6f}")
	print(f"Train RMSE: {train_rmse:.6f} Ah")
	print(f"Train MAE: {train_mae:.6f}")
 
	# Metriche validation
	val_mse = np.mean((val_pred_denorm - val_target_denorm) ** 2)
	val_mae = np.mean(np.abs(val_pred_denorm - val_target_denorm))
	val_rmse = np.sqrt(val_mse)
 
	print(f"Validation Loss: {val_loss:.6f}")
	print(f"Validation RMSE: {val_rmse:.6f} Ah")
	print(f"Validation MAE: {val_mae:.6f}")
	
	# Metriche test
	test_mse = np.mean((test_pred_denorm - test_target_denorm) ** 2)
	test_mae = np.mean(np.abs(test_pred_denorm - test_target_denorm))
	test_rmse = np.sqrt(test_mse)

	print(f"Test Loss: {test_loss:.6f}")
	print(f"Test RMSE: {test_rmse:.6f} Ah")
	print(f"Test MAE: {test_mae:.6f}")
	print(f"Test batch infer_time: {infer_batch_time:.4f} s")

	# Salva metriche
	metrics = {
		'seed': args.seed,
		'test_loss': float(test_loss),
		'test_rmse': float(test_rmse),
		'test_mae': float(test_mae),
		'test_batch_infer_time': float(infer_batch_time),
		'val_loss': float(val_loss),
		'val_rmse': float(val_rmse),
		'val_mae': float(val_mae),
		'train_loss': float(train_loss),
		'train_rmse': float(train_rmse),
		'train_mae': float(train_mae),
		'num_train_samples': len(train_eis),
		'num_val_samples': len(val_eis),
		'num_test_samples': len(test_eis),
		'max_sequence_length': int(max_len)
	}

	with open(f"{output_dir}/metrics.json", 'w') as f:
		json.dump(metrics, f, indent=2)
  
	
	# Plot predizioni vs target (formattato per paper)
	cm2inch = lambda x: x / 2.54
	figsize_cm_w = 8.4
	figsize_cm_h = 6.0
	fig_width = cm2inch(figsize_cm_w)
	fig_height = cm2inch(figsize_cm_h)
	
	# Font sizes per paper
	title_fs = 8
	label_fs = 9
	ticks_fs = 7
	
	fig, ax = plt.subplots(figsize=(fig_width, fig_height))
	ax.scatter(test_target_denorm, test_pred_denorm, alpha=0.6, s=20)
	ax.plot([test_target_denorm.min(), test_target_denorm.max()],
	        [test_target_denorm.min(), test_target_denorm.max()], 'r--', lw=1.5)
	ax.set_xlabel('Ground Truth Capacity [Ah]', fontsize=label_fs)
	ax.set_ylabel('Predicted Capacity [Ah]', fontsize=label_fs)
	ax.set_ylim(1, None)
	#ax.set_title(f'TEST - Predictions vs Target\n(RMSE: {test_rmse:.4f} Ah, MAE: {test_mae:.4f} Ah)', fontsize=title_fs)
	ax.tick_params(axis='both', labelsize=ticks_fs)
	ax.grid(True, alpha=0.3)
	
	fig.tight_layout()
	fig.savefig(f"{output_dir}/predictions.png", dpi=300, bbox_inches='tight', pad_inches=0.02)
	fig.savefig(f"{output_dir}/predictions.pdf", bbox_inches='tight', pad_inches=0.02)
	plt.close()
	
	print(f"\nRisultati salvati in {output_dir}/")


if __name__ == "__main__":
	main()
