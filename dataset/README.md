# KIT Dataset Structure

The three files [`train_dataset20.json`](train_dataset20.json), [`valid_dataset20.json`](valid_dataset20.json), and [`test_dataset20.json`](test_dataset20.json) are the available dataset splits for training, validation, and testing neural networks. They share the structure described below and illustrated in the diagram.


![KIT dataset JSON structure diagram](json_scheme_diagram.png)

The data is organized into nested levels:

```text
JSON file: array of experimental configurations
└── par_id
    └── data: batteries and slave information
        └── data: check-ups
            ├── data_eis: EIS cycle → nominal SoC → EIS measurement → frequency points
            └── data_cap: capacity measurements
```

## Level 1: Global Parameters

- `par_id`: unique identifier of the operating condition (test matrix). In the KIT experiment, IDs 1–16 represent calendar aging, 17–64 cyclic aging, and 65–76 profile aging.
- `temp_C`: target operating temperature in °C.
- `soc_idle`: for calendar-aging cells only, the idle SoC (0–100%) at which the cell rests between check-ups. The values in this experiment are 10, 50, 90, and 100%.
- `soc_min`: lower cycling SoC limit; used for cyclic and profile aging.
- `soc_max`: upper cycling SoC limit; used for cyclic and profile aging.
- `c_rate_chg`: charging C-rate outside check-ups, calculated as charging current in A divided by nominal cell capacity in Ah; used for cyclic and profile aging.
- `c_rate_dis`: discharging C-rate outside check-ups, calculated as discharging current in A divided by nominal cell capacity in Ah; used for cyclic and profile aging.
- `profile`: character identifier for the profile-aging setting in the profile matrix.
- `data`: array of Battery & Slave Info records.

## Level 2: Battery and Slave Information

- `bat_id`: battery identifier; in the KIT experiment, values are 1–3.
- `slave_id`: identifier assigned to each cycler or thermal-management board; it must be unique within the experiment/setup. In the KIT experiment, 0 denotes thermal management and 1–19 denote cycler boards.
- `c_id`: channel number on the slave board to which the cell is connected.
- `data`: array of check-ups and associated data.

## Level 3: Check-Up and Associated Data

- `check_id`: incremental identifier for the check-up of the selected battery.
- `data_eis`: array of EIS information.
- `data_cap`: array of capacity information.

## Level 4.1: EIS Information

- `cyc_charged`: 1 if the EIS measurement was performed during or after charging, 0 otherwise. In this experiment, cells are charged from 0% to 10, 30, 50, 70, and 90% SoC at room temperature, and discharged from 90% to 70, 50, 30, and 10% SoC at operating temperature.
- `data`: array of data grouped by nominal SoC.

### Level 4.1.1: SoC Data

- `soc_nom`: intended SoC to which the cell was charged before the EIS measurement began.
- `data`: array of EIS measurement details.

### Level 4.1.2: EIS Measurement Details

- `timestamp_s`: Unix timestamp, in seconds.
- `timestamp_origin`: indicates the origin of the data and timestamp; values are described in `StateValues`.
- `sd_block_id`: original location of the EIS data on the SD card, expressed as a byte index in multiples of 512 bytes.
- `is_rt`: 1 if the EIS measurement was performed at room temperature (RT), 0 if it was performed at operating temperature (OT).
- `valid`: 1 if the EIS measurement is valid, 0 otherwise. This is not the LinKK test result.
- `z_ref_init_mOhm`: initial reference impedance for the operating condition, in mΩ. It is calculated as the average impedance amplitude at 0.2083, 0.5, 2.083, and 10 Hz. In this experiment it is typically 15–55 mΩ; the fallback value is 75 mΩ.
- `z_ref_now_mOhm`: current reference impedance for the temperature and SoC, calculated using the current EIS procedure. In this experiment it is typically 15–100 mΩ, depending on SoC and temperature.
- `soh_imp`: estimated impedance-based state of health (SoH) of the cell at the measurement's SoC and temperature. The dataset description states that 100 represents 100% and that SoH is 1 for the first EIS measurement at that condition; it is 0 when `z_ref_now_mOhm` is three times `z_ref_init_mOhm`. It is NaN if the EIS measurement or calculated result is invalid.
- `ocv_est_avg_V`: average open-circuit voltage during the EIS measurement, calculated as the average of the start and end voltage; typically 3.2–4.1 V in this experiment.
- `t_avg_deg_C`: average temperature during the EIS measurement, calculated as the average of the start and end temperature; typically 0–41 °C in this experiment.
- `eis_duration_s`: duration of the EIS measurement, in seconds.
- `uptime_ticks`: cycler-board uptime in ticks; one tick equals 0.01048576 s, and the maximum representable runtime is approximately 1.42 years.
- `temp_id`: not useful, according to the dataset description.
- `eis_id`: unique identifier for the EIS measurement within the check-up.
- `data`: array of frequency points for the measurement.

### Level 4.1.3: Frequency Points

- `seq_nr`: sequence number of the impedance measurement point in the EIS procedure at a given temperature and SoC; values are 0–28 in this experiment.
- `freq_Hz`: frequency at which the impedance was measured; approximately 0.05–14,705.8818 Hz in this experiment.
- `z_amp_mOhm`: raw impedance amplitude $|Z|$, in mΩ.
- `z_ph_deg`: raw phase `arg{-Z}`, in degrees. Its sign is inverted for easier plotting, so the phase is positive for the capacitive behavior typical of battery cells below 1 kHz.
- `z_amp_comp_mOhm`: compensated impedance amplitude $|Z|$, in mΩ; implausible values are replaced with NaN.
- `z_ph_comp_deg`: compensated phase `arg{-Z}`, in degrees, with inverted sign for easier plotting.
- `z_re_comp_mOhm`: real part of the compensated, frequency-dependent complex impedance, in mΩ.
- `z_im_comp_mOhm`: negative imaginary part of the compensated, frequency-dependent complex impedance, in mΩ. Its sign is inverted, so positive values indicate the capacitive behavior typical below 1 kHz.

## Level 4.2: Capacity Information

- `ch_dch_id`: identifies the measurement phase; 4 means charging and 5 means discharging.
- `capacity_cc`: capacity calculated by coulomb counting during the constant-current (CC) phase, in Ah.
- `capacity_total`: capacity calculated by coulomb counting during the combined constant-current/constant-voltage (CC-CV) phase, in Ah.
- `first_idx_cc`: index identifying the record at the start of the CC charging phase.
- `last_idx_cc`: index identifying the record at the end of the CC charging phase.
- `timestamp_first_idx`: timestamp of the record identified by `first_idx_cc`.
