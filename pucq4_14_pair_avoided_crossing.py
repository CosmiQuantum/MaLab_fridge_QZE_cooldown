"""Map a candidate PUCQ4 pair before running the artificial TLS experiment.

The shared qubit drive sweeps the same frequency window with the probe off
and on. Both resonators are read sequentially at every current. A forward
and reverse bias sweep are saved independently. Calibrate readout gain, length,
and the tone offset on each row at the scan bias before launching. This scan
tracks each resonator dip and keeps those three calibrated settings fixed.
"""
import argparse
import json
import math
from pathlib import Path
import time

from malab_yokogawa_gs200 import bias_control


def run_settings():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tls-row", type=int, choices=(5, 6), required=True)
    parser.add_argument("--fixed-row", type=int, choices=range(1, 5), help="Override the design partner")
    parser.add_argument("--bias-ma", type=float, nargs=2, required=True, metavar=("START", "STOP"))
    parser.add_argument("--bias-steps", type=int, required=True)
    parser.add_argument("--window-mhz", type=float, nargs=2, required=True, metavar=("LOW", "HIGH"))
    parser.add_argument("--frequency-steps", type=int, required=True)
    parser.add_argument("--probe-gain", type=float, required=True)
    parser.add_argument("--probe-length-us", type=float, required=True)
    parser.add_argument("--relax-us", type=float, required=True)
    parser.add_argument("--reps", type=int, required=True)
    for role in ("fixed", "tls"):
        parser.add_argument(f"--{role}-readout", type=float, nargs=4, required=True,
                            metavar=("DIP_MHZ", "OFFSET_MHZ", "GAIN", "LENGTH_US"),
                            help="First dip seed, tone minus dip, gain and length qualified across the scan")
    parser.add_argument("--readout-calibration", nargs=2, metavar=("FIXED_RUN", "TLS_RUN"),
                        help="Paths to the bias-specific readout calibrations, saved with every trace")
    args = parser.parse_args()
    if args.fixed_row is None:
        args.fixed_row = {5: 1, 6: 2}[args.tls_row]
    if not -10 <= args.bias_ma[0] < args.bias_ma[1] <= 10 or args.bias_steps < 7:
        parser.error("Use at least seven distinct biases within +/-10 mA, in increasing order")
    lo, hi = args.window_mhz
    if not 4915.2 < lo < hi < 9830.4 or args.frequency_steps < 12:
        parser.error("Both ends of the spectroscopy window must lie inside qubit DAC zone 2")
    if not 0 < args.probe_gain <= 1 or not 0 < args.probe_length_us <= 100:
        parser.error("Check the pulse gain and the 100 us length limit")
    if not math.isfinite(args.relax_us) or args.relax_us <= 0 or args.reps < 1:
        parser.error("Relaxation delay and reps must be positive")
    for dip, offset, gain, length in (args.fixed_readout, args.tls_readout):
        if not (4915.2 < dip < 9830.4 and 4915.2 < dip + offset < 9830.4
                and 0 < gain <= 1 and 0 < length <= 100):
            parser.error("Check both resonator tones, readout gain and length")
    return args


def measure(settings, folders):
    import numpy as np
    from build_state import all_qubit_state
    from build_task import add_qubit_experiment
    from expt_config import FRIDGE, expt_cfg, tot_num_of_qubits
    from pucq4_config import create_data_dict
    from section_002_res_spec_ge_mux import ResonanceSpectroscopy
    from section_004_qubit_spec_ge import PulseProbeSpectroscopyProgram
    from section_008_save_data_to_h5 import Data_H5
    from system_config import PUCQ4_ZERO_CURRENT_READOUT_GAIN_MAX, QICK_experiment

    readouts = {settings.fixed_row: settings.fixed_readout, settings.tls_row: settings.tls_readout}
    dips = {row: ro[0] for row, ro in readouts.items()}
    currents = np.linspace(*settings.bias_ma, settings.bias_steps)
    if np.any(np.isclose(currents, 0.0, atol=1e-12, rtol=0)):
        for row, (_, _, gain, _) in readouts.items():
            ceiling = PUCQ4_ZERO_CURRENT_READOUT_GAIN_MAX[row - 1]
            if gain > ceiling:
                raise ValueError(f"M{row} gain {gain} exceeds the zero-bias scan ceiling {ceiling} DAC")
    experiment = QICK_experiment(folders["optimizationFolder"], DAC_attenuator1=10, DAC_attenuator2=15,
                                 qubit_DAC_attenuator1=5, qubit_DAC_attenuator2=4, ADC_attenuator=17, fridge=FRIDGE)
    journal = Path(folders["studyDocumentationFolder"]) / "crossing_traces.jsonl"
    batch = 0
    records = []
    with bias_control(settings.tls_row, folders["logger"]) as (set_bias, read_bias):
        for sweep, grid in (("forward", currents), ("reverse", currents[::-1])):
            for current in grid:
                if (Path(folders["dataSetFolder"]) / "STOP").exists():
                    return records
                states = set_bias(float(current))
                for row, (_, offset, gain, length) in readouts.items():
                    index = row - 1
                    def save(label, values, config):
                        nonlocal batch
                        batch += 1
                        values.update({"Dates": time.time(), "Round Num": 1 if sweep == "forward" else 2,
                                       "Batch Num": batch, "Exp Config": json.dumps(dict(vars(settings), sweep=sweep)),
                                       "Syst Config": json.dumps(dict(config, source_states=states), default=str),
                                       "Current mA": current})
                        data = create_data_dict(values, 1, tot_num_of_qubits)
                        for key, value in values.items():
                            data[index][key][0] = value
                        saver = Data_H5(folders["subStudyDataFolder"], {index: data[index]}, batch, 1)
                        saver.save_to_h5(label, save_dataset_clean=True)
                        return saver.last_saved_path

                    experiment.readout_cfg.update(res_freq_ge=dips[row], res_gain_ge=gain,
                                                  res_length_ge=length, res_length=length,
                                                  res_freq_offset_ge=offset)
                    spec = ResonanceSpectroscopy(index, tot_num_of_qubits, folders["studyDocumentationFolder"],
                                                 batch + 1, save_figs=True, experiment=experiment,
                                                 logger=folders["logger"], unmasking_resgain=True)
                    centers, offsets, seed, amps, cfg = spec.run()
                    save("res_ge", {"Found Freqs": centers, "freq_pts": offsets, "freq_center": seed,
                                    "Amps": amps}, cfg)
                    bins = np.asarray(offsets) + seed
                    if not (np.isfinite(amps).all() and bins[1] <= centers[0] <= bins[-2]):
                        raise RuntimeError(f"M{row} dip missing or at scan edge at {current} mA")
                    dips[row] = centers[0]
                    experiment.readout_cfg["res_freq_ge"] = centers[0] + offset
                    # DAC1 is shared. Only readout tone, integration, and tagging change between rows.
                    cfg = all_qubit_state(experiment, tot_num_of_qubits)[f"Q{index}"]
                    registry = {"qubit_spec_ge": dict(expt_cfg["qubit_spec_ge"],
                                start=settings.window_mhz[0], stop=settings.window_mhz[1],
                                steps=settings.frequency_steps, rounds=1, reps=settings.reps,
                                relax_delay=settings.relax_us, list_of_all_qubits=[index])}
                    cfg.update(add_qubit_experiment(registry, "qubit_spec_ge", index))
                    cfg["qubit_length_ge"] = settings.probe_length_us
                    paths = {}
                    for kind, drive in (("off", 0.0), ("on", settings.probe_gain)):
                        states = read_bias()
                        cfg["qubit_gain_ge"] = drive
                        prog = PulseProbeSpectroscopyProgram(experiment.soccfg, reps=settings.reps,
                                                             final_delay=settings.relax_us, cfg=cfg)
                        iq = np.asarray(prog.acquire(experiment.soc, rounds=1, progress=True)[0][0]).reshape(-1, 2)
                        f = np.asarray(prog.get_pulse_param("qubit_pulse", "freq", as_array=True))
                        paths[kind] = save("qspec_ge", {"Frequencies": f, "I": iq[:, 0], "Q": iq[:, 1],
                                                       "Drive Gain": drive, "Raw IQ": np.asarray(prog.get_raw()[0])}, cfg)
                        read_bias()
                        if iq.shape != (settings.frequency_steps, 2) or not np.isfinite(iq).all():
                            raise RuntimeError(f"Invalid IQ saved at {current} mA on M{row}")
                    record = dict(sweep=sweep, current_mA=states[settings.tls_row - 5]["current_A"] * 1000,
                                  row=row, paths=paths)
                    with journal.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record) + "\n")
                    records.append(record)
    return records


def analyze(records, destination):
    """Fit the saved IQ after parking. Keep each readout and traversal independent."""
    import h5py
    import numpy as np
    from tools.analyze_pucq4_crossing import coupled_fit, line_candidates
    import matplotlib.pyplot as plt

    groups = {}
    for record in records:
        row = record["row"]
        axes, iq = {}, {}
        for kind, path in record["paths"].items():
            with h5py.File(path) as h5:
                group = h5[f"Q{row}"]
                axes[kind] = group["Frequencies"][()].ravel()
                iq[kind] = np.column_stack([group[k][()].ravel() for k in ("I", "Q")])
        freq = axes["on"]
        if not np.array_equal(freq, axes["off"]) or not np.all(np.diff(freq) > 0):
            raise ValueError(f"Frequency axes differ or are unordered: {record}")
        delta = iq["on"] - iq["off"]
        metrics, _ = line_candidates(freq, delta)
        reference, _ = line_candidates(freq, iq["off"])
        overlap = any(abs(a["center_MHz"] - b["center_MHz"]) < max(a["FWHM_MHz"], b["FWHM_MHz"])
                      for a in metrics["candidates"] if a["accepted"]
                      for b in reference["candidates"] if b["accepted"])
        point = dict(record, metrics=metrics, control_review_required=bool(overlap))
        groups.setdefault((row, record["sweep"]), []).append((point, freq, np.linalg.norm(delta, axis=1)))

    fits = {}
    for (row, sweep), traces in groups.items():
        points = [v[0] for v in traces]
        key = f"M{row}_{sweep}"
        # The inherited local two-mode model assumes increasing tunable frequency with current.
        fits[key] = coupled_fit(points)
        fits[key]["measured_points"] = points
        if len(points) < 2:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.pcolormesh([p["current_mA"] for p in points], traces[0][1],
                      np.asarray([v[2] for v in traces]).T, shading="auto")
        ax.set(xlabel="Source current (mA)", ylabel="Qubit drive frequency (MHz)",
               title=f"M{row} {sweep}: magnitude of drive-on minus drive-off IQ")
        fig.tight_layout()
        fig.savefig(destination / f"{key}_crossing.png")
        plt.close(fig)
    (destination / "crossing_fits.json").write_text(json.dumps(fits, indent=2), encoding="utf-8")


def main():
    settings = run_settings()
    from pucq4_config import setup_data_folders
    sub_study = f"cross_m{settings.fixed_row}_m{settings.tls_row}"
    folders = setup_data_folders("qze_005", sub_study, json.dumps(vars(settings), indent=2))
    records = measure(settings, folders)
    analyze(records, Path(folders["studyDocumentationFolder"]))


if __name__ == "__main__":
    main()
