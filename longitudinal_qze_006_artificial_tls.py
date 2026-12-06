"""Repeat the longitudinal Zeno maps with the coupled partner held at its crossing.

Use the one-based M rows on the chip map. Supply a crossing current measured
with the Zeno tone off and the fixed row's readout settings at that bias.
A current readback alone cannot identify a crossing. The bias stays fixed
as the resonator drive sweeps, so photon-induced detuning is retained.
"""
import argparse
from copy import deepcopy
import math
from pathlib import Path
import time

from malab_yokogawa_gs200 import bias_control


def run_settings():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-row", type=int, choices=range(1, 5), help="Defaults to the intended partner from the chip layout")
    parser.add_argument("--tls-row", type=int, choices=(5, 6), required=True,
                        help="M5 = physical Q4 / Yoko 3, M6 = physical Q6 / Yoko 4")
    parser.add_argument("--crossing-ma", type=float, required=True)
    parser.add_argument("--crossing-source", required=True, help="Measured pair and bias calibration reference")
    parser.add_argument("--carrier-mhz", type=float, required=True, help="Fixed-row spectroscopy seed at the crossing")
    parser.add_argument("--readout-mhz", type=float, required=True, help="Calibrated fixed-row tone at this bias")
    parser.add_argument("--readout-length-us", type=float, required=True)
    parser.add_argument("--readout-gain", type=float, required=True,
                        help="Calibrated readout gain. At nonzero bias the startup scan uses this gain too")
    parser.add_argument("--gain-ceiling", type=float, required=True,
                        help="Readout ceiling at the selected bias and length. Exact zero-bias defaults use a separate scan ceiling")
    parser.add_argument("--cycles", type=int, required=True, help="Number of complete spectroscopy/Ramsey/echo/T1 cycles")
    args = parser.parse_args()
    if args.fixed_row is None:
        args.fixed_row = {5: 1, 6: 2}[args.tls_row]
    if not -10 <= args.crossing_ma <= 10 or not args.crossing_source.strip():
        parser.error("Supply a measured crossing within the characterized +/-10 mA range and its source")
    if not 0 < args.readout_gain <= args.gain_ceiling <= 1 or not 0 < args.readout_length_us <= 100:
        parser.error("Readout must be within the measured ceiling and the 100 us pulse limit")
    if not all(math.isfinite(x) and x > 0 for x in (args.readout_mhz, args.carrier_mhz)) or args.cycles < 1:
        parser.error("Frequencies and cycle count must be positive")
    return args


def acquire(settings, folders, read_bias):
    import numpy as np
    from pucq4_config import create_data_dict
    from expt_config import (FRIDGE, expt_cfg, tot_num_of_qubits, apply_pucq4_flux_experiment_config,
                             apply_pucq4_round_robin_profile)
    from pucq4_zero_bias import ZERO_BIAS_POINTS
    from system_config import (PUCQ4_ZERO_CURRENT_READOUT_GAIN_MAX, PUCQ4_ZERO_CURRENT_SCAN_LENGTH_US,
                               QICK_experiment)
    from section_002_res_spec_ge_mux import ResonanceSpectroscopy
    from section_004_qubit_spec_ge import QubitSpectroscopy
    from section_004_qubit_spec_ge_zeno import QubitSpectroscopyZeno
    from section_005_single_shot_ge import SingleShot
    from section_006_amp_rabi_ge import AmplitudeRabiExperiment
    from section_007_T1_ge import T1Measurement
    from section_007_T1_ge_zeno_loop import T1Measurement_with_Zeno_loop
    from section_008_save_data_to_h5 import Data_H5
    from section_009_T2R_ge import T2RMeasurement
    from section_009_T2R_ge_zeno import T2RMeasurementZeno
    from section_010_T2E_ge import T2EMeasurement
    from section_010_T2E_ge_zeno import T2EMeasurementZeno

    np.set_printoptions(threshold=int(1e15))
    QubitIndex = settings.fixed_row - 1
    optimizationFolder = folders["optimizationFolder"]
    subStudyDataFolder = folders["subStudyDataFolder"]
    studyDocumentationFolder = folders["studyDocumentationFolder"]
    logger = folders["logger"]
    scan_center, scan_gain, scan_length = settings.readout_mhz, settings.readout_gain, settings.readout_length_us
    if settings.crossing_ma == 0:
        point = ZERO_BIAS_POINTS[QubitIndex]
        ceiling = PUCQ4_ZERO_CURRENT_READOUT_GAIN_MAX[QubitIndex]
        if point.matches_readout(settings.readout_mhz, settings.readout_gain, settings.readout_length_us):
            scan_center, scan_gain, scan_length = point.dip, ceiling, PUCQ4_ZERO_CURRENT_SCAN_LENGTH_US[QubitIndex]
        elif scan_gain > ceiling:
            raise ValueError(f"M{settings.fixed_row} readout exceeds the zero-bias scan ceiling {ceiling} DAC")
    # The fixed row uses shared zero-bias *seeds*. The flux table is coarse.
    # Never round the source bias or use the tunable row's seed to drive a pulse.
    experiment = QICK_experiment(optimizationFolder, DAC_attenuator1=10, DAC_attenuator2=15,
                                 qubit_DAC_attenuator1=5, qubit_DAC_attenuator2=4,
                                 ADC_attenuator=17, fridge=FRIDGE)
    apply_pucq4_flux_experiment_config(experiment.pucq4_flux_calibration)
    apply_pucq4_round_robin_profile(QubitIndex, experiment.pucq4_flux_calibration, settings.carrier_mhz)
    experiment.readout_cfg.update(res_freq_ge=scan_center, res_gain_ge=scan_gain,
                                  res_length_ge=scan_length, res_length=scan_length)
    qubit = experiment.qubit_cfg
    qubit["qubit_freq_ge"] = settings.carrier_mhz
    qubit["qubit_gain_ge"] = qubit["qubit_gain_ge"][QubitIndex]
    qubit["pi_amp"] = qubit["pi_amp"][QubitIndex]
    # The QSpec Zeno tone spans both the probe and the 5 us resonator ring-up.
    ring_up = expt_cfg["qubit_spec_ge_zeno"]["readout_pulse_delay"]
    probe_length = qubit["qubit_length_ge"][QubitIndex]
    qubit["qubit_length_ge"] = probe_length
    expt_cfg["Readout_Optimization"]["steps"] = 20000
    expt_cfg["artificial_tls"] = dict(vars(settings), fixed_index=QubitIndex, tls_index=settings.tls_row - 1,
                                     tls_physical={5: "Q4", 6: "Q6"}[settings.tls_row],
                                     config_seed_bias_mA=0.0, source_readbacks=read_bias())

    common = dict(QubitIndex=QubitIndex, number_of_qubits=tot_num_of_qubits,
                  outerFolder=studyDocumentationFolder, round_num=0, save_figs=True,
                  experiment=experiment, verbose=True, logger=logger, unmasking_resgain=True)
    refs = ["ss_Q_e", "ss_Q_g", "ss_I_e", "ss_I_g", "I_shots", "Q_shots"]
    qspec_keys = ["I", "Q", "Frequencies", "I Fit", "Found Freq", "Syst Config"]
    rabi_keys = ["I", "Q", "Gains", "Fit", "Pi Amp", "Syst Config"] + refs
    cycle = 0

    def save(label, keys, values, folder=subStudyDataFolder, suffix=""):
        if len(keys) != len(values):
            raise ValueError(f"{label} returned {len(values)} fields, expected {len(keys)}")
        fields = dict(zip(keys, values))
        fields.update({"Round Num": cycle, "Batch Num": cycle, "Dates": time.time(),
                       "Exp Config": deepcopy(expt_cfg)})
        data = create_data_dict(fields, 1, tot_num_of_qubits)
        for key, value in fields.items():
            data[QubitIndex][key][0] = value
        Data_H5(folder, data, cycle, 1).save_to_h5(label, additional_title=suffix)

    def check_reference(Qe, Qg, Ie, Ig):
        e = (np.asarray(Ie) + 1j * np.asarray(Qe)).ravel()
        g = (np.asarray(Ig) + 1j * np.asarray(Qg)).ravel()
        d = e.mean() - g.mean()
        if min(g.size, e.size) < 2 or not np.isfinite(d) or abs(d) == 0:
            raise RuntimeError("Unresolved saved g/e reference")
        axis = d / abs(d)
        se = np.sqrt((e / axis).real.var(ddof=1) / e.size + (g / axis).real.var(ddof=1) / g.size)
        if not np.isfinite(se) or se <= 0 or abs(d) < 5 * se:
            raise RuntimeError("Saved g/e reference below the longitudinal script's SNR threshold")
        return g.mean(), d

    def check_fit(result, fit_index, reference_index, minimum):
        g, delta = check_reference(*result[reference_index:reference_index + 4])
        pop = ((np.asarray(result[0]) + 1j * np.asarray(result[1]) - g) / delta).real
        fit = result[fit_index]
        if fit is None or np.shape(fit) != pop.shape or not np.isfinite(pop).all() or pop.var() == 0:
            raise RuntimeError("Unresolved calibration trace")
        score = 1 - np.mean((pop - fit) ** 2) / pop.var()
        if not np.isfinite(score) or score < minimum:
            raise RuntimeError(f"Calibration fit R squared {score} is below {minimum}")

    def rabi(stage, label="Rabi", folder=optimizationFolder):
        result = AmplitudeRabiExperiment(**common, signal="None").run(scaling=True)
        save(label, rabi_keys, result, folder, "_" + stage)
        check_fit(result, 3, 6, 0.75)
        if not 0.6 <= result[4] <= 0.7:
            raise RuntimeError(f"Pi amplitude outside the calibrated window before {stage}")
        qubit["pi_amp"] = float(result[4])

    def refresh(stage):
        seed = qubit["qubit_freq_ge"]
        cfg = expt_cfg["qubit_spec_ge"]
        previous = cfg.copy()
        try:
            if stage != "baseline":
                cfg.update(start=seed - 1, stop=seed + 1, steps=201, reps=5000, rounds=1, relax_delay=100)
            result = QubitSpectroscopy(**common, signal="None", plot_fit=True).run(scaling=True, return_fwhm=True)
            save("QSpec", qspec_keys + ["FWHM"] + refs, result, optimizationFolder, "_" + stage)
            check_fit(result, 3, 7, 0.3)
            center, width = result[4], result[6]
            freqs = np.asarray(result[2])
            if (center is None or width is None or not 0 < width <= 0.5
                    or not freqs.min() < center < freqs.max()
                    or np.count_nonzero(abs(freqs - center) <= width / 2) < 3):
                raise RuntimeError(f"Unresolved zero-photon spectroscopy before {stage}")
            qubit["qubit_freq_ge"] = float(center)
        finally:
            cfg.clear()
            cfg.update(previous)
        rabi(stage)
        expt_cfg["qubit_spec_ge_zeno"].update(start=float(center) - 1.0, stop=float(center) + 0.5)

    def coherence(label, wrapper, field, zeno=False):
        keys = [field, "Errors", "I", "Q", "Delay Times", "Fit", "Syst Config"] + refs
        options = dict(thresholding=False, scaling=True)
        if zeno:
            keys += ["Gains"]
            if wrapper != T2EMeasurementZeno:
                options["qze_pulse"] = "const"
        result = wrapper(**common, signal="None", fit_data=(wrapper == T1Measurement_with_Zeno_loop)).run(**options)
        save(label, keys, result)
        if zeno:
            check_reference(*result[7:11])

    # Startup follows the longitudinal Ramsey script. The short Ramsey is diagnostic.
    result = ResonanceSpectroscopy(**common).run()
    save("Res", ["Found Freqs", "freq_pts", "freq_center", "Amps", "Syst Config"], result, optimizationFolder)
    experiment.readout_cfg.update(res_freq_ge=settings.readout_mhz, res_gain_ge=settings.readout_gain,
                                  res_length_ge=settings.readout_length_us, res_length=settings.readout_length_us,
                                  res_freq_offset_ge=settings.readout_mhz - result[0][0],
                                  res_freq_qze=settings.readout_mhz, res_phase_qze=experiment.readout_cfg["res_phase"])
    refresh("baseline")
    result = T2RMeasurement(**common, signal="None", fit_data=True, correction=True,
                            correction_round=1).adjust_qspec(thresholding=False, correction=True)
    save("t2_ge_correction_1", ["T2", "Errors", "I", "Q", "Delay Times", "Fit", "Syst Config",
                                "Correction Freq", "I_shots", "Q_shots"], result)
    rabi("baseline_repeat", "rabi_ge_corrected", subStudyDataFolder)
    contrasts = []
    for repeat in (1, 2):
        fid, angle, shots_g, shots_e, config = SingleShot(**dict(common, round_num=repeat)).run()
        Ig, Qg = shots_g[0][0].T
        Ie, Qe = shots_e[0][0].T
        save("ss_ge", ["Fidelity", "Angle", "I_g", "Q_g", "I_e", "Q_e", "Syst Config"],
             [fid, angle, Ig, Qg, Ie, Qe, config], suffix=f"_repeat{repeat}")
        contrasts.append(fid)
    if not all(np.isfinite(value) and value > 0.50 for value in contrasts):
        raise RuntimeError(f"Both startup SSF contrasts must exceed 0.50 before the Zeno maps: {contrasts}")
    coherence("T1_ge_base", T1Measurement, "T1")
    coherence("T2_ge_base", T2RMeasurement, "T2")
    coherence("T2E_ge_base", T2EMeasurement, "T2E")

    # Same frequency, delay and gain grids as longitudinal_qze_005_ge_ramsey.py.
    expt_cfg["qubit_spec_ge_zeno"].update(steps=251, reps=2000, rounds=1, relax_delay=100, readout_ringdown_delay=0.5)
    expt_cfg["Ramsey_ge_zeno"].update(start=0.0, stop=25.0, steps=251, reps=2400, rounds=1,
                                     ramsey_freq=1.0, relax_delay=100, readout_ringdown_delay=0.5)
    expt_cfg["SpinEcho_ge_zeno"].update(start=0.01, stop=50.0, steps=251, reps=2400, rounds=1,
                                       ramsey_freq=0.5, relax_delay=100, readout_ringdown_delay=0.5)
    expt_cfg["T1_IBM_qze_loop"].update(start=0.01, stop=40.0, steps=161, reps=2400, rounds=1,
                                      relax_delay=100, readout_ringdown_delay=0.5)
    for cycle in range(1, settings.cycles + 1):
        if (Path(folders["dataSetFolder"]) / "STOP").exists():
            break
        common["round_num"] = cycle
        expt_cfg["artificial_tls"]["source_readbacks"] = read_bias()
        logger.info("Starting cycle %s at %s mA", cycle, settings.crossing_ma)
        for stage, label in (("qspec_hi", "QSpec_zeno_high_gain"), ("qspec", "QSpec_zeno")):
            refresh(stage)
            normal_gain = qubit["qubit_gain_ge"]
            try:
                qubit["qubit_length_ge"] = min(probe_length, 100 - ring_up)
                if stage == "qspec_hi":
                    qubit["qubit_gain_ge"] = 0.02
                result = QubitSpectroscopyZeno(**common, signal="None", plot_fit=True).run(scaling=True, qze_pulse="const")
                save(label, qspec_keys + refs + ["Gains"], result)
                check_reference(*result[6:10])
            finally:
                qubit["qubit_gain_ge"] = normal_gain
                qubit["qubit_length_ge"] = probe_length
        for stage, label, wrapper, field in (
                ("ramsey", "T2_ge_zeno", T2RMeasurementZeno, "T2"),
                ("echo", "T2E_ge_zeno", T2EMeasurementZeno, "T2E"),
                ("t1", "T1_ge_zeno", T1Measurement_with_Zeno_loop, "T1")):
            refresh(stage)
            coherence(label, wrapper, field, zeno=True)
        logger.info("Saved cycle %s. Bias after the maps: %s", cycle, read_bias())


def main():
    settings = run_settings()
    from pucq4_config import setup_data_folders
    sub_study = f"tls_m{settings.tls_row}_on_m{settings.fixed_row}"
    notes = (f"Fixed M{settings.fixed_row}, index {settings.fixed_row - 1}, physical ID unassigned. "
             f"Tunable M{settings.tls_row}, index {settings.tls_row - 1}, "
             f"physical Q{4 if settings.tls_row == 5 else 6}.\n"
             + "\n".join(f"{key} = {value}" for key, value in vars(settings).items()))
    folders = setup_data_folders("qze_005", sub_study, notes)
    with bias_control(settings.tls_row, folders["logger"]) as (set_bias, read_bias):
        set_bias(settings.crossing_ma)
        acquire(settings, folders, read_bias)


if __name__ == "__main__":
    main()
