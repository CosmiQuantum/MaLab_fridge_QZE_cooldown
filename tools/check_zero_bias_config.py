"""Exercise PUCQ4 config selectors and runner preflight without importing acquisition code."""

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pucq4_zero_bias import ZERO_BIAS_POINTS


def source(path):
    return (ROOT / path).read_text(encoding="utf-8-sig")


def config_functions():
    names = {"_PUCQ4_BIAS_REFERENCE", "_PUCQ4_FIXED_CONFIG_ROWS", "PUCQ4_FLUX_PULSE_CALIBRATION",
             "PUCQ4_FLUX_CALIBRATION", "PUCQ4_FLUX_DEVICE_BY_QUBIT_INDEX",
             "_PUCQ4_REQUIRED_CALIBRATION_KEYS", "PUCQ4_FLUX_CURRENT_GRID_MA",
             "PUCQ4_ZERO_CURRENT_READOUT_GAIN_MAX", "PUCQ4_ZERO_CURRENT_SCAN_LENGTH_US"}
    functions = {"resolve_pucq4_flux_config", "get_pucq4_flux_calibration",
                 "normalize_pucq4_flux_current"}
    nodes = []
    for node in ast.parse(source("system_config.py")).body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in names:
            nodes.append(node)
    namespace = dict(np=np, ZERO_BIAS_POINTS=ZERO_BIAS_POINTS)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "system_config.py", "exec"), namespace)
    return namespace


def check_preflight(script, config, caps, scan_lengths):
    code = source(script)
    start = code.index("fixed_readout_rows = set()")
    stop = code.index("qubit_freqs_ef =", start)
    block = compile(code[start:stop], script, "exec")
    scan_blocks = [node for node in ast.walk(ast.parse(code)) if isinstance(node, ast.If)
                   and isinstance(node.test, ast.Compare)
                   and isinstance(node.test.left, ast.Name) and node.test.left.id == "QubitIndex"
                   and any(isinstance(name, ast.Name) and name.id == "fixed_readout_rows"
                           for name in node.test.comparators)]
    assert len(scan_blocks) == 2
    scan_blocks.sort(key=lambda node: node.lineno)
    for i, point in enumerate(ZERO_BIAS_POINTS):
        def run(gain, length, env):
            gains, lengths = list(config["res_gain_ge"]), list(config["res_length_ge"])
            gains[i], lengths[i] = gain, length
            scope = dict(os=os, ZERO_BIAS_POINTS=ZERO_BIAS_POINTS,
                         PUCQ4_ZERO_CURRENT_READOUT_GAIN_MAX=caps, selected_flux_config=config,
                         res_gain=gains, res_leng_vals=lengths, freq_offsets=config["res_freq_offset_ge"],
                         Qs_to_look_at=[i], YOKO3_CURRENT_MA=0, YOKO4_CURRENT_MA=0,
                         pre_optimize=False, run_flags={"res_spec": False, "ss": True},
                         sub_study="offline", res_power_characterization_max=None)
            with patch.dict(os.environ, env, clear=True):
                exec(block, scope)
            return scope["fixed_readout_rows"]

        assert run(point.gain, point.length, {}) == {i}
        assert run(caps[i], point.length, {}) == set()
        readout = {}
        scan_scope = dict(QubitIndex=i, fixed_readout_rows={i}, ZERO_BIAS_POINTS=ZERO_BIAS_POINTS,
                          experiment=SimpleNamespace(readout_cfg=readout), persisted_gain_limits=caps,
                          PUCQ4_ZERO_CURRENT_SCAN_LENGTH_US=scan_lengths,
                          res_gain=config["res_gain_ge"], res_leng_vals=config["res_length_ge"])
        for node, expected in zip(scan_blocks, [(point.dip, caps[i], scan_lengths[i]),
                                                (point.tone, point.gain, point.length)]):
            exec(compile(ast.Module([node], []), script, "exec"), scan_scope)
            assert (readout["res_freq_ge"], readout["res_gain_ge"], readout["res_length_ge"]) == expected
        for gain, length, env in ((0.99, point.length, {}), (1, point.length + .01, {}),
                                  (1, point.length, {"PUCQ4_READOUT_FREQ_MHZ": str(point.tone + .001)})):
            try:
                run(gain, length, env)
            except ValueError as error:
                assert "gain ceiling" in str(error)
            else:
                raise AssertionError(f"Unexpected high-gain permission for M{i + 1}")


def main():
    namespace = config_functions()
    resolve = namespace["resolve_pucq4_flux_config"]
    config = resolve()
    for i, p in enumerate(ZERO_BIAS_POINTS):
        assert (config["res_freq_ge"][i], config["readout_frequency_ge"][i],
                config["res_gain_ge"][i], config["res_length_ge"][i],
                config["qubit_freq_ge"][i], config["sigma"][i], config["pi_amp"][i]
                ) == (p.dip, p.tone, p.gain, p.length, p.carrier, p.sigma, p.pi)
    for i in (4, 5):
        line = namespace["PUCQ4_FLUX_DEVICE_BY_QUBIT_INDEX"][i]
        row = namespace["PUCQ4_FLUX_CALIBRATION"][line][0.]
        assert ZERO_BIAS_POINTS[i].matches_readout(
            row["readout_frequency_MHz"], row["readout_gain"], row["readout_length_us"])
    grid = namespace["PUCQ4_FLUX_CURRENT_GRID_MA"]
    for a in grid:
        for b in grid:
            if a == b == 0:
                continue
            cfg = resolve(a, b)
            for key, fixed in namespace["_PUCQ4_FIXED_CONFIG_ROWS"].items():
                assert cfg[key][:4] == list(fixed[:4])
            for i, bias in ((4, a), (5, b)):
                key = namespace["PUCQ4_FLUX_DEVICE_BY_QUBIT_INDEX"][i]
                row = namespace["_PUCQ4_BIAS_REFERENCE"][key][bias]
                assert (cfg["res_gain_ge"][i], cfg["readout_frequency_ge"][i],
                        cfg["res_length_ge"][i], cfg["qubit_freq_ge"][i]) == (
                            row["readout_gain"], row["res_base_MHz"] + row["readout_offset_MHz"],
                            row["readout_length_us"], row["qfreq_MHz"])
    for script in ("round_robin_benchmark.py", "round_robin_ramsey_drift.py"):
        check_preflight(script, config, namespace["PUCQ4_ZERO_CURRENT_READOUT_GAIN_MAX"],
                        namespace["PUCQ4_ZERO_CURRENT_SCAN_LENGTH_US"])
    print("Six zero-bias defaults, 80 other bias pairs and both runner preflights passed.")


if __name__ == "__main__":
    main()
