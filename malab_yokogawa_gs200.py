"""Standalone Yokogawa GS200 driver copied from MaLab's ``voltsource.py``.

Upstream source:
https://github.com/ma-quantumlab/malab/blob/main/instruments/voltsource.py

The upstream ``YokogawaGS200`` inherits MaLab's ``SocketInstrument``. This copy
keeps its public SCPI interface but uses the Python standard library so this
repository does not need the complete ``malab`` package. Current ramps enforce
an absolute safety limit and always include the endpoint.
"""

from contextlib import contextmanager
import math
import socket
import time
from typing import Optional


class YokogawaGS200:
    default_port = 7655

    def __init__(self, address: str, port: int = default_port,
                 timeout: float = 10.0, max_current: float = 0.015):
        self.address = address
        self.port = port
        self.max_current = max_current
        self.query_sleep = 0.01
        self._socket = socket.create_connection((address, port), timeout=timeout)
        self._socket.settimeout(timeout)

    def close(self) -> None:
        self._socket.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def write(self, command: str) -> None:
        self._socket.sendall((command.rstrip() + "\n").encode("ascii"))

    def query(self, command: str) -> str:
        self.write(command)
        time.sleep(self.query_sleep)
        chunks = []
        while True:
            chunk = self._socket.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
            if b"\n" in chunk:
                break
        return b"".join(chunks).decode("ascii").strip()

    def get_id(self) -> str:
        return self.query("*IDN?")

    def set_output(self, state: bool = True) -> None:
        self.write(":OUTPUT:STATE %d" % int(state))

    def get_output(self) -> bool:
        return bool(int(self.query(":OUTPUT:STATE?")))

    def set_mode(self, mode: str) -> None:
        normalized = mode.upper()
        if normalized not in ("CURR", "CURRENT"):
            raise ValueError("Flux-bias driver only permits current mode")
        self.write(":SOURCE:FUNCTION CURRENT")

    def get_mode(self) -> str:
        return self.query(":SOURCE:FUNCTION?").upper()

    def set_level(self, level) -> None:
        self.write(":SOURCE:LEVEL %s" % level)

    def get_level(self) -> float:
        return float(self.query(":SOURCE:LEVEL?"))

    def set_range(self, value: float) -> None:
        self.write(":SOURCE:RANGE %f" % value)

    def get_range(self) -> float:
        return float(self.query(":SOURCE:RANGE?"))

    def set_voltage_limit(self, limit: float) -> None:
        self.write(":SOURCE:PROTECTION:VOLT %f" % limit)

    def get_voltage_limit(self) -> float:
        return float(self.query(":SOURCE:PROTECTION:VOLT?"))

    def get_current(self) -> float:
        if not self.get_mode().startswith("CURR"):
            raise RuntimeError("Yokogawa is not in current-source mode")
        return self.get_level()

    def set_current(self, current: float, safety_level: Optional[float] = None) -> None:
        limit = self.max_current if safety_level is None else min(
            abs(safety_level), self.max_current
        )
        if abs(current) > limit:
            raise ValueError(
                "Requested current %.6f A exceeds absolute limit %.6f A"
                % (current, limit)
            )
        if not self.get_mode().startswith("CURR"):
            raise RuntimeError("Yokogawa is not in current-source mode")
        self.set_level("%.9fA" % current)

    def ramp_current(self, current: float, sweeprate: float = 0.0005,
                     interval: float = 0.1) -> None:
        """Ramp in amperes at ``sweeprate`` A/s, matching MaLab's API."""
        if sweeprate <= 0 or interval < 0.01:
            raise ValueError("sweeprate must be positive and interval at least 10 ms")
        start = self.get_current()
        distance = current - start
        step = sweeprate * interval
        count = max(1, int(abs(distance) / step))
        for index in range(1, count + 1):
            self.set_current(start + distance * index / count)
            time.sleep(interval)
        self.set_current(current)


YOKOS = ("192.168.1.73", "192.168.1.77")
LIMIT_A = 0.010
RAMP_A_S = 0.0005
TOLERANCE_A = 1e-7


def instrument_state(source):
    return dict(address=source.address, identity=source.get_id(),
                mode=source.get_mode(), range_A=source.get_range(),
                current_A=source.get_current(), output=source.get_output(),
                voltage_limit_V=source.get_voltage_limit(),
                current_readback_kind=":SOURCE:LEVEL? setting, not an independent ammeter")


def require_parked(state):
    if (state["mode"] != "CURR" or abs(state["current_A"]) > TOLERANCE_A
            or state["output"] or abs(state["range_A"] - LIMIT_A) > 1e-9):
        raise RuntimeError("Expected current mode, 10 mA range, zero current and output off: %s" % state)


def park(source):
    if source.get_mode() != "CURR" or abs(source.get_range() - LIMIT_A) > 1e-9:
        raise RuntimeError("Unexpected source mode/range; refusing blind cleanup")
    source.ramp_current(0.0, sweeprate=RAMP_A_S)
    source.set_output(False)
    state = instrument_state(source)
    require_parked(state)
    return state


@contextmanager
def bias_control(tls_row, logger):
    """Ramp only the selected source. Verify the other source stays parked."""
    if tls_row not in (5, 6):
        raise ValueError("Only M5 and M6 have flux lines")
    active = tls_row - 5
    target = 0.0
    with YokogawaGS200(YOKOS[0], max_current=LIMIT_A) as y3, YokogawaGS200(YOKOS[1], max_current=LIMIT_A) as y4:
        sources = (y3, y4)
        for source, serial in zip(sources, ("90Z114063", "90Z114062")):
            state = instrument_state(source)
            logger.info("Initial source %s", state)
            require_parked(state)
            if serial not in state["identity"]:
                raise RuntimeError(f"Unexpected Yokogawa identity on {source.address}")
        source = sources[active]

        def read_bias():
            states = [instrument_state(y3), instrument_state(y4)]
            require_parked(states[1 - active])
            state = states[active]
            if (not math.isclose(state["current_A"], target, abs_tol=TOLERANCE_A)
                    or state["output"] != bool(target) or state["mode"] != "CURR"):
                raise RuntimeError(f"Crossing bias readback mismatch: {states}")
            return states

        def set_bias(current_ma):
            nonlocal target
            if not -10 <= current_ma <= 10:
                raise ValueError("Current outside characterized +/-10 mA range")
            read_bias()
            target = current_ma / 1000
            if target and not source.get_output():
                source.set_output(True)
            source.ramp_current(target, sweeprate=RAMP_A_S)
            if not target:
                source.set_output(False)
            state = read_bias()
            if active == 0 and abs(current_ma) == 10:
                time.sleep(600)
            return state

        try:
            yield set_bias, read_bias
        finally:
            logger.info("Parked active source %s", park(source))
            idle = instrument_state(sources[1 - active])
            require_parked(idle)
            logger.info("Verified idle source %s", idle)
