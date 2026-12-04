"""Measured PUCQ4 g-e operating points at simultaneous zero current."""

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OperatingPoint:
    dip: float
    tone: float
    gain: float
    length: float
    carrier: float
    sigma: float
    pi: float
    t1: float
    shorter_t1: float
    status: str
    search: str
    contrast_pct: float

    @property
    def offset(self):
        return self.tone - self.dip

    @property
    def reset_us(self):
        return round(7 * self.t1, 3)

    def matches_readout(self, tone, gain, length):
        return (tone, gain, length) == (self.tone, self.gain, self.length)


def _read_points():
    path = Path(__file__).with_name("docs") / "pucq4_zero_bias_readout.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 6:
        raise ValueError("Expected six PUCQ4 zero-bias operating points")
    points = []
    for i, row in enumerate(rows):
        if (row["row"] != f"M{i + 1}" or int(row["index"]) != i
                or float(row["bias_mA"]) != 0):
            raise ValueError(f"Unexpected row or bias in {path} at index {i}")
        t1 = [float(row[key]) for key in ("t1_1_us", "t1_2_us")]
        contrast = [float(row[key]) for key in ("contrast_1_pct", "contrast_2_pct")]
        point = OperatingPoint(
            *(float(row[key]) for key in ("dip_MHz", "tone_MHz", "gain_DAC",
                                          "length_us", "carrier_MHz", "sigma_us", "pi_DAC")),
            sum(t1) / 2, min(t1), row["ssf_gate"], row["search"], sum(contrast) / 2,
        )
        if not (0 < point.length <= min(t1) and 0 < point.gain <= 1
                and 5 * max(t1) <= point.reset_us <= 10 * min(t1)):
            raise ValueError(f"Invalid readout or reset for {row['row']}")
        points.append(point)
    return tuple(points)


ZERO_BIAS_POINTS = _read_points()
