"""Scope settings as the instrument reports them, its step tables, and readouts from a frame."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .device import Trace

GENERAL = [
    "TRIG:STAT?", "TRIG:SWE?", "TRIG:MODE?", "TRIG:EDGE:SOUR?", "TRIG:EDGE:SLOP?", "TRIG:EDGE:LEV?",
    "TIM:SCAL?", "TIM:OFFS?", "ACQ:SRAT?", "ACQ:MDEP?", "ACQ:TYPE?",
]
PER_CHANNEL = ["DISP?", "SCAL?", "OFFS?", "COUP?", "PROB?", "BWL?"]


def queries(channels: int) -> list[str]:
    return GENERAL + [f"CHAN{n}:{q}" for n in range(1, channels + 1) for q in PER_CHANNEL]


def _125(low: int, high: int) -> list[float]:
    """1-2-5 steps from 10**low to 5 x 10**high."""
    return [round(m * 10.0**e, 12) for e in range(low, high + 1) for m in (1, 2, 5)]


TIMEBASES = [t for t in _125(-9, 2) if 5e-9 <= t <= 500]  # 5 ns to 500 s per division.
VOLTS = [v for v in _125(-4, 1) if 5e-4 <= v <= 10]  # 500 µV to 10 V per division, times the probe.
VOLTS_900 = [v for v in _125(-4, 1) if 2e-4 <= v <= 10]  # The DHO900 goes down to 200 µV.
DEPTHS = [1e3, 1e4, 1e5, 1e6, 5e6, 1e7, 2.5e7]
DEPTHS_900 = DEPTHS + [5e7]
DIVISIONS = 8  # Vertical; 10 horizontal.


def step(table: list[float], current: float, direction: int) -> float:
    if direction > 0:
        return next((v for v in table if v > current * 1.001), current)
    return next((v for v in reversed(table) if v < current * 0.999), current)


def number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return math.nan


def plain(value: float) -> str:
    """Decimal text without an exponent."""
    return np.format_float_positional(value, precision=9, fractional=False, trim="-")


@dataclass
class Channel:
    enabled: bool
    coupling: str  # DC, AC or GND
    probe: float
    scale: float  # Volts per division at the probe tip.
    offset: float  # Volts: a trace sits (v + offset) / scale divisions above the centre.
    bandwidth_limit: bool


@dataclass
class Settings:
    trigger: str  # TD, WAIT, RUN, AUTO or STOP
    sweep: str  # AUTO, NORM or SING
    trigger_type: str  # EDGE, PULS, ...: only edge triggers are set here.
    source: str  # CHAN1 to CHAN4, EXT, ...
    slope: str  # POS, NEG or RFAL
    level: float
    time_scale: float
    time_offset: float  # Seconds from the trigger to the screen's centre.
    sample_rate: float
    depth: float
    acquisition: str  # NORM, PEAK, AVER or ULTR
    channels: list[Channel]

    @property
    def stopped(self) -> bool:
        return self.trigger == "STOP"

    @property
    def source_channel(self) -> int | None:
        if self.source.startswith("CHAN") and self.source[4:].isdigit():
            n = int(self.source[4:])
            return n if n <= len(self.channels) else None
        return None

    @property
    def screen_left(self) -> float:
        """Seconds from the trigger to the screen's left edge."""
        return self.time_offset - 5 * self.time_scale

    @classmethod
    def parse(cls, v: dict[str, str], channels: int) -> Settings:
        def channel(n):
            q = lambda k: v[f"CHAN{n}:{k}?"]
            return Channel(q("DISP") == "1", q("COUP").upper(), number(q("PROB")), number(q("SCAL")),
                           number(q("OFFS")), q("BWL").upper() != "OFF")
        return cls(v["TRIG:STAT?"].upper(), v["TRIG:SWE?"].upper(), v["TRIG:MODE?"].upper(),
                   v["TRIG:EDGE:SOUR?"].upper(), v["TRIG:EDGE:SLOP?"].upper(), number(v["TRIG:EDGE:LEV?"]),
                   number(v["TIM:SCAL?"]), number(v["TIM:OFFS?"]), number(v["ACQ:SRAT?"]),
                   number(v["ACQ:MDEP?"]), v["ACQ:TYPE?"].upper(), [channel(n) for n in range(1, channels + 1)])


@dataclass
class Readouts:
    frequency: float
    peak_to_peak: float
    rms: float
    mean: float


def measure(trace: Trace) -> Readouts:
    """Readouts from the frame itself, without asking the instrument."""
    v = trace.volts
    if not len(v):
        return Readouts(math.nan, math.nan, math.nan, math.nan)
    low, high = float(v.min()), float(v.max())
    frequency = math.nan
    if high > low:
        centre, band = (high + low) / 2, (high - low) * 0.1
        index = np.flatnonzero(np.abs(v - centre) > band)  # Hysteresis: the points clearly high or low.
        above = v[index] > centre
        edges = index[1:][above[1:] & ~above[:-1]]
        if len(edges) >= 2:
            frequency = (len(edges) - 1) / ((edges[-1] - edges[0]) * trace.x_increment)
    return Readouts(frequency, high - low, float(np.sqrt(np.mean(v**2))), float(v.mean()))


def si(value: float, unit: str, digits: int = 4, trim: bool = False) -> str:
    """Engineering notation: 0.0005 s is "500.0 µs", or "500 µs" trimmed."""
    if not math.isfinite(value):
        return f"--- {unit}"
    if value == 0:
        return f"0 {unit}"
    value = float(f"{value:.{digits}g}")  # Rounded first: 999.96 is 1.000 k, not 1000.0.
    scale, prefix = next(((s, p) for s, p in ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "µ"))
                          if abs(value) >= s), (1e-9, "n"))
    scaled = value / scale
    decimals = min(6, max(0, digits - 1 - math.floor(math.log10(abs(scaled)))))
    text = f"{scaled:.{decimals}f}"
    if trim and "." in text:
        text = text.rstrip("0").rstrip(".")
    return f"{text} {prefix}{unit}"
