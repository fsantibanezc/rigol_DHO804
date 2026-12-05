"""A TCP server that answers like a DHO804 on its SCPI socket: as its programming guide describes it, and
as one with firmware 00.01.04 was found to (README.md, "Tested on a DHO804").
Run it to try the app without an instrument."""

import math
import socket
import struct
import threading
import time
import zlib

import numpy as np

MAX_RATE = 1.25e9
REFUSED = '-200,"Command execute failed"'  # How a DHO804 refuses a setting.
CHUNK_LIMIT = 1_000_000  # Points per WAV:DATA? in RAW; more is refused, as an instrument may (a DHO804
                         # takes 25M: this is for the client's halving retry).
SHORT = {"CHANNEL": "CHAN", "POSITIVE": "POS", "NEGATIVE": "NEG", "NORMAL": "NORM", "SINGLE": "SING",
         "AVERAGES": "AVER", "MAXIMUM": "MAX", "ASCII": "ASC", "ON": "1", "OFF": "0"}
NUMERIC = {"TRIG:EDGE:LEV", "TIM:SCAL", "TIM:OFFS", "ACQ:MDEP"} | {
    f"CHAN{n}:{k}" for n in range(1, 5) for k in ("SCAL", "OFFS", "PROB")}


def short(value: str) -> str:
    v = value.upper()
    for long, s in SHORT.items():
        if v.startswith(long):
            return s + v[len(long):]
    return v


def png(width: int, height: int, rgb: np.ndarray) -> bytes:
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = np.hstack([np.zeros((height, 1), np.uint8), rgb.reshape(height, width * 3)])
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows.tobytes(), 1)) + chunk(b"IEND", b""))


class FakeScope(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.target = f"127.0.0.1:{self.port}"
        self.running = True
        self.mute = False
        self.log = []
        self.errors = []
        self.largest_read = 0
        self.single_delay = 0.0  # Seconds an armed single trigger waits before it triggers,
        self.single_fill = 0.0  # and then takes to fill its record (TD) before it stops.
        self.identify_delay = 0.0  # Seconds before *IDN? is answered.
        self.model = "DHO804"  # DHO802/812: two channels; DHO9xx: 50M memory.
        self.recorded = None  # Points actually in the RAW record, when fewer than the memory depth.
        self.short_reads = False  # WAV:DATA? answers two bytes short.
        self.stop_delay = 0.3  # Seconds STOP takes to stop it: TRIG:STAT? says TD until then (a DHO804: 30 ms).
        self.stopping = None  # When STOP was sent.
        self.start_delay = 0.05  # Seconds RUN takes to start it: TRIG:STAT? says STOP until then (a DHO804:
        self.starting = None  # up to 0.1 s); when RUN was sent.
        self.sweep_before = "AUTO"  # The sweep a single trigger returns to once it has stopped (a DHO804 does).
        self.armed_status = "WAIT"  # TRIG:STAT? of an armed single that has not triggered.
        self.replies = {}  # Query -> the reply to give instead, such as "AUTO" for ACQ:MDEP?.
        self.lose = []  # Queries, such as "TIM:SCAL?", answered but their reply lost, once for each time listed.
        self.refuse = []  # WAV: commands, such as "WAV:SOUR CHAN2", refused once for each time listed.
        self.broken_blocks = 0  # WAV:DATA? replies that break off half way (a DHO804's may, as its timebase
        self.rest_delay = None  # is moved): the rest never comes, or comes this many seconds later.
        self.rest = None  # (when, bytes): the rest of a broken block, sent before the next reply.
        self.armed = None  # When SING armed the trigger.
        self.wave = {"SOUR": "CHAN1", "MODE": "NORM", "FORM": "BYTE", "STAR": 1, "STOP": 1000}
        self.values = {
            "TRIG:SWE": "AUTO", "TRIG:MODE": "EDGE", "TRIG:EDGE:SOUR": "CHAN1", "TRIG:EDGE:SLOP": "POS",
            "TRIG:EDGE:LEV": 0.0, "TIM:SCAL": 5e-4, "TIM:OFFS": 0.0, "ACQ:MDEP": 1e5, "ACQ:TYPE": "NORM",
        }
        for n, scale, on in ((1, 1.0, "1"), (2, 0.5, "1"), (3, 0.2, "1"), (4, 1.0, "0")):
            self.values |= {f"CHAN{n}:DISP": on, f"CHAN{n}:SCAL": scale, f"CHAN{n}:OFFS": 0.0,
                            f"CHAN{n}:COUP": "DC", f"CHAN{n}:PROB": 1.0, f"CHAN{n}:BWL": "OFF"}

    # ---- The signals: 1 kHz, triggered at time 0

    @staticmethod
    def volts(channel: int, t: np.ndarray) -> np.ndarray:
        phase = t * 1000
        if channel == 1:
            v = np.where(phase % 1 < 0.5, 1.5, -1.5)
        elif channel == 2:
            v = np.sin(2 * math.pi * phase)
        elif channel == 3:
            v = 0.4 * (2 * np.abs(2 * ((phase * 3) % 1) - 1) - 1)  # 3 kHz triangle.
        else:
            v = 0.2 * np.cos(2 * math.pi * phase * 0.5)
        return v + np.random.default_rng().normal(0, 0.003, len(t))

    @property
    def stopped(self) -> bool:
        if self.stopping is not None and time.monotonic() - self.stopping >= self.stop_delay:
            self.values["STATE"], self.stopping = "STOP", None
        if self.armed is not None and time.monotonic() - self.armed >= self.single_delay + self.single_fill:
            self.values["STATE"], self.armed = "STOP", None  # The single trigger came,
            self.values["TRIG:SWE"] = self.sweep_before  # and the sweep goes back to what it was.
        return self.values.get("STATE") == "STOP"

    def sample_rate(self) -> float:
        return min(MAX_RATE, self.values["ACQ:MDEP"] / (10 * self.values["TIM:SCAL"]))

    def record_length(self) -> int:
        depth = int(self.values["ACQ:MDEP"])
        return min(depth, self.recorded) if self.recorded else depth

    def preamble(self) -> list:
        n = int(self.wave["SOUR"][4:])
        scale, offset = self.values[f"CHAN{n}:SCAL"], self.values[f"CHAN{n}:OFFS"]
        word = self.wave["FORM"] == "WORD"
        # As a DHO804 answers: the screen's scaling in RAW too, and in RAW the read window's point count,
        # but the record's x origin, wherever the window starts.
        y_inc, y_ref = (scale / 7500, 32768) if word else (scale / 30, 128)
        if self.wave["MODE"] == "RAW":
            points = max(0, self.wave["STOP"] - self.wave["STAR"] + 1)
            return [int(word), 2, points, 1, 1 / self.sample_rate(), self.record_origin(), 0, y_inc,
                    round(offset / y_inc), y_ref]
        scale_t = self.values["TIM:SCAL"]
        return [int(word), 0, 1000, 1, scale_t / 100, self.record_origin(), 0, y_inc, round(offset / y_inc), y_ref]

    def record_origin(self) -> float:
        """Seconds from the trigger to the first point of the record (RAW) or the screen (NORMal)."""
        if self.wave["MODE"] == "RAW":
            return self.values["TIM:OFFS"] - self.record_length() / self.sample_rate() / 2
        return self.values["TIM:OFFS"] - 5 * self.values["TIM:SCAL"]

    def data(self) -> bytes:
        p = self.preamble()
        n = int(self.wave["SOUR"][4:])
        if self.wave["MODE"] == "RAW" and not self.stopped:
            return b""  # A DHO804: an empty block, and no error.
        start, stop = self.wave["STAR"], self.wave["STOP"]
        # The window is used as set: one left from the other mode, past this mode's points, or crossed
        # (a DHO804 takes a STAR past the STOP), is refused.
        limit = self.record_length() if self.wave["MODE"] == "RAW" else 1000
        if stop > limit or start > stop or stop - start + 1 > CHUNK_LIMIT:
            self.errors.append(REFUSED)
            return b""
        self.largest_read = max(self.largest_read, stop - start + 1)
        index = np.arange(start - 1, stop)
        if self.wave["MODE"] != "RAW":
            time.sleep(0.004)  # About an instrument's pace.
        codes = self.volts(n, self.record_origin() + index * p[4]) / p[7] + p[8] + p[9]
        top = 65535 if p[0] else 255
        codes = np.clip(np.round(codes), 0, top)
        data = codes.astype("<u2" if p[0] else np.uint8).tobytes()
        return data[:-2] if self.short_reads else data

    def screen(self) -> bytes:
        y, x = np.mgrid[0:600, 0:1024]
        rgb = np.zeros((600, 1024, 3), np.uint8)
        rgb[..., 2] = 40 + y * 60 // 600
        rgb[(x % 102 == 0) | (y % 75 == 0)] = 70
        t = self.values["TIM:OFFS"] + (x[0] / 1024 - 0.5) * 10 * self.values["TIM:SCAL"]
        row = np.clip(300 - self.volts(1, t) / self.values["CHAN1:SCAL"] * 75, 0, 599).astype(int)
        rgb[row, x[0]] = (255, 216, 77)
        return png(1024, 600, rgb)

    # ---- Commands

    def answer(self, command: str):
        self.log.append(command.lstrip(":"))
        name, _, value = command.partition(" ")
        name = name.upper().lstrip(":")
        value = value.strip()
        block = lambda data: b"#9%09d" % len(data) + data + b"\n"
        text = lambda s: (str(s) + "\n").encode()
        if name in self.replies:
            return text(self.replies[name])
        if self.model.endswith("2") and name.startswith(("CHAN3:", "CHAN4:")):
            self.errors.append('-113,"Undefined header; command cannot be found"')
            return b""  # Not on a two-channel model: no answer.
        if name == "*IDN?":
            time.sleep(self.identify_delay)
            return text(f"RIGOL TECHNOLOGIES,{self.model},DHO8A000000001,00.01.04")
        if name == "*CLS":
            self.errors.clear()
        elif name == "*OPC?":
            return text(1)
        elif name in ("SYST:ERR?", "SYST:ERR:NEXT?"):
            return text(self.errors.pop(0) if self.errors else '0,"No error"')
        elif name == "RUN" and self.armed is not None:
            pass  # A DHO804: a single trigger armed and waiting stays so.
        elif name in ("RUN", "STOP"):
            if name == "STOP" and not self.stopped:
                self.stopping = self.stopping or time.monotonic()
                if self.armed is not None:
                    self.values["TRIG:SWE"] = self.sweep_before
            elif name == "RUN" and self.stopped:
                self.values["STATE"], self.stopping, self.starting = "RUN", None, time.monotonic()
            self.armed = None
        elif name == "SING" or (name == "TRIG:SWE" and short(value).startswith("SING")):
            # The guide: SING is the same as TRIG:SWE SING; it waits for a trigger, then stops.
            if self.values["TRIG:SWE"] != "SING":
                self.sweep_before = self.values["TRIG:SWE"]
            self.values |= {"TRIG:SWE": "SING", "STATE": "WAIT"}
            self.armed, self.stopping = time.monotonic(), None
        elif name == "TFOR":
            if self.armed is not None:  # The guide: forces the single trigger.
                self.armed = time.monotonic() - self.single_delay
        elif name == "CLE":
            pass
        elif name == "AUT":
            self.values |= {"TIM:SCAL": 5e-4, "TIM:OFFS": 0.0, "STATE": "RUN"}
            self.armed = self.stopping = None
        elif name == "TRIG:STAT?":
            if self.stopped:
                return text("STOP")
            if self.starting is not None and time.monotonic() - self.starting < self.start_delay:
                return text("STOP")
            waiting = self.armed is not None and time.monotonic() - self.armed < self.single_delay
            return text(self.armed_status if waiting else "TD")
        elif name == "ACQ:SRAT?":
            return text(f"{self.sample_rate():.5E}")
        elif name.startswith("WAV:") and name[4:] in self.wave:
            key = name[4:]
            if f"{name} {value}" in self.refuse:
                self.refuse.remove(f"{name} {value}")
                self.errors.append(REFUSED)
                return b""
            if key == "SOUR" and self.values.get(f"{short(value)}:DISP", "1") != "1":
                self.errors.append(REFUSED)  # A DHO804: a channel that is off can not be the source.
                return b""
            if key in ("STAR", "STOP"):
                # The guide: 1 to 1000 in NORMal, 1 to the memory depth in RAW.
                limit = self.record_length() if self.wave["MODE"] == "RAW" else 1000
                point = int(value)
                if not 1 <= point <= limit:
                    self.errors.append(REFUSED)
                    return b""
                self.wave[key] = point
            else:
                self.wave[key] = short(value)
        elif name.startswith("WAV:") and name.endswith("?") and name[4:-1] in self.wave:
            return text(self.wave[name[4:-1]])
        elif name == "WAV:PRE?":
            return text(",".join(f"{v:.6E}" if isinstance(v, float) else str(v) for v in self.preamble()))
        elif name == "WAV:DATA?":
            return block(self.data())
        elif name == "DISP:DATA?":
            return block(self.screen())
        elif name.endswith("?") and name[:-1] in self.values:
            v = self.values[name[:-1]]
            return text(f"{v:.6E}" if isinstance(v, float) else v)
        elif name == "ACQ:MDEP":
            # The guide, for a DHO800: 25M with one channel on, 10M with two, 5M with three or four.
            on = sum(self.values[f"CHAN{n}:DISP"] == "1" for n in range(1, 5))
            limit = 25e6 if on <= 1 else 10e6 if on == 2 else 5e6
            limit *= 2 if self.model.startswith("DHO9") else 1  # 50M, 25M or 10M on a DHO900.
            v = value.upper()
            try:
                depth = float(v[:-1]) * {"K": 1e3, "M": 1e6}[v[-1]] if v[-1:] in ("K", "M") else float(v)
            except ValueError:  # AUTO: not simulated.
                depth = math.nan
            if depth not in (1e3, 1e4, 1e5, 1e6, 5e6, 1e7, 2.5e7, 5e7) or depth > limit:
                self.errors.append('-222,"Data out of range"')
            else:
                self.values[name] = depth
        elif name in self.values:
            try:
                self.values[name] = float(value) if name in NUMERIC else short(value)
            except ValueError:
                self.errors.append('-224,"Illegal parameter value"')
        else:
            self.errors.append('-113,"Undefined header; command cannot be found"')
        return b""  # A query the instrument does not know gets no answer.

    def serve(self, connection: socket.socket):
        pending = b""
        with connection:
            while self.running:
                try:
                    data = connection.recv(65536)
                except OSError:
                    return
                if not data:
                    return
                pending += data
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    if self.rest is not None:  # In order: the rest of a broken block before anything else.
                        (when, rest), self.rest = self.rest, None
                        time.sleep(max(0.0, when - time.monotonic()))
                        connection.sendall(rest)
                    replies, path = [], ""
                    for part in filter(None, (c.strip() for c in line.decode().split(";"))):
                        # IEEE 488.2: a header after ";" is relative to the last one's path, unless it
                        # starts with ":" or "*".
                        full = part if part[0] in ":*" or not path else f"{path}:{part}"
                        header = full.lstrip(":").split(" ")[0]
                        if part[0] != "*":
                            path = header.rsplit(":", 1)[0] if ":" in header else ""
                        reply = self.answer(full)
                        if header.upper() in self.lose:
                            self.lose.remove(header.upper())
                        elif reply:
                            replies.append(reply)
                    if replies and not self.mute:
                        # IEEE 488.2: one message, its replies joined by ";" (a data block stays whole).
                        text = all(not r.startswith(b"#") for r in replies)
                        message = b";".join(r.rstrip(b"\n") for r in replies) + b"\n" if text else b"".join(replies)
                        if self.broken_blocks and message.startswith(b"#") and len(message) > 20:
                            self.broken_blocks -= 1
                            half = len(message) // 2
                            message, rest = message[:half], message[half:]
                            if self.rest_delay is not None:
                                self.rest = (time.monotonic() + self.rest_delay, rest)
                        connection.sendall(message)

    def run(self):
        while self.running:
            try:
                connection, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self.serve, args=(connection,), daemon=True).start()

    def close(self):
        self.running = False
        self.server.close()


if __name__ == "__main__":
    fake = FakeScope()
    fake.start()
    print(f"uv run dholink --host {fake.target}", flush=True)
    fake.join()
