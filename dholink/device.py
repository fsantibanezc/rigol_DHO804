"""SCPI to a Rigol DHO800/DHO900 over USB (the kernel's USBTMC driver) or LAN (its SCPI socket)."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import glob
import math
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RIGOL_VENDOR = "1ab1"
LAN_PORT = 5555
SCREEN_POINTS = 1000  # A NORMal read: the screen's 10 divisions, 100 points each.
CHUNK_POINTS = 1_000_000  # Points per RAW read: a DHO804 sends 25M in one, but 1M at a time is quickest.
SMALLEST_CHUNK = 1000  # A refused read is tried again at half the size, down to this.
BROKEN_TRIES = 5  # Times a capture reads again a part whose reply broke off, before it gives up.
STOP_TIME = 3  # Seconds an instrument may take to stop, saying TD meanwhile (a DHO804: 30 ms).
START_TIME = 1  # Seconds it may take to start, saying STOP meanwhile (a DHO804: up to 0.1 s).
STALL_TIME = 1.5  # Seconds without more of a block: it broke off (a DHO804's may, as its timebase is moved).
RESYNC_TIME = 3  # Seconds for the instrument to answer a *IDN? after a reply that did not come.


def restarts(command: str) -> bool:
    """Whether a command starts acquiring again, ending a stop that may still be under way."""
    header = command.lstrip(":").upper().split(" ")[0]
    single = header.startswith("TRIG:SWE") and command.upper().split(" ")[-1].startswith("SING")
    return header in ("RUN", "SING", "SINGLE", "AUT", "AUTOSET", "*RST") or single
# WORD samples. The guide does not give the byte order: to check on the instrument.
WORD = np.dtype("<u2")

# linux/usb/tmc.h
USBTMC_IOCTL_SET_TIMEOUT = 0x40045B0A  # _IOW('[', 10, __u32), milliseconds.
# Bytes asked for per USB read. A DHO804 sends at most 24 564 bytes per USBTMC transfer: asked for
# more, it breaks the transfer's framing, and its USB stops answering until it is replugged.
USB_READ_SIZE = 16384


class LinkError(Exception):
    """The link is lost or out of step: close the scope and open it again."""


class ScopeError(Exception):
    """The instrument refused a request; the link is still good."""


class ReplyError(ScopeError):
    """A reply did not come, or broke off (a DHO804 may, while its controls are being used); the session
    is back in step with the instrument."""


class _Timeout(LinkError):
    """No more of a reply came in time."""


@dataclass
class Trace:
    channel: int
    x_increment: float
    x_origin: float  # Seconds from the trigger to the first sample.
    y_increment: float
    y_origin: float
    volts: np.ndarray  # At the probe tip.

    @property
    def time(self) -> np.ndarray:
        return self.x_origin + np.arange(len(self.volts)) * self.x_increment


@dataclass
class Frame:
    sequence: int
    traces: list[Trace]


def number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float("nan")


def parse_preamble(text: str) -> list[float]:
    """format, type, points, count, x-increment, x-origin, x-reference, y-increment, y-origin, y-reference."""
    try:
        fields = [float(x) for x in text.split(",")]
    except ValueError:
        fields = []
    if len(fields) != 10:
        raise LinkError(f"unexpected waveform preamble: {text!r}")
    return fields


def to_trace(channel: int, preamble: list[float], data: bytes) -> Trace:
    """Volts from the samples: (code - y-origin - y-reference) x y-increment."""
    dtype = WORD if preamble[0] == 1 else np.dtype(np.uint8)
    if len(data) % dtype.itemsize:
        raise LinkError(f"waveform data of {len(data)} bytes is not whole samples")
    codes = np.frombuffer(data, dtype)
    _, _, _, _, x_increment, x_origin, _, y_increment, y_origin, y_reference = preamble
    volts = (codes - y_origin - y_reference) * y_increment
    return Trace(channel, x_increment, x_origin, y_increment, y_origin, volts)


CSV_BLOCK = 500_000  # Rows written at a time, for progress: about half a second each.


def save_csv(path, frame: Frame, progress=None) -> int:
    """Writes `time_s,ch1_V,...` (the channels that are on); returns the number of rows.
    `progress` is told the part written, 0 to 1. The file appears whole or not at all: it is written
    as `<path>.part`, renamed when complete, and removed if anything (`progress` too) raises."""
    if not frame.traces:
        raise ValueError("the frame has no traces: no channel was read")
    rows = min(len(t.volts) for t in frame.traces)
    first = frame.traces[0]
    columns, names, formats = [first.time[:rows]], ["time_s"], ["%.15g"]  # ps at 1000 s.
    for t in frame.traces:
        columns.append(t.volts[:rows])
        names.append(f"ch{t.channel}_V")
        formats.append("%.6g")
    part = f"{os.fspath(path)}.part"
    try:
        with open(part, "w") as f:
            f.write(",".join(names) + "\n")
            for start in range(0, rows, CSV_BLOCK):
                block = np.column_stack([c[start:start + CSV_BLOCK] for c in columns])
                np.savetxt(f, block, fmt=formats, delimiter=",")
                if progress:
                    progress(min(rows, start + CSV_BLOCK) / rows)
        os.replace(part, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(part)
        raise
    return rows


# ---- Links: bytes to and from the instrument


class UsbTmcLink:
    """/dev/usbtmcN. Each write is one message; each read returns what the instrument sends next."""

    slice = None  # A read can not be interrupted: it waits for the whole timeout.

    def __init__(self, path: str):
        self.name = f"USB {path}"
        try:
            self.fd = os.open(path, os.O_RDWR)
        except OSError as e:
            reason = {errno.EACCES: "no permission. Install 70-dholink.rules.",
                      errno.EBUSY: "in use by another program."}.get(e.errno, e.strerror)
            raise LinkError(f"{path}: {reason}") from e
        # No USBTMC CLEAR: after one, a DHO804 (firmware 00.01.04) drops the reply to the next query.
        # Nor is it needed: a reply left unread by an earlier session is dropped by the next command.
        self._timeout = None

    def write(self, data: bytes):
        try:
            os.write(self.fd, data)
        except OSError as e:
            raise LinkError(f"write failed: {e.strerror}") from e

    def read(self, timeout: float) -> bytes:
        ms = max(100, int(timeout * 1000))
        try:
            if ms != self._timeout:
                fcntl.ioctl(self.fd, USBTMC_IOCTL_SET_TIMEOUT, struct.pack("I", ms))
                self._timeout = ms
            return os.read(self.fd, USB_READ_SIZE)
        except OSError as e:
            if e.errno == errno.ETIMEDOUT:
                return b""
            raise LinkError(f"read failed: {e.strerror}") from e

    def close(self):
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class SocketLink:
    """The instrument's raw SCPI socket."""

    slice = 0.1  # Reads wait this long at most, so a cancel is noticed.

    def __init__(self, host: str, port: int = LAN_PORT):
        self.host = host
        self.name = f"LAN {host}" if port == LAN_PORT else f"LAN {host}:{port}"
        try:
            self.sock = socket.create_connection((host, port), timeout=3)
        except (OSError, UnicodeError, ValueError) as e:  # UnicodeError: a name the resolver refuses.
            raise LinkError(f"{host}:{port}: {getattr(e, 'strerror', None) or e}") from e
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def write(self, data: bytes):
        try:
            self.sock.settimeout(5)
            self.sock.sendall(data)
        except OSError as e:
            raise LinkError(f"write failed: {e.strerror or e}") from e

    def read(self, timeout: float) -> bytes:
        try:
            self.sock.settimeout(max(0.001, timeout))
            data = self.sock.recv(1 << 20)
        except socket.timeout:
            return b""
        except OSError as e:
            raise LinkError(f"read failed: {e.strerror or e}") from e
        if not data:
            raise LinkError("the instrument closed the connection")
        return data

    def close(self):
        self.sock.close()


def find_usb() -> str | None:
    """The first /dev/usbtmcN made by a Rigol instrument."""
    for device in sorted(glob.glob("/sys/class/usbmisc/usbtmc*")):
        try:
            vendor = Path(device, "device", "..", "idVendor").read_text().strip()
        except OSError:
            continue
        if vendor == RIGOL_VENDOR:
            return f"/dev/{os.path.basename(device)}"
    return None


def open_link(target: str | None):
    """None: the first Rigol on USB. A /dev path: that USBTMC device. Otherwise `host` or `host:port`."""
    if target is None:
        target = find_usb()
        if target is None:
            raise LinkError("No Rigol instrument found on USB")
    if target.startswith("/dev/"):
        return UsbTmcLink(target)
    host, port = parse_address(target)
    return SocketLink(host, port)


def parse_address(text: str) -> tuple[str, int]:
    """`host`, `host:port`, `[v6]:port` or a bare IPv6 address; a pasted http:// URL is taken too."""
    text = text.strip()
    if "://" in text:
        text = text.split("://", 1)[1]
    text = text.split("/", 1)[0]
    if text.startswith("["):
        host, _, rest = text[1:].partition("]")
        port = rest[1:] if rest.startswith(":") else ""
    elif text.count(":") == 1:
        host, _, port = text.partition(":")
    else:
        host, port = text, ""
    if not host or (port and not (port.isascii() and port.isdigit() and 0 < int(port) < 65536)):
        raise LinkError(f"not an address: {text!r}")
    return host, int(port) if port else LAN_PORT


# ---- The instrument


class Scope:
    """One SCPI session. Not thread-safe, except `cancel`."""

    def __init__(self, target: str | None = None):
        self.link = open_link(target)
        self.name = self.link.name
        self.host = getattr(self.link, "host", None)  # On LAN, for the instrument's web page.
        self._cancelled = threading.Event()
        self._stop_sent = -math.inf  # When STOP was last sent,
        self._run_sent = -math.inf  # and RUN, SINGLE, AUTOSET, ...
        self._buffer = bytearray()
        self._wave: dict[str, str] = {}
        self._preambles: dict[int, tuple[float, tuple]] = {}  # Screen preambles: when read, and what.
        self._sequence = 0
        try:
            self.identity = self._identify()
        except BaseException:
            self.close()
            raise
        self.model, self.serial, self.version = self.identity[1:4]
        self.channels = 2 if self.model.endswith("2") else 4  # DHO802, DHO812: two and EXT.

    def _identify(self) -> list[str]:
        fields = self.query("*IDN?").split(",")
        if len(fields) < 4 or not fields[0].upper().startswith("RIGOL"):
            raise LinkError(f"{self.name}: not a Rigol instrument ({','.join(fields)})")
        return [f.strip() for f in fields]

    def close(self):
        self.link.close()

    def cancel(self):
        """Makes a running exchange fail as soon as it can; may be called from another thread."""
        self._cancelled.set()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ---- Exchanges

    def _fill(self, deadline: float):
        """Waits for more bytes, until the deadline."""
        while True:
            if self._cancelled.is_set():
                raise LinkError("cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _Timeout("timed out waiting for the instrument")
            data = self.link.read(min(remaining, self.link.slice or remaining))
            if data:
                self._buffer += data
                return

    def _take(self, size: int) -> bytes:
        data = bytes(self._buffer[:size])
        del self._buffer[:size]
        return data

    def _send(self, command: str):
        prefix = "" if command[:1] in (":", "*") else ":"
        try:
            data = f"{prefix}{command}\n".encode("ascii")
        except UnicodeEncodeError as e:
            raise ValueError(f"not an ASCII command: {command!r}") from e
        self.link.write(data)
        if command.lstrip(":").upper() == "STOP":
            self._stop_sent, self._run_sent = time.monotonic(), -math.inf
        elif restarts(command):
            self._stop_sent, self._run_sent = -math.inf, time.monotonic()

    def send(self, command: str):
        """Sends a command without waiting. It may change the waveform settings (WAV:..., *RST),
        so they are sent again before the next read."""
        self._forget()
        self._send(command)

    def _resync(self, command: str, error: _Timeout):
        """After a reply that did not come, or broke off: drops what came of it, and finds the reply to a
        `*IDN?` past whatever more of it may still come. ReplyError when that works; LinkError if not."""
        if not hasattr(self, "identity"):  # Still opening: not known to be an instrument that answers.
            raise error
        self._buffer.clear()
        self._forget()
        self._send("*IDN?")
        marker = self.identity[0].encode("ascii", "replace")
        deadline = time.monotonic() + RESYNC_TIME
        while (start := self._buffer.find(marker)) < 0 or (end := self._buffer.find(b"\n", start)) < 0:
            try:
                self._fill(deadline)
            except _Timeout:
                raise error from None
        del self._buffer[:end + 1]
        raise ReplyError(f"{command}: {error}")

    def query(self, command: str, timeout: float = 3) -> str:
        """The reply. ReplyError if it does not come (the session is still good); LinkError if the
        instrument does not answer at all."""
        if ";" in command:  # Commands may come before the query: as for send().
            self._forget()
        self._send(command)
        deadline = time.monotonic() + timeout
        try:
            while (end := self._buffer.find(b"\n")) < 0:
                self._fill(deadline)
        except _Timeout as e:
            self._resync(command, e)
        return self._take(end + 1).decode("ascii", "replace").strip()

    def query_block(self, command: str, timeout: float = 5, progress=None) -> bytes:
        """A definite-length block: #N, N digits of length, the bytes, LF. ReplyError if it does not
        come, or breaks off (the session is still good); LinkError if the instrument does not answer."""
        try:
            return self._block(command, timeout, progress)
        except _Timeout as e:
            self._resync(command, e)

    def _block(self, command: str, timeout: float, progress) -> bytes:
        self._send(command)
        deadline = time.monotonic() + timeout
        while len(self._buffer) < 2:
            self._fill(deadline)
        if self._buffer[:1] != b"#" or self._buffer[1] not in b"0123456789":
            raise LinkError(f"{command}: expected a data block, got {bytes(self._buffer[:40])!r}")
        digits = int(chr(self._buffer[1]))
        while len(self._buffer) < 2 + digits:
            self._fill(deadline)
        length = self._take(2 + digits)[2:]
        if not (length.isascii() and length.isdigit()):
            raise LinkError(f"{command}: bad block length {length!r}")
        size = int(length)
        while len(self._buffer) < size + 1:  # The block and its LF.
            self._fill(time.monotonic() + STALL_TIME)  # Arriving: broken off if it stops.
            if progress:
                progress(min(1.0, len(self._buffer) / max(1, size)))
        block = self._take(size)
        if self._buffer[:1] == b"\n":
            self._take(1)
        return block

    def command(self, command: str, timeout: float = 3) -> str | None:
        """Sends a command; returns the instrument's error, or None. `timeout` is for the command to
        finish: the error query waits behind it. Not for queries: use `query`."""
        if "?" in command:
            raise ValueError(f"{command!r} is a query: use query()")
        self._send("*CLS")  # Errors left by earlier commands are not this one's.
        self.send(command)
        error = self.query("SYST:ERR?", timeout)
        return None if error.startswith("0") else error

    # ---- Waveforms

    def _set_wave(self, key: str, value):
        """WAV:<key> <value>, unless the instrument has it already."""
        if self._wave.get(key) != str(value):
            self._send(f"WAV:{key} {value}")
            self._wave[key] = str(value)
            if key == "MODE":  # The range allowed changes with the mode: set it again.
                self._wave.pop("STAR", None)
                self._wave.pop("STOP", None)

    def _set_range(self, start: int, stop: int):
        # The start may not pass the stop, so the order depends on the way the range moves.
        if "STOP" not in self._wave:
            self._set_wave("STAR", 1)
        if start > int(self._wave.get("STOP", 0)):
            self._set_wave("STOP", stop)
            self._set_wave("STAR", start)
        else:
            self._set_wave("STAR", start)
            self._set_wave("STOP", stop)

    def _select(self, channel: int, mode: str):
        self._set_wave("SOUR", f"CHAN{channel}")
        self._set_wave("MODE", mode)
        self._set_wave("FORM", "WORD")

    def _forget(self):
        """The waveform settings and preambles kept are no longer known to be the instrument's."""
        self._wave.clear()
        self._preambles.clear()

    def frame(self, channels: list[int], timeout: float = 5, preamble_age: float = 0) -> Frame:
        """What the screen shows: 1000 points of each channel in `channels`. A channel's preamble is
        read again when older than `preamble_age` seconds (a slow query after a source change), or
        after any command. A channel the instrument refuses to read twice is left out of this frame,
        as its data may be another channel's."""
        self._send("*CLS")  # So an error read below is this frame's.
        traces, now = [], time.monotonic()
        for n in channels:  # Quick: one error check for them all.
            self._select(n, "NORM")
            self._set_range(1, SCREEN_POINTS)
            if n not in self._preambles or now - self._preambles[n][0] > preamble_age:
                self._preambles[n] = (now, parse_preamble(self.query("WAV:PRE?")))
            preamble = self._preambles[n][1]
            data = self.query_block("WAV:DATA?", timeout)
            if len(data) != int(preamble[2]) * (2 if preamble[0] == 1 else 1):
                break
            traces.append(to_trace(n, preamble, data))
        else:
            if self.query("SYST:ERR?").startswith("0"):
                self._sequence += 1
                return Frame(self._sequence, traces)
        # Something refused: each channel again, with its own check, its source set again.
        self._send("*CLS")
        self._forget()
        traces = []
        for n in channels:
            for attempt in range(2):
                self._select(n, "NORM")
                self._set_range(1, SCREEN_POINTS)
                preamble = parse_preamble(self.query("WAV:PRE?"))
                data = self.query_block("WAV:DATA?", timeout)
                # A refused setting leaves the last channel's preamble and data, and the cache wrong.
                size = 2 if preamble[0] == 1 else 1
                if self.query("SYST:ERR?").startswith("0") and len(data) == int(preamble[2]) * size:
                    traces.append(to_trace(n, preamble, data))
                    break
                self._send("*CLS")
                self._forget()
        self._sequence += 1
        return Frame(self._sequence, traces)

    def stopped(self) -> bool:
        return self.query("TRIG:STAT?") == "STOP"

    def wait_stopped(self, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while not self.stopped():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return True

    def capture(self, channels: list[int], timeout: float = 10, progress=None) -> Frame:
        """Every sample in memory, for each channel in `channels`. The record can only be read
        stopped. A running instrument is stopped for the read, which keeps the acquisition it had,
        and then runs again. A single trigger is never stopped, as a trigger arriving meanwhile would
        be lost: an acquisition that may be under way is given a record's time to finish, and an
        armed trigger that has not fired is a ScopeError. ScopeError too when the instrument refuses
        part of the record."""
        self._send("*CLS")  # So an error read below is this capture's.
        # The sweep before and after the status: a single that ends puts the sweep back, then says STOP,
        # and one may be started between the two. Either way, a single is not taken for running.
        single = self.query("TRIG:SWE?").upper().startswith("SING")
        status = self.query("TRIG:STAT?")
        if status != "STOP" and (left := self._stop_sent + STOP_TIME - time.monotonic()) > 0:
            # Stopping, not running: not to be stopped by the capture and run again after it.
            if not self.wait_stopped(left):
                raise ScopeError("the instrument did not stop")
            status = "STOP"
        elif status == "STOP" and (left := self._run_sent + START_TIME - time.monotonic()) > 0:
            # Starting, not stopped: stopped for the read, and run again after it.
            deadline = time.monotonic() + left
            while status == "STOP" and time.monotonic() < deadline:
                time.sleep(0.05)
                status = self.query("TRIG:STAT?")
        single = self.query("TRIG:SWE?").upper().startswith("SING") or single
        resume = None
        traces = []
        try:
            if status != "STOP" and single:
                finished = False
                if status != "WAIT":
                    # TD, RUN or AUTO: maybe triggered and filling its record (the guide does not say
                    # which these mean in a single sweep). A record's time is long enough to finish.
                    depth, rate = number(self.query("ACQ:MDEP?")), number(self.query("ACQ:SRAT?"))
                    record = depth / rate if rate > 0 and depth >= 0 else 0
                    finished = self.wait_stopped(min(timeout, record + 0.5))
                if not finished:
                    status = self.query("TRIG:STAT?")  # As it is now: it may have been read before SING.
                    raise ScopeError({
                        "WAIT": "a single trigger is armed and waiting: save once it has triggered, "
                                "or press STOP first",
                        "TD": "the single acquisition has triggered and is still recording: save once "
                              "it has stopped",
                    }.get(status, f"a single acquisition is armed or recording ({status}): save once "
                                  "it has stopped"))
            elif status != "STOP":
                resume = "RUN"
                self._send("STOP")
                if not self.wait_stopped(STOP_TIME):
                    raise ScopeError("the instrument did not stop")
            # The record's length: the preamble's point count is the read window's (on a DHO804).
            # ACQ:MDEP? is a number even in AUTO memory depth.
            depth = number(self.query("ACQ:MDEP?"))
            if not depth >= 1:
                raise ScopeError(f"the memory depth is not known ({depth}): choose one to save the record")
            points = int(depth)
            for i, n in enumerate(channels):
                for attempt in range(2):
                    self._select(n, "RAW")
                    self._set_range(1, min(CHUNK_POINTS, points))  # A window within the record.
                    preamble = parse_preamble(self.query("WAV:PRE?"))
                    # A refused setting leaves the last channel's preamble, and its volts per code.
                    if (error := self.query("SYST:ERR?")).startswith("0"):
                        break
                    self._send("*CLS")
                    self._forget()
                else:
                    raise ScopeError(f"the instrument refused to read CH{n}: {error}")
                parts, start, chunk, broken = [], 1, CHUNK_POINTS, 0
                size = 2 if preamble[0] == 1 else 1
                while start <= points:
                    stop = min(points, start + chunk - 1)
                    self._set_range(start, stop)
                    try:
                        part = self.query_block("WAV:DATA?", timeout)
                    except ReplyError as e:  # Broken off, not refused: read again, at the same size.
                        broken += 1
                        if broken >= BROKEN_TRIES:
                            raise ScopeError(f"points {start} to {stop} of CH{n} did not come whole "
                                             f"in {broken} tries: {e}") from e
                        self._send("*CLS")
                        continue  # The resync forgot the window: it is set again.
                    # A refused STAR or STOP leaves the last window: its data again, the same length.
                    error = self.query("SYST:ERR?")
                    if error.startswith("0") and len(part) == (stop - start + 1) * size:
                        parts.append(part)
                        start, broken = stop + 1, 0
                        if progress:
                            progress((i + stop / points) / len(channels))
                        continue
                    self._send("*CLS")
                    self._forget()  # The instrument may not have taken STAR or STOP.
                    if chunk > SMALLEST_CHUNK:  # It may allow fewer points per read.
                        chunk = max(SMALLEST_CHUNK, chunk // 2)
                        continue
                    raise ScopeError(f"the instrument refused points {start} to {stop} of CH{n} "
                                     f"({len(part)} bytes): {error}")
                traces.append(to_trace(n, preamble, b"".join(parts)))
        finally:
            if resume:
                self._send(resume)
        self._sequence += 1
        return Frame(self._sequence, traces)

    def screen(self) -> bytes:
        """The instrument's screen as a PNG file."""
        return self.query_block("DISP:DATA? PNG", 10)
