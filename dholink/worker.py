"""The thread that owns the instrument: polls it, and runs the window's requests between polls."""

from __future__ import annotations

import math
import queue
import time
import traceback
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from .device import START_TIME, STOP_TIME, LinkError, ReplyError, Scope, ScopeError, restarts, save_csv
from .settings import DEPTHS, DEPTHS_900, TIMEBASES, VOLTS, VOLTS_900, Settings, plain, queries, step

PAUSED = ""
MIRROR_STATUS = ["TRIG:STAT?", "ACQ:SRAT?", "ACQ:MDEP?", "ACQ:TYPE?"]  # A target: no connection until another is chosen.

class Worker(QThread):
    connected = Signal(object)  # The Scope: model, version, channels, name.
    disconnected = Signal(str, str)  # Why, and what the worker does next.
    settings_changed = Signal(object)
    frame_ready = Signal(object)
    screen_ready = Signal(bytes)
    fps_changed = Signal(float)
    message = Signal(str)
    saved = Signal(str)
    progress = Signal(float)  # Of a CSV capture: 0 to 1, or -1 when it ended.

    def __init__(self, folder: Path, target: str | None = None):
        super().__init__()
        self.folder = folder
        self.target = target  # None: the first Rigol on USB; a /dev path; `host[:port]`; or PAUSED.
        self._generation = 0  # Counts target changes: a session ends when it changes, even back to its own.
        self.mirror = False
        self._running = True
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._scope: Scope | None = None
        self._values: dict[str, str] = {}
        self._stop_sent = -math.inf  # When STOP was sent, until it stopped;
        self._run_sent = -math.inf  # RUN (or SINGLE, AUTOSET, ...), until it started,
        self._run_shown = "RUN"  # and the status shown meanwhile.
        self._queries: list[str] = []

    # ---- Called by the window

    def stop(self, timeout_ms: int | None = None) -> bool:
        """Ends the thread; False if it is still busy after `timeout_ms` (opening a link, or a
        USB read, can not be interrupted)."""
        self._running = False
        if scope := self._scope:
            scope.cancel()
        return self.wait() if timeout_ms is None else self.wait(timeout_ms)

    def connect_to(self, target: str | None):
        """Drops the current link and opens `target`; nothing if `target` is the current link."""
        if target == self.target and self._scope is not None:
            return
        self.target = target
        self._generation += 1
        if scope := self._scope:
            scope.cancel()

    def command(self, text: str):
        self._jobs.put(lambda: self._command(text))

    def adjust(self, what: str, direction: float):
        """Steps a setting from its value at the time the request runs, so quick clicks add up."""
        self._jobs.put(lambda: self._adjust(what, direction))

    def run_stop(self):
        def toggle():
            if "TRIG:STAT?" in self._values:  # Not yet read: the state is unknown.
                self._command("RUN" if self._values["TRIG:STAT?"] == "STOP" else "STOP")
        self._jobs.put(toggle)

    def save_csv(self):
        self._jobs.put(self._save_csv)

    # ---- Thread

    def run(self):
        while self._running:
            generation, target = self._generation, self.target
            if target == PAUSED:
                self.disconnected.emit("Disconnected.", "")
                while self._running and self.target == PAUSED:
                    time.sleep(0.05)
                continue
            try:
                scope = Scope(target)
            except Exception as e:  # LinkError, or anything else: the thread must live on.
                if not isinstance(e, LinkError):
                    traceback.print_exc()
                if self._generation == generation:  # Not news about a target already given up.
                    self.disconnected.emit(str(e), self._next(target))
                self._idle(1, generation)
                continue
            if self._generation != generation or not self._running:  # Changed while it was opening.
                scope.close()
                continue
            self._scope = scope
            try:
                self._jobs = queue.SimpleQueue()  # Requests for the old connection.
                self._queries = queries(scope.channels)
                self._values = {}
                self._stop_sent = self._run_sent = -math.inf
                self._pending = list(self._queries)
                self._rotation = 0
                self._signature = None
                self.connected.emit(scope)
                self._poll(scope, generation)
            except Exception as e:
                if not isinstance(e, LinkError):
                    traceback.print_exc()
                if self._running and self._generation == generation:
                    print(f"dholink: {e}; reconnecting")
                    self.disconnected.emit(f"Lost the instrument: {e}", self._next(target))
                    self._idle(0.5, generation)
            finally:
                self._scope = None
                scope.close()
            if self._running and self._generation != generation and self.target != PAUSED:  # Left it.
                self.disconnected.emit(f"Leaving {scope.name}.", self._next(self.target))

    @staticmethod
    def _next(target) -> str:
        return "Searching USB…" if target is None else "" if target == PAUSED else f"Connecting to {target}…"

    def _idle(self, seconds: float, generation: int):
        end = time.monotonic() + seconds
        while self._running and self._generation == generation and time.monotonic() < end:
            time.sleep(0.05)

    def _poll(self, scope: Scope, generation: int):
        count, since = 0, time.monotonic()
        self._mirrored = False
        while self._running and self._generation == generation:
            try:
                self._poll_once(scope)
            except ScopeError as e:  # A reply that did not come, or broke off: the session is still good.
                print(f"dholink: {e}; carrying on")
            count += 1
            if (elapsed := time.monotonic() - since) >= 1:
                self.fps_changed.emit(count / elapsed)
                count, since = 0, time.monotonic()

    def _poll_once(self, scope: Scope):
        while not self._jobs.empty():
            self._jobs.get()()
        if self.mirror:
            self.screen_ready.emit(scope.screen())
            # The top bar's status: the rest is read when the scope view comes back.
            complete = len(self._values) == len(self._queries)
            self._read_and_tell(scope, MIRROR_STATUS if complete else self._queries)
            self._mirrored = True
        else:
            if self._mirrored:  # Settings were not all read while mirroring: all of them, before drawing.
                self._read_and_tell(scope, self._queries)
                self._mirrored = False
            self._poll_scope(scope)

    def _read_and_tell(self, scope: Scope, batch: list[str]):
        before = dict(self._values)
        self._read_settings(scope, batch)
        if self._values != before and len(self._values) == len(self._queries):
            self.settings_changed.emit(self._settings())

    def _settings(self) -> Settings:
        return Settings.parse(self._values, self._scope.channels)

    def _read_settings(self, scope: Scope, batch: list[str]):
        for i, q in enumerate(batch):
            try:
                self._values[q] = scope.query(q)
            except ScopeError:  # A reply that did not come: it and the rest are read next time.
                self._pending[:0] = [r for r in batch[i:] if r in self._queries and r not in self._pending]
                raise
            if q == "TRIG:STAT?":
                self._show_status(time.monotonic())

    def _show_status(self, read: float):
        # A RUN or STOP sent takes a moment, the instrument saying the old status meanwhile: the new one
        # is shown, and toggled from, until the instrument says it, or for the most it may take. Timed
        # from when the status was read: a reply lost after it may hold up the next read for seconds.
        if self._values["TRIG:STAT?"] == "STOP":
            self._stop_sent = -math.inf
            if read - self._run_sent < START_TIME:
                self._values["TRIG:STAT?"] = self._run_shown
        else:
            self._run_sent = -math.inf
            if read - self._stop_sent < STOP_TIME:
                self._values["TRIG:STAT?"] = "STOP"

    def _poll_scope(self, scope: Scope):
        # Settings are read when a frame or a command shows they may have changed; the trigger
        # status and which channels are on every frame; and one other setting per frame in turn,
        # for changes made on the instrument that the waveforms do not show.
        if len(self._values) < len(self._queries):
            batch, self._pending = self._pending, []
        else:
            batch, self._pending = self._pending[:6], self._pending[6:]
            batch.append(self._queries[self._rotation])
            self._rotation = (self._rotation + 1) % len(self._queries)
        before = dict(self._values)
        every = ["TRIG:STAT?"] + [f"CHAN{n}:DISP?" for n in range(1, scope.channels + 1)]
        self._read_settings(scope, every + [q for q in batch if q not in every])
        settings = self._settings()
        if self._values != before:
            self.settings_changed.emit(settings)
        # A preamble kept a second: read again (slowly) after a source change, it makes a frame slow.
        frame = scope.frame([n for n, c in enumerate(settings.channels, 1) if c.enabled], preamble_age=1)
        self._notice(frame)
        self.frame_ready.emit(frame)
        if settings.stopped:
            time.sleep(0.15)  # The same picture: no need to read it as fast as possible.

    def _refresh(self, *prefixes: str):
        self._pending += [q for q in self._queries if q.startswith(prefixes) and q not in self._pending]

    def _notice(self, frame):
        """Queues the settings behind whatever changed in the frame since the last one."""
        signature = {t.channel: (t.x_increment, t.x_origin, t.y_increment, t.y_origin) for t in frame.traces}
        before, self._signature = self._signature, signature
        if before is None or before == signature:
            return
        for ch in before.keys() & signature.keys():
            if before[ch][:2] != signature[ch][:2]:
                self._refresh("TIM:", "ACQ:")
            if before[ch][2:] != signature[ch][2:]:
                self._refresh(f"CHAN{ch}:", "TRIG:EDGE:LEV?")

    # ---- Requests

    def _command(self, text: str):
        scope = self._scope
        try:
            error = scope.command(text, 15 if text in ("AUT", "AUToset") else 3)  # Autoset takes seconds.
        except ReplyError as e:  # Sent, but whether it was taken is not known: all is read again.
            self.message.emit(f"{text}: {e}")
            self._refresh("")
            return
        if error:
            self.message.emit(f"{text}: {error}")
        header, _, value = text.partition(" ")
        if not error and f"{header}?" in self._values:
            self._values[f"{header}?"] = value  # Until it is read back.
        if not error and header in ("RUN", "STOP", "SING"):  # Shown until the instrument is read.
            self._values["TRIG:STAT?"] = {"RUN": "RUN", "STOP": "STOP", "SING": "WAIT"}[header]
        if not error and header == "STOP":
            self._stop_sent, self._run_sent = time.monotonic(), -math.inf
        elif not error and restarts(text):  # RUN, SING, AUT, ...: running, whatever the instrument says yet.
            self._stop_sent, self._run_sent = -math.inf, time.monotonic()
            self._run_shown = "WAIT" if "SING" in text.upper() else "RUN"
        if header.startswith("CHAN"):
            self._refresh(header.split(":")[0] + ":", "TRIG:EDGE:LEV?", "ACQ:")
        elif header.startswith(("TIM:", "ACQ:")):
            self._refresh("TIM:", "ACQ:")
        elif header.startswith("TRIG:"):
            self._refresh("TRIG:")
        else:  # RUN, AUT, ...: anything may have changed. All of it before the next frame is drawn.
            self._read_settings(scope, self._queries)
        if len(self._values) == len(self._queries):
            self.settings_changed.emit(self._settings())

    def _adjust(self, what: str, direction: float):
        if len(self._values) < len(self._queries):
            return
        s = self._settings()
        dho900 = self._scope.model.upper().startswith("DHO9")
        volts, depths = (VOLTS_900, DEPTHS_900) if dho900 else (VOLTS, DEPTHS)
        if what == "time":
            text = f"TIM:SCAL {plain(step(TIMEBASES, s.time_scale, direction))}"
        elif what == "delay":
            text = f"TIM:OFFS {plain(s.time_offset + direction * s.time_scale if direction else 0)}"
        elif what == "depth":
            depth = s.depth if math.isfinite(s.depth) else depths[0] / 2 if direction > 0 else depths[-1] * 2
            text = f"ACQ:MDEP {plain(step(depths, depth, direction))}"  # From AUTO: an end of the table.
        elif what == "level":
            n = s.source_channel
            scale = s.channels[n - 1].scale if n else 1
            text = f"TRIG:EDGE:LEV {plain(s.level + direction * scale)}"
        else:
            n = int(what[-1])
            c = s.channels[n - 1]
            if what.startswith("scale"):
                probe = c.probe if c.probe > 0 else 1
                text = f"CHAN{n}:SCAL {plain(step(volts, c.scale / probe, direction) * probe)}"
            else:
                text = f"CHAN{n}:OFFS {plain(c.offset + direction * c.scale if direction else 0)}"
        if "nan" in text or "inf" in text:  # A value the instrument gave that is not a number.
            self.message.emit(f"{text.split()[0]}: the instrument's current value is unknown")
            return
        self._command(text)

    def path(self, suffix: str) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        stamp = f"{datetime.now():%Y-%m-%d_%H-%M-%S-%f}"[:-3]  # To the millisecond.
        return self.folder / f"scope-{stamp}{suffix}"

    def _save_csv(self):
        scope, generation = self._scope, self._generation
        self.progress.emit(0)

        def written(part):  # Writing can take a while: it ends with the session, or the app.
            if not self._running or self._generation != generation:
                raise LinkError("cancelled")
            self.progress.emit(0.5 + part / 2)

        try:
            self._read_settings(scope, self._queries)  # Fresh: after Mirror, they may be old.
            self.settings_changed.emit(self._settings())
            channels = [n for n, c in enumerate(self._settings().channels, 1) if c.enabled]
            if not channels:
                self.message.emit("No channel is on")
                return
            # Half the bar each: reading over USB or LAN, and writing the text, take about as long.
            frame = scope.capture(channels, progress=lambda part: self.progress.emit(part / 2))
            path = self.path(".csv")
            save_csv(path, frame, progress=written)
            self.saved.emit(str(path))
        except ScopeError as e:
            self.message.emit(f"No CSV: {e}")
        except OSError as e:
            self.message.emit(f"Could not save: {e}")
        finally:
            self.progress.emit(-1)  # On every path: the window's button waits for it.
            if scope._run_sent > self._run_sent:  # The capture ran it again: shown running meanwhile.
                self._stop_sent, self._run_sent, self._run_shown = -math.inf, scope._run_sent, "RUN"
            self._refresh("TRIG:STAT?")
