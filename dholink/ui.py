"""The window: a live scope view and a mirror of the instrument's screen, with screenshot and CSV buttons."""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QApplication, QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget)

from .device import Frame, Scope
from .settings import DIVISIONS, Settings, measure, si
from .worker import PAUSED, Worker

CHANNEL_COLORS = ["#ffd84d", "#4dd8ff", "#ff6bd6", "#5b8cff"]
TRIGGER_COLOR = "#ff8a3d"
STYLE = """
* { color: #e8edf2; font-size: 14px; }
QMainWindow, QWidget#page, QStackedWidget { background: #0b0e12; }
QWidget#panel, QScrollArea#panel { background: #141a21; border: none; }
QLabel { background: transparent; }
QLabel#muted { color: #8a96a3; }
QLabel#mono { font-family: monospace; }
QLabel#badge { color: black; font-weight: bold; border-radius: 4px; padding: 3px 10px; }
QPushButton { background: #26303b; border: none; border-radius: 6px; padding: 7px 10px; }
QPushButton:hover { background: #32404e; }
QPushButton:pressed { background: #3f5163; }
QPushButton:checked { background: #2f6fab; }
QPushButton:disabled { color: #5d6873; }
QPushButton#run { color: black; font-weight: bold; }
QLineEdit { background: #26303b; border: none; border-radius: 6px; padding: 7px 10px; min-width: 220px; }
QScrollBar:vertical { background: #141a21; width: 8px; }
QScrollBar::handle:vertical { background: #3c4a5a; border-radius: 4px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }
"""


def label(text="", name="", color=None) -> QLabel:
    w = QLabel(text, objectName=name)
    if color:
        w.setStyleSheet(f"color: {color};")
    return w


def button(text, on_click, **properties) -> QPushButton:
    w = QPushButton(text, **properties)
    w.setFocusPolicy(Qt.NoFocus)
    w.clicked.connect(lambda: on_click())
    return w


class Choice(QWidget):
    """A row of buttons of which one is chosen."""

    def __init__(self, options, on_select):
        super().__init__()
        row = QHBoxLayout(self, spacing=2)
        row.setContentsMargins(0, 0, 0, 0)
        self.group = QButtonGroup(self)
        for i, text in enumerate(options):
            b = button(text, lambda i=i: on_select(i), checkable=True)
            self.group.addButton(b, i)
            row.addWidget(b)

    def select(self, i):
        if b := self.group.button(i):
            b.setChecked(True)
        elif b := self.group.checkedButton():  # A value with no button: none is chosen.
            self.group.setExclusive(False)
            b.setChecked(False)
            self.group.setExclusive(True)


class Stepper(QWidget):
    def __init__(self, text, on_step, on_reset=None):
        super().__init__()
        row = QHBoxLayout(self, spacing=4)
        row.setContentsMargins(0, 0, 0, 0)
        name = label(text, "muted")
        name.setFixedWidth(62)
        self.value = label("", "mono")
        self.value.setAlignment(Qt.AlignCenter)
        row.addWidget(name)
        for w in (button("−", lambda: on_step(-1)), self.value, button("+", lambda: on_step(1))):
            row.addWidget(w, 1 if w is self.value else 0)
        if on_reset:
            row.addWidget(button("0", on_reset))


class Plot(QWidget):
    """A 10 x 8 division graticule with the traces, trigger point, trigger level and channel grounds."""

    def __init__(self):
        super().__init__()
        self.settings: Settings | None = None
        self.frame: Frame | None = None
        self.setMinimumSize(400, 300)

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#0b0e12"))
        for i in range(11):
            p.setPen(QColor("#3c4a5a" if i == 5 else "#26303b"))
            x = min(w - 1, w * i // 10)
            p.drawLine(x, 0, x, h)
        for i in range(DIVISIONS + 1):
            p.setPen(QColor("#3c4a5a" if i == DIVISIONS // 2 else "#26303b"))
            y = min(h - 1, h * i // DIVISIONS)
            p.drawLine(0, y, w, y)
        p.setPen(QColor("#3c4a5a"))
        for i in range(51):
            p.drawLine(w * i // 50, h // 2 - 4, w * i // 50, h // 2 + 4)
        for i in range(DIVISIONS * 5 + 1):
            p.drawLine(w // 2 - 4, h * i // (DIVISIONS * 5), w // 2 + 4, h * i // (DIVISIONS * 5))
        s = self.settings
        if s is None or not s.time_scale > 0:
            return
        p.setRenderHint(QPainter.Antialiasing)

        def y_of(volts, c):
            return h / 2 - (volts + c.offset) / c.scale * h / DIVISIONS

        left, span = s.screen_left, s.time_scale * 10
        for t in self.frame.traces if self.frame else []:
            if t.channel > len(s.channels):
                continue
            c = s.channels[t.channel - 1]
            if not c.enabled or not c.scale > 0 or not len(t.volts):
                continue
            xs = (t.time - left) / span * w
            ys = np.clip(y_of(t.volts, c), -2, h + 2)
            points = QPolygonF([QPointF(a, b) for a, b in zip(xs.tolist(), ys.tolist())])
            p.setPen(QPen(QColor(CHANNEL_COLORS[t.channel - 1]), 1.4))
            p.drawPolyline(points)

        def marker(color, *points):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(color))
            p.drawPolygon(QPolygonF([QPointF(*q) for q in points]))

        for c, color in zip(s.channels, CHANNEL_COLORS):
            if c.enabled and c.scale > 0:
                y = min(h - 7, max(7, y_of(0, c)))
                marker(color, (0, y - 7), (12, y), (0, y + 7))
        n = s.source_channel
        if n and s.trigger_type == "EDGE" and math.isfinite(s.level):
            c = s.channels[n - 1]
            if c.enabled and c.scale > 0:
                y = y_of(s.level, c)
                line = QColor(TRIGGER_COLOR)
                line.setAlphaF(0.5)
                p.setPen(QPen(line, 1.5, Qt.DashLine))
                p.drawLine(QPointF(0, y), QPointF(w, y))
                marker(TRIGGER_COLOR, (w, y - 7), (w - 12, y), (w, y + 7))
        x = -left / span * w
        if 0 <= x <= w:
            marker(TRIGGER_COLOR, (x - 8, 0), (x + 8, 0), (x, 12))
        else:  # The trigger is off screen: an arrow at the edge it is beyond.
            e = 0 if x < 0 else w
            d = 1 if x < 0 else -1
            marker(TRIGGER_COLOR, (e, 6), (e + 12 * d, 0), (e + 12 * d, 12))


class ScopeView(QWidget):
    def __init__(self, worker: Worker):
        super().__init__()
        self.worker = worker
        self.count = 4
        row = QHBoxLayout(self, spacing=0)
        row.setContentsMargins(0, 0, 0, 0)
        self.display = QWidget(objectName="page")  # What a screenshot shows.
        column = QVBoxLayout(self.display)
        self.plot = Plot()
        column.addWidget(self.plot, 1)
        scales, self.readouts = QGridLayout(horizontalSpacing=20, verticalSpacing=2), []
        self.scales = [label("", "mono", c) for c in CHANNEL_COLORS]
        for i, w in enumerate(self.scales):
            scales.addWidget(w, i // 2, i % 2)
        self.horizontal = label("", "mono")
        self.trigger = label("", "mono", TRIGGER_COLOR)
        scales.addWidget(self.horizontal, 0, 2)
        scales.addWidget(self.trigger, 1, 2)
        scales.setColumnStretch(3, 1)
        column.addLayout(scales)
        for color in CHANNEL_COLORS:
            w = label("", "mono", color)
            self.readouts.append(w)
            column.addWidget(w)
        row.addWidget(self.display, 1)
        row.addWidget(self._controls())

    def _controls(self) -> QWidget:
        w = self.worker
        panel = QWidget(objectName="panel")
        column = QVBoxLayout(panel, spacing=7)

        def title(text, color=None):
            t = label(text)
            t.setStyleSheet(f"font-weight: bold; color: {color or '#ffffff'};")
            return t

        def add(*widgets):
            for x in widgets:
                column.addWidget(x)

        grid = QGridLayout(spacing=6)
        self.run = button("STOP", w.run_stop, objectName="run")
        grid.addWidget(self.run, 0, 0)
        grid.addWidget(button("SINGLE", lambda: w.command("SING")), 0, 1)
        grid.addWidget(button("AUTO", lambda: w.command("AUT")), 1, 0)
        grid.addWidget(button("FORCE", lambda: w.command("TFOR")), 1, 1)
        grid.addWidget(button("CLEAR", lambda: w.command("CLE")), 2, 0, 1, 2)
        column.addLayout(grid)

        self.acquisitions = ["NORM", "PEAK", "AVER"]
        self.acquisition = Choice(["Normal", "Peak", "Average"],
                                  lambda i: w.command(f"ACQ:TYPE {self.acquisitions[i]}"))
        self.depth = Stepper("Memory", lambda d: w.adjust("depth", d))
        self.time = Stepper("Time/div", lambda d: w.adjust("time", d))
        self.delay = Stepper("Delay", lambda d: w.adjust("delay", d), lambda: w.adjust("delay", 0))
        add(title("Acquisition"), self.acquisition, self.depth, title("Horizontal"), self.time, self.delay)

        self.channels = []
        for n, color in enumerate(CHANNEL_COLORS, 1):
            box = QWidget()
            inner = QVBoxLayout(box, spacing=7)
            inner.setContentsMargins(0, 0, 0, 0)
            on = button("On", lambda n=n: w.command(f"CHAN{n}:DISP {int(self.channels[n - 1][1].isChecked())}"),
                        checkable=True)
            head = QHBoxLayout()
            head.addWidget(title(f"CH{n}", color), 1)
            head.addWidget(on)
            inner.addLayout(head)
            scale = Stepper("V/div", lambda d, n=n: w.adjust(f"scale{n}", d))
            offset = Stepper("Offset", lambda d, n=n: w.adjust(f"offset{n}", d / 2),
                             lambda n=n: w.adjust(f"offset{n}", 0))
            coupling = Choice(["DC", "AC", "GND"], lambda i, n=n: w.command(f"CHAN{n}:COUP {('DC', 'AC', 'GND')[i]}"))
            for x in (scale, offset, coupling):
                inner.addWidget(x)
            column.addWidget(box)
            self.channels.append((box, on, scale, offset, coupling))

        self.sources = [f"CHAN{n}" for n in range(1, 5)]
        self.source = Choice([f"CH{n}" for n in range(1, 5)], lambda i: w.command(f"TRIG:EDGE:SOUR CHAN{i + 1}"))
        self.slopes = ["POS", "NEG", "RFAL"]
        self.slope = Choice(["↑", "↓", "↕"], lambda i: w.command(f"TRIG:EDGE:SLOP {self.slopes[i]}"))
        self.sweeps = ["AUTO", "NORM", "SING"]
        self.sweep = Choice(self.sweeps, lambda i: w.command(f"TRIG:SWE {self.sweeps[i]}"))
        self.level = Stepper("Level", lambda d: w.adjust("level", d / 5))
        self.trigger_note = label("", "muted")
        self.trigger_note.setWordWrap(True)
        add(title("Trigger", TRIGGER_COLOR), self.trigger_note, self.sweep, self.source, self.slope, self.level)
        column.addStretch()

        scroll = QScrollArea(objectName="panel", widgetResizable=True)
        scroll.setWidget(panel)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(300)
        return scroll

    def clear(self):
        """Nothing shown until the new connection's settings and frames arrive."""
        self.plot.settings = self.plot.frame = None
        self.plot.update()
        for w in (*self.scales, *self.readouts):
            w.hide()
        self.horizontal.clear()
        self.trigger.clear()

    def set_channel_count(self, count: int):
        self.count = count
        for i, (box, *_) in enumerate(self.channels):
            box.setVisible(i < count)
        for i, b in enumerate(self.source.group.buttons()):
            b.setVisible(i < count)

    def set_settings(self, s: Settings):
        self.plot.settings = s
        self.plot.update()
        self.run.setText("RUN" if s.stopped else "STOP")
        self.run.setStyleSheet(f"background: {'#3ddc84' if s.stopped else '#ff5252'};")
        self.acquisition.select(self.acquisitions.index(s.acquisition) if s.acquisition in self.acquisitions else -1)
        self.depth.value.setText(si(s.depth, "pts", 3, True) if math.isfinite(s.depth) else "Auto")
        self.time.value.setText(si(s.time_scale, "s", 3, True))
        self.delay.value.setText(si(s.time_offset, "s", 3, True))
        for i, (c, (_, on, scale, offset, coupling)) in enumerate(zip(s.channels, self.channels)):
            on.setChecked(c.enabled)
            for w in (scale, offset, coupling):
                w.setVisible(c.enabled)
            scale.value.setText(si(c.scale, "V", 3, True))
            offset.value.setText(si(c.offset, "V", 3, True))
            coupling.select(("DC", "AC", "GND").index(c.coupling) if c.coupling in ("DC", "AC", "GND") else -1)
            self.scales[i].setVisible(c.enabled)
            self.scales[i].setText(f"CH{i + 1}  {si(c.scale, 'V', 3, True)}/div  {c.coupling}  ×{c.probe:g}"
                                   + ("  BW" if c.bandwidth_limit else ""))
            self.readouts[i].setVisible(c.enabled)
        for i in range(len(s.channels), 4):
            self.scales[i].hide()
            self.readouts[i].hide()
        self.horizontal.setText(f"H  {si(s.time_scale, 's', 3, True)}/div  delay {si(s.time_offset, 's', 3, True)}")
        edge = s.trigger_type == "EDGE"
        slope = {"POS": "↑", "NEG": "↓", "RFAL": "↕"}.get(s.slope, s.slope)
        self.trigger.setText(f"T  {s.sweep}  " + (f"{s.source} {slope} {si(s.level, 'V', 3)}" if edge else s.trigger_type))
        self.trigger_note.setText("" if edge else f"The trigger type is {s.trigger_type}: set it on the instrument.")
        self.trigger_note.setVisible(not edge)
        for x in (self.source, self.slope, self.level):
            x.setVisible(edge)
        self.source.select(self.sources.index(s.source) if s.source in self.sources else -1)
        self.slope.select(self.slopes.index(s.slope) if s.slope in self.slopes else -1)
        self.sweep.select(self.sweeps.index(s.sweep) if s.sweep in self.sweeps else -1)
        self.level.value.setText(si(s.level, "V", 3, True))

    def set_frame(self, frame: Frame):
        self.plot.frame = frame
        self.plot.update()
        for t in frame.traces:
            m = measure(t)
            self.readouts[t.channel - 1].setText(
                f"CH{t.channel}  f {si(m.frequency, 'Hz')}   Vpp {si(m.peak_to_peak, 'V')}   "
                f"Vrms {si(m.rms, 'V')}   Mean {si(m.mean, 'V')}")


class Screen(QWidget):
    """The instrument's screen, scaled to fit."""

    def __init__(self):
        super().__init__()
        self.image = QImage()

    def paintEvent(self, _):
        if self.image.isNull():
            return
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        x, y = (self.width() - size.width()) // 2, (self.height() - size.height()) // 2
        p.drawImage(self.rect().adjusted(x, y, -(self.width() - size.width() - x), -(self.height() - size.height() - y)),
                    self.image)


class MirrorView(QWidget):
    def __init__(self):
        super().__init__()
        column = QVBoxLayout(self, spacing=10)
        self.screen = Screen()
        self.png = b""
        column.addWidget(self.screen, 1)
        row = QHBoxLayout()
        self.note = label("View only: the instrument takes no remote key presses.", "muted")
        self.web = button("Open web control", self.open_web)
        self.web.setToolTip("The instrument's own web page, which can operate it")
        self.host = None
        row.addWidget(self.note)
        row.addStretch()
        row.addWidget(self.web)
        column.addLayout(row)

    def clear(self):
        self.png = b""
        self.screen.image = QImage()
        self.screen.update()

    def set_host(self, host: str | None):
        self.host = host
        self.web.setVisible(host is not None)

    def open_web(self):
        if self.host:
            QDesktopServices.openUrl(QUrl(f"http://[{self.host}]" if ":" in self.host else f"http://{self.host}"))


class Window(QMainWindow):
    def __init__(self, worker: Worker, store: QSettings):
        super().__init__()
        self.worker = worker
        self.store = store
        self.online = self.saving = False
        self.setWindowTitle("DHOLink")
        self.resize(1280, 860)

        page = QWidget(objectName="page")
        column = QVBoxLayout(page, spacing=0)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self._bar())
        self.stack = QStackedWidget()
        column.addWidget(self.stack, 1)
        self.setCentralWidget(page)

        self.scope = ScopeView(worker)
        self.mirror = MirrorView()
        self.offline = self._offline()
        for w in (self.offline, self.scope, self.mirror):
            self.stack.addWidget(w)

        self.toast = label("", "", "#ffffff")
        self.toast.setParent(page)
        self.toast.setStyleSheet("background: #32404e; border-radius: 6px; padding: 10px 16px;")
        self.toast.hide()
        self.toast_timer = QTimer(self, singleShot=True)
        self.toast_timer.timeout.connect(self.toast.hide)

        worker.connected.connect(self._connected)
        worker.disconnected.connect(self._disconnected)
        worker.settings_changed.connect(self._settings)
        worker.frame_ready.connect(self.scope.set_frame)
        worker.screen_ready.connect(self._screen)
        worker.fps_changed.connect(lambda f: self.fps.setText(f"{f:.1f} fps"))
        worker.message.connect(self.notify)
        worker.saved.connect(lambda path: self.notify(f"Saved {path}"))
        worker.progress.connect(self._progress)
        self._show_view()

    def _bar(self) -> QWidget:
        bar = QWidget(objectName="panel")
        row = QHBoxLayout(bar, spacing=12)
        self.badge = label("", "badge")
        self.badge.hide()
        self.status = label("", "mono")
        self.fps = label("", "muted")
        self.identity = label("", "muted")
        self.shot = button("Screenshot", self.save_screenshot)
        self.shot.setToolTip("Save the trace, or the instrument's screen in Mirror, as PNG")
        self.csv = button("Save CSV", self.save_csv)
        self.csv.setToolTip("Save every sample in the instrument's memory as CSV")
        folder = button("Open folder", self.open_folder)
        folder.setToolTip(str(self.worker.folder))
        self.disconnect = button("Disconnect", lambda: self.worker.connect_to(PAUSED))
        self.views = Choice(["Scope", "Mirror"], self._select_view)
        self.views.select(0)
        for w in (self.badge, self.status):
            row.addWidget(w)
        row.addStretch()
        for w in (self.fps, self.identity, self.shot, self.csv, folder, self.disconnect, self.views):
            row.addWidget(w)
        return bar

    def _offline(self) -> QWidget:
        page = QWidget()
        column = QVBoxLayout(page, spacing=16)
        self.offline_text = label("Connecting…")
        self.offline_text.setWordWrap(True)
        self.offline_text.setAlignment(Qt.AlignCenter)
        self.host = QLineEdit(self.store.value("host", ""), placeholderText="IP address, e.g. 192.168.1.50")
        self.host.returnPressed.connect(self._connect_lan)
        lan = QHBoxLayout(spacing=8)
        lan.addStretch()
        lan.addWidget(self.host)
        lan.addWidget(button("Connect over LAN", self._connect_lan))
        lan.addStretch()
        usb = button("Search USB", self._search_usb)
        column.addStretch()
        column.addWidget(self.offline_text)
        column.addLayout(lan)
        column.addWidget(usb, 0, Qt.AlignCenter)
        column.addStretch()
        return page

    def _search_usb(self):
        self.offline_text.setText("Searching USB…")
        self.worker.connect_to(None)

    def _connect_lan(self):
        host = self.host.text().strip()
        if host:
            self.store.setValue("host", host)
            self.offline_text.setText(f"Connecting to {host}…")
            self.worker.connect_to(host)

    def _select_view(self, i):
        if i == 1 and not self.worker.mirror:
            self.mirror.clear()  # Not the screen from the last time in Mirror.
        self.worker.mirror = i == 1
        self._show_view()

    def _show_view(self):
        mirror = self.worker.mirror
        self.stack.setCurrentWidget(self.offline if not self.online else self.mirror if mirror else self.scope)
        self.shot.setEnabled(self.online)
        self.csv.setEnabled(self.online and not self.saving)
        self.disconnect.setVisible(self.online)

    # ---- From the worker

    def _connected(self, scope: Scope):
        self.online = True
        self.saving = False  # A save queued for the last connection is dropped with it.
        self.scope.clear()
        self.mirror.clear()
        self.identity.setText(f"{scope.model}  {scope.version}  ·  {scope.name}")
        self.scope.set_channel_count(scope.channels)
        self.mirror.set_host(scope.host)
        self._show_view()

    def _disconnected(self, reason, next_step):
        self.online = self.saving = False
        self.csv.setText("Save CSV")
        self.badge.hide()
        for w in (self.status, self.fps, self.identity):
            w.clear()
        help = ("USB: connect the rear USB DEVICE port.  "
                "LAN: set the instrument's network in Utility → IO, then enter its address.")
        self.offline_text.setText("\n\n".join(x for x in (reason, next_step, help) if x))
        self._show_view()

    def _settings(self, s: Settings):
        self.badge.setText(s.trigger)
        self.badge.setStyleSheet(f"background: {'#ff5252' if s.stopped else '#3ddc84'};")
        self.badge.show()
        depth = si(s.depth, "pts", 3) if math.isfinite(s.depth) else "Auto"  # MDEP AUTO: not a number.
        self.status.setText(f"{si(s.sample_rate, 'Sa/s', 3)}   {depth}   {s.acquisition}")
        self.scope.set_settings(s)

    def _screen(self, png):
        image = QImage.fromData(png)
        if not image.isNull():
            self.mirror.png = png
            self.mirror.screen.image = image
            self.mirror.screen.update()

    def _progress(self, part):
        self.saving = part >= 0
        self.csv.setText(f"Saving {part:.0%}" if self.saving else "Save CSV")
        self._show_view()

    # ---- Actions

    def save_csv(self):
        if not self.saving:  # Disabled at once: a second click before the worker starts is ignored.
            self.saving = True
            self._show_view()
            self.worker.save_csv()

    def save_screenshot(self):
        try:
            path = self.worker.path(".png")
            if self.worker.mirror:
                if not self.mirror.png:
                    return self.notify("No screen from the instrument yet")
                path.write_bytes(self.mirror.png)  # The instrument's own file.
                ok = True
            else:
                ok = self.scope.display.grab().save(str(path))
        except OSError as e:
            return self.notify(f"Could not save: {e}")
        self.notify(f"Saved {path}" if ok else f"Could not save {path}")

    def open_folder(self):
        try:
            self.worker.folder.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            return self.notify(f"Could not open {self.worker.folder}: {e}")
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.worker.folder)))

    def notify(self, text):
        self.toast.setText(text)
        self.toast.adjustSize()
        self.toast.move(16, self.centralWidget().height() - self.toast.height() - 16)
        self.toast.show()
        self.toast.raise_()
        self.toast_timer.start(5000)

    def closeEvent(self, event):
        self.hide()  # On USB the worker may finish a read first: up to a query's timeout.
        if not self.worker.stop(3000):  # Stuck opening a link (a name that does not resolve): leave anyway.
            self.store.sync()
            os._exit(0)
        event.accept()


def main():
    parser = argparse.ArgumentParser(prog="dholink", description="Desktop client for a Rigol DHO800/DHO900")
    link = parser.add_mutually_exclusive_group()
    link.add_argument("--host", help="connect over LAN to HOST or HOST:PORT (default port 5555)")
    link.add_argument("--usb", metavar="DEVICE", help="connect to this USBTMC device, such as /dev/usbtmc0")
    parser.add_argument("--folder", type=Path, default=Path.home() / "DHOLink",
                        help="where screenshots and CSV files are saved (default: %(default)s)")
    args = parser.parse_args()
    if args.usb is not None:
        usb = args.usb if "/" in args.usb else f"/dev/{args.usb}"  # "usbtmc0" is /dev/usbtmc0.
        if not usb.startswith("/dev/") or len(usb) <= 5:
            parser.error(f"--usb: not a device under /dev: {args.usb!r}")
        args.usb = usb
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app = QApplication(sys.argv[:1])
    app.setStyleSheet(STYLE)
    store = QSettings("DHOLink", "DHOLink")
    if args.host:
        store.setValue("host", args.host)
    worker = Worker(args.folder.expanduser().resolve(), args.host or args.usb)
    window = Window(worker, store)
    window.show()
    worker.start()
    sys.exit(app.exec())
