# DHOLink

A Linux desktop client for a Rigol DHO800/DHO900 oscilloscope (written for the DHO804), over USB or LAN.
It shows the live traces with their controls, mirrors the instrument's screen, and saves screenshots and
full-memory CSV files. It is the Rigol counterpart of ScopeLink (`../../ZOYI_APP/ScopeLink/desktop`).

![The live view on a DHO804, over USB](docs/scope.png)

## Run

With [uv](https://docs.astral.sh/uv/), from this folder (the locked PySide6 needs glibc 2.34 or later on
x86-64, such as Ubuntu 22.04 or Debian 12, and glibc 2.39 or later on ARM64):

```sh
uv run dholink                       # The first Rigol on USB, or choose USB / LAN in the window.
uv run dholink --host 192.168.1.50   # LAN, SCPI socket port 5555.
uv run dholink --usb /dev/usbtmc0
```

**USB:** connect the rear **USB DEVICE** port. Linux's own `usbtmc` driver makes it `/dev/usbtmc0` (or
another number); no Rigol software is needed. Your user needs access to it, which the udev rule gives:

```sh
sudo cp 70-dholink.rules /etc/udev/rules.d/
sudo udevadm control --reload
```

Then replug the instrument, or apply the rule to it as it is: `sudo udevadm trigger --subsystem-match=usbmisc`.

**LAN:** set the instrument's network in **Utility → IO** and enter its address in the window (it is
remembered). Over LAN, **Mirror** also offers the instrument's own web control page, which can operate it.

## What it does

- **Scope:** the waveform of each channel that is on (the 1000 points the screen shows), run/stop, single,
  autoset, force, acquisition type and memory depth, time/div and delay, per-channel V/div, offset and
  coupling, and the edge trigger. Other trigger types are shown, and set on the instrument.
- **Mirror:** the instrument's screen (`:DISP:DATA? PNG`). View only: there is no remote key command.
- **Screenshot** saves a PNG of the trace and its readouts, or the instrument's own PNG in Mirror.
- **Save CSV** saves every sample in memory: `time_s,ch1_V,...`, with time 0 at the trigger and volts at the
  probe tip. The memory can only be read stopped: a running instrument is stopped for the read, which keeps
  the acquisition on screen, and runs again after.

| Mirror: the instrument's own screen (DHO804) | Three channels on (the simulated instrument) |
| --- | --- |
| ![Mirror](docs/mirror.png) | ![Three channels](docs/channels.png) |

With nothing connected, it searches USB and offers LAN:

![The connection page](docs/connect.png)

Files go to `~/DHOLink` (change it with `--folder`), named by date and time.

## From Python

```python
from dholink import Scope, save_csv

with Scope("192.168.1.50") as scope:      # Or Scope() for USB.
    scope.command("CHAN1:SCAL 0.5")        # Returns the instrument's error, or None.
    print(scope.query("TRIG:STAT?"))
    frame = scope.capture([1, 2])          # Every sample; scope.frame([1, 2]) is the screen's 1000 points.
    ch1 = frame.traces[0]
    print(ch1.time, ch1.volts)             # NumPy arrays.
    save_csv("wave.csv", frame)
```

## Develop

`uv run pytest` runs the tests against a simulated instrument. `uv run tests/fake_scope.py` starts one
and prints the command that connects the app to it.

## Tested on a DHO804

Over USB and LAN, on a DHO804 with firmware 00.01.04 (2026-12-05), with its 1 kHz probe-compensation signal:

- **Readouts** match the instrument's own measurements: Vpp 3.0346 V (its 3.0347 V), 1000 Hz, Vrms
  2.0857 V (its 2.0846 V), mean 1.4702 V (its 1.4703 V). The CSV's time 0 is at the trigger.
- **Speed:** the live view runs at 5 frames a second with one channel on, 2.8 with four (about 22 ms per
  query is the instrument's own pace, on USB and LAN alike). For that pace, the live view keeps each
  channel's scaling for a second: after a change made on the instrument's panel, a trace may be drawn
  at the old scale for that long. Save CSV reads 1M points in 0.5 s (LAN) to 2.5 s (USB), 25M in 6 to
  8 s; writing 25M rows of text takes about 25 s more.
- **What the instrument does,** and the code relies on:
  - `:WAV:FORM WORD` samples are little-endian. RAW samples use the screen's scaling (16 bits a sample).
  - In RAW, the preamble's point count is the read window's, so the record's length comes from
    `:ACQ:MDEP?`, which is a number even in AUTO. The preamble's x origin is the record's start.
  - One `:WAV:DATA?` takes up to the whole 25M record, but reads of 1M points (`CHUNK_POINTS`) are the
    quickest. Over USB, each read asks for 16 kB (`USB_READ_SIZE`): asked for more than 24 564 bytes, the
    instrument breaks the USBTMC framing, and its USB stops answering until it is replugged.
  - A USBTMC CLEAR makes it drop the reply to the next query, so none is sent; a reply left unread is
    dropped by the next command anyway.
  - `:TRIG:STAT?` says STOP 30 ms after STOP, and still says STOP up to 0.1 s after RUN; the app shows
    the new state meanwhile. A finished single trigger puts `:TRIG:SWE` back to what it was; RUN does
    not end a single trigger that waits.
  - A refused `:WAV:SOUR` (a channel that is off), `:WAV:STAR` or `:WAV:STOP` gives `-200` in
    `:SYST:ERR?` and keeps the old value, which is how a read of the wrong channel or window is caught.
    A RAW read while running gives an empty block. A STAR past the STOP is taken without an error.
  - While its timebase is moved on the instrument, a `:WAV:DATA?` reply may break off part way (seen
    over LAN; untried over USB, where the session may be connected to again instead). A reply that
    stops for 1.5 s (`STALL_TIME`), or does not come, is given up: a `*IDN?` puts the session back in
    step (`ReplyError`), the live view skips that frame or reads that setting again, and a capture
    reads that part again, 5 times in all at most. Only an instrument that does not answer the `*IDN?`
    either is taken as lost, and connected to again.

The simulated instrument (`tests/fake_scope.py`) does the same, but takes at most 1M points a read. Over
LAN the SCPI socket is at port 5555, and a session dropped part way through a reply does not disturb the
next. Still untried: the DHO802/812 and DHO900 models.

## License

MIT (see `LICENSE`). DHOLink is an independent project, not affiliated with or endorsed by RIGOL
TECHNOLOGIES CO., LTD.; RIGOL is their trademark. It speaks the instrument's documented SCPI commands and
includes none of RIGOL's manuals or software: see the *DHO800/DHO900 Programming Guide* on RIGOL's site.
