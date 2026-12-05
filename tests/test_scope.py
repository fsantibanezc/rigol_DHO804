import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import fake_scope
from fake_scope import FakeScope

import dholink.device
from dholink import LinkError, ReplyError, Scope, ScopeError, save_csv
from dholink.device import open_link, parse_address, parse_preamble, to_trace
from dholink.settings import TIMEBASES, VOLTS, Settings, measure, plain, queries, si, step


@pytest.fixture
def fake():
    f = FakeScope()
    f.start()
    yield f
    f.close()


def test_identifies_the_model(fake):
    with Scope(fake.target) as scope:
        assert (scope.model, scope.channels, scope.version) == ("DHO804", 4, "00.01.04")
        assert scope.name == f"LAN {fake.target}"


def test_frame_is_the_screen_in_volts(fake):
    with Scope(fake.target) as scope:
        frame = scope.frame([1, 2, 3])
        assert [t.channel for t in frame.traces] == [1, 2, 3]
        ch1, ch2, ch3 = frame.traces
        assert len(ch1.volts) == 1000
        assert ch1.time[0] == pytest.approx(-2.5e-3) and ch1.x_increment == pytest.approx(5e-6)
        m = measure(ch1)
        assert m.peak_to_peak == pytest.approx(3, abs=0.03)
        assert m.frequency == pytest.approx(1000, rel=0.01)
        assert measure(ch2).rms == pytest.approx(1 / math.sqrt(2), abs=0.01)
        assert measure(ch3).frequency == pytest.approx(3000, rel=0.01)


def test_offset_moves_the_codes_not_the_volts(fake):
    with Scope(fake.target) as scope:
        before = scope.frame([2]).traces[0]
        assert scope.command("CHAN2:OFFS 0.7") is None
        after = scope.frame([2]).traces[0]
        assert after.y_origin != before.y_origin
        assert measure(after).mean == pytest.approx(measure(before).mean, abs=0.01)


def test_capture_reads_memory_in_chunks_and_runs_again(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(dholink.device, "CHUNK_POINTS", 100_000)
    fake.values["ACQ:MDEP"] = 1e6
    with Scope(fake.target) as scope:
        assert not scope.stopped()
        frame = scope.capture([1, 2])
        time.sleep(0.2)  # Starting takes a moment, saying STOP meanwhile.
        assert not scope.stopped()  # Running again.
        after_last_read = len(fake.log) - fake.log[::-1].index("WAV:DATA?")
        assert fake.log[after_last_read:after_last_read + 2] == ["SYST:ERR?", "RUN"]
        assert fake.log.count("STOP") == 1
        assert fake.largest_read == 100_000 and fake.log.count("WAV:DATA?") == 20
        assert all(len(t.volts) == 1_000_000 for t in frame.traces)
        assert save_csv(tmp_path / "a.csv", frame) == 1_000_000
        fake.log.clear()
        assert len(scope.frame([1]).traces[0].volts) == 1000  # The live view gets its range back,
        assert fake.log.count("WAV:DATA?") == 1  # at the first try: STAR before STOP, past RAW's window.
    with open(tmp_path / "a.csv") as f:
        assert f.readline() == "time_s,ch1_V,ch2_V\n"
        data = np.loadtxt(f, delimiter=",", max_rows=600_000)
    rate = 1e6 / 5e-3
    assert np.diff(data[:, 0]) == pytest.approx(1 / rate, rel=1e-3)
    trigger = 500_000  # Time 0: the middle of the record.
    assert data[trigger, 0] == pytest.approx(0, abs=1 / rate)
    assert data[trigger + 10] == pytest.approx([10 / rate, 1.5, 0], abs=0.02)


def test_capture_while_stopped_stays_stopped(fake):
    with Scope(fake.target) as scope:
        scope.send("STOP")
        while not scope.stopped():  # STOP takes a moment.
            time.sleep(0.05)
        scope.capture([3])
        assert scope.stopped() and "RUN" not in fake.log


def test_an_old_error_is_not_the_next_commands(fake):
    fake.values["ACQ:MDEP"] = 5e6
    with Scope(fake.target) as scope:
        scope.send("BOGUS 1")  # Leaves -113 in the error queue.
        assert scope.command("CHAN1:SCAL 1") is None
        scope.send("BOGUS 1")
        fake.log.clear()
        scope.capture([1])
        assert fake.log.count("WAV:DATA?") == 5  # The -113 cost no retry: 5M in five reads,
        assert fake.log.count("WAV:PRE?") == 1  # and one preamble.


def test_force_triggers_a_waiting_single(fake):
    fake.single_delay = 60
    with Scope(fake.target) as scope:
        scope.send("SING")
        assert scope.query("TRIG:STAT?") == "WAIT"
        assert scope.command("TFOR") is None
        assert scope.stopped()


def test_command_reports_the_instruments_error(fake):
    with Scope(fake.target) as scope:
        assert scope.command("CHAN1:SCAL 2") is None
        assert fake.values["CHAN1:SCAL"] == 2
        assert scope.command("CHAN1:BOGUS 1").startswith("-113")
        assert scope.command("CHAN1:SCAL 0.5") is None  # The old error is gone.


def test_an_unanswered_query_is_a_reply_error_and_the_session_goes_on(fake):
    with Scope(fake.target) as scope:
        with pytest.raises(ReplyError):
            scope.query("BOGUS?", timeout=0.3)  # The instrument answers no query it does not know.
        assert scope.query("TRIG:STAT?") == "TD"


def test_an_instrument_that_answers_nothing_is_a_link_error_and_reopening_recovers(fake):
    with Scope(fake.target) as scope:
        fake.mute = True
        with pytest.raises(LinkError):
            scope.query("TRIG:STAT?", timeout=0.3)
    fake.mute = False
    with Scope(fake.target) as scope:
        assert scope.query("TRIG:STAT?") == "TD"


def test_cancel_ends_a_wait(fake):
    with Scope(fake.target) as scope:
        fake.mute = True
        threading.Timer(0.3, scope.cancel).start()
        start = time.monotonic()
        with pytest.raises(LinkError, match="cancelled"):
            scope.query("TRIG:STAT?", timeout=5)
        assert 0.25 < time.monotonic() - start < 1


def test_capture_leaves_a_waiting_single_trigger_armed(fake):
    fake.single_delay = 60
    with Scope(fake.target) as scope:
        scope.send("SING")
        assert scope.query("TRIG:STAT?") == "WAIT"
        with pytest.raises(ScopeError, match="armed"):
            scope.capture([1])
        assert scope.query("TRIG:STAT?") == "WAIT"  # Still armed: never stopped, so no trigger lost.
        assert "STOP" not in fake.log and "RUN" not in fake.log


def test_capture_lets_a_triggered_single_acquisition_finish(fake):
    fake.single_fill = 0.3  # Less than the half second a capture gives it.
    with Scope(fake.target) as scope:
        scope.send("SING")
        assert scope.query("TRIG:STAT?") == "TD"
        scope.capture([1])
        assert scope.stopped()
        assert "STOP" not in fake.log and fake.log.count("SING") == 1


def test_an_armed_single_reported_as_run_is_left_armed(fake):
    fake.single_delay, fake.armed_status = 60, "RUN"  # The guide lists RUN too; it may mean armed.
    with Scope(fake.target) as scope:
        scope.send("SING")
        assert scope.query("TRIG:STAT?") == "RUN"
        start = time.monotonic()
        with pytest.raises(ScopeError, match="armed"):
            scope.capture([1])
        assert time.monotonic() - start < 2  # A record's time and a half second, not the timeout.
        assert scope.query("TRIG:STAT?") == "RUN" and "STOP" not in fake.log


def test_a_slow_single_acquisition_is_given_its_record_time(fake):
    fake.values["TIM:SCAL"] = 0.1  # A 1 s record.
    fake.single_fill = 0.9  # Longer than the half second added to it.
    with Scope(fake.target) as scope:
        scope.send("SING")
        assert scope.query("TRIG:STAT?") == "TD"
        frame = scope.capture([1])
        assert len(frame.traces[0].volts) == 100_000 and "STOP" not in fake.log


def test_a_single_still_recording_past_the_timeout_is_not_called_armed(fake):
    fake.single_fill = 60
    fake.values["TIM:SCAL"] = 1  # A 10 s record: the timeout, not the record, ends the wait.
    with Scope(fake.target) as scope:
        scope.send("SING")
        assert scope.query("TRIG:STAT?") == "TD"
        start = time.monotonic()
        with pytest.raises(ScopeError, match="triggered and is still recording"):
            scope.capture([1], timeout=0.5)
        assert time.monotonic() - start < 2
        assert "STOP" not in fake.log


def test_a_zero_sample_rate_does_not_crash_a_capture(fake):
    fake.replies["ACQ:SRAT?"] = "0.000000E+00"
    fake.single_fill = 0.2
    with Scope(fake.target) as scope:
        scope.send("SING")
        scope.capture([1])  # Half a second's wait: enough here.


def test_the_sweep_selector_arms_a_single_trigger_too(fake):
    fake.single_delay = 60
    with Scope(fake.target) as scope:
        assert scope.command("TRIG:SWE SING") is None
        assert scope.query("TRIG:STAT?") == "WAIT"


def test_memory_depth_is_limited_by_the_channels_on(fake):
    with Scope(fake.target) as scope:  # Three channels on: 5M at most on a DHO800.
        assert scope.command("ACQ:MDEP 5000000") is None
        assert scope.command("ACQ:MDEP 10000000").startswith("-222")
        assert scope.command("CHAN3:DISP 0") is None
        assert scope.command("ACQ:MDEP 10000000") is None


def test_raw_commands_are_not_lost_in_the_waveform_cache(fake):
    with Scope(fake.target) as scope:
        scope.frame([2])
        scope.send("WAV:SOUR CHAN1")  # The instrument changes behind the cache's back.
        assert scope.frame([2]).traces[0].y_increment == pytest.approx(0.5 / 7500)  # CH2's scale.
        assert fake.wave["SOUR"] == "CHAN2"


def test_a_compound_query_is_not_lost_in_the_waveform_cache(fake):
    with Scope(fake.target) as scope:
        scope.frame([2])
        assert scope.query("WAV:SOUR CHAN1;:WAV:SOUR?") == "CHAN1"
        scope.frame([2])
        assert fake.wave["SOUR"] == "CHAN2"


def test_saving_an_empty_frame_is_refused(tmp_path):
    with pytest.raises(ValueError):
        save_csv(tmp_path / "a.csv", dholink.device.Frame(1, []))


def test_command_refuses_queries(fake):
    with Scope(fake.target) as scope:
        with pytest.raises(ValueError):
            scope.command("*IDN?")
        assert scope.query("TRIG:STAT?") == "TD"  # Still in step.


def test_reads_too_large_for_the_instrument_get_smaller(fake, monkeypatch):
    monkeypatch.setattr(fake_scope, "CHUNK_LIMIT", 250_000)
    monkeypatch.setattr(dholink.device, "CHUNK_POINTS", 500_000)
    fake.values["ACQ:MDEP"] = 1e6
    with Scope(fake.target) as scope:
        frame = scope.capture([1])
    assert len(frame.traces[0].volts) == 1_000_000 and fake.largest_read == 250_000
    t, v = frame.traces[0].time, frame.traces[0].volts
    assert v[500_010] == pytest.approx(1.5, abs=0.02)  # Its own chunk's samples, not a repeat.
    assert v[250_010] == pytest.approx(-1.5, abs=0.02)


def test_a_record_shorter_than_the_memory_depth_is_an_error_not_copies(fake):
    fake.values["ACQ:MDEP"] = 1e6
    fake.recorded = 500_000  # Past this, every STAR and STOP is refused.
    with Scope(fake.target) as scope:
        with pytest.raises(ScopeError, match="-200"):
            scope.capture([1])
        time.sleep(0.2)  # Starting takes a moment.
        assert not scope.stopped()  # Running again, and the link still works.


def test_a_short_read_is_an_error(fake):
    fake.short_reads = True
    with Scope(fake.target) as scope:
        with pytest.raises(ScopeError, match="bytes"):
            scope.capture([1])


class ScriptedLink:
    """Gives the replies it is told to, one per read."""
    slice = 0.05
    name = "scripted"

    def __init__(self, *replies):
        self.replies = [b"RIGOL TECHNOLOGIES,DHO804,X,1\n", *replies]

    def write(self, data):
        pass

    def read(self, timeout):
        return self.replies.pop(0) if self.replies else b""

    def close(self):
        pass


@pytest.mark.parametrize("reply", [b"#9 0000004abcd\n", b"#x\n", b"WAIT\n"])
def test_garbled_block_is_a_link_error(monkeypatch, reply):
    monkeypatch.setattr(dholink.device, "open_link", lambda target: ScriptedLink(reply))
    with Scope() as scope:
        with pytest.raises(LinkError):
            scope.query_block("WAV:DATA?", timeout=0.5)


def test_addresses():
    assert parse_address("192.168.1.50") == ("192.168.1.50", 5555)
    assert parse_address(" 10.0.0.2:5025 ") == ("10.0.0.2", 5025)
    assert parse_address("http://10.0.0.2/index.html") == ("10.0.0.2", 5555)
    assert parse_address("[fe80::1]:6000") == ("fe80::1", 6000)
    assert parse_address("fe80::1") == ("fe80::1", 5555)
    for bad in ("10.0.0.2:abc", "10.0.0.2:0", "10.0.0.2:70000", "10.0.0.2:²", ":5555", ""):
        with pytest.raises(LinkError):
            parse_address(bad)
    with pytest.raises(LinkError):
        open_link("a" * 70 + ".example")  # The resolver refuses it with a UnicodeError.


def test_screen_is_a_png(fake):
    with Scope(fake.target) as scope:
        assert scope.screen().startswith(b"\x89PNG\r\n\x1a\n")


def test_settings_parse(fake):
    with Scope(fake.target) as scope:
        s = Settings.parse({q: scope.query(q) for q in queries(scope.channels)}, scope.channels)
    assert (s.trigger, s.sweep, s.trigger_type, s.source_channel, s.slope) == ("TD", "AUTO", "EDGE", 1, "POS")
    assert s.time_scale == 5e-4 and s.screen_left == pytest.approx(-2.5e-3)
    assert [c.enabled for c in s.channels] == [True, True, True, False]
    assert s.channels[1].scale == 0.5 and s.channels[0].coupling == "DC"


def test_no_instrument_is_a_link_error():
    with pytest.raises(LinkError):
        open_link("127.0.0.1:1")


def test_byte_and_word_samples():
    preamble = parse_preamble("1,0,3,1,1.0E-6,-1.0E-6,0,0.001,-100,32768")
    trace = to_trace(1, preamble, np.array([32668, 32768, 33668], "<u2").tobytes())
    assert trace.volts == pytest.approx([0, 0.1, 1])
    assert trace.time == pytest.approx([-1e-6, 0, 1e-6])
    byte = to_trace(1, parse_preamble("0,0,2,1,1,0,0,0.04,0,128"), bytes([128, 153]))
    assert byte.volts == pytest.approx([0, 1])
    with pytest.raises(LinkError):
        to_trace(1, preamble, b"\x00\x01\x02")  # Not whole WORD samples.


def test_steps_and_text():
    assert TIMEBASES[0] == 5e-9 and TIMEBASES[-1] == 500
    assert plain(step(TIMEBASES, 1e-6, 1)) == "0.000002"
    assert plain(step(TIMEBASES, 5e-9, -1)) == "0.000000005"
    assert VOLTS[0] == 5e-4 and step(VOLTS, 2, 1) == 5
    assert (si(0.0005, "s", 3, True), si(1000, "Hz"), si(math.nan, "V")) == ("500 µs", "1.000 kHz", "--- V")


def test_a_refused_source_is_set_again_before_the_next_read(fake):
    fake.values["ACQ:MDEP"] = 1e4
    with Scope(fake.target) as scope:
        scope.send("STOP")
        while not scope.stopped():
            time.sleep(0.05)
        expected = scope.capture([1, 2])
        assert not np.allclose(expected.traces[0].volts, expected.traces[1].volts, atol=0.1)
        fake.refuse.append("WAV:SOUR CHAN2")  # CH1's data would come back as CH2's.
        frame = scope.capture([1, 2])
    assert not fake.refuse
    for got, want in zip(frame.traces, expected.traces):
        assert np.allclose(got.volts, want.volts, atol=0.1)  # The same but for the fake's noise.


def test_the_fake_refuses_a_window_past_the_modes_points(fake):
    with Scope(fake.target) as scope:
        scope.send("STOP")
        while not scope.stopped():
            time.sleep(0.05)
        for command in ("WAV:MODE RAW", "WAV:STAR 1", "WAV:STOP 5000", "WAV:MODE NORM"):
            scope.send(command)
        scope.query_block("WAV:DATA?")
        assert scope.query("SYST:ERR?").startswith("-200")


def test_a_channel_refused_twice_is_a_scope_error(fake):
    fake.values["ACQ:MDEP"] = 1e4
    with Scope(fake.target) as scope:
        scope.capture([1])
        fake.refuse += ["WAV:SOUR CHAN2"] * 2
        with pytest.raises(ScopeError, match="CH2"):
            scope.capture([2])


def test_a_refused_window_is_set_again_before_the_next_read(fake):
    fake.values["ACQ:MDEP"] = 5e6
    with Scope(fake.target) as scope:
        scope.send("STOP")
        while not scope.stopped():
            time.sleep(0.05)
        expected = scope.capture([1])
        fake.refuse.append("WAV:STOP 2000000")  # And then STAR 1000001 is past the old STOP.
        frame = scope.capture([1])
    assert not fake.refuse
    # Not the first 1M points again: the record, but for the fake's noise.
    assert np.allclose(frame.traces[0].volts, expected.traces[0].volts, atol=0.1)


def test_a_refused_source_in_a_frame_is_set_again(fake):
    with Scope(fake.target) as scope:
        expected = scope.frame([1, 2])
        scope.frame([1])
        fake.refuse.append("WAV:SOUR CHAN2")  # Would leave CH1's data, and the cache saying CHAN2.
        frame = scope.frame([2])
    assert [t.channel for t in frame.traces] == [2]
    assert np.allclose(frame.traces[0].volts, expected.traces[1].volts, atol=0.1)


def test_a_channel_refused_every_time_is_left_out_of_the_frame(fake):
    with Scope(fake.target) as scope:
        scope.frame([1])
        fake.refuse += ["WAV:SOUR CHAN2"] * 3  # The quick read, then two careful ones.
        frame = scope.frame([2, 3])
        assert [t.channel for t in frame.traces] == [3]
        assert [t.channel for t in scope.frame([2]).traces] == [2]  # The next frame tries it again.


def test_an_old_error_does_not_drop_a_frames_channel(fake):
    with Scope(fake.target) as scope:
        scope.send("BOGUS 1")
        assert [t.channel for t in scope.frame([1, 2]).traces] == [1, 2]
        assert fake.log.count("WAV:DATA?") == 2


def test_an_unknown_depth_is_an_error_not_a_short_record(fake):
    fake.replies["ACQ:MDEP?"] = "AUTO"  # Not a DHO804's answer, which is a number even in AUTO,
    with Scope(fake.target) as scope:  # and the preamble's count is the read window's.
        with pytest.raises(ScopeError, match="memory depth"):
            scope.capture([1])


def test_a_short_read_leaves_the_channel_out_of_the_frame(fake):
    with Scope(fake.target) as scope:
        fake.short_reads = True  # Whole samples, one short: no error from the instrument.
        assert scope.frame([1]).traces == []
        fake.short_reads = False
        assert len(scope.frame([1]).traces[0].volts) == 1000


def test_a_capture_right_after_stop_leaves_it_stopped(fake):
    fake.values["ACQ:MDEP"] = 1e4
    with Scope(fake.target) as scope:
        assert scope.command("STOP") is None
        assert scope.query("TRIG:STAT?") == "TD"  # Still stopping.
        scope.capture([1])
        assert scope.stopped()
        assert fake.log.count("STOP") == 1 and "RUN" not in fake.log


def test_a_run_after_a_stop_is_running_again_for_a_capture(fake):
    fake.values["ACQ:MDEP"] = 1e4
    with Scope(fake.target) as scope:
        scope.send("STOP")
        scope.send("RUN")
        fake.log.clear()
        start = time.monotonic()
        scope.capture([1])
        assert time.monotonic() - start < 2  # Not waiting for the STOP to take effect.
        scope.query("TRIG:STAT?")  # Answered after the RUN, which has no reply.
        assert fake.log[-3:-1] == ["SYST:ERR?", "RUN"]  # Stopped for the read, and run again.


def test_csv_time_keeps_sub_nanosecond_steps_a_second_from_the_trigger(tmp_path):
    from dholink.device import Frame, Trace
    trace = Trace(1, 8e-10, 1.0, 1.0, 0.0, np.zeros(1000))
    save_csv(tmp_path / "t.csv", Frame(1, [trace]))
    time_s = np.loadtxt(tmp_path / "t.csv", delimiter=",", skiprows=1)[:, 0]
    assert np.all(np.diff(time_s) > 0)


def test_the_fake_answers_a_compound_query_in_one_line(fake):
    with Scope(fake.target) as scope:
        assert scope.query(":TRIG:SWE?;:TRIG:MODE?") == "AUTO;EDGE"
        assert scope.query("TRIG:SWE?;MODE?") == "AUTO;EDGE"  # Relative to TRIG:.
        assert scope.query("TRIG:SWE?;TRIG:MODE?") == "AUTO"  # TRIG:TRIG:MODE? is not a header.


def test_a_two_channel_model_is_asked_about_two_channels(fake):
    fake.model = "DHO802"
    with Scope(fake.target) as scope:
        assert scope.channels == 2


def test_capture_progress_runs_once_over_every_channel(fake):
    fake.values["ACQ:MDEP"] = 1e6
    steps = []
    with Scope(fake.target) as scope:
        scope.capture([1, 2], progress=steps.append)
    assert steps == sorted(steps) and steps[-1] == pytest.approx(1)
    assert steps[len(steps) // 2 - 1] == pytest.approx(0.5)  # Four reads a channel: CH1 is half.


def test_single_after_stop_is_not_waited_on_as_a_stop(fake):
    fake.single_delay = 60
    with Scope(fake.target) as scope:
        scope.send("STOP")
        scope.send("SING")
        start = time.monotonic()
        with pytest.raises(ScopeError, match="armed"):
            scope.capture([1])
        assert time.monotonic() - start < 2


def test_a_stop_that_does_not_take_is_an_error_not_a_restart(fake):
    fake.stop_delay = 60
    with Scope(fake.target) as scope:
        assert scope.command("STOP") is None
        with pytest.raises(ScopeError, match="did not stop"):
            scope.capture([1])
        scope.query("TRIG:STAT?")  # After anything sent without a reply.
        assert fake.log.count("STOP") == 1 and "RUN" not in fake.log


def test_the_fake_ends_a_single_as_a_dho804_does(fake):
    fake.single_delay = 60
    with Scope(fake.target) as scope:
        assert scope.command("SING") is None
        assert scope.command("RUN") is None  # Armed and waiting: RUN changes nothing.
        assert scope.query("TRIG:STAT?") == "WAIT" and scope.query("TRIG:SWE?") == "SING"
        assert scope.command("TFOR") is None
        assert scope.stopped() and scope.query("TRIG:SWE?") == "AUTO"  # The sweep it had before.
        assert scope.command("RUN") is None
        assert scope.query("TRIG:STAT?") == "STOP"  # Starting,
        time.sleep(0.1)
        assert scope.query("TRIG:STAT?") == "TD"  # and running.


def test_csv_writing_tells_its_progress_and_keeps_every_row(tmp_path, monkeypatch):
    from dholink.device import Frame, Trace
    monkeypatch.setattr(dholink.device, "CSV_BLOCK", 400)
    trace = Trace(2, 1e-3, 0.0, 1.0, 0.0, np.arange(1000.0))
    steps = []
    def progress(part):  # Until it is whole, under another name: a crash leaves no short CSV.
        assert not (tmp_path / "t.csv").exists()
        steps.append(part)
    assert save_csv(tmp_path / "t.csv", Frame(1, [trace]), progress=progress) == 1000
    assert steps == [0.4, 0.8, 1.0] and [f.name for f in tmp_path.iterdir()] == ["t.csv"]
    with open(tmp_path / "t.csv") as f:
        assert f.readline() == "time_s,ch2_V\n"
        data = np.loadtxt(f, delimiter=",")
    assert np.array_equal(data[:, 1], np.arange(1000.0)) and data[-1, 0] == pytest.approx(0.999)


def test_a_second_capture_has_the_same_time_axis(fake):
    fake.values["ACQ:MDEP"] = 1e6
    with Scope(fake.target) as scope:
        first = scope.capture([1])  # Leaves the read window at the record's end.
        second = scope.capture([1])
    assert second.traces[0].x_origin == first.traces[0].x_origin == pytest.approx(-2.5e-3)


def test_a_sweep_change_other_than_single_is_not_a_restart():
    from dholink.device import restarts
    assert restarts("TRIG:SWE SING") and restarts(":TRIG:SWEep SINGle") and restarts("RUN")
    assert not restarts("TRIG:SWE AUTO") and not restarts("TRIG:SWE NORM") and not restarts("STOP")


def test_a_failed_csv_write_leaves_nothing(tmp_path):
    from dholink.device import Frame, Trace
    def fail(part):
        raise RuntimeError("stop")
    with pytest.raises(RuntimeError):
        save_csv(tmp_path / "t.csv", Frame(1, [Trace(1, 1e-3, 0.0, 1.0, 0.0, np.zeros(10))]), progress=fail)
    assert not list(tmp_path.iterdir())


def test_a_frame_reads_each_preamble_once_while_it_is_young(fake):
    with Scope(fake.target) as scope:
        scope.frame([1, 2], preamble_age=60)
        fake.log.clear()
        scope.frame([1, 2], preamble_age=60)
        assert fake.log.count("WAV:PRE?") == 0 and fake.log.count("SYST:ERR?") == 1
        scope.command("CHAN1:SCAL 2")  # A command: maybe new scaling.
        fake.log.clear()
        frame = scope.frame([1, 2], preamble_age=60)
        assert fake.log.count("WAV:PRE?") == 2
        assert frame.traces[0].y_increment == pytest.approx(2 / 7500)
        fake.log.clear()
        time.sleep(0.2)
        scope.frame([1, 2], preamble_age=0.1)  # Old: read again, for changes made on the instrument.
        assert fake.log.count("WAV:PRE?") == 2


def test_a_capture_right_after_run_takes_it_for_running(fake):
    fake.values["ACQ:MDEP"] = 1e4
    fake.start_delay = 0.5  # Saying STOP meanwhile.
    with Scope(fake.target) as scope:
        assert scope.command("STOP") is None
        while not scope.stopped():
            time.sleep(0.05)
        scope.send("RUN")
        assert scope.query("TRIG:STAT?") == "STOP"
        fake.log.clear()
        assert len(scope.capture([1]).traces[0].volts) == 10_000  # Not an empty block: stopped for it,
        scope.query("TRIG:STAT?")
        assert fake.log.count("STOP") == 1 and fake.log.count("RUN") == 1  # and run again.


def test_usb_reads_ask_for_less_than_a_dho804s_largest_transfer(tmp_path, monkeypatch):
    from dholink.device import UsbTmcLink
    asked = []
    monkeypatch.setattr(dholink.device.fcntl, "ioctl", lambda *a: 0)
    monkeypatch.setattr(dholink.device.os, "read", lambda fd, n: asked.append(n) or b"")
    (tmp_path / "usbtmc0").touch()
    link = UsbTmcLink(str(tmp_path / "usbtmc0"))
    link.read(1)
    link.close()
    assert asked and asked[0] <= 24_564  # More, and its framing breaks until it is replugged.


@pytest.mark.parametrize("rest_delay", [None, 2.0])  # The rest never comes, or comes after the stall.
def test_a_block_that_breaks_off_is_a_reply_error_and_the_session_goes_on(fake, rest_delay):
    fake.broken_blocks, fake.rest_delay = 1, rest_delay
    with Scope(fake.target) as scope:
        start = time.monotonic()
        with pytest.raises(ReplyError):
            scope.frame([1])
        assert time.monotonic() - start < 2.5  # A second and a half without data, not the timeout.
        assert len(scope.frame([1]).traces[0].volts) == 1000  # In step: the late rest skipped.
        assert scope.query("TRIG:STAT?") == "TD"


def test_a_capture_reads_a_chunk_that_broke_off_again(fake):
    fake.values["ACQ:MDEP"] = 5e6
    with Scope(fake.target) as scope:
        scope.send("STOP")
        while not scope.stopped():
            time.sleep(0.05)
        expected = scope.capture([1])
        fake.broken_blocks = 1
        frame = scope.capture([1])
    assert np.allclose(frame.traces[0].volts, expected.traces[0].volts, atol=0.1)


def test_a_single_that_ends_as_a_capture_starts_is_not_run_again(fake):
    fake.single_fill = 30  # Triggered and recording: ended by hand below.
    with Scope(fake.target) as scope:
        scope.send("SING")
        assert scope.query("TRIG:STAT?") == "TD"
        answer = fake.answer

        def ending(command):  # The single ends right after the first of the two status queries.
            reply = answer(command)
            if command.lstrip(":").upper() in ("TRIG:STAT?", "TRIG:SWE?") and fake.armed is not None:
                fake.armed = time.monotonic() - 100
                assert fake.stopped  # Ended now, its sweep back to the old one.
            return reply

        fake.answer = ending
        start = len(fake.log)
        scope.capture([1])
        assert "RUN" not in fake.log[start:] and "STOP" not in fake.log[start:]
        assert scope.stopped()  # The single acquisition kept.


def test_a_capture_reads_broken_parts_again_at_their_size(fake, monkeypatch):
    monkeypatch.setattr(dholink.device, "STALL_TIME", 0.3)
    fake.values["ACQ:MDEP"] = 2e6
    with Scope(fake.target) as scope:
        scope.send("STOP")
        while not scope.stopped():
            time.sleep(0.05)
        expected = scope.capture([1])
        fake.broken_blocks = dholink.device.BROKEN_TRIES - 1
        answer = fake.answer

        refilled = []

        def second_part(command):  # It breaks off as often again: the tries count per part.
            if command.lstrip(":").upper() == "WAV:STAR 1000001" and not refilled:
                refilled.append(True)
                fake.broken_blocks = dholink.device.BROKEN_TRIES - 1
            return answer(command)

        fake.answer = second_part
        start = len(fake.log)
        frame = scope.capture([1])
        assert np.allclose(frame.traces[0].volts, expected.traces[0].volts, atol=0.1)
        assert "WAV:STOP 500000" not in fake.log[start:]  # Not halved, as a refused read is.
        fake.answer = answer
        fake.broken_blocks = dholink.device.BROKEN_TRIES
        with pytest.raises(ScopeError, match="did not come whole in 5 tries"):
            scope.capture([1])
        assert scope.query("TRIG:STAT?") == "STOP"  # In step after giving up.


def test_a_channel_refused_once_in_the_careful_read_is_read_again(fake):
    fake.refuse = ["WAV:SOUR CHAN1", "WAV:SOUR CHAN1"]  # In the quick read, and the careful one's first.
    with Scope(fake.target) as scope:
        frame = scope.frame([1])
    assert [t.channel for t in frame.traces] == [1] and not fake.refuse


def test_a_single_started_as_a_capture_starts_is_left_armed(fake):
    fake.single_delay = 30  # Armed, waiting for a trigger.
    with Scope(fake.target) as scope:
        answer = fake.answer

        def starting(command):  # SINGLE pressed on the panel right after the first sweep query.
            reply = answer(command)
            if command.lstrip(":").upper() == "TRIG:SWE?" and fake.armed is None:
                answer("SING")
            return reply

        fake.answer = starting
        start = len(fake.log)
        with pytest.raises(ScopeError, match="armed and waiting"):
            scope.capture([1])
        fake.answer = answer
        assert "STOP" not in fake.log[start:] and "RUN" not in fake.log[start:]
        assert scope.query("TRIG:STAT?") == "WAIT"
