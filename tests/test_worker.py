"""The worker thread against the simulated instrument, without a window."""

import math
import sys
import threading
import time
from pathlib import Path

import pytest
from PySide6.QtCore import Qt

sys.path.insert(0, str(Path(__file__).parent))
from fake_scope import FakeScope

from dholink.worker import PAUSED, Worker


def until(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def fake():
    f = FakeScope()
    f.start()
    yield f
    f.close()


@pytest.fixture
def worker(tmp_path):
    w = Worker(tmp_path, PAUSED)
    paused = threading.Event()  # Its first news, before a test listens: not the test's.
    w.disconnected.connect(lambda reason, step: paused.set(), Qt.DirectConnection)
    w.start()
    assert paused.wait(5)
    w.disconnected.disconnect()
    yield w
    w.stop()


def connected_to(worker, fake):
    scope = worker._scope
    return scope is not None and scope.name == f"LAN {fake.target}"


def test_a_bad_address_leaves_the_worker_alive(worker, fake):
    for bad in ("127.0.0.1:abc", "a" * 70 + ".example"):
        worker.connect_to(bad)
        time.sleep(0.3)
        assert worker.isRunning()
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake))


def test_a_new_target_while_opening_wins(worker, fake):
    other = FakeScope()
    other.start()
    announced = []  # Every connection the window would be told of, as it happens.
    worker.connected.connect(lambda scope: announced.append(scope.name), Qt.DirectConnection)
    try:
        fake.identify_delay = 1.0
        worker.connect_to(fake.target)
        assert until(lambda: "*IDN?" in fake.log)  # The worker is waiting for the first one.
        worker.connect_to(other.target)
        assert until(lambda: connected_to(worker, other))
        time.sleep(1.2)  # The first one has answered by now: it must not take over.
        assert connected_to(worker, other)
        assert announced == [f"LAN {other.target}"]  # The late answer was never announced.
        fake.identify_delay = 0
        worker.connect_to(fake.target)
        assert until(lambda: connected_to(worker, fake))
    finally:
        other.close()


def test_leaving_a_silent_instrument_does_not_wait_for_its_timeout(worker, fake):
    other = FakeScope()
    other.start()
    try:
        worker.connect_to(fake.target)
        assert until(lambda: connected_to(worker, fake))
        fake.mute = True
        time.sleep(0.2)  # The worker is now waiting for an answer.
        start = time.monotonic()
        worker.connect_to(other.target)
        assert until(lambda: connected_to(worker, other), timeout=2.5)  # A query waits 3 s or more.
        assert time.monotonic() - start < 1.5
    finally:
        other.close()


def test_requests_for_a_lost_link_are_not_sent_to_the_next(worker, fake):
    other = FakeScope()
    other.start()
    try:
        worker.connect_to(fake.target)
        assert until(lambda: connected_to(worker, fake))
        fake.mute = True
        time.sleep(0.2)  # The worker waits on the silent instrument; requests queue up.
        worker.command("CHAN1:SCAL 2")
        worker.connect_to(other.target)
        assert until(lambda: connected_to(worker, other))
        time.sleep(0.5)
        assert other.values["CHAN1:SCAL"] == 1.0 and "CHAN1:SCAL 2" not in other.log
    finally:
        other.close()


def test_leaving_a_live_link_tells_the_window(worker, fake):
    other = FakeScope()
    other.start()
    try:
        news = []
        worker.disconnected.connect(lambda *a: news.append(a), Qt.DirectConnection)
        worker.connect_to(fake.target)
        assert until(lambda: connected_to(worker, fake))
        other.identify_delay = 1.0
        worker.connect_to(other.target)
        assert until(lambda: news)  # Before the other has answered.
        assert news[0][0] == f"Leaving LAN {fake.target}." and worker._scope is None
    finally:
        other.close()


def test_a_dho900_steps_further(worker, fake, monkeypatch):
    fake.model = "DHO914"
    fake.values |= {"CHAN2:DISP": "0", "CHAN3:DISP": "0", "CHAN1:SCAL": 5e-4, "ACQ:MDEP": 2.5e7}
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and len(worker._values) == len(worker._queries))
    worker.adjust("scale1", -1)
    worker.adjust("depth", 1)
    assert until(lambda: "CHAN1:SCAL 0.0002" in fake.log and "ACQ:MDEP 50000000" in fake.log)
    assert until(lambda: float(worker._values.get("ACQ:MDEP?", "nan")) == 5e7)  # Taken.


def test_mirror_shows_the_screen_and_keeps_the_status(worker, fake):
    screens = []
    worker.screen_ready.connect(screens.append, Qt.DirectConnection)
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and len(worker._values) == len(worker._queries))
    worker.mirror = True
    assert until(lambda: screens)
    assert screens[-1].startswith(b"\x89PNG")
    fake.values["STATE"] = "STOP"
    assert until(lambda: worker._values["TRIG:STAT?"] == "STOP")  # The top bar's status.
    fake.values["CHAN1:COUP"] = "AC"  # Changed at the instrument while mirroring.
    fake.log.clear()
    worker.mirror = False
    assert until(lambda: "WAV:PRE?" in fake.log)
    first_frame = fake.log.index("WAV:PRE?")
    assert "CHAN1:COUP?" in fake.log[:first_frame]  # Read before the first frame is drawn.
    assert worker._values["CHAN1:COUP?"] == "AC"


def test_autoset_reads_every_setting_before_the_next_frame(worker, fake):
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and len(worker._values) == len(worker._queries))
    fake.values["CHAN3:SCAL"] = 0.05
    fake.log.clear()
    worker.command("AUT")
    assert until(lambda: "WAV:PRE?" in fake.log[fake.log.index("AUT"):] if "AUT" in fake.log else False)
    after = fake.log[fake.log.index("AUT"):]
    assert "CHAN3:SCAL?" in after[:after.index("WAV:PRE?")]


def test_save_csv_with_every_channel_off_lets_the_button_go(worker, fake):
    for n in range(1, 5):
        fake.values[f"CHAN{n}:DISP"] = "0"
    progress, messages, lost = [], [], []
    worker.progress.connect(progress.append, Qt.DirectConnection)
    worker.message.connect(messages.append, Qt.DirectConnection)
    worker.disconnected.connect(lambda *a: lost.append(a), Qt.DirectConnection)
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and len(worker._values) == len(worker._queries))
    scope = worker._scope
    worker.save_csv()
    assert until(lambda: progress[-1:] == [-1])
    assert messages == ["No channel is on"]
    time.sleep(0.3)
    assert not lost and worker._scope is scope  # The link was kept.


def test_connecting_to_the_current_link_keeps_it(worker, fake):
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake))
    scope, lost = worker._scope, []
    worker.disconnected.connect(lambda *a: lost.append(a), Qt.DirectConnection)
    worker.connect_to(fake.target)
    time.sleep(1.0)  # A dropped link would be open again after about 0.6 s.
    assert worker._scope is scope and not lost


def test_stepping_from_an_unknown_value_sends_nothing(worker, fake):
    messages = []
    worker.message.connect(messages.append, Qt.DirectConnection)
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and len(worker._values) == len(worker._queries))
    fake.replies["TIM:OFFS?"] = "garbled"
    worker._refresh("TIM:OFFS?")
    assert until(lambda: worker._values.get("TIM:OFFS?") == "garbled")
    fake.log.clear()
    worker.adjust("delay", 1)
    assert until(lambda: messages)
    assert "unknown" in messages[0] and not any(c.startswith("TIM:OFFS ") for c in fake.log)


def test_memory_steps_out_of_auto(worker, fake):
    fake.replies["ACQ:MDEP?"] = "AUTO"
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and len(worker._values) == len(worker._queries))
    worker.adjust("depth", 1)
    assert until(lambda: "ACQ:MDEP 1000" in fake.log)


def test_which_channels_are_on_is_read_every_frame(worker, fake):
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and len(worker._values) == len(worker._queries))
    fake.log.clear()
    time.sleep(0.5)
    log = list(fake.log)
    frames = log.count("TRIG:STAT?")
    assert frames >= 5
    for n in range(1, 5):  # Not once per turn of the other settings: a front-panel change shows at once.
        assert abs(log.count(f"CHAN{n}:DISP?") - frames) <= 1


def test_a_quick_second_run_stop_runs_again(worker, fake):
    fake.stop_delay = 1.0  # Still stopping when the second click comes.
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and worker._values.get("TRIG:STAT?") == "TD")
    fake.log.clear()
    worker.run_stop()
    assert until(lambda: "STOP" in fake.log)
    worker.run_stop()
    assert until(lambda: "RUN" in fake.log)
    worker.run_stop()  # And a third: running again, so it stops.
    assert until(lambda: fake.log.count("STOP") == 2)
    assert [c for c in fake.log if c in ("RUN", "STOP")] == ["STOP", "RUN", "STOP"]


def test_run_from_the_instruments_panel_after_a_stop_is_stopped_again(worker, fake):
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and worker._values.get("TRIG:STAT?") == "TD")
    worker.run_stop()
    assert until(lambda: fake.stopped)
    assert until(lambda: worker._stop_sent == -math.inf)  # The worker has read the STOP.
    fake.values["STATE"] = "RUN"  # RUN pressed on the instrument, within the time a stop may take.
    assert until(lambda: worker._values.get("TRIG:STAT?") == "TD")
    fake.log.clear()
    worker.run_stop()
    assert until(lambda: "STOP" in fake.log)
    assert "RUN" not in fake.log


def test_a_stopping_instrument_is_shown_stopped(worker, fake):
    fake.stop_delay = 1.0
    shown = []
    worker.settings_changed.connect(lambda s: shown.append(s.trigger), Qt.DirectConnection)
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and worker._values.get("TRIG:STAT?") == "TD")
    worker.run_stop()
    assert until(lambda: "STOP" in shown)
    time.sleep(0.6)  # Still stopping: TD from the instrument, every frame.
    assert not fake.stopped
    assert shown[shown.index("STOP"):] == ["STOP"] * len(shown[shown.index("STOP"):])


def test_disconnect_and_back_at_once_is_a_new_session_not_a_lost_one(worker, fake):
    reasons, names = [], []
    worker.disconnected.connect(lambda reason, step: reasons.append(reason), Qt.DirectConnection)
    worker.connected.connect(lambda scope: names.append(scope.name), Qt.DirectConnection)
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and names)
    worker.connect_to(PAUSED)
    worker.connect_to(fake.target)
    assert until(lambda: len(names) == 2)
    assert not any(r.startswith("Lost") for r in reasons)


def test_a_two_channel_model_reads_every_setting(worker, fake):
    fake.model = "DHO802"
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and len(worker._values) == len(worker._queries))
    assert not any(q.startswith(("CHAN3", "CHAN4")) for q in worker._queries)


def test_autoset_right_after_stop_is_shown_running(worker, fake):
    fake.stop_delay = 1.0
    shown = []
    worker.settings_changed.connect(lambda s: shown.append(s.trigger), Qt.DirectConnection)
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and worker._values.get("TRIG:STAT?") == "TD")
    worker.run_stop()
    assert until(lambda: "STOP" in shown)
    worker.command("AUT")  # Runs again: not shown stopped for the rest of the stop's time.
    assert until(lambda: shown[-1] == "TD", timeout=1.5)


def test_save_csv_reads_which_channels_are_on_after_mirror(worker, fake):
    saved = []
    worker.saved.connect(saved.append, Qt.DirectConnection)
    worker.mirror = True
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and len(worker._values) == len(worker._queries))
    fake.values["CHAN4:DISP"] = "1"  # On the instrument, while only the status is read.
    worker.save_csv()
    assert until(lambda: saved, timeout=10)
    with open(saved[0]) as f:
        assert f.readline() == "time_s,ch1_V,ch2_V,ch3_V,ch4_V\n"


def test_a_failed_open_of_a_left_address_is_not_news(worker, fake):
    silent = FakeScope()
    silent.mute = True
    silent.start()
    reasons = []
    worker.disconnected.connect(lambda reason, step: reasons.append(reason), Qt.DirectConnection)
    try:
        worker.connect_to(silent.target)
        time.sleep(0.5)  # Opening: waiting for *IDN?.
        worker.connect_to(fake.target)
        assert until(lambda: connected_to(worker, fake))
        time.sleep(3)  # Past the silent one's timeout.
        assert not any("timed out" in r for r in reasons)
    finally:
        silent.close()


def test_closing_while_a_csv_is_written_leaves_no_partial_file(worker, fake, tmp_path, monkeypatch):
    import dholink.device
    monkeypatch.setattr(dholink.device, "CSV_BLOCK", 2000)  # Many blocks, so many chances to stop.
    fake.values["ACQ:MDEP"] = 1e6
    writing = threading.Event()
    worker.progress.connect(lambda part: part > 0.5 and writing.set(), Qt.DirectConnection)
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and len(worker._values) == len(worker._queries))
    worker.save_csv()
    assert writing.wait(20)
    assert worker.stop(3000)
    assert not list(tmp_path.glob("*.csv*"))


def test_a_starting_instrument_is_shown_running_and_a_quick_click_stops_it(worker, fake):
    fake.start_delay = 1.0
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and worker._values.get("TRIG:STAT?") == "TD")
    worker.run_stop()
    assert until(lambda: fake.stopped and worker._stop_sent == -math.inf)
    shown = []
    worker.settings_changed.connect(lambda s: shown.append(s.trigger), Qt.DirectConnection)
    fake.log.clear()
    worker.run_stop()  # RUN: the instrument says STOP for a second.
    assert until(lambda: "RUN" in fake.log)
    time.sleep(0.5)
    assert "STOP" not in shown
    worker.run_stop()
    assert until(lambda: "STOP" in fake.log)
    assert [c for c in fake.log if c in ("RUN", "STOP")] == ["RUN", "STOP"]


def test_stop_on_the_instruments_panel_after_it_started_is_shown(worker, fake):
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and worker._values.get("TRIG:STAT?") == "TD")
    worker.run_stop()
    assert until(lambda: fake.stopped and worker._stop_sent == -math.inf)
    worker.run_stop()  # RUN,
    assert until(lambda: worker._run_sent == -math.inf and worker._values.get("TRIG:STAT?") == "TD")
    fake.values["STATE"] = "STOP"  # then STOP on the panel, within the time a start may take.
    assert until(lambda: worker._values.get("TRIG:STAT?") == "STOP", timeout=0.8)


def test_a_broken_block_while_the_timebase_moves_is_not_a_lost_instrument(worker, fake):
    reasons, frames = [], []
    worker.disconnected.connect(lambda reason, step: reasons.append(reason), Qt.DirectConnection)
    worker.frame_ready.connect(frames.append, Qt.DirectConnection)
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and frames)
    fake.broken_blocks, fake.rest_delay = 2, 2.0
    assert until(lambda: fake.broken_blocks == 0, timeout=10)
    count = len(frames)
    assert until(lambda: len(frames) > count + 5, timeout=10)  # Frames go on,
    assert not reasons and connected_to(worker, fake)  # on the same session.


def test_a_reply_lost_in_the_first_settings_read_is_read_again_not_a_lost_instrument(worker, fake):
    reasons, settings = [], []
    worker.disconnected.connect(lambda reason, step: reasons.append(reason), Qt.DirectConnection)
    worker.settings_changed.connect(settings.append, Qt.DirectConnection)
    fake.lose = ["TIM:SCAL?"]
    worker.connect_to(fake.target)
    assert until(lambda: settings, timeout=10)  # Every setting read, the lost one again,
    assert not reasons and connected_to(worker, fake)  # on the same session.


def test_settings_a_lost_reply_left_unread_are_read_at_the_next_frame(worker, fake):
    frames = []
    worker.frame_ready.connect(frames.append, Qt.DirectConnection)
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and frames)
    fake.values["ACQ:TYPE"] = "PEAK"  # Changed on the instrument's panel, unseen in the frames.
    fake.lose = ["TIM:SCAL?"]  # A reply lost early in the reading that a frame's change asks for.
    worker._jobs.put(lambda: worker._refresh("TIM:", "ACQ:"))
    assert until(lambda: not fake.lose, timeout=10)
    count = len(frames)
    assert until(lambda: len(frames) > count + 2)
    assert worker._values["ACQ:TYPE?"] == "PEAK"  # Not left for the rotation, 30-odd frames on.


def test_a_command_whose_check_is_lost_is_told_and_read_again(worker, fake):
    messages, frames = [], []
    worker.message.connect(messages.append, Qt.DirectConnection)
    worker.frame_ready.connect(frames.append, Qt.DirectConnection)
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and frames)
    pending = []
    worker._jobs.put(lambda: fake.lose.append("SYST:ERR?"))  # The command's check, not a frame's.
    worker.command("TRIG:EDGE:SLOP NEG")
    worker._jobs.put(lambda: pending.extend(worker._pending))
    assert until(lambda: messages)
    assert messages[0].startswith("TRIG:EDGE:SLOP NEG:")
    assert until(lambda: pending) and set(pending) == set(worker._queries)  # All of it, read again.


def test_a_single_is_shown_waiting_while_the_instrument_still_says_stop(worker, fake):
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and worker._values.get("TRIG:STAT?") == "TD")
    fake.single_delay = 30  # Armed, waiting for a trigger.
    shown = []
    worker.settings_changed.connect(lambda s: shown.append(s.trigger), Qt.DirectConnection)
    fake.replies["TRIG:STAT?"] = "STOP"  # As a starting instrument says, for a moment.
    worker.command("SING")
    assert until(lambda: "SING" in fake.log and shown)
    time.sleep(0.5)  # Frames, each reading the status.
    assert set(shown) == {"WAIT"}


def test_a_lost_reply_after_run_still_shows_running_and_a_click_stops_it(worker, fake):
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and worker._values.get("TRIG:STAT?") == "TD")
    worker.command("STOP")
    assert until(lambda: fake.stopped and worker._values.get("TRIG:STAT?") == "STOP")
    fake.start_delay = 0.5  # It says STOP a while after RUN,
    worker.command("RUN")
    worker._jobs.put(lambda: fake.lose.append("CHAN1:DISP?"))  # and a later reply of that read is lost.
    assert until(lambda: "RUN" in fake.log and not fake.lose)
    start = len(fake.log)
    worker.run_stop()  # While the lost reply is waited for.
    assert until(lambda: [c for c in fake.log[start:] if c in ("RUN", "STOP")], timeout=8)
    assert [c for c in fake.log[start:] if c in ("RUN", "STOP")] == ["STOP"]


def test_a_save_that_ran_the_instrument_again_is_shown_running(worker, fake):
    fake.values["ACQ:MDEP"] = 1e3  # Read and written at once.
    fake.start_delay = 0.5  # After the capture's RUN, it says STOP for a while.
    saved = []
    worker.saved.connect(saved.append, Qt.DirectConnection)
    worker.connect_to(fake.target)
    assert until(lambda: connected_to(worker, fake) and worker._values.get("TRIG:STAT?") == "TD")
    worker.save_csv()
    assert until(lambda: saved)
    time.sleep(0.25)  # Frames read while it still says STOP.
    start = len(fake.log)
    worker.run_stop()
    assert until(lambda: [c for c in fake.log[start:] if c in ("RUN", "STOP")])
    assert [c for c in fake.log[start:] if c in ("RUN", "STOP")] == ["STOP"]
