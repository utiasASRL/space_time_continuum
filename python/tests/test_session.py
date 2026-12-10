"""The standalone interface session."""

import threading
import time

import pytest

import spacetime as st
from spacetime import interface

from conftest import batch_estimator, estimator_options, make_wnoa_robot, run_session


def test_offline_session_runs_to_end_time():
    _, prior = make_wnoa_robot()
    estimator = batch_estimator()
    estimator.addModel(prior)
    session = run_session(estimator, end_time=0.5, period=0.25)
    assert session.finished()
    assert session.endTime() == pytest.approx(0.5)
    assert estimator.getSnapshot().time == pytest.approx(0.5)
    assert session.isRealTime() is False


def test_join_releases_the_gil():
    _, prior = make_wnoa_robot(nodes=5)
    estimator = st.Estimator(estimator_options(1.0))  # fixed-lag: batch mode cannot run in real time
    estimator.addModel(prior)
    ticks = []
    stop = threading.Event()

    def ticker():
        while not stop.is_set():
            ticks.append(1)
            time.sleep(0.001)

    # Paced by the wall clock, so join() blocks for ~0.3 s however fast the machine (offline, the
    # run can finish within the ticker's first sleep).
    options = st.SessionOptions()
    options.end_time = 0.3
    options.period = 0.05
    options.real_time = True
    session = st.Session(options)
    thread = threading.Thread(target=ticker)
    thread.start()
    try:
        session.start(estimator)
        before = len(ticks)
        session.join()
        during = len(ticks) - before
    finally:
        stop.set()
        thread.join()
    assert during > 10


def test_tick_callback_sees_every_estimate():
    _, prior = make_wnoa_robot()
    estimator = batch_estimator()
    estimator.addModel(prior)
    options = st.SessionOptions()
    options.end_time = 0.5
    options.period = 0.25
    session = st.Session(options)
    times = []
    session.setTickCallback(lambda t: times.append(t))
    session.start(estimator)
    session.join()
    assert times == pytest.approx([0.0, 0.25, 0.5])


def test_snapshot_history():
    _, prior = make_wnoa_robot()
    estimator = batch_estimator()
    estimator.addModel(prior)
    run_session(estimator, end_time=0.2)
    history = interface.SnapshotHistory()
    assert history.latest() is None
    history.record(estimator.getSnapshot())
    assert history.size() == 1
    assert history.at(0.2).time == pytest.approx(0.2)


class FakeViewer(interface.ViewerBase):
    """A ViewerBase written in Python, logging what the session asks of it."""

    def __init__(self, online):
        super().__init__()
        self.online = online
        self.log = []
        self.on_closed = None
        self.live = None

    def open(self, estimator, on_closed):
        self.log.append("open")
        self.on_closed = on_closed

    def isOnline(self):
        return self.online

    def beginPlayback(self, start_time, end_time, live_time_source):
        self.log.append(("play", start_time, end_time, live_time_source is not None))
        self.live = live_time_source

    def run(self):
        self.log.append("run")
        return 3

    def requestClose(self):
        self.log.append("close")


def offline_session(end_time=0.5, period=0.25):
    options = st.SessionOptions()
    options.end_time = end_time
    options.period = period
    return st.Session(options)


def test_offline_viewer_replays_the_run_after_estimation():
    _, prior = make_wnoa_robot()
    estimator = batch_estimator()
    estimator.addModel(prior)
    viewer = FakeViewer(online=False)
    session = offline_session()
    session.start(estimator, viewer)
    assert viewer.log == ["open"]
    session.joinEstimation()
    assert session.finished()
    assert viewer.log == ["open"]  # not shown yet
    session.join()
    assert viewer.log == ["open", ("play", 0.0, 0.5, False), "run"]
    assert session.viewerExitCode() == 3


def test_online_viewer_follows_the_session_clock():
    _, prior = make_wnoa_robot()
    estimator = batch_estimator()
    estimator.addModel(prior)
    viewer = FakeViewer(online=True)
    session = offline_session()
    session.start(estimator, viewer)
    assert viewer.log[1] == ("play", 0.0, 0.5, True)
    session.join()
    assert viewer.log == ["open", ("play", 0.0, 0.5, True), "run"]
    assert viewer.live() == pytest.approx(session.now())


class RunInfoViewer(FakeViewer):
    """A FakeViewer that records the RunInfo the session gives it, and follows its mode."""

    def __init__(self):
        super().__init__(online=False)
        self.run_info = None

    def setRunInfo(self, run):
        self.log.append("run_info")
        self.run_info = run
        self.online = run.real_time


def test_the_session_gives_its_viewer_the_run_info():
    """The period, real-time mode and estimator window are declared once, on the session and
    estimator: the session hands them to its viewer before opening it."""
    _, prior = make_wnoa_robot()
    estimator = st.Estimator(0.5)  # a sliding window: its lag is the viewer's window
    estimator.addModel(prior)
    viewer = RunInfoViewer()
    options = st.SessionOptions()
    options.end_time = 0.5
    options.period = 0.25
    session = st.Session(options)
    session.start(estimator, viewer)
    session.join()
    assert viewer.log[:2] == ["run_info", "open"]
    assert viewer.run_info.period == pytest.approx(0.25)
    assert not viewer.run_info.real_time
    assert viewer.run_info.estimator_window == pytest.approx(0.5)


def test_until_stopped_runs_a_real_time_session_until_requested():
    _, prior = make_wnoa_robot()
    estimator = st.Estimator(0.5)
    estimator.addModel(prior)
    viewer = RunInfoViewer()
    options = st.SessionOptions()
    options.end_time = st.SessionOptions.UNTIL_STOPPED
    options.period = 0.05
    options.real_time = True
    session = st.Session(options)
    session.start(estimator, viewer)
    assert viewer.run_info.real_time and viewer.online  # the viewer follows the session's mode
    assert viewer.log[2][0] == "play"  # live playback begins at once
    import time
    time.sleep(0.2)
    assert not session.finished()
    session.requestStop()
    session.join()
    assert session.finished()
    assert session.endTime() == float("inf")


def test_closing_the_viewer_stops_the_session():
    _, prior = make_wnoa_robot(nodes=5)
    estimator = batch_estimator()
    estimator.addModel(prior)
    viewer = FakeViewer(online=True)
    options = st.SessionOptions()
    options.end_time = 100.0
    options.period = 0.01
    session = st.Session(options)
    session.start(estimator, viewer)
    viewer.on_closed()  # e.g. the user closed the window
    session.join()
    assert session.finished()
    assert estimator.getSnapshot() is None or estimator.getSnapshot().time < 100.0


def test_dropping_an_unjoined_session_closes_its_viewer():
    _, prior = make_wnoa_robot()
    estimator = batch_estimator()
    estimator.addModel(prior)
    viewer = FakeViewer(online=False)
    session = offline_session()
    session.start(estimator, viewer)
    del session
    assert viewer.log == ["open", "close", "run"]


class ManualTime:
    """A clock source advanced by hand, like a simulator's time."""

    def __init__(self):
        self.time = 0.0

    def __call__(self):
        return self.time


def test_session_options_take_every_option_by_keyword():
    source = ManualTime()
    options = st.SessionOptions(start_time=1.0, end_time=2.0, period=0.25, real_time=True, clock=source)
    assert (options.start_time, options.end_time, options.period, options.real_time) == (1.0, 2.0, 0.25, True)
    source.time = 1.5
    assert options.clock() == 1.5
    assert st.SessionOptions().clock is None
    partial = st.SessionOptions(end_time=0.3, period=0.1)  # any subset, without a clock
    assert (partial.start_time, partial.end_time, partial.period, partial.real_time, partial.clock) == (0.0, 0.3, 0.1, False, None)
    assert st.SessionOptions(clock=None).clock is None
    with pytest.raises(TypeError):
        st.SessionOptions(clock=1.0)  # not callable
    with pytest.raises(TypeError):
        st.SessionOptions(1.0)  # keywords only


def test_a_session_follows_an_external_clock_and_waits_while_it_stands_still():
    _, prior = make_wnoa_robot()
    estimator = st.Estimator(estimator_options(0.5))  # fixed-lag: a live run cannot be batch
    estimator.addModel(prior)
    source = ManualTime()
    session = st.Session(st.SessionOptions(end_time=0.5, period=0.1, clock=source))
    ticks = []  # (estimate time, the source's time then)
    session.setTickCallback(lambda t: ticks.append((t, source.time)))
    viewer = RunInfoViewer()
    session.start(estimator, viewer)
    assert viewer.run_info.real_time and viewer.online  # a live run: the viewer plays along

    def advance_to(t):
        source.time = t
        deadline = time.monotonic() + 2.0
        while not (ticks and ticks[-1][0] >= t - 1e-9):
            assert time.monotonic() < deadline, f"no estimate at t = {t}"
            time.sleep(0.001)

    for t in (0.0, 0.1, 0.2):
        advance_to(t)
    held = len(ticks)
    time.sleep(0.15)  # the source stands still, e.g. a paused simulator
    assert len(ticks) == held
    assert session.now() == pytest.approx(0.2)
    for t in (0.3, 0.4, 0.5):
        advance_to(t)
    session.join()
    assert [t for t, _ in ticks] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])  # on the schedule
    assert all(t <= source_time + 1e-9 for t, source_time in ticks)  # never ahead of the source


def test_request_stop_ends_a_session_waiting_on_an_external_clock():
    _, prior = make_wnoa_robot()
    estimator = st.Estimator(estimator_options(0.5))
    estimator.addModel(prior)
    session = st.Session(st.SessionOptions(end_time=st.SessionOptions.UNTIL_STOPPED, clock=lambda: 0.0))
    session.start(estimator)
    time.sleep(0.05)
    assert not session.finished()
    session.requestStop()
    session.join()
    assert session.finished()
