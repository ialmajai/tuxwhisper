"""Tests for switching the speech model and downloading a new one."""
import os
import types

import pytest
from conftest import notified

from tuxwhisper import desktop, engine, model_switch, store


def test_switching_the_model_without_systemd_just_saves_it(monkeypatch):
    def no_systemctl(cmd, **k):
        raise FileNotFoundError("systemctl")
    monkeypatch.setattr(model_switch.subprocess, "run", no_systemctl)
    assert model_switch.switch_asr_model("small") is False
    assert store.read_config()["asr_model"] == "small"


def test_downloaded_model_waits_for_the_take_in_progress_before_restarting(monkeypatch):
    answers = iter(["yes", "yes", "no"])
    asked = []
    monkeypatch.setattr(model_switch.client, "request", lambda cmd, timeout=5: asked.append(cmd) or next(answers))
    monkeypatch.setattr(model_switch.time, "sleep", lambda s: None)
    model_switch.wait_between_takes()
    assert asked == ["busy"] * 3


def test_download_stops_waiting_for_a_pause_after_half_an_hour(monkeypatch):
    """Dictation that never pauses (or a busy answer stuck on yes) mustn't keep the new model
    waiting forever."""
    clock = [0.0]
    def monotonic():
        clock[0] += 60
        return clock[0]
    monkeypatch.setattr(model_switch, "time", types.SimpleNamespace(monotonic=monotonic, sleep=lambda s: None))
    asked = []
    def busy(cmd, timeout=5):
        asked.append(cmd)
        if len(asked) > model_switch.BETWEEN_TAKES_WAIT / 60:
            pytest.fail("still waiting after half an hour")
        return "yes"
    monkeypatch.setattr(model_switch.client, "request", busy)
    model_switch.wait_between_takes()


def test_switching_the_model_says_when_dictation_is_back(monkeypatch):
    monkeypatch.setattr(model_switch.subprocess, "run", lambda cmd, **k: types.SimpleNamespace(returncode=0))
    assert model_switch.switch_asr_model("small") is True
    assert os.path.exists(store.waiting_path())  # the restarted daemon says "ready"


@pytest.fixture
def download(monkeypatch):
    """Run `tuxwhisper download`'s flow with the download, the wait and the switch faked;
    returns what happened, in order."""
    import faster_whisper.utils
    events = []
    monkeypatch.setattr(engine, "DEVICE", "cuda")
    monkeypatch.setattr(faster_whisper.utils, "download_model", lambda name: events.append(f"download {name}"))
    monkeypatch.setattr(model_switch, "wait_between_takes", lambda: events.append("wait"))
    monkeypatch.setattr(model_switch, "switch_asr_model", lambda name: events.append(f"switch {name}") or True)
    monkeypatch.setattr(desktop, "notify", lambda msg, **kw: notified.append(msg) or ("5" if kw.get("persistent") else None))
    monkeypatch.setattr(desktop, "close_notification", lambda nid: events.append(f"close {nid}"))
    return events


def test_downloaded_model_is_switched_to_between_takes(download):
    store.set_pending_model("medium")
    model_switch.download_asr_model("medium")
    assert download == ["download medium", "close 5", "wait", "switch medium"]
    assert notified == ["Downloading the speech model medium…", "Downloaded medium"]
    assert store.pending_model() is None


def test_model_picked_while_another_downloaded_isn_t_switched_away_from(download):
    store.set_pending_model("small")  # picked after "medium" started downloading
    model_switch.download_asr_model("medium")
    assert download == ["download medium", "close 5"]  # kept, not switched to
    assert store.pending_model() == "small"


def test_failed_download_says_so_and_keeps_the_current_model(monkeypatch, download):
    import faster_whisper.utils
    def offline(name):
        raise OSError("no network")
    monkeypatch.setattr(faster_whisper.utils, "download_model", offline)
    store.set_pending_model("medium")
    with pytest.raises(SystemExit, match="download of medium failed"):
        model_switch.download_asr_model("medium")
    assert download == ["close 5"] and notified[-1] == "Couldn't download the speech model medium"
    assert store.pending_model() is None  # the menu no longer shows it as downloading


def test_vulkan_downloads_whisper_cpp_s_file(monkeypatch, download):
    monkeypatch.setattr(engine, "DEVICE", "vulkan")
    monkeypatch.setattr(engine, "download_ggml", lambda name: download.append(f"ggml {name}"))
    store.set_pending_model("medium")
    model_switch.download_asr_model("medium")
    assert download[0] == "ggml medium"
