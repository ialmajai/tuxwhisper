"""Tests for the save key: checking the transcript, then writing the recording."""
import os
import stat
import types

import numpy as np
import pytest
from conftest import (
    InlineThread,
    make_dictation,
    notified,
    real_add_history,
)

from tuxwhisper import desktop, recordings, store


def save_with_answer(monkeypatch, d, answer):
    """Press the save key; the confirmation dialog returns answer (None = Cancel)."""
    shown = []
    monkeypatch.setattr(recordings, "threading", types.SimpleNamespace(Thread=InlineThread))
    monkeypatch.setattr(desktop, "edit_text", lambda text, title, ok, explain=None: shown.append(text) or answer)
    d.save()
    return shown


def saved_rows():
    with open(os.path.join(store.RECORDINGS, "metadata.csv")) as f:
        return f.read().splitlines()[1:]


def test_saved_recordings_are_private(monkeypatch):
    d = make_dictation(monkeypatch)
    d.recordings.last_take = recordings.Take(np.zeros(store.RATE, dtype=np.float32), "hello")
    save_with_answer(monkeypatch, d, "hello")
    mode = stat.S_IMODE(os.stat(store.RECORDINGS).st_mode)
    assert mode == 0o700


def test_two_takes_saved_in_the_same_second_are_both_kept(monkeypatch):
    class Frozen(recordings.datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 10, 25, 12, 0, 0)
    monkeypatch.setattr(recordings.datetime, "datetime", Frozen)
    d = make_dictation(monkeypatch)
    for text in ("one", "two"):
        d.recordings.write_recording(np.zeros(store.RATE, dtype=np.float32), text, None)
    with open(os.path.join(store.RECORDINGS, "metadata.csv")) as f:
        rows = f.read().splitlines()
    assert rows == ["file_name,transcription", "20261025-120000.wav,one", "20261025-120000-2.wav,two"]
    assert sorted(n for n in os.listdir(store.RECORDINGS) if n.endswith(".wav")) == [
        "20261025-120000-2.wav", "20261025-120000.wav"]


def test_save_asks_first_and_keeps_the_fixed_transcript(monkeypatch):
    d = make_dictation(monkeypatch)
    d.recordings.last_take = recordings.Take(np.zeros(store.RATE, dtype=np.float32), "send it to jon")
    shown = save_with_answer(monkeypatch, d, "send it to John")
    assert shown == ["send it to jon"]
    assert [r.split(",", 1)[1] for r in saved_rows()] == ["send it to John"]


def test_save_dialog_that_fails_is_reported_and_the_take_kept(monkeypatch):
    d = make_dictation(monkeypatch)
    take = d.recordings.last_take = recordings.Take(np.zeros(store.RATE, dtype=np.float32), "hello")
    monkeypatch.setattr(recordings, "threading", types.SimpleNamespace(Thread=InlineThread))
    def missing(*a):
        raise RuntimeError("zenity isn't installed")
    monkeypatch.setattr(desktop, "edit_text", missing)
    d.save()
    assert notified == ["Couldn't open the save dialog"] and d.recordings.last_take is take


def test_save_that_fails_to_write_is_reported_and_the_take_kept(monkeypatch):
    d = make_dictation(monkeypatch)
    take = d.recordings.last_take = recordings.Take(np.zeros(store.RATE, dtype=np.float32), "hello")
    def full(*a):
        raise OSError("No space left on device")
    d.recordings.write_recording = full
    save_with_answer(monkeypatch, d, "hello")
    assert notified == ["Couldn't save the recording"] and d.recordings.last_take is take


@pytest.mark.parametrize("err, body", [
    (OSError(28, "No space left on device"), "The disk is full."),
    (PermissionError(13, "Permission denied"), "No permission to write to {}."),
    (PermissionError(1, "Operation not permitted"), "No permission to write to {}."),
    (ValueError("odd"), "odd")])
def test_save_errors_are_said_plainly(err, body):
    assert recordings.write_error(err) == body.format(store.RECORDINGS)


def test_cancelled_save_does_not_bring_back_an_older_take(monkeypatch):
    d = make_dictation(monkeypatch)
    d.recordings.last_take = recordings.Take(np.zeros(store.RATE, dtype=np.float32), "old")
    monkeypatch.setattr(recordings, "threading", types.SimpleNamespace(Thread=InlineThread))
    def dialog(text, title, ok, explain=None):
        # While it's open, a newer take is dictated and the save key takes it for its own dialog.
        d.recordings.takes += 1
        d.recordings.last_take = None
        # ... and then this one is cancelled (returns None)
    monkeypatch.setattr(desktop, "edit_text", dialog)
    d.save()
    assert d.recordings.last_take is None


def test_cancelled_save_writes_nothing_and_can_be_asked_again(monkeypatch):
    d = make_dictation(monkeypatch)
    take = recordings.Take(np.zeros(store.RATE, dtype=np.float32), "hello")
    d.recordings.last_take = take
    save_with_answer(monkeypatch, d, None)
    assert not os.path.exists(store.RECORDINGS)
    assert d.recordings.last_take is take  # the save key offers it again


def test_holding_the_save_key_with_nothing_to_save_says_so_once(monkeypatch):
    d = make_dictation(monkeypatch)
    clock = [100.0]
    monkeypatch.setattr(recordings.time, "monotonic", lambda: clock[0])
    for _ in range(5):  # auto-repeats of a held key
        d.save()
        clock[0] += 0.1
    assert notified == ["Nothing to save"]
    clock[0] += 2
    d.save()
    assert notified == ["Nothing to save"] * 2  # a new press says it again


def test_save_key_uses_the_desktop_s_repeat_delay(monkeypatch):
    d = make_dictation(monkeypatch)
    d.REPEAT_WINDOW = 1.0  # from gsettings; longer than the class default
    windows = []
    d.recordings.save = lambda window: windows.append(window)
    d.save()
    assert windows == [1.0]


def test_save_with_the_transcript_emptied_writes_nothing_and_keeps_the_take(monkeypatch):
    d = make_dictation(monkeypatch)
    take = recordings.Take(np.zeros(store.RATE, dtype=np.float32), "hello")
    d.recordings.last_take = take
    save_with_answer(monkeypatch, d, "  ")
    assert not os.path.exists(store.RECORDINGS) and d.recordings.last_take is take


def test_save_that_fails_mid_write_leaves_no_half_written_file(monkeypatch):
    """A .wav with no transcript row would sit in the fine-tuning set; the retry saves cleanly."""
    d = make_dictation(monkeypatch)
    d.recordings.last_take = recordings.Take(np.zeros(store.RATE, dtype=np.float32), "hello")
    def full(self, data):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(recordings.wave.Wave_write, "writeframes", full)
        save_with_answer(monkeypatch, d, "hello")
    assert notified[-1] == "Couldn't save the recording" and os.listdir(store.RECORDINGS) == []
    save_with_answer(monkeypatch, d, "hello")  # the take was kept for another try
    assert [r.split(",", 1)[1] for r in saved_rows()] == ["hello"] and len(os.listdir(store.RECORDINGS)) == 2


def test_failed_metadata_write_leaves_no_wav_and_the_table_whole(monkeypatch):
    d = make_dictation(monkeypatch)
    d.recordings.write_recording(np.zeros(store.RATE, dtype=np.float32), "first", None)
    before = sorted(os.listdir(store.RECORDINGS))
    def full(path, text):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(store, "atomic_write", full)
    with pytest.raises(OSError):
        d.recordings.write_recording(np.zeros(store.RATE, dtype=np.float32), "second", None)
    assert sorted(os.listdir(store.RECORDINGS)) == before
    assert [r.split(",", 1)[1] for r in saved_rows()] == ["first"]


def test_recording_without_its_own_transcript_is_not_linked_to_an_earlier_one(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    earlier = real_add_history("an earlier take", typed=True)
    d = make_dictation(monkeypatch)
    d.recordings.write_recording(np.zeros(store.RATE, dtype=np.float32), "this take", None)
    assert store.load_history() == [earlier]  # still there, and no recording linked to it


def test_saved_take_is_linked_to_its_own_transcript(monkeypatch, tmp_path):
    """So Correct last transcript can fix the recording's transcript too."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    d = make_dictation(monkeypatch)
    entry = real_add_history("send it to jon", typed=True)
    d.recordings.last_take = recordings.Take(np.zeros(store.RATE, dtype=np.float32), "send it to jon", entry)
    save_with_answer(monkeypatch, d, "send it to jon")
    [saved] = [n for n in os.listdir(store.RECORDINGS) if n.endswith(".wav")]
    assert store.load_history() == [{**entry, "recording": saved, "saved": "send it to jon"}]


def test_saved_row_starts_its_own_line_after_a_table_without_a_final_newline(monkeypatch):
    os.makedirs(store.RECORDINGS)
    with open(os.path.join(store.RECORDINGS, "metadata.csv"), "w") as f:
        f.write("file_name,transcription\na.wav,hello")  # hand-fixed, saved without a final newline
    recordings.Recordings().write_recording(np.zeros(store.RATE, dtype=np.float32), "world", None)
    [saved] = [n for n in os.listdir(store.RECORDINGS) if n.endswith(".wav")]
    assert saved_rows() == ["a.wav,hello", f"{saved},world"]


def test_unreadable_table_leaves_no_wav():
    os.makedirs(store.RECORDINGS)
    with open(os.path.join(store.RECORDINGS, "metadata.csv"), "wb") as f:
        f.write(b"file_name,transcription\r\na.wav,caf\xe9\r\n")  # not UTF-8
    with pytest.raises(UnicodeDecodeError):
        recordings.Recordings().write_recording(np.zeros(store.RATE, dtype=np.float32), "world", None)
    assert sorted(os.listdir(store.RECORDINGS)) == ["metadata.csv"]


def test_saved_recording_is_not_called_failed_when_its_history_can_t_be_written(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    d = make_dictation(monkeypatch)
    entry = real_add_history("hello", typed=True)
    d.recordings.last_take = recordings.Take(np.zeros(store.RATE, dtype=np.float32), "hello", entry)
    def full(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(store, "update_history_entry", full)
    save_with_answer(monkeypatch, d, "hello")
    assert len([n for n in os.listdir(store.RECORDINGS) if n.endswith(".wav")]) == 1
    assert "Couldn't save the recording" not in notified and any(n.startswith("Saved") for n in notified)
    assert d.recordings.last_take is None  # not offered again: it would be saved twice


def test_save_after_a_correction_offers_the_fix_and_stays_linked(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    d = make_dictation(monkeypatch)
    entry = real_add_history("wether it works", typed=True)
    d.recordings.last_take = recordings.Take(np.zeros(store.RATE, dtype=np.float32), "wether it works", entry)
    store.update_history_entry(entry, text="whether it works", at=entry["at"] + 5)  # Correct last transcript
    shown = save_with_answer(monkeypatch, d, "whether it works")
    assert shown == ["whether it works"]
    [saved] = [n for n in os.listdir(store.RECORDINGS) if n.endswith(".wav")]
    assert store.load_history()[-1]["recording"] == saved


def test_save_dialog_keeps_whisper_s_text_for_a_replaced_take(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    d = make_dictation(monkeypatch)
    entry = real_add_history("send it to John", typed=True, replaced=True)  # a rule changed "jon"
    d.recordings.last_take = recordings.Take(np.zeros(store.RATE, dtype=np.float32), "send it to jon", entry)
    assert save_with_answer(monkeypatch, d, None) == ["send it to jon"]  # what the audio says
