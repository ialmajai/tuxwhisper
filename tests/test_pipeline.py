"""Tests for pasting: the clipboard kept and put back, and the cleanup's deadline."""
import threading
import types

import pytest
from conftest import (
    FakeKeyboard,
    burst,
    denied,
    make_dictation,
    notified,
)

from tuxwhisper import daemon, desktop, pipeline, store

real_clipboard_save, real_clipboard_set = desktop.clipboard_save, desktop.clipboard_set


def real_paster(monkeypatch, board):
    """A dictation with the real paste, a fake keyboard and a fake clipboard: board maps each
    selection to what desktop.clipboard_save() reads; returns (dictation, writes, restores)."""
    monkeypatch.setattr(daemon.time, "sleep", lambda s: None)
    d = make_dictation(monkeypatch)
    del d.paster.paste  # the real one
    d.paster.RESTORE_AFTER = 0
    d.paster.ec = types.SimpleNamespace(EV_KEY=1, KEY_LEFTCTRL=29, KEY_V=47, KEY_LEFTSHIFT=42, KEY_INSERT=110)
    d.paster.kbd = FakeKeyboard()
    writes, restores = [], []
    monkeypatch.setattr(desktop, "clipboard_save", lambda sel="clipboard": board[sel])
    def write(text, sel="clipboard"):
        writes.append((sel, text))
        board[sel] = ("text", text.encode())
        return True
    monkeypatch.setattr(desktop, "clipboard_set", write)
    def restore(saved, sel="clipboard"):
        restores.append((sel, saved))
        board[sel] = saved
        return True
    monkeypatch.setattr(desktop, "clipboard_restore", restore)
    return d, writes, restores


def settled(paster):
    """Wait for the paste's clipboard restore, which runs in the background."""
    assert paster.clipboard.acquire(timeout=5)
    paster.clipboard.release()


def test_paste_puts_back_the_clipboard_as_it_was_at_the_paste_image_included(monkeypatch):
    board = {"clipboard": ("text", b"old"), "primary": ("text", b"old primary")}
    d, writes, restores = real_paster(monkeypatch, board)
    board["clipboard"] = ("image/png", b"\x89PNG...")  # copied while the take was transcribed
    assert d.paster.paste("hi ")
    settled(d.paster)
    assert sorted(writes) == [("clipboard", "hi "), ("primary", "hi ")]
    assert sorted(restores) == [("clipboard", ("image/png", b"\x89PNG...")), ("primary", ("text", b"old primary"))]


def test_paste_that_can_t_set_the_clipboard_puts_yours_back(monkeypatch):
    board = {"clipboard": ("text", b"old"), "primary": ("text", b"old primary")}
    d, _, restores = real_paster(monkeypatch, board)
    monkeypatch.setattr(desktop, "clipboard_set", lambda text, sel="clipboard": sel == "clipboard")  # primary fails
    assert not d.paster.paste("hi ")
    assert ("clipboard", ("text", b"old")) in restores and notified[-1] == pipeline.COPY_FAILED[0]
    assert d.paster.kbd.keys == []  # nothing pasted


def test_next_paste_waits_for_the_last_one_s_clipboard_restore(monkeypatch):
    board = {"clipboard": ("text", b"yours"), "primary": None}
    d, _, _ = real_paster(monkeypatch, board)
    store.save_settings({"paste_key": "ctrl+v"})
    d.paster.RESTORE_AFTER = 0.2
    assert d.paster.paste("one ")
    assert d.paster.paste("two ")  # right after: must not read "one " as yours
    settled(d.paster)
    assert board["clipboard"] == ("text", b"yours")


def test_paste_key_that_can_t_be_pressed_leaves_the_text_copied(monkeypatch):
    """The text is on the clipboard by then: say so, rather than call the take failed."""
    board = {"clipboard": ("text", b"old"), "primary": None}
    d, writes, restores = real_paster(monkeypatch, board)
    def broken(kind, code, val):
        raise OSError(5, "Input/output error")
    d.paster.kbd.write = broken
    assert d.paster.paste("hi ") is False
    assert notified[-1] == "Copied" and ("clipboard", "hi ") in writes and restores == []
    assert d.paster.clipboard.acquire(blocking=False)  # released for the next paste


def test_paste_whose_clipboard_restore_can_t_start_doesn_t_block_the_next_paste(monkeypatch):
    """Out of threads (or memory for one): that take fails, but the clipboard is let go."""
    d, _, _ = real_paster(monkeypatch, {"clipboard": ("text", b"old"), "primary": None})
    start = threading.Thread.start
    def no_restore(thread):
        if getattr(thread._target, "__name__", "") == "_restore":
            raise RuntimeError("can't start new thread")
        start(thread)
    monkeypatch.setattr(threading.Thread, "start", no_restore)
    with pytest.raises(RuntimeError):
        d.paster.paste("hi ")
    assert d.paster.clipboard.acquire(blocking=False)


def test_paste_over_an_unreadable_clipboard_says_it_was_not_kept(monkeypatch):
    board = {"clipboard": desktop.UNREADABLE, "primary": desktop.UNREADABLE}
    d, writes, restores = real_paster(monkeypatch, board)
    assert d.paster.paste("hi ")
    settled(d.paster)
    assert sorted(writes) == [("clipboard", "hi "), ("primary", "hi ")]
    assert restores == []  # nothing to put back
    assert notified == ["Your clipboard couldn't be kept"]  # the primary selection isn't worth a notice


def test_cleanup_deadline_grows_with_the_text():
    assert pipeline.cleanup_deadline("short") == 15
    assert pipeline.cleanup_deadline("x" * 2000) == 25


@pytest.mark.parametrize(("copied", "notice"), [(True, "Copied"), (False, pipeline.COPY_FAILED[0])])
def test_without_keyboard_access_the_text_is_only_copied(monkeypatch, copied, notice):
    """No /dev/uinput access: nothing can be pasted, so the text goes on the clipboard and the
    notice says to paste it, or where to find it if even that failed."""
    d = make_dictation(monkeypatch)
    del d.paster.paste  # the real one
    d.paster.kbd = None
    writes = []
    monkeypatch.setattr(desktop, "clipboard_set", lambda text, sel="clipboard": writes.append(text) or copied)
    assert d.paster.paste("hi ") is False
    assert writes == ["hi "] and notified[-1] == notice


@pytest.mark.parametrize(("seconds", "pasted"), [(0.2, []), (0.4, ["take1"])])
def test_take_too_short_to_be_speech_is_not_transcribed(monkeypatch, seconds, pasted):
    """Whisper invents text for a blip; a short word is still kept."""
    d = make_dictation(monkeypatch)
    d.pipeline.run(pipeline.TakeContext([burst(seconds * 0.8, total=seconds)[:, None]]))
    assert d.pasted == pasted


@pytest.mark.parametrize(("paste_key", "selections"), [
    ("shift+insert", ("clipboard", "primary")), ("ctrl+v", ("clipboard",)), ("ctrl+shift+v", ("clipboard",))])
def test_shift_insert_also_sets_the_primary_selection(paste_key, selections):
    """Terminals paste the primary selection on Shift+Insert; Ctrl shortcuts use the clipboard."""
    assert pipeline.paste_selections(paste_key) == selections


def test_clipboard_tool_that_can_t_run_stops_the_paste(monkeypatch):
    """Pressing the paste key then would paste your old clipboard instead of the transcript."""
    d, _, _ = real_paster(monkeypatch, {})
    monkeypatch.setattr(desktop, "clipboard_save", real_clipboard_save)
    monkeypatch.setattr(desktop, "clipboard_set", real_clipboard_set)
    monkeypatch.setattr(desktop.subprocess, "run", denied)
    assert d.paster.paste("hi ") is False
    assert d.paster.kbd.keys == [] and notified == [pipeline.COPY_FAILED[0]]


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")  # raises on purpose
def test_clipboard_write_that_raises_stops_the_paste(monkeypatch):
    """A worker that raised has no result: that must count as not copied, not as copied."""
    d, _, _ = real_paster(monkeypatch, {"clipboard": None})
    def broken(text, sel="clipboard"):
        raise RuntimeError("boom")
    monkeypatch.setattr(desktop, "clipboard_set", broken)
    assert d.paster.paste("hi ") is False
    assert d.paster.kbd.keys == [] and notified == [pipeline.COPY_FAILED[0]]


def test_broken_character_from_the_cleanup_is_still_pasted(monkeypatch):
    """Half an emoji's escape in Ollama's JSON reply can't be encoded as it is."""
    sent = []
    monkeypatch.setattr(desktop, "USE_XCLIP", True)
    monkeypatch.setattr(desktop.subprocess, "run", lambda cmd, input=None, **k: sent.append(input))
    assert real_clipboard_set("Hi \ud83d there")
    assert sent == [b"Hi ? there"]
