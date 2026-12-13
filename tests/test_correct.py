"""Tests for correcting the last transcript and learning from the correction."""
import json
import os
import types

import pytest
from conftest import notified, real_add_history

from tuxwhisper import client, correct, desktop, store


def test_suggest_learning_names_get_rules_and_vocabulary():
    got = correct.suggest_learning("I use tux whisper daily.", "I use TuxWhisper daily.")
    assert ("rule", "tux whisper", "TuxWhisper", True) in got
    assert ("vocab", "TuxWhisper", "TuxWhisper", True) in got


def test_suggest_learning_plain_words_start_unticked():
    assert correct.suggest_learning("we need two copies", "we need three copies") == [
        ("rule", "two", "three", False)]


def test_suggest_learning_skips_rewrites_punctuation_and_known_words():
    assert correct.suggest_learning("Hello, world", "Hello world.") == []
    assert correct.suggest_learning("one two three four five six", "a b c d e f") == []
    got = correct.suggest_learning("ask kubernetes", "ask Kubernetes", ["Kubernetes"])
    assert got == [("rule", "kubernetes", "Kubernetes", True)]


def fake_dialogs(monkeypatch, edited, ticked):
    """zenity: the text box returns edited; the checklist ticks the rows whose label contains
    one of the ticked strings, and returns their indexes."""
    shown = []
    def dialog(*args):
        shown.append(args)
        if "--text-info" in args:
            return edited
        if "--checklist" in args:  # rows (tick, index, label) follow the options
            rows = args[next(i for i, a in enumerate(args) if not a.startswith("-")):]
            return " ".join(i for i, label in zip(rows[1::3], rows[2::3]) if any(t in label for t in ticked))
        return None
    monkeypatch.setattr(desktop, "zenity", dialog)
    copied = []
    monkeypatch.setattr(desktop, "clipboard_set", lambda text, *a: copied.append(text) or True)
    return shown, copied


def test_correct_last_copies_fix_and_learns_ticked_items(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    real_add_history("I use tux whisper daily.")
    _, copied = fake_dialogs(monkeypatch, "I use TuxWhisper daily.",
                             ['"tux whisper" as "TuxWhisper"', 'Add "TuxWhisper" to the vocabulary'])
    correct.correct_last()
    assert copied == ["I use TuxWhisper daily."]
    assert store.load_history()[-1]["text"] == "I use TuxWhisper daily."
    assert store.apply_replacements("tux whisper rocks") == "TuxWhisper rocks"
    assert store.vocab() == "TuxWhisper"


def test_correct_last_unchanged_does_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    real_add_history("Fine as it is.")
    shown, copied = fake_dialogs(monkeypatch, "Fine as it is.", [])
    correct.correct_last()
    assert copied == [] and len(shown) == 1


def test_correct_last_fixes_the_saved_recording(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    os.makedirs(store.RECORDINGS)
    with open(os.path.join(store.RECORDINGS, "metadata.csv"), "w") as f:
        f.write("file_name,transcription\na.wav,first take\nb.wav,send it to jon\n")
    store.update_history_entry(real_add_history("send it to jon"), recording="b.wav")
    fake_dialogs(monkeypatch, "send it to John", ["saved recording"])  # not the "jon" rule or vocabulary
    correct.correct_last()
    with open(os.path.join(store.RECORDINGS, "metadata.csv")) as f:
        assert f.read().splitlines() == ["file_name,transcription", "a.wav,first take",
                                         "b.wav,send it to John"]


@pytest.mark.parametrize("changed", ["rewritten", "replaced"])
def test_correct_last_never_offers_to_fix_a_rewritten_or_replaced_take(monkeypatch, tmp_path, changed):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    store.update_history_entry(real_add_history("Dear team, the build failed.", **{changed: True}), recording="c.wav")
    shown, _ = fake_dialogs(monkeypatch, "Dear team, the build passed.", [])
    correct.correct_last()
    assert not any("saved recording" in a for args in shown for a in args)


def test_correct_last_replaces_in_place_when_the_daemon_can(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    at = real_add_history("send it to jon", typed=True)["at"]
    jobs = []
    def fake_request(cmd):
        with open(store.retype_path()) as f:
            jobs.append(f.read())
        return "ok"
    monkeypatch.setattr(client, "request", fake_request)
    _, copied = fake_dialogs(monkeypatch, "send it to John", [])
    correct.correct_last()
    assert copied == []  # typed in place, so nothing to paste by hand
    assert [json.loads(j) for j in jobs] == [{"delete": 15, "text": "send it to John", "at": at}]  # 14 + the space
    assert notified[-1] == "Replaced the dictated text"


@pytest.mark.parametrize("typed, age, expected", [
    (True, 0, True),                          # fresh and typed: replace in place
    (False, 0, False),                        # only copied (paste failed): never erase
    (True, correct.RETYPE_WITHIN + 1, False),     # too old: the cursor has probably moved
])
def test_correct_last_retypes_only_a_fresh_typed_dictation(monkeypatch, typed, age, expected):
    real_add_history("send it to jon", typed=typed)
    items = store.load_history()
    items[-1]["at"] -= age
    store.save_history(items)
    asked = []
    monkeypatch.setattr(client, "request", lambda cmd: asked.append(cmd) or "ok")
    _, copied = fake_dialogs(monkeypatch, "send it to John", [])
    correct.correct_last()
    assert bool(asked) is expected and bool(copied) is not expected


@pytest.mark.parametrize("typed, age, label", [
    (True, 0, "Replace"), (False, 0, "Copy"), (True, correct.RETYPE_WITHIN + 1, "Copy")])
def test_correct_last_button_says_what_it_will_do(monkeypatch, typed, age, label):
    real_add_history("send it to jon", typed=typed)
    items = store.load_history()
    items[-1]["at"] -= age
    store.save_history(items)
    monkeypatch.setattr(client, "request", lambda cmd: "ok")
    shown, _ = fake_dialogs(monkeypatch, "send it to jon", [])
    correct.correct_last()
    assert f"--ok-label={label}" in shown[0]


def test_correction_keeps_takes_dictated_while_its_dialog_was_open(monkeypatch):
    real_add_history("send it to jon")
    fake_dialogs(monkeypatch, "send it to John", [])
    dialog = desktop.zenity
    def slow_dialog(*args):
        if "--text-info" in args:
            real_add_history("a new take")  # the daemon pastes another take meanwhile
        return dialog(*args)
    monkeypatch.setattr(desktop, "zenity", slow_dialog)
    correct.correct_last()
    assert [h["text"] for h in store.load_history()] == ["send it to John", "a new take"]


def test_menu_correction_waits_for_one_opened_with_the_key(monkeypatch):
    opened = []
    monkeypatch.setattr(correct, "correct_last", lambda: opened.append(True))
    monkeypatch.setattr(store, "_instance_locks", [])
    assert store.single_instance("correct")  # F6's correction window is open
    correct.correct_last_once()
    assert opened == [] and notified[-1] == "A correction is already open"
    for f in store._instance_locks:
        f.close()  # F6's window closed
    correct.correct_last_once()
    correct.correct_last_once()  # the menu's own lock was let go after the first
    assert opened == [True, True]


def test_correct_last_says_so_when_the_fix_could_not_be_copied(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    real_add_history("I use tux whisper daily.")
    fake_dialogs(monkeypatch, "I use TuxWhisper daily.", [])
    monkeypatch.setattr(desktop, "clipboard_set", lambda text, *a: False)
    correct.correct_last()
    assert notified[-1] == "Couldn't copy the corrected text"


def test_capital_at_the_start_of_the_text_is_not_learned_as_a_name():
    """A sentence's first word is capitalised anyway: only a capital further in marks a name."""
    assert correct.suggest_learning("hello there", "Hello there") == [("rule", "hello", "Hello", True)]


def test_correction_left_open_too_long_is_copied_not_retyped(monkeypatch):
    """The cursor has likely moved while the dialog sat open: retyping would erase the wrong text."""
    clock = [1000.0]
    monkeypatch.setattr(correct, "time", types.SimpleNamespace(time=lambda: clock[0]))
    real_add_history("send it to jon", typed=True)
    items = store.load_history()
    items[-1]["at"] = clock[0]
    store.save_history(items)
    asked = []
    monkeypatch.setattr(client, "request", lambda cmd: asked.append(cmd) or "ok")
    _, copied = fake_dialogs(monkeypatch, "send it to John", [])
    dialog = desktop.zenity
    def slow_dialog(*args):
        if "--text-info" in args:
            clock[0] += correct.RETYPE_WITHIN + 1  # left open
        return dialog(*args)
    monkeypatch.setattr(desktop, "zenity", slow_dialog)
    correct.correct_last()
    assert asked == [] and copied == ["send it to John"]


@pytest.mark.parametrize("path, old, line", [
    ("REPLACEMENTS", "teh => the", "jon => John"),
    ("VOCAB", "Kubernetes", "Ollama"),
    ("VOCAB", "café", "Müller"),  # a multi-byte last character
])
def test_learned_line_goes_on_its_own_line_after_a_file_without_a_final_newline(path, old, line):
    path = getattr(store, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(old)  # saved by an editor that adds no final newline
    correct.append_line(path, line, "# header\n")
    with open(path) as f:
        assert f.read() == f"{old}\n{line}\n"


def test_learned_line_starts_a_new_file_with_its_header():
    correct.append_line(store.VOCAB, "Ollama", "# header\n")
    with open(store.VOCAB) as f:
        assert f.read() == "# header\nOllama\n"


def test_correct_last_won_t_undo_a_fix_made_in_the_save_dialog(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    os.makedirs(store.RECORDINGS)
    with open(os.path.join(store.RECORDINGS, "metadata.csv"), "w") as f:
        f.write("file_name,transcription\nb.wav,whether it works\n")
    entry = real_add_history("wether it works")  # fixed to "whether" in the save dialog only
    store.update_history_entry(entry, recording="b.wav", saved="whether it works")
    shown, _ = fake_dialogs(monkeypatch, "wether it worked", ["saved recording"])
    correct.correct_last()
    assert not any("saved recording" in a for args in shown for a in args)
    with open(os.path.join(store.RECORDINGS, "metadata.csv")) as f:
        assert "b.wav,whether it works" in f.read()


def test_correct_last_twice_fixes_the_saved_recording_both_times(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    os.makedirs(store.RECORDINGS)
    with open(os.path.join(store.RECORDINGS, "metadata.csv"), "w") as f:
        f.write("file_name,transcription\nb.wav,send it to jon\n")
    entry = real_add_history("send it to jon")
    store.update_history_entry(entry, recording="b.wav", saved="send it to jon")
    for fixed in ("send it to John", "send it to John now"):
        fake_dialogs(monkeypatch, fixed, ["saved recording"])
        correct.correct_last()
    with open(os.path.join(store.RECORDINGS, "metadata.csv")) as f:
        assert f.read().splitlines()[1] == "b.wav,send it to John now"
