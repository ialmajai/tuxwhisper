"""Tests for settings, history and the files shared by the daemon, the menu and the CLI."""
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
from conftest import make_dictation, notified, real_add_history

from tuxwhisper import store


def test_replacements():
    Path(store.REPLACEMENTS).write_text(
        "# comment => ignored\nnew line => \\n\ncomma => ,\ntux whisper => TuxWhisper\n")
    assert store.apply_replacements("Hello. New line. World.") == "Hello.\nWorld."
    assert store.apply_replacements("I like tux whisper") == "I like TuxWhisper"
    assert store.apply_replacements("commander") == "commander"  # whole words only


@pytest.mark.parametrize("rule, said, written", [
    ("e.g. => for example", "Use a tool, e.g. ruff, here.", "Use a tool, for example ruff, here."),
    ("Dr. => Doctor", "Call Dr. Smith.", "Call Doctor Smith."),
    ("C# => C sharp", "I write C# daily.", "I write C sharp daily."),
    (".NET => dotnet", "Built on .NET today.", "Built on dotnet today."),
    ("jon => John", "Send it to jon, not jonathan.", "Send it to John, not jonathan."),
])
def test_replacement_rules_with_punctuation_at_their_edges(rule, said, written):
    Path(store.REPLACEMENTS).write_text(rule + "\n")
    assert store.apply_replacements(said) == written


def test_replacement_with_backslashes_is_written_as_is():
    Path(store.REPLACEMENTS).write_text("home folder => C:\\Users\\1\\g<0>\n")
    assert store.apply_replacements("in my home folder") == "in my C:\\Users\\1\\g<0>"


def test_deletion_rule_keeps_the_words_around_it_apart():
    Path(store.REPLACEMENTS).write_text("um =>\nnew line => \\n\n")
    assert store.apply_replacements("Hello, um, world.") == "Hello, world."
    assert store.apply_replacements("I um think so.") == "I think so."
    assert store.apply_replacements("Um, I think so.") == "I think so."
    assert store.apply_replacements("Yummy.") == "Yummy."  # whole words only
    assert store.apply_replacements("New line. Hello.") == "\nHello."  # a leading line break stays


def test_replacements_missing_file():
    assert store.apply_replacements("unchanged") == "unchanged"


def test_toml_value_round_trips():
    cfg = {"sounds": True, "sound_volume": 57, "language": "", "mode": 'Say "hi"',
           "mode_models": {"Email": "qwen3:8b", 'My "q" mode': "x"}}
    store.save_settings(cfg)
    with open(store.CONFIG, "rb") as f:
        assert tomllib.load(f) == cfg


def test_settings_reject_bad_values():
    with open(store.CONFIG, "w") as f:
        f.write('sound_volume = "loud"\npaste_key = "alt+v"\nlanguage = 7\nmode_models = "x"\n')
    s = store.settings()
    assert s.sound_volume == 40
    assert s.paste_key == "shift+insert"
    assert s.language == ""  # a wrong-typed language would reach Whisper
    assert s.mode_models == {}


def test_settings_of_the_wrong_type_fall_back_to_their_defaults():
    with open(store.CONFIG, "w") as f:
        f.write('language = ["en"]\npaste_key = ["ctrl+v"]\nsounds = "no"\nstream_long_takes = 0\n'
                'rewrite_model = 5\nasr_model = 3\nmode = 1\nasr_unload_minutes = true\n'
                'mode_models = {"Clean up" = 5, "Email" = "qwen3"}\n')
    s = store.settings()  # a hand-edited file must never stop the daemon or the menu
    assert (s.language, s.paste_key, s.sounds, s.stream_long_takes) == ("", "shift+insert", True, True)
    assert (s.rewrite_model, s.asr_model, s.mode, s.asr_unload_minutes) == ("llama3.2", "", "Clean up", 30)
    assert s.mode_models == {"Email": "qwen3"}


def test_settings_file_that_isn_t_utf8_counts_as_unreadable(monkeypatch):
    with open(store.CONFIG, "wb") as f:
        f.write(b'mode = "\xff\xfe"\n')
    assert store.read_config() == {} and store.settings().mode == "Clean up"
    assert notified == ["Settings file is unreadable; using defaults"]
    store.save_settings({"sounds": False})  # the unreadable file is kept, not overwritten
    assert any(".unreadable-" in n for n in os.listdir(os.path.dirname(store.CONFIG)))


def test_settings_clamp_volume():
    with open(store.CONFIG, "w") as f:
        f.write("sound_volume = 250\n")
    assert store.settings().sound_volume == 100


def test_bad_env_volume_does_not_crash_import(tmp_path):
    env = dict(os.environ, ASR_SOUND_VOLUME="abc", XDG_CONFIG_HOME=str(tmp_path))
    code = "import tuxwhisper.asr; from tuxwhisper import store; print(store.settings().sound_volume)"
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "40"


def test_unload_settings_validate():
    with open(store.CONFIG, "w") as f:
        f.write('asr_unload_minutes = -5\nllm_unload_minutes = "soon"\n')
    s = store.settings()
    assert s.asr_unload_minutes == 30 and s.llm_unload_minutes == 30


def test_settings_with_emoji_and_control_characters_round_trip():
    store.save_settings({"mode": "🐦 Tweet", "mode_models": {"📧 Email": "qwen3:8b"}, "rewrite_model": "a\x7fb"})
    assert store.read_config() == {"mode": "🐦 Tweet", "mode_models": {"📧 Email": "qwen3:8b"},
                                   "rewrite_model": "a\x7fb"}


def test_saving_drops_hand_added_keys_that_would_make_the_file_unreadable():
    with open(store.CONFIG, "w") as f:
        f.write('sounds = false\nwhen = 2024-01-01\nbig = inf\n"my key" = 1\n[[t]]\nx = 1\n')
    store.update_settings({"mode": "Formal"})  # saving from the menu
    assert store.read_config() == {"sounds": False, "mode": "Formal"}  # still readable


def test_unreadable_settings_are_reported_and_kept(monkeypatch):
    with open(store.CONFIG, "w") as f:
        f.write('mode = "unterminated\n')
    assert store.read_config() == {}
    assert notified == ["Settings file is unreadable; using defaults"]
    store.save_settings({"sounds": False})
    kept = [n for n in os.listdir(os.path.dirname(store.CONFIG)) if ".unreadable-" in n]
    assert len(kept) == 1 and store.read_config() == {"sounds": False}


def test_update_settings_keeps_a_change_made_elsewhere_meanwhile():
    store.save_settings({"sounds": True})
    stale = store.read_config()                      # the menu read this...
    store.update_settings({"asr_model": "small"})    # ...then a download switched the model
    stale["sounds"] = False
    store.update_settings({k: v for k, v in stale.items() if v is False})
    assert store.read_config() == {"sounds": False, "asr_model": "small"}


def test_atomic_write_leaves_no_temporary_files(tmp_path):
    path = str(tmp_path / "sub" / "f.txt")
    store.atomic_write(path, "one")
    store.atomic_write(path, "two")
    with open(path) as f:
        assert f.read() == "two"
    assert os.listdir(tmp_path / "sub") == ["f.txt"]


def test_failed_atomic_write_keeps_the_old_file_and_no_temporary_one(tmp_path, monkeypatch):
    path = str(tmp_path / "f.txt")
    store.atomic_write(path, "old")
    def full(fd):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(store.os, "fsync", full)
    with pytest.raises(OSError):
        store.atomic_write(path, "new")
    assert os.listdir(tmp_path) == ["f.txt"]
    with open(path) as f:
        assert f.read() == "old"


def test_dataset_frames_counts_the_listed_recordings_by_file_size(monkeypatch):
    d = make_dictation(monkeypatch)
    for seconds in (1, 2):  # saved in the same second: the second one is named …-2.wav
        d.recordings.write_recording(np.zeros(seconds * store.RATE, dtype=np.float32), "hi", None)
    meta = os.path.join(store.RECORDINGS, "metadata.csv")
    assert store.dataset_frames(meta) == (2, 3 * store.RATE)
    with open(meta) as f:
        first = f.read().splitlines()[1].split(",")[0]  # the 1 s recording
    os.remove(os.path.join(store.RECORDINGS, first))
    assert store.dataset_frames(meta) == (1, 2 * store.RATE)  # deleted by hand


def test_only_one_instance_of_a_dialog_runs(monkeypatch):
    held = []
    monkeypatch.setattr(store, "_instance_locks", held)
    assert store.single_instance("correct")
    assert not store.single_instance("correct")  # a repeat press while it's open
    assert store.single_instance("settings")     # other dialogs are independent
    for f in held:
        f.close()  # what the process exiting does
    assert store.single_instance("correct")
    for f in held:
        f.close()


def test_settings_path_that_is_a_directory_is_moved_aside_on_save():
    os.makedirs(store.CONFIG)
    store.save_settings({"sounds": False})
    assert store.read_config()["sounds"] is False
    assert any(".unreadable-" in n for n in os.listdir(os.path.dirname(store.CONFIG)))


def test_rule_with_nothing_on_the_spoken_side_is_ignored():
    Path(store.REPLACEMENTS).write_text("=> foo\n => \num =>\n")  # half-typed lines
    assert store.apply_replacements("Hello, um, world.") == "Hello, world."


def test_unreadable_vocab_and_replacements_are_skipped():
    Path(store.VOCAB).write_bytes(b"Caf\xe9\nTuxWhisper\n")  # Latin-1, not UTF-8
    Path(store.REPLACEMENTS).write_bytes(b"caf\xe9 => cafe\ntux whisper => TuxWhisper\n")
    assert "TuxWhisper" in store.vocab()
    assert store.apply_replacements("I like tux whisper") == "I like TuxWhisper"
    Path(store.REPLACEMENTS).unlink()
    Path(store.REPLACEMENTS).mkdir()  # an OSError other than a missing file
    assert store.apply_replacements("unchanged") == "unchanged"


def test_log_shows_dictated_text_only_when_asked(monkeypatch):
    monkeypatch.delenv("ASR_LOG_TEXT", raising=False)
    assert store.logged("my password") == "<11 characters>"
    monkeypatch.setenv("ASR_LOG_TEXT", "1")
    assert store.logged("my password") == "'my password'"


def test_unreadable_word_file_is_reported_once():
    store.apply_replacements("x")
    assert notified == []  # no file is the usual case
    Path(store.REPLACEMENTS).mkdir()  # there, but can't be read as a file
    store.apply_replacements("x")
    store.apply_replacements("x")  # the next take
    assert notified == ["Couldn't read replacements.txt"]


def test_settings_defaults_come_from_one_place():
    from tuxwhisper.settings import Settings
    assert Settings.from_config({}, env={}) == Settings()
    bad = {"sound_volume": "loud", "paste_key": "f13", "asr_unload_minutes": -5, "llm_unload_minutes": True,
           "stream_long_takes": "yes", "language": "xx"}
    assert Settings.from_config(bad, env={}) == Settings()  # every bad value falls back to its default


def test_settings_change_keeps_a_symlinked_config_a_symlink(tmp_path):
    target = tmp_path / "dotfiles" / "config.toml"
    target.parent.mkdir()
    target.write_text("sounds = false\n")
    os.symlink(target, store.CONFIG)
    store.update_settings({"language": "de"})
    assert os.path.islink(store.CONFIG)
    assert store.read_config() == {"sounds": False, "language": "de"}


@pytest.mark.parametrize(("typed", "url"), [
    ("http://localhost:11434/", "http://localhost:11434"),
    (" https://gpu-box.lan:8443 ", "https://gpu-box.lan:8443"),
    ("http://[::1]:11434", "http://[::1]:11434"),
    ("localhost:11434", None),          # no scheme
    ("ftp://host", None),
    ("http://host:port", None),         # not a port number
    ("http://", None),
    ("http://host/?q=1", None),
])
def test_server_url_accepts_only_http_addresses(typed, url):
    from tuxwhisper.settings import server_url
    assert server_url(typed) == url


@pytest.mark.parametrize(("url", "local"), [
    ("http://localhost:11434", True), ("http://127.0.0.1:11434", True), ("http://[::1]:11434", True),
    ("http://ollama.localhost:11434", True),
    ("http://192.168.1.20:11434", False), ("https://ollama.example.com", False),
])
def test_on_this_machine(url, local):
    from tuxwhisper.settings import on_this_machine
    assert on_this_machine(url) is local


def test_ollama_address_from_the_environment_unless_the_menu_set_one():
    from tuxwhisper.settings import Settings
    env = {"OLLAMA_URL": "http://gpu-box:11434/"}
    assert Settings.from_config({}, env=env).ollama_url == "http://gpu-box:11434"
    assert Settings.from_config({"ollama_url": "http://localhost:9999"}, env=env).ollama_url == "http://localhost:9999"
    assert Settings.from_config({"ollama_url": "not a url"}, env={}).ollama_url == "http://localhost:11434"


def test_history_keeps_the_last_20_transcripts():
    for i in range(25):
        real_add_history(f"take {i}")
    assert [e["text"] for e in store.load_history()] == [f"take {i}" for i in range(5, 25)]


@pytest.mark.parametrize(("value", "on"), [("0", False), ("1", True), ("yes", True)])
def test_on_off_variables_are_off_only_at_0(value, on):
    from tuxwhisper.settings import Settings
    got = Settings.from_config({}, env={"ASR_SOUNDS": value, "ASR_STREAM": value})
    assert got.sounds is on and got.stream_long_takes is on


def test_history_entries_from_before_ids_are_matched_by_time_and_text():
    """Entries written before ids existed (a session that started on an older version)."""
    old = {"time": "10:00", "text": "send it to jon", "at": 1.0}
    assert store.same_entry(old, dict(old))
    assert not store.same_entry(old, {**old, "text": "something else"})
    assert not store.same_entry(old, {**old, "at": 2.0})
    assert not store.same_entry(old, {**old, "id": 1.0})  # a new entry is never an old one
