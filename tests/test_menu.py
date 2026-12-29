"""Tests for the settings menu and its dialogs."""
import os
import types

import pytest
from conftest import denied, notified, real_add_history

from tuxwhisper import desktop, menu, model_switch, store


def test_paste_key_labels_map_to_stored_values(monkeypatch):
    assert set(menu.PASTE_LABELS) == set(store.PASTE_KEYS)
    picks = iter(["Ctrl+Shift+V"])
    seen = []
    def fake_pick(title, options, current):
        seen.append((options, current))
        return next(picks)
    choices = iter(["more", "paste_key", None, None])
    monkeypatch.setattr(menu, "menu_choice", lambda rows, more=False: next(choices))
    monkeypatch.setattr(menu, "keys_summary", lambda: "")
    monkeypatch.setattr(menu.shutil, "which", lambda name: "/usr/bin/zenity")
    monkeypatch.setattr(desktop, "pick", fake_pick)
    menu.settings_menu()
    assert seen == [(["Shift+Insert", "Ctrl+V", "Ctrl+Shift+V"], "Shift+Insert")]
    assert store.read_config()["paste_key"] == "ctrl+shift+v"


def drive_settings_menu(monkeypatch, picks, answers):
    """Run settings_menu with fake dialogs: the menu picks each of picks in turn, then Close;
    every other dialog returns the next of answers. Returns the menu rows shown each time,
    as {key: value}."""
    picks, answers, shown = iter(picks), iter(answers), []
    def dialog(*args):
        if "--title=TuxWhisper Settings" in args or "--title=More settings" in args:
            rows = args[next(i for i, a in enumerate(args) if not a.startswith("-")):]
            shown.append(dict(zip(rows[0::4], rows[2::4])))
            return next(picks, None)
        return next(answers)
    monkeypatch.setattr(desktop, "have_yad", lambda: False)
    monkeypatch.setattr(desktop, "zenity", dialog)
    monkeypatch.setattr(desktop, "gnome_shortcuts", lambda: None)
    monkeypatch.setattr(menu.shutil, "which", lambda name: "/usr/bin/zenity")
    menu.settings_menu()
    return shown


def test_settings_menu_toggles_sounds(monkeypatch):
    shown = drive_settings_menu(monkeypatch, ["sounds"], [])
    assert store.read_config() == {"sounds": False}
    assert shown[0]["sounds"] == "On (default)" and shown[1]["sounds"] == "Off"


def test_settings_menu_sets_the_language(monkeypatch):
    shown = drive_settings_menu(monkeypatch, ["language"], ["French (fr)"])
    assert store.read_config() == {"language": "fr"}
    assert shown[0]["language"] == "auto-detect (default)" and shown[1]["language"] == "French"


def test_settings_menu_sets_the_cleanup_style(monkeypatch):
    shown = drive_settings_menu(monkeypatch, ["mode"], ["Email"])
    assert store.read_config() == {"mode": "Email"}
    assert shown[1]["mode"] == "Email"


def test_settings_menu_sets_the_paste_key(monkeypatch):
    drive_settings_menu(monkeypatch, ["more", "paste_key"], ["Ctrl+V"])
    assert store.read_config() == {"paste_key": "ctrl+v"}


def test_settings_menu_saves_the_volume_then_previews_it(monkeypatch):
    played = []
    monkeypatch.setattr(desktop, "sound", lambda name: played.append(store.settings().sound_volume))
    drive_settings_menu(monkeypatch, ["more", "sound_volume"], ["55"])
    assert store.read_config() == {"sound_volume": 55} and played == [55]


def test_settings_menu_cancelled_dialog_saves_nothing(monkeypatch):
    drive_settings_menu(monkeypatch, ["language", "more", "paste_key", "sound_volume"], [None, None, None])
    assert not os.path.exists(store.CONFIG)


@pytest.mark.parametrize("picked, typed, saved", [
    ("open for 10 min after a take", None, 10),
    ("Other…", "45", 45),                       # any number of minutes
    ("Other…", " 0 ", 0),                       # released after each take
    ("Other…", "soon", None),                   # not a number: nothing changes
    ("Other…", "99999", None),                  # more than a day
    ("Other…", None, None),                     # cancelled
])
def test_mic_open_time_can_be_picked_or_typed(monkeypatch, picked, typed, saved):
    errors = []
    def dialog(*args):
        if "--entry" in args:
            return typed
        if "--error" in args:
            errors.append(args)
        return None
    monkeypatch.setattr(desktop, "zenity", dialog)
    monkeypatch.setattr(desktop, "pick", lambda title, options, current: picked)
    changes = menu.edit_mic_open(store.settings())
    assert changes == (None if saved is None else {"mic_open_minutes": saved})
    assert bool(errors) is (typed is not None and typed.strip() in ("soon", "99999"))


def test_a_typed_mic_open_time_is_shown_ticked_next_time(monkeypatch):
    store.save_settings({"mic_open_minutes": 45})
    shown = {}
    monkeypatch.setattr(desktop, "pick", lambda title, options, current: shown.update(o=options, c=current))
    menu.edit_mic_open(store.settings())
    assert shown["c"] == "open for 45 min after a take" and shown["c"] in shown["o"]


@pytest.mark.parametrize("model, language, answer, saved", [
    ("distil-large-v3.5", "fr", None, None),   # English-only model, French: asked, said No
    ("distil-large-v3.5", "fr", "", "fr"),     # asked, said Yes
    ("distil-large-v3.5", "en", None, "en"),   # English: not asked
    ("distil-large-v3.5", "", None, ""),       # auto-detect: not asked
    ("large-v3-turbo", "fr", None, "fr"),      # a multilingual model: not asked
])
def test_setting_a_language_an_english_only_model_can_t_hear_asks_first(monkeypatch, model, language, answer, saved):
    store.save_settings({"asr_model": model})
    asked = []
    monkeypatch.setattr(desktop, "zenity", lambda *args: asked.append(args) or answer)
    names = {"": "auto-detect", "en": "English (en)", "fr": "French (fr)"}
    monkeypatch.setattr(desktop, "pick", lambda title, options, current: names[language])
    assert menu.edit_language(store.settings()) == (None if saved is None else {"language": saved})
    assert bool(asked) is (model.startswith("distil") and language == "fr")
    assert all("--question" in a for a in asked)


@pytest.mark.parametrize("language, asks", [("de", False), ("", False), ("ar", True)])
def test_parakeet_with_a_language_it_doesn_t_know_asks_first(monkeypatch, language, asks):
    asked = []
    monkeypatch.setattr(desktop, "zenity", lambda *args: asked.append(args[-1]))
    assert menu.confirm_language(menu.engine.PARAKEET, language, "Speech model") is not asks
    assert [("25 European languages only, so Arabic" in a) for a in asked] == [True] * asks


@pytest.mark.parametrize("model, on, shown", [
    ("small", True, "On"), ("parakeet-v3", True, "On (not with this model)"), ("parakeet-v3", False, "Off")])
def test_live_typing_says_when_the_speech_model_can_t_do_it(model, on, shown):
    store.save_settings({"asr_model": model, "live_typing": on})
    row = next(r for r in menu.MORE_SETTINGS if r.key == "live_typing")
    assert row.value(store.settings()) == shown


def test_picking_an_english_only_model_with_another_language_set_asks_first(monkeypatch):
    store.save_settings({"language": "fr"})
    monkeypatch.setattr(menu.engine, "model_downloaded", lambda name: True)
    dialogs = []
    def zenity(*args):
        dialogs.append(args)
        return "distil-large-v3.5" if "--list" in args else None
    monkeypatch.setattr(desktop, "zenity", zenity)
    monkeypatch.setattr(model_switch, "switch_asr_model", lambda name: switched.append(name) or False)
    switched = []
    menu.pick_asr_model("large-v3-turbo")
    assert [a[0] for a in dialogs] == ["--list", "--question"] and switched == []  # said No: not switched


def test_model_picker_lists_the_current_model_first(monkeypatch):
    """The dialog opens on its first row, so Select without a click must not switch models."""
    monkeypatch.setattr(menu.engine, "model_downloaded", lambda name: True)
    switched, shown = [], []
    def zenity(*args):
        shown.extend(args[next(i for i, a in enumerate(args) if not a.startswith("-")):])
        return shown[1]
    monkeypatch.setattr(desktop, "zenity", zenity)
    monkeypatch.setattr(model_switch, "switch_asr_model", switched.append)
    menu.pick_asr_model("small")
    assert shown[:4] == ["✓", "small", "0.5 GB", "downloaded"] and switched == []


@pytest.mark.parametrize("downloaded", [True, False])
def test_picked_model_switches_now_if_downloaded_else_downloads_first(monkeypatch, downloaded):
    store.set_pending_model("large-v3")
    monkeypatch.setattr(menu.engine, "model_downloaded", lambda name: downloaded and name == "small")
    dialogs = []
    def zenity(*args):
        dialogs.append(args[0])
        return "small" if "--list" in args else None
    monkeypatch.setattr(desktop, "zenity", zenity)
    switched, started = [], []
    monkeypatch.setattr(model_switch, "switch_asr_model", lambda name: switched.append(name) or True)
    monkeypatch.setattr(model_switch, "start_download", started.append)
    menu.pick_asr_model("medium")
    assert dialogs == ["--list", "--info"]
    if downloaded:  # used now; the download in progress no longer switches away from it
        assert switched == ["small"] and started == [] and store.pending_model() is None
    else:
        assert switched == [] and started == ["small"] and store.pending_model() == "large-v3"


def test_quit_button_stops_the_daemon_after_asking(monkeypatch):
    monkeypatch.setattr(menu.shutil, "which", lambda name: "/usr/bin/zenity")
    monkeypatch.setattr(menu, "keys_summary", lambda: "")
    choices = iter(["quit", "quit", None])
    monkeypatch.setattr(menu, "menu_choice", lambda rows, more=False: next(choices))
    answers = iter([None, ""])  # first No, then Yes
    monkeypatch.setattr(desktop, "zenity", lambda *args: next(answers))
    ran = []
    monkeypatch.setattr(menu.subprocess, "run", lambda cmd, **k: ran.append(cmd) or types.SimpleNamespace(returncode=0))
    menu.settings_menu()
    assert ran == [["systemctl", "--user", "stop", "tuxwhisper"]]  # said No once, then stopped
    assert next(choices) is None  # the menu closed with the daemon: the last choice wasn't shown
    assert notified[-1] == "TuxWhisper stopped"


def test_quit_that_fails_to_stop_the_service_says_so_and_keeps_the_menu(monkeypatch):
    monkeypatch.setattr(menu.shutil, "which", lambda name: "/usr/bin/zenity")
    monkeypatch.setattr(menu, "keys_summary", lambda: "")
    choices = iter(["quit", None])
    monkeypatch.setattr(menu, "menu_choice", lambda rows, more=False: next(choices))
    monkeypatch.setattr(desktop, "zenity", lambda *args: "")  # Yes
    monkeypatch.setattr(menu.subprocess, "run", lambda cmd, **k: types.SimpleNamespace(returncode=5))
    menu.settings_menu()
    assert notified[-1] == "Couldn't stop TuxWhisper" and next(choices, "closed") == "closed"  # the menu went on


def test_zenity_menu_quit_button_and_choices(monkeypatch):
    monkeypatch.setattr(desktop, "have_yad", lambda: False)
    replies = iter([(1, menu.QUIT + "\n"), (0, "keys\n"), (1, "")])
    monkeypatch.setattr(desktop.subprocess, "run", lambda cmd, **k: types.SimpleNamespace(
        returncode=(reply := next(replies))[0], stdout=reply[1], stderr=""))
    rows = [("keys", "Keys", "F5", "The keys")]
    assert [menu.menu_choice(rows) for _ in range(3)] == ["quit", "keys", None]


def test_yad_menu_shows_the_logo_and_parts_the_groups_with_lines(monkeypatch):
    cmds = []
    monkeypatch.setattr(desktop, "have_yad", lambda: True)
    monkeypatch.setattr(desktop.subprocess, "run", lambda cmd, **k: cmds.append(cmd) or types.SimpleNamespace(
        returncode=0, stdout="<b>Keys &amp; more</b>|F5|The keys\n"))
    rows = [("history", "Recent transcripts", "3 (default)", "Your last"), ("language", "Language", "English", "Spoken"),
            ("mode", "Keys & more", "F5", "The keys")]
    assert menu.menu_choice(rows) == "mode"
    cmd = cmds[0]
    assert f"--image={desktop.LOGO}" in cmd and os.path.exists(desktop.LOGO) and "--sep-column=1" in cmd and f"--sep-value={menu.SEPARATOR}" in cmd
    assert f"--button={menu.QUIT}:2" in cmd
    assert cmd[cmd.index("--") + 1:] == [
        "<b>Recent transcripts</b>", '3 <span alpha="55%">(default)</span>', "Your last", menu.SEPARATOR, "", "",
        "<b>Language</b>", "English", "Spoken", menu.SEPARATOR, "", "", "<b>Keys &amp; more</b>", "F5", "The keys"]


def test_recent_transcripts_copy_failure_is_reported(monkeypatch):
    real_add_history("Hello")
    monkeypatch.setattr(desktop, "zenity", lambda *args: "0|")
    monkeypatch.setattr(desktop, "clipboard_set", lambda text, *a: False)
    menu.show_history(store.settings())
    assert notified[-1] == "Couldn't copy it"


def test_recent_transcripts_offer_the_words_a_cleanup_changed(monkeypatch):
    real_add_history("Dear Jon, see you Friday.", rewritten=True, spoken="tell jon see you friday")
    real_add_history("Plain take")
    shown = []
    monkeypatch.setattr(desktop, "zenity", lambda *args: shown.extend(args) or "2|")
    copied = []
    monkeypatch.setattr(desktop, "clipboard_set", lambda text, *a: copied.append(text) or True)
    menu.show_history(store.settings())
    assert "tell jon see you friday" in shown
    assert copied == ["tell jon see you friday"]  # rows newest first: Plain take, the cleanup, as spoken


def test_settings_key_without_a_dialog_tool_says_so(monkeypatch):
    monkeypatch.setattr(desktop, "have_yad", lambda: False)
    monkeypatch.setattr(menu.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit):
        menu.settings_menu()
    assert notified == ["The settings menu needs yad or zenity"]


def test_less_used_settings_are_under_more_settings_and_back_returns_to_the_menu(monkeypatch):
    shown = drive_settings_menu(monkeypatch, ["more", "paste_key", None, "sounds"], ["Ctrl+V"])
    assert store.read_config() == {"paste_key": "ctrl+v", "sounds": False}
    main, more = shown[0], shown[1]
    assert "more" in main and "paste_key" not in main and "language" in main
    assert "paste_key" in more and "language" not in more and "more" not in more
    assert shown[3]["sounds"] == "On (default)"  # Back led to the main menu, which went on
    assert {k for rows in (main, more) for k in rows} - {"more"} == {r.key for r in menu.SETTINGS + menu.MORE_SETTINGS} - {"more"}


def test_more_settings_has_back_instead_of_close_and_quit(monkeypatch):
    calls = []
    monkeypatch.setattr(desktop, "have_yad", lambda: False)
    monkeypatch.setattr(desktop, "zenity", lambda *args: calls.append(args))
    rows = [("paste_key", "Paste key", "Shift+Insert", "Key used to paste")]
    assert menu.menu_choice(rows, more=True) is None
    args = calls[0]
    assert "--title=More settings" in args and "--cancel-label=Back" in args
    assert not any(a.startswith("--extra-button") for a in args)


def test_yad_menu_that_fails_is_reported_not_taken_for_close(monkeypatch):
    monkeypatch.setattr(desktop, "have_yad", lambda: True)
    replies = iter([(1, ""), (252, ""), (70, "")])
    monkeypatch.setattr(desktop.subprocess, "run", lambda cmd, **k: types.SimpleNamespace(
        returncode=next(replies)[0], stdout="", stderr="Gtk-WARNING: cannot open display"))
    rows = [("keys", "Keys", "F5", "The keys")]
    assert menu.menu_choice(rows) is None and menu.menu_choice(rows) is None  # Close, window closed
    with pytest.raises(RuntimeError, match="cannot open display"):
        menu.menu_choice(rows)


@pytest.mark.parametrize(("typed", "answer", "saved", "dialogs"), [
    ("http://localhost:8080/", None, "http://localhost:8080", ["--entry"]),
    ("http://gpu-box:11434", "", "http://gpu-box:11434", ["--entry", "--question"]),   # Yes
    ("http://gpu-box:11434", None, None, ["--entry", "--question"]),                   # No
    ("gpu-box:11434", None, None, ["--entry", "--error"]),
])
def test_ollama_address_is_checked_and_another_machine_asked_about(monkeypatch, typed, answer, saved, dialogs):
    shown = []
    def zenity(*args):
        shown.append(args[0])
        return typed if args[0] == "--entry" else answer
    monkeypatch.setattr(desktop, "zenity", zenity)
    changes = menu.edit_ollama_url(store.settings())
    assert changes == (None if saved is None else {"ollama_url": saved}) and shown == dialogs


def run_keys_menu(monkeypatch, answers, gnome=True):
    """Run the Keys dialog, answering its dialogs in turn (the list's pick, the key's pick, an
    entry, a question; then Back). GNOME has our toggle on F5 and another program on F9.
    Returns (dialog kinds shown, shortcuts set)."""
    shortcuts = {"/p/0/": ("F5", "/x/asr toggle"), "/p/1/": ("F9", "foo --bar")} if gnome else None
    answers, kinds, changed = iter(answers), [], []
    monkeypatch.setattr(desktop, "gnome_shortcuts", lambda: shortcuts)
    monkeypatch.setattr(desktop, "zenity", lambda *args: kinds.append(args[0]) or next(answers, None))
    monkeypatch.setattr(desktop, "set_shortcut", lambda *a: changed.append(a))
    menu.keys_menu()
    return kinds, changed


def test_keys_dialog_changes_a_key(monkeypatch):
    kinds, changed = run_keys_menu(monkeypatch, ["toggle", "F8"])
    assert changed == [("toggle", "F8", "/p/0/", ["/p/0/", "/p/1/"])] and kinds == ["--list", "--list", "--list"]


def test_keys_dialog_refuses_a_key_that_would_stop_you_typing(monkeypatch):
    kinds, changed = run_keys_menu(monkeypatch, ["toggle", "Other…", "q"])  # a bare letter
    assert changed == [] and "--error" in kinds


@pytest.mark.parametrize(("answer", "set_it"), [(None, False), ("", True)])  # No, Yes
def test_keys_dialog_asks_before_taking_another_program_s_key(monkeypatch, answer, set_it):
    kinds, changed = run_keys_menu(monkeypatch, ["rewrite", "F9", answer])
    assert "--question" in kinds
    assert changed == ([("rewrite", "F9", None, ["/p/0/", "/p/1/"])] if set_it else [])


def test_keys_dialog_outside_gnome_points_to_the_desktop_s_settings(monkeypatch):
    kinds, changed = run_keys_menu(monkeypatch, [], gnome=False)
    assert kinds == ["--info"] and changed == []


@pytest.mark.parametrize(("picked", "saved"), [
    ("qwen3:8b", {"mode_models": {"Email": "llama3.1", "Clean up": "qwen3:8b"}}),
    ("same as cleanup model", {"mode_models": {"Email": "llama3.1"}}),  # its own model removed
    (None, None),                                                        # cancelled
])
def test_model_for_a_cleanup_style_is_set_or_removed_for_that_style_only(monkeypatch, picked, saved):
    store.save_settings({"mode_models": {"Email": "llama3.1", "Clean up": "llama3.2"}})
    monkeypatch.setattr(menu, "ollama_models", lambda: ["llama3.1:latest", "qwen3:8b"])
    monkeypatch.setattr(desktop, "pick", lambda title, options, current: picked)
    assert menu.edit_mode_model(store.settings()) == saved


def test_cleanup_model_from_a_registry_with_a_port_is_marked_as_the_current_one(monkeypatch):
    store.save_settings({"rewrite_model": "registry:5000/llama3.2"})  # no tag: the colon is the port's
    monkeypatch.setattr(menu, "ollama_models", lambda: ["registry:5000/llama3.2:latest"])
    current = []
    monkeypatch.setattr(desktop, "pick", lambda title, options, now: current.append(now))
    menu.edit_rewrite_model(store.settings())
    assert current == ["registry:5000/llama3.2:latest"]


def test_cleanup_models_say_so_when_ollama_can_t_be_reached(monkeypatch):
    def down(path, payload=None, timeout=30):
        raise ConnectionRefusedError(111, "Connection refused")
    monkeypatch.setattr(menu.llm, "ollama", down)
    shown = []
    monkeypatch.setattr(desktop, "zenity", lambda *args: shown.append(args) or None)
    assert menu.edit_mode_model(store.settings()) is None and menu.edit_rewrite_model(store.settings()) is None
    assert all(a[0] == "--error" and "Can't reach Ollama at http://localhost:11434" in a[2] for a in shown)


def test_systemctl_that_can_t_run_counts_as_no_systemd(monkeypatch):
    monkeypatch.setattr(menu.subprocess, "run", denied)
    monkeypatch.delenv("TUXWHISPER_SERVICE_ENV", raising=False)
    monkeypatch.setattr(menu.os, "execve", lambda *a: pytest.fail("restarted with the service's environment"))
    menu.with_service_env()  # the menu still opens, with its own environment
    monkeypatch.setattr(desktop, "zenity", lambda *args: "")  # yes, quit
    assert menu.quit_daemon() is False and notified[-1] == "Couldn't stop TuxWhisper"
    assert model_switch.switch_asr_model("small") is False  # used from the next start
