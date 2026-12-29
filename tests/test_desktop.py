"""Tests for notifications, dialogs, the clipboard and GNOME shortcuts."""
import os
import subprocess
import time
import types

import pytest
from conftest import denied, real_close_notification, real_notify, wait_until

from tuxwhisper import desktop


def result(stdout="", returncode=0, stderr=""):
    """What subprocess.run returns for a faked command."""
    return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def fake_run(monkeypatch, **returned):
    """Make every command return result(**returned); the list of commands run."""
    cmds = []
    monkeypatch.setattr(desktop.subprocess, "run", lambda cmd, **k: cmds.append(cmd) or result(**returned))
    return cmds


def missing(cmd, **k):
    raise FileNotFoundError(cmd[0])


def hang(cmd, **k):
    raise subprocess.TimeoutExpired(cmd[0], 1)


@pytest.mark.parametrize("text, binding", [
    ("F6", "F6"), ("f12", "F12"), ("Ctrl+Alt+D", "<Control><Alt>d"), ("super+space", "<Super>space"),
    ("Alt+F9", "<Alt>F9"), ("Shift+Insert", "<Shift>Insert"),
    ("d", None), ("space", None), ("Hyper+X", None), ("F25", None), ("Ctrl+", None), ("", None),
])
def test_parse_key(text, binding):
    assert desktop.parse_key(text) == binding


@pytest.mark.parametrize("binding, label", [
    ("<Alt>F9", "Alt+F9"), ("<Control><Alt>d", "Ctrl+Alt+D"), ("<Primary>h", "Ctrl+H"),
    ("F5", "F5"), ("<Super>space", "Super+Space"), ("", ""),
])
def test_key_label(binding, label):
    assert desktop.key_label(binding) == label


def test_key_suggestions_round_trip():
    for label in desktop.KEY_SUGGESTIONS:
        assert desktop.key_label(desktop.parse_key(label)) == label


def test_fit_sizes_list_dialogs():
    rows = zip(["F5", "F3"], ["Dictation", "Cleanup"])  # callers pass iterators
    width, height = desktop.fit(("Key", "Action"), rows)
    assert width.startswith("--width=") and height.startswith("--height=")
    long_row = desktop.fit(("Value",), [("x" * 120,)])[0]
    assert int(long_row.split("=")[1]) > int(width.split("=")[1])  # long cells widen the dialog


def test_yad_args_translate_zenity_options():
    assert desktop.yad_args(("--list", "--ok-label=Copy", "--column=A")) == [
        "--list", "--column=A", "--button=Cancel:1", "--button=Copy:0"]
    assert desktop.yad_args(("--error", "--text=x")) == ["--image=dialog-error", "--text=x", "--button=OK:0"]
    assert desktop.yad_args(("--question", "--text=x"))[-2:] == ["--button=No:1", "--button=Yes:0"]
    assert desktop.yad_args(("--question", "--text=x", "--ok-label=Quit", "--cancel-label=Cancel"))[-2:] == [
        "--button=Cancel:1", "--button=Quit:0"]


@pytest.mark.parametrize("current, first", [("30 min", "30 min"), ("never listed", "off"), (None, "off")])
def test_pick_lists_the_current_choice_first(monkeypatch, current, first):
    """The dialog opens on its first row, so Select without a click must change nothing."""
    monkeypatch.setattr(desktop, "zenity", lambda *args: next(a for a in args if not a.startswith("-") and a not in ("", "✓")))
    assert desktop.pick("Microphone", ["off", "5 min", "30 min"], current) == first


@pytest.mark.parametrize("code, result", [(0, "text"), (1, None), (252, None), (5, RuntimeError)])
def test_dialog_failure_is_not_mistaken_for_cancel(monkeypatch, code, result):
    fake_run(monkeypatch, returncode=code, stdout="text\n", stderr="cannot open display")
    if result is RuntimeError:
        with pytest.raises(RuntimeError):
            desktop.zenity("--entry")
    else:
        assert desktop.zenity("--entry") == result


def test_missing_dialog_tool_raises(monkeypatch):
    monkeypatch.setattr(desktop.subprocess, "run", missing)
    with pytest.raises(RuntimeError):
        desktop.zenity("--entry")


def test_edit_text_drafts_are_private_unique_and_removed(monkeypatch, tmp_path):
    seen = []
    def dialog(*args):
        path = next(a for a in args if a.startswith("--filename=")).removeprefix("--filename=")
        seen.append(path)
        os.remove(path)  # already gone (e.g. the session ended) must not raise
        return "x"
    monkeypatch.setattr(desktop, "zenity", dialog)
    assert desktop.edit_text("a", "t", "OK") == "x" and desktop.edit_text("a", "t", "OK") == "x"
    assert seen[0] != seen[1] and all(os.path.dirname(p) == str(tmp_path) for p in seen)
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    with pytest.raises(OSError):
        desktop.edit_text("a", "t", "OK")


@pytest.mark.parametrize("offered, saved", [
    (["TARGETS", "image/png", "text/html"], ("image/png", b"data of image/png")),  # a screenshot
    (["TARGETS", "UTF8_STRING", "text/html"], ("text", b"the text")),    # rich text: as text
    (["TARGETS", "image/png", "UTF8_STRING"], ("text", b"the text")),   # copied cells, with a picture
    (["TARGETS", "x-special/gnome-copied-files"], ("x-special/gnome-copied-files",
                                                   b"data of x-special/gnome-copied-files")),
    ([], None),                                                                    # empty
])
def test_clipboard_save_keeps_images_and_other_formats_not_only_text(monkeypatch, offered, saved):
    monkeypatch.setattr(desktop, "USE_XCLIP", True)
    def run(cmd, **k):
        kind = cmd[cmd.index("-t") + 1]
        out = "\n".join(offered).encode() if kind == "TARGETS" else f"data of {kind}".encode()
        return result(out, returncode=0 if offered else 1)
    monkeypatch.setattr(desktop.subprocess, "run", run)
    monkeypatch.setattr(desktop, "clipboard_get", lambda sel="clipboard": "the text")
    assert desktop.clipboard_save() == saved


def test_clipboard_set_survives_missing_tool(monkeypatch):
    monkeypatch.setattr(desktop.subprocess, "run", missing)
    assert desktop.clipboard_set("text") is False


def test_clipboard_set_survives_hang(monkeypatch):
    monkeypatch.setattr(desktop.subprocess, "run", hang)
    assert desktop.clipboard_set("text") is False


def test_list_rows_starting_with_a_dash_are_not_options(monkeypatch):
    cmds = fake_run(monkeypatch, returncode=1)
    for yad in (True, False):
        monkeypatch.setattr(desktop, "have_yad", lambda y=yad: y)
        desktop.zenity("--list", "--column=i", "--column=Text", "--ok-label=Copy", "0", "- Buy milk")
    for cmd in cmds:
        assert cmd[-3:] == ["--", "0", "- Buy milk"]
        assert not any(a.startswith("--button") for a in cmd[cmd.index("--"):])


@pytest.mark.parametrize("out, window", [("uint32 500\n", 0.7), ("uint32 900\n", 1.1), ("", 0.7)])
def test_repeat_window_follows_the_desktop_repeat_delay(monkeypatch, out, window):
    fake_run(monkeypatch, stdout=out)
    assert desktop.repeat_window(0.7) == pytest.approx(window)


@pytest.mark.parametrize("level, body, timeout", [
    ("info", None, "1500"), ("info", "b", "6000"), ("warn", None, "8000"), ("error", "b", "8000")])
def test_notify_timeout_follows_its_level(monkeypatch, level, body, timeout):
    cmds = []
    monkeypatch.setattr(desktop.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(desktop, "spawn", cmds.append)
    real_notify("Title", body=body, level=level)
    assert cmds[0][cmds[0].index("-t") + 1] == timeout


def test_spawned_helper_is_reaped_without_waiting_for_it():
    p = []
    real = desktop.subprocess.Popen
    with pytest.MonkeyPatch.context() as m:
        m.setattr(desktop.subprocess, "Popen", lambda cmd, **k: p.append(real(cmd, **k)) or p[-1])
        desktop.spawn(["sleep", "0.2"])
    assert p[0].returncode is None  # spawn returned at once
    wait_until(lambda: p[0].returncode is not None)
    assert p[0].returncode == 0  # waited for: no zombie left behind


def test_persistent_notify_stays_and_can_replace(monkeypatch, tmp_path):
    monkeypatch.setattr(desktop.shutil, "which", lambda name: "/usr/bin/" + name)
    cmds = fake_run(monkeypatch, stdout="9\n")
    assert real_notify("Transcribing…", persistent=True, icon="mic", replace="5") == "9"
    cmd = cmds[0]
    assert cmd[cmd.index("-t") + 1] == "0" and cmd[cmd.index("-u") + 1] == "normal"
    assert cmd[cmd.index("-r") + 1] == "5" and cmd[cmd.index("-i") + 1] == "mic"


def test_notification_is_not_changed_while_its_banner_slides_in(monkeypatch):
    monkeypatch.setattr(desktop, "BANNER_SETTLE", 0.1)  # GNOME's 0.5 s, shortened for the test
    shown_at = []
    monkeypatch.setattr(desktop.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(desktop.subprocess, "run", lambda cmd, **k: shown_at.append(time.monotonic()) or
                        result("11\n"))
    real_notify("Recording…", persistent=True)
    real_notify("Transcribing…", persistent=True, replace="11")
    assert shown_at[1] - shown_at[0] >= desktop.BANNER_SETTLE - 0.05


def test_notification_closed_while_its_banner_slides_in_closes_once_settled(monkeypatch):
    monkeypatch.setattr(desktop, "BANNER_SETTLE", 0.1)  # GNOME's 0.5 s, shortened for the test
    closed_at = []
    monkeypatch.setattr(desktop.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(desktop, "spawn", lambda cmd: closed_at.append((cmd[-1], time.monotonic())))
    monkeypatch.setitem(desktop._shown, "12", time.monotonic())
    start = time.monotonic()
    real_close_notification("12")
    assert closed_at == [] and time.monotonic() - start < desktop.BANNER_SETTLE / 2  # the caller isn't held up
    wait_until(lambda: closed_at)
    assert closed_at[0][0] == "12" and closed_at[0][1] - start >= desktop.BANNER_SETTLE - 0.05
    real_close_notification("13")  # long settled (or never tracked): closes at once
    assert closed_at[-1][0] == "13"


def test_shortcut_installed_under_a_path_with_a_space_is_recognised(monkeypatch):
    printed = {"custom-keybindings": "['/k/tuxwhisper-toggle/']", "binding": "'F5'",
               "command": "\"'/home/a b/asr' toggle\""}  # gsettings double-quotes a value with a '
    monkeypatch.setattr(desktop.subprocess, "run", lambda args, **k: result(printed[args[-1]] + "\n"))
    shortcuts = desktop.gnome_shortcuts()
    assert shortcuts == {"/k/tuxwhisper-toggle/": ("F5", "'/home/a b/asr' toggle")}
    assert desktop.our_shortcut(shortcuts, "toggle") == ("/k/tuxwhisper-toggle/", "F5")


def test_plural():
    assert desktop.plural(1, "word", "words") == "1 word"
    assert desktop.plural(0, "word", "words") == "0 words"
    assert desktop.plural(3, "recording", "recordings") == "3 recordings"


@pytest.mark.parametrize("command, ours", [
    ("/home/me/tuxwhisper/asr toggle", True),
    ("'/home/me/my apps/asr' toggle", True),
    ("/home/me/.local/bin/tuxwhisper toggle", True),
    ("/opt/fooasr toggle", False),           # another program whose name ends in "asr"
    ("notify-send asr toggle", False),
    ("/home/me/tuxwhisper/asr toggle --x", False),
    ("/home/me/tuxwhisper/asr save", False),
    ("'unbalanced", False),
])
def test_runs_command_matches_only_our_program(command, ours):
    assert desktop.runs_command(command, "toggle") is ours


def test_settings_shortcut_label_matches_the_keys_menu(monkeypatch):
    monkeypatch.setattr(desktop, "gnome_shortcuts", lambda: {"/p/": ("<Control><Alt>d", "/x/asr settings")})
    assert desktop.settings_shortcut() == "Ctrl+Alt+D"


PACTL_SINK_INPUTS = """Sink Input #42
\tDriver: PipeWire
\tMute: no
\tProperties:
\t\tmedia.name = "Echo-Cancel Playback"
Sink Input #7313
\tDriver: PipeWire
\tMute: no
\tProperties:
\t\tapplication.name = "gnome-radio"
\t\tapplication.process.id = "4321"
Sink Input #7400
\tDriver: PipeWire
\tMute: yes
\tProperties:
\t\tapplication.name = "Firefox"
\t\tapplication.process.id = "5000"
"""


def test_playing_streams_are_apps_own_unmuted_ones(monkeypatch):
    """Not the desktop's echo-cancel stream (it carries every sound, the beeps included), and
    not one already muted, which must not be unmuted after."""
    cmds = fake_run(monkeypatch, stdout=PACTL_SINK_INPUTS)
    assert desktop.playing_streams() == ["7313"]
    desktop.mute_streams(["7313"], True)
    desktop.mute_streams(["7313"], False)
    assert cmds[1:] == [["pactl", "set-sink-input-mute", "7313", "1"], ["pactl", "set-sink-input-mute", "7313", "0"]]


def test_no_pactl_means_nothing_to_mute(monkeypatch):
    monkeypatch.setattr(desktop.subprocess, "run", missing)
    assert desktop.playing_streams() == []
    desktop.mute_streams(["1"], True)  # no error either


def test_yad_dialogs_get_the_logo_and_the_styles():
    """Every yad dialog: the window icon by path (yad doesn't find it by name) and the CSS."""
    icon = next(a for a in desktop.YAD_APP if a.startswith("--window-icon=")).split("=", 1)[1]
    css = next(a for a in desktop.YAD_APP if a.startswith("--gtkrc=")).split("=", 1)[1]
    assert os.path.exists(icon) and os.path.exists(css)
    with open(css) as f:
        assert "hover" in f.read()


@pytest.mark.parametrize("text, presses", [
    ("caf\u00e9", 4),
    ("cafe\u0301", 4),          # e + combining accent: one letter in GTK
    ("\u0442\u0435\u0441\u0442", 4),  # Cyrillic
    ("\u0928\u092e\u0938\u094d\u0924\u0947", 6),  # Hindi: the virama and vowel sign each a BackSpace
    ("\u0645\u064e\u0631\u0652\u062d\u064e\u0628\u064b\u0627", 9),  # Arabic vowel marks too
])
def test_typed_length_counts_backspaces_as_gtk_erases(text, presses):
    assert desktop.typed_length(text) == presses


def test_yad_list_shows_user_text_as_typed_and_returns_it_unescaped(monkeypatch):
    """yad reads list cells as Pango markup, and prints the cell's markup back."""
    monkeypatch.setattr(desktop, "have_yad", lambda: True)
    cmds = fake_run(monkeypatch, stdout="a &lt; b &amp; c|\n")
    assert desktop.zenity("--list", "--column=Text", "a < b & c", "<i>plain</i>") == "a < b & c"
    assert cmds[0][cmds[0].index("--") + 1:] == ["a &lt; b &amp; c", "&lt;i&gt;plain&lt;/i&gt;"]


def test_clipboard_whose_app_does_not_answer_is_unreadable_not_empty(monkeypatch):
    monkeypatch.setattr(desktop, "USE_XCLIP", True)
    monkeypatch.setattr(desktop.subprocess, "run", hang)
    assert desktop.clipboard_save() is desktop.UNREADABLE
    fake_run(monkeypatch, stdout=b"UTF8_STRING")
    monkeypatch.setattr(desktop, "clipboard_get", lambda sel="clipboard": None)  # offered text, then no answer
    assert desktop.clipboard_save() is desktop.UNREADABLE


def test_edited_list_replaces_the_file_a_symlink_points_to(monkeypatch, tmp_path):
    target = tmp_path / "dotfiles" / "vocab.txt"
    target.parent.mkdir()
    target.write_text("# header\nOld\n")
    link = tmp_path / "config" / "vocab.txt"
    link.parent.mkdir()
    link.symlink_to(target)
    monkeypatch.setattr(desktop, "zenity", lambda *a: "# header\nKubernetes")
    desktop.edit_list(str(link), "Vocabulary", "# header\n")
    assert link.is_symlink() and target.read_text() == "# header\nKubernetes\n"
    assert [p.name for p in target.parent.iterdir()] == ["vocab.txt"]  # no temporary file left


def test_notify_once_says_it_once_or_once_per_interval(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(desktop.time, "monotonic", lambda: now[0])
    shown = []
    monkeypatch.setattr(desktop, "notify", lambda msg, **kw: shown.append((msg, kw.get("level"))))
    assert desktop.notify_once("config", "Settings file is unreadable", level="warn")
    assert not desktop.notify_once("config", "Settings file is unreadable", level="warn")
    assert desktop.notify_once("gpu", "No GPU memory", every=10)
    now[0] += 5
    assert not desktop.notify_once("gpu", "No GPU memory", every=10)
    now[0] += 6
    assert desktop.notify_once("gpu", "No GPU memory", every=10)
    assert shown == [("Settings file is unreadable", "warn"), ("No GPU memory", None), ("No GPU memory", None)]


@pytest.mark.parametrize("xclip", [True, False])
@pytest.mark.parametrize("selection", ["clipboard", "primary"])
def test_clipboard_commands_for_each_tool(monkeypatch, xclip, selection):
    """The exact commands each clipboard tool is run with, for both selections."""
    monkeypatch.setattr(desktop, "USE_XCLIP", xclip)
    ran = []
    def run(cmd, **kw):
        ran.append(cmd)
        listing = "TARGETS" in cmd or "--list-types" in cmd
        return result(b"image/png" if listing else b"data")
    monkeypatch.setattr(desktop.subprocess, "run", run)
    desktop.clipboard_get(selection)
    desktop.clipboard_save(selection)  # lists the formats, then reads the image
    desktop.clipboard_restore(("image/png", b"data"), selection)
    desktop.clipboard_set("text", selection)
    p = ["--primary"] if selection == "primary" else []
    if xclip:
        x = ["xclip", "-selection", selection]
        assert ran == [[*x, "-o", "-t", "UTF8_STRING"], [*x, "-o", "-t", "TARGETS"], [*x, "-o", "-t", "image/png"],
                       [*x, "-t", "image/png"], x]
    else:
        assert ran == [["wl-paste", "--no-newline", "--type", "text", *p], ["wl-paste", "--list-types", *p],
                       ["wl-paste", "--type", "image/png", *p], ["wl-copy", "--type", "image/png", *p], ["wl-copy", *p]]


def test_stale_muted_streams_are_unmuted_on_start(monkeypatch):
    cmds = []
    monkeypatch.setattr(desktop.subprocess, "run", lambda cmd, **k: cmds.append(cmd))
    desktop.mute_streams(["41", "42"], True)
    desktop.mute_streams(["41"], False)  # the take that muted them ended; 42 was left (a crash)
    cmds.clear()
    desktop.unmute_stale_streams()
    assert cmds == [["pactl", "set-sink-input-mute", "42", "0"]]
    cmds.clear()
    desktop.unmute_stale_streams()
    assert cmds == []  # once only


def test_first_bind_keeps_your_keys_and_skips_keys_other_programs_use(monkeypatch, capsys):
    base = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings"
    monkeypatch.setattr(desktop, "gnome_shortcuts", lambda: {
        f"{base}/custom0/": ("F7", "/old/clone/asr toggle"),  # dictation, moved to F7 by the user
        f"{base}/custom1/": ("F3", "flameshot gui"),           # F3 belongs to another program
    })
    monkeypatch.setattr(desktop.store, "command_path", lambda: "/opt/tw")
    ran = []
    monkeypatch.setattr(desktop.subprocess, "run", lambda cmd, **k: ran.append(cmd[2:]))
    desktop.bind_gnome()
    keys = desktop.MEDIA_KEYS
    assert [f"{keys}.custom-keybinding:{base}/custom0/", "command", "/opt/tw toggle"] in ran  # path updated
    assert not any(c[0].endswith("custom0/") and c[1] == "binding" for c in ran)  # F7 kept
    assert not any(c[-1] == "/opt/tw rewrite" for c in ran)  # not bound over flameshot
    bound = {c[0].rsplit("/", 2)[-2]: c[-1] for c in ran if c[1] == "binding"}
    assert bound == {"tuxwhisper-save": "F4", "tuxwhisper-correct": "F6", "tuxwhisper-settings": "<Alt>F9"}
    out = capsys.readouterr().out
    assert "F7      Dictate (already bound)" in out and "skipped, the key already runs flameshot gui" in out


def test_bind_outside_gnome_points_to_the_docs(monkeypatch):
    monkeypatch.setattr(desktop, "gnome_shortcuts", lambda: None)
    with pytest.raises(SystemExit, match="other-desktops.md"):
        desktop.bind_gnome()


def test_helper_that_can_t_start_is_skipped(monkeypatch):
    """No memory to fork, say: a beep or notice is skipped rather than raising into a take."""
    def no_fork(cmd, **k):
        raise OSError(12, "Cannot allocate memory")
    monkeypatch.setattr(desktop.subprocess, "Popen", no_fork)
    monkeypatch.setattr(desktop.subprocess, "run", no_fork)
    monkeypatch.setattr(desktop.shutil, "which", lambda name: "/usr/bin/" + name)
    desktop.spawn(["pw-play", "beep.oga"])
    real_notify("Copied")
    assert real_notify("Recording…", persistent=True) is None


def test_pactl_that_can_t_run_leaves_nothing_to_mute(monkeypatch):
    """Raising there stopped "Recording…" from showing, or left other apps muted after a take."""
    monkeypatch.setattr(desktop.subprocess, "run", denied)
    assert desktop.playing_streams() == []
    desktop.mute_streams(["7"], False)


def test_gsettings_that_can_t_run_counts_as_not_saying(monkeypatch):
    monkeypatch.setattr(subprocess, "run", denied)
    assert desktop.repeat_window(0.6) == 0.6  # the daemon still starts
    assert desktop.gnome_shortcuts() is None


@pytest.mark.parametrize("out, gap", [("uint32 30\n", 0.35), ("uint32 500\n", 0.7), ("", 0.35)])
def test_release_gap_follows_a_slow_repeat_interval(monkeypatch, out, gap):
    cmds = fake_run(monkeypatch, stdout=out)
    assert desktop.release_gap(0.35) == pytest.approx(gap)
    assert cmds[0][-1] == "repeat-interval"


@pytest.mark.parametrize("read, saved", [
    (hang, desktop.UNREADABLE),                                        # the app doesn't answer
    (lambda cmd, **k: result(b"", returncode=1), desktop.UNREADABLE),  # the tool failed
    (missing, None),                                                   # no clipboard tool at all
])
def test_image_that_can_t_be_read_isn_t_taken_for_an_empty_clipboard(monkeypatch, read, saved):
    """Unreadable stops the paste, so the clipboard isn't overwritten and lost."""
    monkeypatch.setattr(desktop, "USE_XCLIP", True)
    monkeypatch.setattr(desktop, "clipboard_types", lambda sel="clipboard": ["TARGETS", "image/png"])
    monkeypatch.setattr(desktop.subprocess, "run", read)
    assert desktop.clipboard_save() is saved


def test_notices_left_open_by_a_crash_are_closed_on_start(monkeypatch):
    monkeypatch.setattr(desktop.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(desktop, "close_notification", real_close_notification)
    closed = []
    monkeypatch.setattr(desktop, "spawn", lambda cmd: closed.append(cmd[-1]))
    desktop.track_notification("7", open_=True)
    desktop.track_notification("9", open_=True)  # a daemon died with both on screen
    desktop.close_stale_notifications()
    assert sorted(closed) == ["7", "9"]
    closed.clear()
    desktop.close_stale_notifications()
    assert closed == []  # once only


@pytest.mark.parametrize("env, tools, xclip", [
    ({"DISPLAY": ":0"}, "xclip wl-copy wl-paste", True),  # X11
    ({"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-0", "XDG_CURRENT_DESKTOP": "ubuntu:GNOME"}, "xclip wl-copy wl-paste", True),
    ({"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-0", "XDG_CURRENT_DESKTOP": "KDE"}, "xclip wl-copy wl-paste", False),
    ({"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-0", "XDG_CURRENT_DESKTOP": "KDE"}, "xclip", True),  # all there is
    ({"DISPLAY": ":0", "XDG_CURRENT_DESKTOP": "KDE"}, "xclip wl-copy wl-paste", True),  # KDE on X11
    ({"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-1", "XDG_CURRENT_DESKTOP": "sway"}, "xclip wl-copy wl-paste", False),
    ({"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-1"}, "xclip wl-copy wl-paste", False),  # Sway doesn't name itself
    ({"WAYLAND_DISPLAY": "wayland-0"}, "xclip wl-copy wl-paste", False),  # no XWayland
])
def test_clipboard_tool_for_each_desktop(monkeypatch, env, tools, xclip):
    """On Wayland, xclip can miss what Wayland apps copy, and they what it copies: on KDE a take put
    back an old transcript, and on Sway it pasted the user's copied text instead of the transcript."""
    monkeypatch.setattr(desktop.shutil, "which", lambda name: name if name in tools.split() else None)
    assert desktop.use_xclip(env) is xclip
