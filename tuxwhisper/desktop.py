"""Desktop integration: notifications, sounds, the clipboard, GNOME shortcuts and dialogs."""
import ast
import contextlib
import functools
import html
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass

from tuxwhisper import store

log = logging.getLogger(__name__)

# How long a notice stays up, in ms: a bare title is read at a glance, a body takes longer,
# and a warning or error should stay long enough to read even when looking away.
NOTIFY_TIMEOUTS = {"info": 1500, "info+body": 6000, "warn": 8000, "error": 8000}
NOTIFY_ICONS = {"warn": "dialog-warning", "error": "dialog-error"}
# GNOME Shell (49) breaks if a notification is replaced or closed while its banner slides in:
# it then shows no banners from any app until the next login. So a persistent notification is
# left alone for this long (seconds) after it was shown or changed.
BANNER_SETTLE = 0.5
_shown: dict[str, float] = {}  # persistent notification ID -> when it was last shown or changed


def _unsettled(nid: str | None) -> float:
    """Seconds until notification nid may be changed or closed."""
    return max(0.0, _shown.get(nid, 0.0) + BANNER_SETTLE - time.monotonic()) if nid else 0.0


def spawn(cmd: list[str]) -> None:
    """Run a helper without waiting for it, but reap it when it exits: a finished child left
    unwaited stays in the service as a zombie until the next subprocess call. A helper that
    can't start (e.g. no memory to fork) is skipped: a beep or notice must not lose a take."""
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e:
        log.info(f"couldn't run {cmd[0]}: {e}")
        return
    threading.Thread(target=p.wait, daemon=True).start()


def notify(msg: str, persistent: bool = False, body: str | None = None, level: str = "info",
           icon: str | None = None, replace: str | None = None) -> str | None:
    """Show a desktop notification; level is "info", "warn" or "error". persistent=True keeps
    it on screen until close_notification() is called with the returned ID; replace=<ID>
    swaps the text of that one in place, so a status changes without a new popup."""
    extra = [body] if body else []
    icon = icon or NOTIFY_ICONS.get(level)
    opts = ["-a", store.APP, "-h", "boolean:transient:true", *(["-i", icon] if icon else [])]
    if not shutil.which("notify-send"):  # notifications are optional
        print(msg, flush=True)
        return None
    if persistent:
        time.sleep(_unsettled(replace))
        try:
            r = subprocess.run(["notify-send", *opts, "-u", "normal", "-t", "0", "-p",
                                *(["-r", replace] if replace else []), msg, *extra],
                               capture_output=True, text=True, timeout=2)
            nid = r.stdout.strip() or None
            if nid:
                _shown[nid] = time.monotonic()
            track_notification(nid, open_=True)
            return nid
        except (subprocess.TimeoutExpired, OSError):  # e.g. no memory to fork: notices are optional
            return None
    timeout = NOTIFY_TIMEOUTS["info+body" if level == "info" and body else level]
    spawn(["notify-send", *opts, "-t", str(timeout), msg, *extra])
    return None


@dataclass(frozen=True)
class Notice:
    """Something to tell the user, described where the problem is found (the LLM cleanup, the
    speech engine) and shown by the code that decides whether to: a take may have moved on."""
    title: str
    body: str | None = None
    level: str = "info"


def show(notice: Notice | None) -> None:
    if notice:
        notify(notice.title, body=notice.body, level=notice.level)


_said: dict[str, float] = {}  # notify_once's key -> when it was last said
_said_lock = threading.Lock()


def notify_once(key: str, msg: str, every: float | None = None, **kw) -> bool:
    """notify(), unless key was said before: ever (every None), or within every seconds. For
    problems met on every take or thread, which would otherwise stack up the same notice.
    Whether it was shown."""
    now = time.monotonic()
    with _said_lock:
        last = _said.get(key)
        if last is not None and (every is None or now - last < every):
            return False
        _said[key] = now
    notify(msg, **kw)
    return True


def plural(n: int, one: str, many: str) -> str:
    """"1 recording", "3 recordings"."""
    return f"{n} {one if n == 1 else many}"


def settings_shortcut() -> str | None:
    """The GNOME shortcut bound to the settings command, e.g. "Alt+F9", or None."""
    ours = our_shortcut(gnome_shortcuts() or {}, "settings")
    return key_label(ours[1]) if ours else None


def keyboard_ms(key: str) -> int | None:
    """A GNOME key-repeat setting in ms ("delay", "repeat-interval"); None if it doesn't say."""
    try:
        r = subprocess.run(["gsettings", "get", "org.gnome.desktop.peripherals.keyboard", key],
                           capture_output=True, text=True, timeout=2)
        return int(r.stdout.split()[-1])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):  # e.g. no memory to run it
        return None


def repeat_window(default: float) -> float:
    """How soon a second press counts as the key's auto-repeat: the first repeat comes after
    the desktop's repeat delay (GNOME's default 500 ms), so allow that plus a margin. Users
    with a longer delay (common for accessibility) would otherwise have a hold cut short.
    default when the desktop doesn't say."""
    ms = keyboard_ms("delay")
    return default if ms is None else ms / 1000 + 0.2


def release_gap(default: float) -> float:
    """How long a held key goes without repeating before it counts as let go: default, or the
    desktop's repeat interval plus a margin if that's longer (slow repeat, for accessibility),
    else every slow repeat would end the hold."""
    ms = keyboard_ms("repeat-interval")
    return default if ms is None else max(default, ms / 1000 + 0.2)


GNOME_KEYS = {"toggle": "F5", "rewrite": "F3", "save": "F4", "correct": "F6", "settings": "<Alt>F9"}
KEY_ACTIONS = {"toggle": "Dictate", "rewrite": "Dictate with LLM cleanup",
               "save": "Save the last recording", "settings": "Open this settings menu",
               "correct": "Correct the last transcript"}
KEY_SUGGESTIONS = ["F5", "F3", "F4", "F6", "F7", "F8", "F9", "F10", "F12", "Alt+F9",
                   "Ctrl+Alt+D", "Super+H"]
MEDIA_KEYS = "org.gnome.settings-daemon.plugins.media-keys"


def key_label(binding: str) -> str:
    """GNOME's "<Control><Alt>d" as "Ctrl+Alt+D"."""
    mods, key = re.match(r"((?:<\w+>)*)(.*)", binding).groups()  # type: ignore[union-attr]  # always matches
    mods = re.sub(r"<(\w+)>", r"\1+", mods).replace("Primary+", "Ctrl+").replace("Control+", "Ctrl+")
    return mods + key[:1].upper() + key[1:]


def parse_key(text: str) -> str | None:
    """"Ctrl+Alt+D" or "F6" as GNOME's "<Control><Alt>d" / "F6"; None if it isn't a usable key."""
    *mods, key = [part.strip() for part in text.split("+")]
    names = {"ctrl": "<Control>", "control": "<Control>", "alt": "<Alt>", "shift": "<Shift>",
             "super": "<Super>"}
    special = {"space": "space", "insert": "Insert", "home": "Home", "end": "End", "pause": "Pause",
               "print": "Print", "menu": "Menu"}
    if any(m.lower() not in names for m in mods):
        return None
    if re.fullmatch(r"[Ff]([1-9]|1[0-9]|2[0-4])", key):
        key = key.upper()
    elif re.fullmatch(r"[A-Za-z0-9]", key) or key.lower() in special:
        if not mods:  # a bare letter or space would stop you typing it
            return None
        key = special.get(key.lower(), key.lower())
    else:
        return None
    return "".join(names[m.lower()] for m in mods) + key


def gnome_shortcuts() -> dict[str, tuple[str, str]] | None:
    """Every GNOME custom shortcut as {path: (binding, command)}, or None when not on GNOME."""
    def get(*args):
        r = subprocess.run(["gsettings", "get", *args], capture_output=True, text=True, timeout=5)
        if r.returncode:
            raise FileNotFoundError(r.stderr)
        return r.stdout.strip()
    try:
        paths = re.findall(r"'([^']+)'", get(MEDIA_KEYS, "custom-keybindings"))
        return {p: (gvariant_string(get(f"{MEDIA_KEYS}.custom-keybinding:{p}", "binding")),
                    gvariant_string(get(f"{MEDIA_KEYS}.custom-keybinding:{p}", "command")))
                for p in paths}
    except (OSError, subprocess.TimeoutExpired):  # FileNotFoundError above, or gsettings can't run
        return None


def gvariant_string(printed: str) -> str:
    """A string as gsettings prints it: in single quotes, or double ones if it holds a single
    quote (a path such as '/home/a b/asr', quoted for the shell, comes back as "'/home/a b/asr' x")."""
    try:
        value = ast.literal_eval(printed)
    except (ValueError, SyntaxError):
        return printed
    return value if isinstance(value, str) else printed


def runs_command(command: str, cmd: str) -> bool:
    """Whether a shortcut's command line runs TuxWhisper's cmd: `<path>/asr cmd` from a git
    clone or `<path>/tuxwhisper cmd` when installed, paths quoted or not. Exact, so a shortcut
    running some other program whose name merely ends in "asr" isn't mistaken for ours."""
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    return len(words) == 2 and os.path.basename(words[0]) in ("asr", store.APP) and words[1] == cmd


def our_shortcut(shortcuts: dict[str, tuple[str, str]], cmd: str) -> tuple[str, str] | None:
    """(path, binding) of the shortcut running cmd, from gnome_shortcuts(), or None."""
    return next(((p, b) for p, (b, c) in shortcuts.items() if runs_command(c, cmd)), None)


def set_shortcut(cmd: str, binding: str, path: str | None, paths: list[str]) -> str:
    """Point TuxWhisper's shortcut for cmd at binding, creating the shortcut if needed; its path."""
    def gs(*args):
        subprocess.run(["gsettings", "set", *args], check=True, timeout=5)
    if path is None:
        path = f"/{MEDIA_KEYS.replace('.', '/')}/custom-keybindings/tuxwhisper-{cmd}/"
        while path in paths:
            path = path[:-1] + "-1/"
        gs(f"{MEDIA_KEYS}.custom-keybinding:{path}", "name", f"TuxWhisper {cmd}")
        gs(f"{MEDIA_KEYS}.custom-keybinding:{path}", "command", f"{shlex.quote(store.command_path())} {cmd}")
        gs(MEDIA_KEYS, "custom-keybindings", str([*paths, path]))
    gs(f"{MEDIA_KEYS}.custom-keybinding:{path}", "binding", binding)
    return path


def bind_gnome() -> None:
    """Add GNOME custom shortcuts for the default keys, keeping any the user already changed."""
    shortcuts = gnome_shortcuts()
    if shortcuts is None:
        sys.exit(f"GNOME's gsettings not found; bind the keys by hand: {store.DOCS}other-desktops.md")
    paths, cmd_path = list(shortcuts), shlex.quote(store.command_path())
    for cmd, key in GNOME_KEYS.items():
        ours = our_shortcut(shortcuts, cmd)
        if ours:  # keep the key the user chose; only update the path, in case the repo moved
            subprocess.run(["gsettings", "set", f"{MEDIA_KEYS}.custom-keybinding:{ours[0]}", "command",
                            f"{cmd_path} {cmd}"], check=True, timeout=5)
            print(f"{key_label(ours[1]):7} {KEY_ACTIONS[cmd]} (already bound)")
            continue
        taken = next((c for b, c in shortcuts.values() if b == key), None)
        if taken:
            print(f"{key_label(key):7} {KEY_ACTIONS[cmd]}: skipped, the key already runs {taken}. "
                  f"Bind {cmd_path} {cmd} to another key.")
            continue
        paths.append(set_shortcut(cmd, key, None, paths))
        print(f"{key_label(key):7} {KEY_ACTIONS[cmd]}")


def sound(name: str) -> None:
    """Play a freedesktop theme sound; silently skipped if no player or file is found."""
    path = f"/usr/share/sounds/freedesktop/stereo/{name}.oga"
    settings = store.settings()
    volume = settings.sound_volume / 100
    if shutil.which("pw-play"):
        cmd = ["pw-play", f"--volume={volume}", path]
    elif shutil.which("paplay"):
        cmd = ["paplay", f"--volume={int(volume * 65536)}", path]
    else:
        return
    if settings.sounds and os.path.exists(path):
        spawn(cmd)


def playing_streams() -> list[str]:
    """The IDs of the apps' output streams that are playing unmuted (PipeWire or PulseAudio,
    through pactl); [] without them. Only apps' own streams: a desktop's echo-cancel or
    loopback stream carries all sound, the start and stop beeps included."""
    try:
        r = subprocess.run(["pactl", "list", "sink-inputs"], capture_output=True, text=True, timeout=2,
                           env={**os.environ, "LC_ALL": "C"})  # "Mute: no" in English
    except (OSError, subprocess.TimeoutExpired):
        return []
    streams = []
    for block in r.stdout.split("Sink Input #")[1:]:
        if "Mute: no" in block and "application.process.id" in block:
            streams.append(block.split("\n", 1)[0].strip())
    return streams


def mute_streams(streams: list[str], mute: bool) -> None:
    """Mute or unmute each stream; one that has ended since is skipped."""
    if mute:  # noted first: a daemon that dies before unmuting them does so on its next start
        track_muted(streams, True)
    for stream in streams:
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(["pactl", "set-sink-input-mute", stream, "1" if mute else "0"],
                           capture_output=True, timeout=2)
    if not mute:
        track_muted(streams, False)


def muted_path():
    return store.runtime_file("muted")


_tracked_lock = threading.Lock()


def tracked_ids(path: str | None) -> list[str]:
    """The IDs in a runtime file that track_ids keeps; none without the file."""
    if not path:
        return []
    try:
        with open(path) as f:
            return f.read().split()
    except FileNotFoundError:
        return []


def track_ids(path: str | None, ids: list[str], add: bool) -> None:
    """Add ids to, or remove them from, a runtime file of IDs that a daemon which dies
    mid-take leaves for its next start to clean up."""
    if not ids or not path:
        return
    with _tracked_lock:
        kept = set(tracked_ids(path))
        kept = kept | set(ids) if add else kept - set(ids)
        with open(path, "w") as f:
            f.write("\n".join(sorted(kept)))


def track_muted(streams: list[str], muted: bool) -> None:
    """Remember which apps' streams a take muted."""
    track_ids(muted_path(), streams, muted)


def unmute_stale_streams() -> None:
    """Unmute the streams a daemon that died mid-take left muted."""
    mute_streams(tracked_ids(muted_path()), False)


def open_notifications_path():
    return store.runtime_file("notifications")


def track_notification(nid, open_):
    """Remember which persistent notifications are on screen, so a daemon that died while one
    was open can close it on its next start (GNOME keeps them, even on the lock screen)."""
    track_ids(open_notifications_path(), [nid] if nid else [], open_)


def close_stale_notifications() -> None:
    for nid in tracked_ids(open_notifications_path()):
        close_notification(nid)


def close_notification(nid: str | None) -> None:
    """Close a persistent notification; one shown under BANNER_SETTLE ago closes once it has
    settled, without holding up the caller."""
    track_notification(nid, open_=False)
    if nid and shutil.which("gdbus"):
        wait = _unsettled(nid)
        _shown.pop(nid, None)
        cmd = ["gdbus", "call", "--session", "--dest", "org.freedesktop.Notifications",
               "--object-path", "/org/freedesktop/Notifications",
               "--method", "org.freedesktop.Notifications.CloseNotification", nid]
        if wait:
            threading.Timer(wait, spawn, [cmd]).start()
        else:
            spawn(cmd)


# Desktops whose Wayland gives wl-clipboard no access from the background: it has to take the
# focus from the user's window for a moment. xclip works there, through XWayland.
FOCUS_ONLY_CLIPBOARD = {"GNOME", "X-Cinnamon", "Pantheon"}


def use_xclip(env: Mapping[str, str]) -> bool:
    """Whether to reach the clipboard with xclip (X11, and FOCUS_ONLY_CLIPBOARD) or with
    wl-clipboard. Elsewhere on Wayland, XWayland's clipboard isn't always the desktop's: on
    Plasma 6.8 a take "restored" an older transcript over the user's copied text, and on Sway
    1.12 it pasted that copied text instead of the transcript."""
    if not (env.get("DISPLAY") and shutil.which("xclip")):
        return False
    if not env.get("WAYLAND_DISPLAY") or FOCUS_ONLY_CLIPBOARD & set(env.get("XDG_CURRENT_DESKTOP", "").split(":")):
        return True
    return not (shutil.which("wl-copy") and shutil.which("wl-paste"))


USE_XCLIP = use_xclip(os.environ)


def read_cmd(selection: str, xclip_target: str, *wl_paste_args: str) -> list[str]:
    """The command that prints the clipboard or primary selection: as xclip_target with xclip
    ("TARGETS" lists the formats), else with wl-paste and its own options."""
    if USE_XCLIP:
        return ["xclip", "-selection", selection, "-o", "-t", xclip_target]
    return ["wl-paste", *wl_paste_args, *(["--primary"] if selection == "primary" else [])]


def write_selection(selection: str, data: bytes, kind: str | None = None) -> bool:
    """Put data in the clipboard or primary selection, as kind (a MIME type) or else as text;
    whether it worked."""
    if USE_XCLIP:
        cmd = ["xclip", "-selection", selection, *(["-t", kind] if kind else [])]
    else:
        cmd = ["wl-copy", *(["--type", kind] if kind else []), *(["--primary"] if selection == "primary" else [])]
    try:
        subprocess.run(cmd, input=data, check=True, timeout=2)
        return True
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f"clipboard: {e}", flush=True)
        return False


def clipboard_get(selection: str = "clipboard") -> str | None:
    """Text in the clipboard or primary selection, or None if empty or not text (e.g. an image)."""
    cmd = read_cmd(selection, "UTF8_STRING", "--no-newline", "--type", "text")
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=1)
    except (subprocess.TimeoutExpired, OSError):
        return None
    return r.stdout.decode(errors="replace") if r.returncode == 0 else None


def clipboard_types(selection: str = "clipboard") -> list[str] | None:
    """The formats the clipboard or primary selection offers; [] if it's empty, None if the app
    holding it didn't answer."""
    try:
        r = subprocess.run(read_cmd(selection, "TARGETS", "--list-types"), capture_output=True, timeout=1)
    except FileNotFoundError:
        return []
    except (subprocess.TimeoutExpired, OSError):  # e.g. no memory to run it: can't tell
        return None
    return r.stdout.decode(errors="replace").split() if r.returncode == 0 else []


# clipboard_save() of a selection that has contents it couldn't read (its app didn't answer).
UNREADABLE = ("unreadable", b"")


def clipboard_save(selection: str = "clipboard") -> tuple[str, bytes] | None:
    """The selection's contents as (format, data), for clipboard_restore(): text as text, else
    an image as an image, else its first format's data; None if empty, UNREADABLE if it has
    contents that couldn't be read. One format is kept, so rich text comes back as plain text."""
    types = clipboard_types(selection)
    if types is None:
        return UNREADABLE
    # Text first: a copy that offers both is text with a picture of it (office suites add one
    # for copied cells), and the picture alone wouldn't paste back into a text field.
    if any(t == "UTF8_STRING" or t.startswith("text/plain") for t in types):
        text = clipboard_get(selection)
        return ("text", text.encode()) if text is not None else UNREADABLE
    kind = (next((t for t in types if t.startswith("image/")), None)
            or next((t for t in types if "/" in t), None))  # a MIME type, not an X11 atom
    if kind is None:
        return None
    try:
        r = subprocess.run(read_cmd(selection, kind, "--type", kind), capture_output=True, timeout=2)
    except FileNotFoundError:
        return None
    except (subprocess.TimeoutExpired, OSError):
        return UNREADABLE
    if r.returncode != 0:
        return UNREADABLE
    return (kind, r.stdout) if r.stdout else None


def clipboard_restore(saved: tuple[str, bytes], selection: str = "clipboard") -> bool:
    """Put back what clipboard_save() read."""
    kind, data = saved
    return write_selection(selection, data, None if kind == "text" else kind)


def clipboard_set(text: str, selection: str = "clipboard") -> bool:
    # A broken character (half an emoji's escape in a cleanup's reply) becomes "?", not an error.
    return write_selection(selection, text.encode(errors="replace"))


@functools.cache
def have_yad() -> bool:
    return shutil.which("yad") is not None


DATA = os.path.dirname(os.path.abspath(__file__))
LOGO = os.path.join(DATA, "logo.png")  # tiny: yad shows an image file at its own size
# The app name GNOME matches to the launcher, so dialogs show its icon instead of yad's; the
# logo by path, as yad doesn't find it by its icon name; and the styles (rows light up under
# the pointer).
YAD_APP = ["--name=tuxwhisper-settings", f"--window-icon={LOGO}", f"--gtkrc={os.path.join(DATA, 'menu.css')}",
           "--borders=10"]
YAD_ICONS = {"--info": "dialog-information", "--error": "dialog-error", "--question": "dialog-question"}


def yad_args(args):
    """zenity's options in yad's spelling: yad has no dialog-type flags or button-label options."""
    out = []
    ok, cancel = ("Yes", "No") if "--question" in args else ("OK", "Cancel")
    for a in args:
        opt, _, value = a.partition("=")
        if opt == "--ok-label":
            ok = value
        elif opt == "--cancel-label":
            cancel = value
        elif opt in YAD_ICONS:
            out.append(f"--image={YAD_ICONS[opt]}")
        else:
            out.append(a)
    if "--info" in args or "--error" in args:
        return [*out, f"--button={ok}:0"]
    return [*out, f"--button={cancel}:1", f"--button={ok}:0"]


# Exit codes for Cancel, No or closing the window: 1 in zenity; in yad, 1 for our Cancel and No
# buttons (see yad_args) and 252 for closing the window. Anything else means the dialog failed.
DIALOG_CANCELLED = (1, 252)


def run_dialog(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run a dialog tool and wait for its answer; RuntimeError if it isn't installed. Every
    dialog goes through here, so tests can answer them instead of opening real ones."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as e:
        raise RuntimeError(f"{cmd[0]} isn't installed") from e


def dialog_failed(cmd: list[str], r: subprocess.CompletedProcess) -> RuntimeError:
    """The error for a dialog that exited with neither an answer nor Cancel."""
    return RuntimeError(f"{cmd[0]} failed ({r.returncode}): {r.stderr.strip()}")


def zenity(*args: str) -> str | None:
    """Show a zenity dialog, or the same dialog in yad when it's installed: yad opens about
    a second sooner than zenity 4. None if cancelled; raises RuntimeError if the dialog
    couldn't be shown, so a missing or broken tool isn't mistaken for the user's Cancel."""
    rows = []
    if "--list" in args:  # rows follow the options; "--" keeps a row like "- item" from reading as one
        first_row = next((i for i, a in enumerate(args) if not a.startswith("-")), len(args))
        args, rows = args[:first_row], list(args[first_row:])
        if have_yad():  # yad reads cells as Pango markup: a transcript's < or & must show as typed
            rows = [html.escape(r, quote=False) for r in rows]
        rows = ["--", *rows]
    cmd = ["yad", *YAD_APP, "--center", *yad_args(args)] if have_yad() else ["zenity", *args]
    cmd += rows
    r = run_dialog(cmd)
    out = r.stdout.strip()
    if r.returncode == 1 and out and f"--extra-button={out}" in args:
        return out  # zenity prints an extra button's label, with Cancel's exit code
    if r.returncode in DIALOG_CANCELLED:
        return None
    if r.returncode != 0:
        raise dialog_failed(cmd, r)
    if have_yad() and "--list" in args:
        return html.unescape(out.removesuffix("|"))  # yad prints the cell's markup, ending the row with |
    return out


def fit(headers, rows):
    """--width/--height for a list dialog, sized to its longest visible cell in each column;
    fixed sizes cut long values off. zenity (GTK 4) pads columns and the dialog more than yad."""
    rows = list(rows)
    chars = sum(max(len(str(c)) for c in col) for col in zip(headers, *rows))
    pad, row, extra = (20, 29, 170) if have_yad() else (50, 27, 250)
    width = chars * 8 + pad * len(headers) + 60
    height = row * len(rows) + extra
    return f"--width={min(max(width, 360), 1400)}", f"--height={min(max(height, 300), 800)}"


def edit_list(path: str, title: str, help_text: str) -> None:
    """Edit a vocab/replacements file in a dialog; the file keeps its comments."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(help_text)
    text = zenity("--text-info", "--editable", f"--filename={path}", f"--title={title}",
                  "--width=520", "--height=420", "--ok-label=Save")
    if text is not None:
        # In one step: the daemon reads these files on every take, and a half-written one
        # (or one cut off by a crash) would lose rules. Through a symlink (a dotfiles repo),
        # the file it points to is replaced, not the link.
        store.atomic_write(os.path.realpath(path), text + "\n")


def edit_text(text: str, title: str, ok_label: str, explain: str | None = None) -> str | None:
    """Show text in an editable box, with explain above it; the edited text, or None if
    cancelled. zenity's text-info has no --text, so there explain goes in the title. The draft lives in
    the private runtime dir, since it's dictated text, and never anywhere else; a file of its
    own, since two dialogs can be open at once."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime:
        raise OSError("XDG_RUNTIME_DIR is not set; run this from a desktop session")
    if explain and not have_yad():
        title = f"{title}: {explain}"
    fd, draft = tempfile.mkstemp(prefix=f"{store.APP}-draft-", suffix=".txt", dir=runtime)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        return zenity("--text-info", "--editable", f"--filename={draft}", f"--title={title}",
                      *([f"--text={explain}"] if explain and have_yad() else []),
                      "--width=560", "--height=260", f"--ok-label={ok_label}")
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(draft)


def pick(title: str, options: list[str], current: str | None) -> str | None:
    # A plain list, not --radiolist: there, clicking a row's text doesn't tick its button,
    # so Select silently returned the old value. The current choice comes first: the dialog
    # opens on its first row, so Select (or Enter) without a click must not change the setting.
    options = sorted(options, key=lambda o: o != current)
    return zenity("--list", f"--title={title}", *fit(("Current", "Value"), [("✓", o) for o in options]),
                  "--column=Current", "--column=Value", "--print-column=2", "--ok-label=Select",
                  *[x for o in options for x in ("✓" if o == current else "", o)])


# Scripts whose letter and its combining accents GTK (Pango) erases with one BackSpace; in
# others, such as Arabic with vowel marks or Hindi, each BackSpace erases one code point.
WHOLE_CLUSTER_SCRIPTS = {"LATIN", "GREEK", "CYRILLIC", "HIRAGANA", "KATAKANA", "HANGUL"}


def typed_length(text):
    """How many BackSpaces erase text in a GTK app: one per character, an accented Latin,
    Greek or Cyrillic letter counting once, but each mark counting in other scripts."""
    count, script = 0, ""
    for c in text:
        if unicodedata.combining(c):
            if script in WHOLE_CLUSTER_SCRIPTS:
                continue
        else:
            script = unicodedata.name(c, "").split(" ")[0]
        count += 1
    return count
