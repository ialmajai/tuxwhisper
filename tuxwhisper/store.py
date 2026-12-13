"""Paths, settings and the files shared by the daemon, the menu and the CLI.

Every key press imports this module, so the heavier standard modules (tomllib, json, csv, re,
shutil) are imported where they're used, not here: together they cost a press about 20 ms."""
import fcntl
import os
import time

APP = "tuxwhisper"
PASTE_KEYS = {"shift+insert": ["KEY_LEFTSHIFT", "KEY_INSERT"],
              "ctrl+v": ["KEY_LEFTCTRL", "KEY_V"],
              "ctrl+shift+v": ["KEY_LEFTCTRL", "KEY_LEFTSHIFT", "KEY_V"]}
CONFIG_DIR = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), APP)
DATA_DIR = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), APP)
# The settings menu writes here; its values override the environment variables above.
CONFIG = os.path.join(CONFIG_DIR, "config.toml")
RATE = 16000
RECORDINGS = os.path.join(DATA_DIR, "recordings")
# Names and jargon Whisper should spell right, one per line; re-read on every take.
VOCAB_HEADER = "# Names and jargon Whisper should spell right, one per line.\n"
REPLACEMENTS_HEADER = "# One rule per line: spoken words => written text. \\n is a line break.\n"
VOCAB = os.path.join(CONFIG_DIR, "vocab.txt")
# "spoken words => text" rules applied before pasting; re-read on every take.
REPLACEMENTS = os.path.join(CONFIG_DIR, "replacements.txt")
# Messages link here: the PyPI package doesn't ship the docs folder.
DOCS = "https://github.com/ialmajai/tuxwhisper/blob/main/docs/"
# Where to send a user to find out why something failed.
LOG_CMD = f"journalctl --user -u {APP}"
SEE_LOG = f"See the log: {LOG_CMD}"
# Before 0.2 these lived in the git clone, next to asr.py.
OLD_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def runtime_file(name: str) -> str | None:
    """Our file name in $XDG_RUNTIME_DIR, which is private to the user and emptied at logout;
    None without one (there's nowhere private to keep it)."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    return os.path.join(runtime, f"{APP}-{name}") if runtime else None


class file_lock:
    """Serialise a read-change-write of path between the daemon and the menu or CLI, which
    otherwise each write their own stale copy and lose the other's change. Does nothing
    without XDG_RUNTIME_DIR (nowhere private to keep the lock)."""

    def __init__(self, path):
        self.path = path
        self.f = None

    def __enter__(self):
        lock = runtime_file(f"{os.path.basename(self.path)}.lock")
        if lock:
            self.f = open(lock, "a")
            fcntl.flock(self.f, fcntl.LOCK_EX)

    def __exit__(self, *exc):
        if self.f:
            fcntl.flock(self.f, fcntl.LOCK_UN)
            self.f.close()


_instance_locks: list = []  # held open (and so locked) until the process exits


def single_instance(name: str) -> bool:
    """Whether this is the only process running name (e.g. a dialog): False if another one
    holds its lock. A key held down re-runs its shortcut, which would open a window per repeat."""
    lock = instance_lock(name)
    if lock is False:
        return False
    if lock is not None:
        _instance_locks.append(lock)
    return True


def instance_lock(name: str):
    """name's lock, held until the returned file is closed (or the process exits); False if
    another process holds it; None if there's nowhere to keep locks."""
    path = runtime_file(f"{name}.lock")
    if not path:
        return None
    f = open(path, "a")  # noqa: SIM115 - held open: it is the lock
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return False
    return f


def atomic_write(path: str, text: str) -> None:
    """Replace path's contents in one step: a reader never sees a half-written file, and a
    crash mid-write leaves the old file instead of a truncated one."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    try:
        with open(tmp, "w", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:  # e.g. a full disk: don't leave a stray temp file per failed write
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def read_config() -> dict[str, object]:
    """Only the settings changed in the menu. An unreadable file counts as empty (defaults),
    but is reported once, and save_settings keeps a copy of it rather than overwriting it."""
    import tomllib
    try:
        with open(CONFIG, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError) as e:
        # Imported here, not at the top: desktop imports store.
        from tuxwhisper import desktop
        if desktop.notify_once("unreadable-config", "Settings file is unreadable; using defaults",
                               body=f"Check {CONFIG}.", level="warn"):
            print(f"{CONFIG} is unreadable ({e}); using default settings", flush=True)
        return {}


def settings():  # -> Settings (see tuxwhisper.settings)
    """Live settings: environment defaults overridden by the config file, re-read on every use."""
    from tuxwhisper.settings import Settings
    return Settings.from_config(read_config())


def __getattr__(name):
    """store.Settings, imported on first use: dataclasses costs a key press ~6 ms."""
    if name == "Settings":
        from tuxwhisper.settings import Settings
        return Settings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


MODES_FILE = os.path.join(CONFIG_DIR, "modes.txt")


def logged(text: str) -> str:
    """Dictated text as the log shows it: its length, unless ASR_LOG_TEXT=1. journald keeps the
    log on disk past logout, unlike the history in $XDG_RUNTIME_DIR."""
    return repr(text) if os.environ.get("ASR_LOG_TEXT") == "1" else f"<{len(text)} characters>"


def say_unreadable(path: str, e: OSError) -> None:
    """Tell the user a word file can't be read, once per daemon: it's re-read on every take,
    and skipping it silently would leave its rules or words unused without a word."""
    if isinstance(e, FileNotFoundError):  # none is the usual case
        return
    from tuxwhisper import desktop
    desktop.notify_once(f"unreadable:{path}", f"Couldn't read {os.path.basename(path)}", level="warn",
                        body=f"{e.strerror or e}. It's skipped until it can be read.")


def vocab() -> str | None:
    try:
        with open(VOCAB, errors="replace") as f:  # a stray non-UTF-8 byte mustn't fail every take
            words = [w.strip() for w in f if w.strip() and not w.startswith("#")]
    except OSError as e:
        say_unreadable(VOCAB, e)
        return None
    return ", ".join(words) or None


def apply_replacements(text: str) -> str:
    import re
    try:
        with open(REPLACEMENTS, errors="replace") as f:
            rules = [line.split("=>", 1) for line in f if "=>" in line and not line.startswith("#")]
    except OSError as e:
        say_unreadable(REPLACEMENTS, e)
        return text
    for spoken, written in rules:
        spoken, written = spoken.strip(), written.strip().replace("\\n", "\n")
        if not spoken:  # a half-typed "=> x" would match between every two words
            continue
        # Whole words, any case. A line-break rule also eats the punctuation and spaces
        # Whisper puts around it ("Hello. New line. World." -> "Hello.\nWorld.").
        # A deletion rule ("um =>") takes the space before the word and a comma after it
        # ("Hello, um, world." -> "Hello, world.").
        # No letter or digit just outside, rather than \b, which needs one just inside: a rule
        # starting or ending with punctuation ("e.g.", "C#", ".NET") never matched.
        pattern = r"(?<!\w)" + re.escape(spoken) + r"(?!\w)"
        if not written:
            pattern = r"\s*" + pattern + r",?"
        elif not written.strip():
            pattern = r"[ ,]*" + pattern + r"[.,]?[ ]*"
        # Backslashes escaped: written is text, not a template with \1 or \g<name> in it.
        text = re.sub(pattern, written.replace("\\", "\\\\"), text, flags=re.IGNORECASE)
    return text.lstrip(" ")  # a deleted first word leaves none


WAV_HEADER = 44  # bytes before the samples in the files write_recording makes; 2 bytes a sample


def dataset_frames(meta: str) -> tuple[int, int]:
    """(takes, samples) of the recordings listed in meta, from the files' sizes (no need to
    open each one)."""
    import csv
    takes, frames = 0, 0
    with open(meta, newline="") as f:
        for row in csv.DictReader(f):
            try:
                frames += max(0, os.path.getsize(os.path.join(RECORDINGS, row["file_name"])) - WAV_HEADER) // 2
                takes += 1
            except (OSError, KeyError, TypeError):  # file deleted by hand
                pass
    return takes, frames


def history_path() -> str | None:
    # In the runtime dir, so dictated text doesn't pile up on disk.
    return runtime_file("history.json")


def load_history() -> list[dict]:
    import json
    path = history_path()
    if not path:
        return []
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def add_history(text: str, rewritten: bool = False, typed: bool = False, replaced: bool = False,
                spoken: str | None = None) -> dict | None:
    """Keep the last 20 transcripts for "Recent transcripts" and "Correct last transcript".
    typed: it was typed at the cursor (not just copied), so a correction may erase and retype it;
    rewritten, replaced: the LLM cleanup or a replacement rule changed Whisper's text;
    spoken: Whisper's text, kept when the cleanup changed it (a model may answer instead)."""
    if history_path():
        at = time.time()
        # id stays when a correction changes the text and time, so the take stays linked to it.
        entry = {"time": time.strftime("%H:%M"), "text": text, "rewritten": rewritten,
                 "replaced": replaced, "typed": typed, "at": at, "id": at}
        if spoken:
            entry["spoken"] = spoken
        with file_lock(history_path()):
            save_history((load_history() + [entry])[-20:])
        return entry
    return None


def save_history(items: list[dict]) -> None:
    import json
    if path := history_path():
        atomic_write(path, json.dumps(items))


def same_entry(a: dict, b: dict) -> bool:
    """Whether two history entries are the same take: by id, or for entries from before ids,
    by time and text."""
    if "id" in a or "id" in b:
        return a.get("id") == b.get("id")
    return a.get("at") == b.get("at") and a.get("text") == b.get("text")


def find_history_entry(entry: dict) -> dict | None:
    """The history's current copy of entry (corrected since, perhaps), if it's still there."""
    return next((i for i in load_history() if same_entry(i, entry)), None)


def update_history_entry(entry: dict, **changes: object) -> None:
    """Change one history entry, found again by its id: other takes may have been added since
    it was read."""
    with file_lock(history_path()):
        items = load_history()
        match = next((i for i in items if same_entry(i, entry)), None)
        if match is not None:
            match.update(changes)
            save_history(items)


def retype_path() -> str | None:
    return runtime_file("retype.json")


# Every language Whisper knows, roughly by total speakers (native and second language).
LANGUAGES = {
    "en": "English", "zh": "Chinese", "hi": "Hindi", "es": "Spanish", "fr": "French",
    "ar": "Arabic", "bn": "Bengali", "pt": "Portuguese", "ru": "Russian", "ur": "Urdu",
    "id": "Indonesian", "de": "German", "ja": "Japanese", "mr": "Marathi", "te": "Telugu",
    "tr": "Turkish", "ta": "Tamil", "yue": "Cantonese", "vi": "Vietnamese", "tl": "Tagalog",
    "ko": "Korean", "fa": "Persian", "ha": "Hausa", "sw": "Swahili", "jw": "Javanese",
    "it": "Italian", "pa": "Punjabi", "ms": "Malay", "gu": "Gujarati", "th": "Thai",
    "kn": "Kannada", "am": "Amharic", "yo": "Yoruba", "pl": "Polish", "ml": "Malayalam",
    "uk": "Ukrainian", "my": "Burmese", "su": "Sundanese", "uz": "Uzbek", "ln": "Lingala",
    "ro": "Romanian", "sd": "Sindhi", "nl": "Dutch", "ps": "Pashto", "ne": "Nepali",
    "mg": "Malagasy", "az": "Azerbaijani", "so": "Somali", "si": "Sinhala", "km": "Khmer",
    "as": "Assamese", "el": "Greek", "hu": "Hungarian", "sn": "Shona", "cs": "Czech",
    "sv": "Swedish", "ht": "Haitian Creole", "kk": "Kazakh", "sr": "Serbian", "be": "Belarusian",
    "bg": "Bulgarian", "he": "Hebrew", "tg": "Tajik", "da": "Danish", "fi": "Finnish",
    "sk": "Slovak", "no": "Norwegian", "hr": "Croatian", "ka": "Georgian", "ca": "Catalan",
    "hy": "Armenian", "sq": "Albanian", "lt": "Lithuanian", "tk": "Turkmen", "tt": "Tatar",
    "mn": "Mongolian", "lo": "Lao", "bs": "Bosnian", "gl": "Galician", "sl": "Slovenian",
    "lv": "Latvian", "mk": "Macedonian", "ba": "Bashkir", "et": "Estonian", "bo": "Tibetan",
    "yi": "Yiddish", "eu": "Basque", "cy": "Welsh", "af": "Afrikaans", "nn": "Norwegian Nynorsk",
    "lb": "Luxembourgish", "mt": "Maltese", "is": "Icelandic", "br": "Breton", "oc": "Occitan",
    "mi": "Maori", "fo": "Faroese", "haw": "Hawaiian", "la": "Latin", "sa": "Sanskrit",
}


def toml_value(v):
    import json
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, dict):  # inline table
        return "{ " + ", ".join(f"{toml_value(k)} = {toml_value(x)}" for k, x in v.items()) + " }"
    # JSON escapes characters outside the BMP (emoji) as surrogate pairs, which TOML rejects.
    return json.dumps(v, ensure_ascii=False).replace("\x7f", "\\u007F")


def save_settings(s: dict[str, object]) -> None:
    """Write only the given settings, so unchanged ones keep following the environment. Other
    keys (hand-added; nothing reads them) are left out: some, such as dates or arrays of
    tables, can't be written back here and would make the file unreadable."""
    import dataclasses
    import tomllib

    from tuxwhisper.settings import Settings
    known = {f.name for f in dataclasses.fields(Settings)}
    s = {k: v for k, v in s.items() if k in known}
    os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
    try:
        with open(CONFIG, "rb") as f:
            tomllib.load(f)
    except FileNotFoundError:
        pass
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError):  # keep what can't be read, instead of overwriting it
        os.replace(CONFIG, f"{CONFIG}.unreadable-{time.strftime('%Y%m%d-%H%M%S')}")
    # Through a symlink (a dotfiles repo), the file it points to is replaced, not the link.
    atomic_write(os.path.realpath(CONFIG), "# Written by the settings menu; overrides the ASR_* environment variables.\n"
                 + "".join(f"{k} = {toml_value(v)}\n" for k, v in s.items()))


def update_settings(changes: dict[str, object]) -> None:
    """Save only these settings on top of the current file, so a change made elsewhere in the
    meantime (e.g. a speech model download finishing) isn't overwritten with an old value."""
    if changes:
        with file_lock(CONFIG):
            save_settings({**read_config(), **changes})


def pending_model_path() -> str | None:
    return runtime_file("pending-model")


def pending_model() -> str | None:
    """The speech model being downloaded to switch to, if any."""
    path = pending_model_path()
    if not path:
        return None
    try:
        with open(path) as f:
            return f.read().strip() or None
    except FileNotFoundError:
        return None


def set_pending_model(name: str | None) -> None:
    path = pending_model_path()
    if path:
        with open(path, "w") as f:
            f.write(name or "")


def fix_recording_text(name: str, text: str) -> None:
    """Replace the transcript of recordings/name in metadata.csv."""
    import csv
    import io
    meta = os.path.join(RECORDINGS, "metadata.csv")
    with file_lock(meta):  # F4 appends to the same file
        with open(meta, newline="") as f:
            rows = list(csv.reader(f))
        for row in rows[1:]:
            if row and row[0] == name:
                row[1] = text
        out = io.StringIO()
        csv.writer(out).writerows(rows)
        atomic_write(meta, out.getvalue())


def waiting_path() -> str | None:
    """Touched by a key press that found the daemon down, and by a model switch: the daemon's
    next start says it's ready, so the user needn't guess when to press again."""
    return runtime_file("down")


def cli() -> str:
    """The command to tell a user to type: ./asr in a git clone (the wrapper sets
    TUXWHISPER_CMD), else the installed command."""
    return "./asr" if os.environ.get("TUXWHISPER_CMD", "").endswith("/asr") else APP


def command_path() -> str:
    """How shortcuts, the service and the launcher run TuxWhisper: ./asr in a git clone (the
    wrapper sets TUXWHISPER_CMD), else the `tuxwhisper` command that pip or uv installed."""
    import shutil
    return os.environ.get("TUXWHISPER_CMD") or shutil.which(APP) or os.path.join(OLD_REPO, "asr")
