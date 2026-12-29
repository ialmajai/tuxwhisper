"""The settings menu and its dialogs: the settings, keys, speech model picker and recent transcripts."""
import dataclasses
import html
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable

from tuxwhisper import correct, desktop, engine, llm, model_switch, store
from tuxwhisper.settings import on_this_machine, server_url


def keys_menu():
    """Change the key for each action; GNOME applies it immediately."""
    def esc(text):  # zenity reads --text as Pango markup
        return html.escape(text, quote=False)
    while True:
        shortcuts = desktop.gnome_shortcuts()
        if shortcuts is None:
            desktop.zenity("--info", "--title=Keys", "--text=On this desktop, keys are set in its own shortcut "
                   f"settings. See {store.DOCS}other-desktops.md for each desktop.")
            return
        ours = {cmd: desktop.our_shortcut(shortcuts, cmd) for cmd in desktop.KEY_ACTIONS}
        keys = {cmd: desktop.key_label(found[1]) if found else None for cmd, found in ours.items()}
        rows = [x for cmd, label in desktop.KEY_ACTIONS.items() for x in (cmd, label, keys[cmd] or "not bound")]
        cmd = desktop.zenity("--list", "--title=Keys", *desktop.fit(("Action", "Key"), zip(rows[1::3], rows[2::3])),
                     "--text=Pick an action to change its key.", "--column=cmd", "--column=Action",
                     "--column=Key", "--hide-column=1", "--print-column=1",
                     "--ok-label=Change", "--cancel-label=Back", *rows)
        if not cmd:
            return
        cmd = cmd.split("|")[0]
        found = ours[cmd]
        path = found[0] if found else None
        picked = desktop.pick(f"Key: {desktop.KEY_ACTIONS[cmd]}", [*desktop.KEY_SUGGESTIONS, "Other…"], keys[cmd])
        if picked == "Other…":
            picked = desktop.zenity("--entry", f"--title=Key: {desktop.KEY_ACTIONS[cmd]}",
                            "--text=Type a key or combination, e.g. F6, Ctrl+Alt+D or Super+Space:")
        if not picked:
            continue
        binding = desktop.parse_key(picked)
        if not binding:
            desktop.zenity("--error", "--title=Keys", f"--text={esc(picked)} isn't a key TuxWhisper can use. "
                   "Try a function key (F1–F24) or a combination with Ctrl, Alt, Shift or Super.")
            continue
        other = next((c for p, (b, c) in shortcuts.items() if b == binding and p != path), None)
        if other is not None and desktop.zenity(
                "--question", "--title=Keys",
                f"--text={esc(desktop.key_label(binding))} already runs:\n{esc(other)}\n\nUse it anyway?") is None:
            continue
        desktop.set_shortcut(cmd, binding, path, list(shortcuts))


def with_service_env():
    """Re-run with the daemon's Environment= lines, so the menu shows the daemon's defaults."""
    if os.environ.get("TUXWHISPER_SERVICE_ENV"):
        return
    try:
        r = subprocess.run(["systemctl", "--user", "show", store.APP, "-p", "Environment", "--value"],
                           capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):  # no systemd, or it can't run: use our own environment
        return
    env = dict(os.environ, TUXWHISPER_SERVICE_ENV="1")
    for item in shlex.split(r.stdout):
        name, eq, value = item.partition("=")
        if eq:
            env[name] = value
    os.execve(sys.executable, [sys.executable, "-P", "-m", store.APP, "settings"], env)


def pick_asr_model(current):
    """Choose the speech model. A downloaded one is used at once; a new one downloads in the
    background while dictation carries on with the current model."""
    current = current or engine.short_name(engine.default_asr_model())
    pending = store.pending_model()
    def state(n):
        return "downloading" if n == pending else "downloaded" if engine.model_downloaded(n) else ""
    # The current model first, as in desktop.pick.
    models = sorted(engine.asr_models(), key=lambda m: m[0] != current)
    rows = [("✓" if n == current else "", n, size, state(n), about) for n, about, size in models]
    headers = ("Current", "Model", "Size", "Status", "About")
    name = desktop.zenity("--list", "--title=Speech model", *desktop.fit(headers, rows),
                    "--text=The model that turns your speech into text. Bigger is more accurate but slower.",
                    *[f"--column={h}" for h in headers], "--print-column=2", "--ok-label=Select",
                    *[x for row in rows for x in row])
    if not name or name in (current, pending):
        return
    if not confirm_language(name, store.settings().language, "Speech model"):
        return
    if engine.model_downloaded(name):
        store.set_pending_model(None)  # a download in progress finishes, but won't switch away from this
        restarted = model_switch.switch_asr_model(name)
        desktop.zenity("--info", "--title=Speech model", f"--text=Switching to {name}. "
               + ("Dictation is back in about 15 seconds." if restarted
                  else "It's used from the next start of TuxWhisper."))
        return
    model_switch.start_download(name)
    desktop.zenity("--info", "--title=Speech model", f"--text=Downloading {name} in the background. Keep "
           f"dictating with {current}; TuxWhisper switches to {name} when the download is done.")


# The rows a new group of settings starts at, in the main menu and in More settings.
GROUP_STARTS = ("language", "mode", "more")
MORE_GROUP_STARTS = ("rewrite_model", "paste_key")
SEPARATOR = "—"  # a yad row whose Setting column is this is drawn as a line between groups
QUIT = "Quit TuxWhisper"  # the menu's third button, returned by menu_choice as the key "quit"


def menu_choice(rows, more=False):
    """Show the settings list (rows: (key, setting, value, help)) and return the picked key,
    "quit" for the Quit TuxWhisper button, or None, with each row's help in a column of its own.
    more: the More settings list, which has a Back button instead of Close and Quit."""
    text = "--text=Pick a row to change it. Most changes apply to your next dictation."
    title = "--title=More settings" if more else "--title=TuxWhisper Settings"
    groups = MORE_GROUP_STARTS if more else GROUP_STARTS
    if desktop.have_yad():
        # The logo by the heading, and the groups of rows parted by lines. No hidden key column here, so rows are told apart by their names.
        # Cells are Pango markup: setting names in bold, "(default)" dimmed.
        by_name = {f"<b>{html.escape(name)}</b>": key for key, name, _, _ in rows}
        shown = []
        for key, name, value, help_ in rows:
            if key in groups:
                shown.append((SEPARATOR, "", ""))
            value = html.escape(value).replace(" (default)", ' <span alpha="55%">(default)</span>')
            shown.append((f"<b>{html.escape(name)}</b>", value, html.escape(help_)))
        buttons = ["--button=Back:1"] if more else [f"--button={QUIT}:2", "--button=Close:1"]
        cmd = ["yad", *desktop.YAD_APP, "--list", title,
               *desktop.fit(("Setting", "Value", "What it does"), [r[1:] for r in rows]),
               "--center", f"--image={desktop.LOGO}", text,
               "--column=Setting", "--column=Value", "--column=What it does",
               "--print-column=1", "--sep-column=1", f"--sep-value={SEPARATOR}",
               "--no-click", "--expand-column=3",  # headers don't re-sort the groups
               *buttons, "--button=Select:0", "--", *[x for row in shown for x in row]]
        r = desktop.run_dialog(cmd)
        if r.returncode == 2:
            return "quit"
        if r.returncode in desktop.DIALOG_CANCELLED:
            return None
        if r.returncode != 0:  # not Close: say so (the caller does) rather than vanish
            raise desktop.dialog_failed(cmd, r)
        return by_name.get(r.stdout.strip().split("|")[0])
    buttons = ["--cancel-label=Back"] if more else ["--cancel-label=Close", f"--extra-button={QUIT}"]
    choice = desktop.zenity("--list", title,
                    *desktop.fit(("Setting", "Value", "What it does"), [row[1:] for row in rows]), text,
                    "--column=key", "--column=Setting", "--column=Value", "--column=What it does",
                    "--hide-column=1", "--print-column=1", "--ok-label=Select", *buttons,
                    *[x for row in rows for x in row])
    if choice == QUIT:
        return "quit"
    return choice.split("|")[0] if choice else None


def quit_daemon():
    """Stop the daemon until the dictation key or the next login starts it again. The menu
    closes with it: its rows are about a running TuxWhisper."""
    if desktop.zenity("--question", "--title=Quit TuxWhisper",
                      "--text=Stop TuxWhisper? Dictation stops until you press the dictation key "
                      "or log in again.", "--ok-label=Quit", "--cancel-label=Cancel") is None:
        return False
    try:
        stopped = subprocess.run(["systemctl", "--user", "stop", store.APP], capture_output=True).returncode == 0
    except OSError:  # no systemd (or it can't run): the daemon was started some other way
        stopped = False
    if not stopped:
        desktop.notify("Couldn't stop TuxWhisper", level="error",
                       body="It isn't running as a service here; stop the `tuxwhisper serve` process instead.")
        return False
    desktop.notify("TuxWhisper stopped", body="The dictation key, or your next login, starts it again.")
    return True


def unload_label(minutes, never):
    """Menu wording for an idle-unload setting; never is the value that means "keep loaded"."""
    if minutes == never or minutes < 0:
        return "always loaded"
    return "unload right after use" if minutes == 0 else f"unload after {minutes} min idle"


# The paste keys as people write them; the settings file keeps store.PASTE_KEYS' names.
PASTE_LABELS = {"shift+insert": "Shift+Insert", "ctrl+v": "Ctrl+V", "ctrl+shift+v": "Ctrl+Shift+V"}


def keys_summary():
    shortcuts = desktop.gnome_shortcuts()
    if shortcuts is None:
        return "set in your desktop"
    keys = [desktop.key_label(ours[1]) if (ours := desktop.our_shortcut(shortcuts, cmd)) else "–" for cmd in desktop.KEY_ACTIONS]
    return ", ".join(keys)


@dataclasses.dataclass
class Setting:
    """One row of the settings menu. edit asks for a new value and returns the settings to save,
    or None when there's nothing to save (cancelled, or an action such as a dialog of its own);
    after runs once they're saved."""
    key: str  # a config.toml key, whose row says "(default)" until it's set; else just an ID
    label: str  # {mode} is the current cleanup style
    value: Callable[[store.Settings], str]
    edit: Callable[[store.Settings], dict | None]
    help: str
    after: Callable[[], None] | None = None


def confirm_language(model: str, language: str, title: str) -> bool:
    """Whether to go on with model and language together when the model doesn't understand the
    language: asks, as the speech would come out wrong. True otherwise."""
    known = engine.model_languages(model)
    if known is None or not language or language in known:
        return True
    name = store.LANGUAGES.get(language, language)
    only = "English" if len(known) == 1 else f"{len(known)} European languages"
    return desktop.zenity("--question", f"--title={title}",
                          f"--text={engine.short_name(model)} understands {only} only, so {name} speech "
                          f"would come out wrong.\n\nUse them together anyway?") is not None


def edit_language(s):
    names = {"auto-detect": "", **{f"{n} ({c})": c for c, n in store.LANGUAGES.items()}}
    current = next((n for n, c in names.items() if c == s.language), "auto-detect")
    picked = desktop.pick("Language", list(names), current)
    if not picked or not confirm_language(s.asr_model or engine.default_asr_model(), names[picked], "Language"):
        return None
    return {"language": names[picked]}


def edit_paste_key(s):
    labels = {PASTE_LABELS[k]: k for k in store.PASTE_KEYS}
    picked = desktop.pick("Paste key", list(labels), PASTE_LABELS[s.paste_key])
    return {"paste_key": labels[picked]} if picked else None


def edit_unload(key, title, never):
    """An idle-unload setting's editor; never is the value that means "keep loaded"."""
    options = [-1, 5, 10, 30, 60] if never == 0 else [0, 5, 10, 30, 60, -1]
    def edit(s):
        labels = {unload_label(m, never): m for m in options}
        picked = desktop.pick(title, list(labels), unload_label(getattr(s, key), never))
        return {key: max(labels[picked], never)} if picked else None  # "always loaded" is stored as never
    return edit


def mic_label(minutes):
    return f"open for {minutes} min after a take" if minutes else "released after each take"


MIC_OPEN_MAX = 24 * 60  # minutes; longer, and the mic would simply never be released


def edit_mic_open(s):
    """Pick how long the mic stays open after a take, or type any number of minutes."""
    labels = {mic_label(m): m for m in sorted({0, 5, 10, 30, 60, s.mic_open_minutes})}
    picked = desktop.pick("Microphone", [*labels, "Other…"], mic_label(s.mic_open_minutes))
    if picked != "Other…":
        return {"mic_open_minutes": labels[picked]} if picked else None
    typed = desktop.zenity("--entry", "--title=Microphone", f"--entry-text={s.mic_open_minutes or 30}",
                           f"--text=Minutes the mic stays open after a take (1 to {MIC_OPEN_MAX}; 0 releases it at once):")
    if typed is None:
        return None
    try:
        minutes = int(typed.strip())
    except ValueError:
        minutes = -1
    if not 0 <= minutes <= MIC_OPEN_MAX:
        desktop.zenity("--error", "--title=Microphone",
                       f"--text=Type a whole number of minutes, from 0 to {MIC_OPEN_MAX}.")
        return None
    return {"mic_open_minutes": minutes}


def edit_sound_volume(s):
    picked = desktop.zenity("--scale", "--title=Sound volume", "--min-value=0", "--max-value=100",
                            "--step=5", f"--value={s.sound_volume}", "--text=Percent of your system volume:")
    return {"sound_volume": int(picked)} if picked else None


def edit_mode(s):
    picked = desktop.pick("Cleanup style", list(llm.modes()), llm.current_mode())
    return {"mode": picked} if picked else None


def ollama_models():
    """The installed Ollama models, so cleanup can't be pointed at one that doesn't exist; None
    (after saying why) when there are none to offer."""
    try:
        models = sorted(m["name"] for m in llm.ollama("/api/tags", timeout=3)["models"])
    except (OSError, ValueError, KeyError):
        desktop.zenity("--error", "--title=Cleanup model",
                       f"--text=Can't reach Ollama at {llm.ollama_url()}. Start it, or check "
                       "More settings → Ollama address, and try again.")
        return None
    if not models:
        desktop.zenity("--info", "--title=Cleanup model",
                       "--text=No Ollama models installed. Install one with: ollama pull llama3.2")
        return None
    return models


def edit_ollama_url(s):
    """Type the Ollama server's address; asks first when it's another machine, which would
    then receive every cleanup take's transcript."""
    typed = desktop.zenity("--entry", "--title=Ollama address", f"--entry-text={s.ollama_url}",
                           "--text=The Ollama server used for LLM cleanup, e.g. http://localhost:11434:")
    if typed is None:
        return None
    url = server_url(typed)
    if url is None:
        desktop.zenity("--error", "--title=Ollama address",
                       "--text=Type an address starting with http:// or https://, e.g. http://localhost:11434.")
        return None
    if not on_this_machine(url) and desktop.zenity(
            "--question", "--title=Ollama address",
            f"--text={html.escape(url, quote=False)} isn't this computer. The transcript of every cleanup "
            "take will be sent to it, unencrypted unless it uses https.\n\nUse it anyway?") is None:
        return None
    return {"ollama_url": url}


def edit_rewrite_model(s):
    models = ollama_models()
    if not models:
        return None
    picked = desktop.pick("Cleanup model", models, llm.with_tag(s.rewrite_model))
    return {"rewrite_model": picked} if picked else None


def edit_mode_model(s):
    models = ollama_models()
    if not models:
        return None
    mode, same = llm.current_mode(), "same as cleanup model"
    picked = desktop.pick(f"Model for {mode}", [same, *models], s.mode_models.get(mode, same))
    if not picked:
        return None
    mode_models = {k: v for k, v in s.mode_models.items() if k != mode}
    if picked != same:
        mode_models[mode] = picked
    return {"mode_models": mode_models}


def show_history(s):
    """Recent transcripts: pick one to copy it again. Saves nothing."""
    items = store.load_history()[::-1]  # newest first
    if not items:
        desktop.zenity("--info", "--title=Recent transcripts", "--text=Nothing dictated this session yet.")
        return
    shown = []  # (time, text): each transcript, then the words its LLM cleanup changed
    for h in items:
        shown.append((h["time"], h["text"]))
        if h.get("spoken"):
            shown.append((f'{h["time"]} as spoken', h["spoken"]))
    rows = [x for i, (at, text) in enumerate(shown)
            for x in (str(i), at, text.replace("\n", " ⏎ ")[:90])]
    picked = desktop.zenity("--list", "--title=Recent transcripts", *desktop.fit(("Time", "Text"), zip(rows[1::3], rows[2::3])),
                    "--text=Pick one to copy it to the clipboard.",
                    "--column=i", "--column=Time", "--column=Text",
                    "--hide-column=1", "--print-column=1", "--ok-label=Copy", *rows)
    if picked:
        if desktop.clipboard_set(shown[int(picked.split("|")[0])][1]):
            desktop.notify("Copied", body="Paste it with Ctrl+V.")
        else:
            desktop.notify("Couldn't copy it", level="error", body="Is xclip or wl-clipboard installed?")


def switch(key):
    """An on/off setting's editor: it turns it the other way."""
    return lambda s: {key: not getattr(s, key)}


def on_off(key):
    return lambda s: "On" if getattr(s, key) else "Off"


def live_typing_label(s):
    """On or Off, saying so when it's on with Parakeet, which can't do it."""
    return "On (not with this model)" if s.live_typing and s.asr_model == engine.PARAKEET else on_off("live_typing")(s)


def action(fn):
    """A row that runs fn (a dialog of its own) and saves nothing here."""
    def run(s):
        fn()
    return run


def edit_file(path, title, header):
    return action(lambda: desktop.edit_list(path, title, header))


# The rows most people use, in groups: past transcripts, speech, then cleanup, keys and sounds.
SETTINGS = [
    Setting("correct", "Correct last transcript", lambda s: "Fix…", action(lambda: correct.correct_last_once()),
            "Fix the last transcript; TuxWhisper offers to remember the fix for next time"),
    Setting("history", "Recent transcripts", lambda s: f"{len(store.load_history())} this session", show_history,
            "Your last 20 transcripts; pick one to copy it again"),
    Setting("language", "Language", lambda s: store.LANGUAGES.get(s.language, "auto-detect"), edit_language,
            "The language you speak; fixed avoids misdetection on short clips"),
    Setting("asr_model", "Speech model", lambda s: s.asr_model or engine.short_name(engine.default_asr_model()),
            lambda s: pick_asr_model(s.asr_model),  # returns None: it saves and restarts itself
            "The Whisper model (bigger is more accurate, smaller is faster), or Parakeet"),
    Setting("vocab", "Vocabulary", lambda s: "Edit…", edit_file(store.VOCAB, "Vocabulary", store.VOCAB_HEADER),
            "Names and jargon Whisper should spell right (English)"),
    Setting("replacements", "Replacements", lambda s: "Edit…",
            edit_file(store.REPLACEMENTS, "Replacements", store.REPLACEMENTS_HEADER),
            'Spoken words to replace, e.g. "new line" with a line break'),
    Setting("mode", "Cleanup style", lambda s: llm.current_mode(), edit_mode,
            "What LLM cleanup does: clean up, fix grammar, email, bullet points…"),
    Setting("keys", "Keys", lambda s: keys_summary(), action(lambda: keys_menu()),
            "The keys for dictation, cleanup, saving, correcting and this menu"),
    Setting("sounds", "Sounds", on_off("sounds"), switch("sounds"),
            "Beep when recording starts and stops"),
    Setting("more", "More settings", lambda s: "Open…", action(lambda: settings_list(MORE_SETTINGS, more=True)),
            "Memory use, the microphone, typing as you speak, cleanup models and Ollama, the paste key and sound volume"),
]
# The rest, behind More settings: memory and the mic, LLM cleanup, then pasting and sound.
MORE_SETTINGS: list[Setting] = [
    Setting("asr_unload_minutes", "Speech model in memory", lambda s: unload_label(s.asr_unload_minutes, 0),
            edit_unload("asr_unload_minutes", "Speech model in memory", 0),
            "Free GPU memory when you haven't dictated for a while; reloads in under a second"),
    Setting("llm_unload_minutes", "LLM in memory", lambda s: unload_label(s.llm_unload_minutes, -1),
            edit_unload("llm_unload_minutes", "LLM in memory", -1),
            "Free the cleanup model's GPU memory after a while; reloading takes a few seconds"),
    Setting("mic_open_minutes", "Microphone", lambda s: mic_label(s.mic_open_minutes), edit_mic_open,
            "Kept open, recording starts at once (the mic indicator stays on; nothing is recorded)"),
    Setting("live_typing", "Type as you speak", live_typing_label, switch("live_typing"),
            "Type words while you talk and correct each sentence as it ends; keep the cursor put (NVIDIA)"),
    Setting("rewrite_model", "Cleanup model", lambda s: s.rewrite_model, edit_rewrite_model,
            "The Ollama model used for LLM cleanup"),
    Setting("mode_model", "Model for {mode}", lambda s: s.mode_models.get(llm.current_mode(), "same as cleanup model"),
            edit_mode_model, "A different LLM model for this cleanup style only"),
    Setting("modes", "Custom cleanup styles", lambda s: "Edit…",
            edit_file(store.MODES_FILE, "Custom cleanup styles",
                      "# One cleanup style per line: Name => instruction for the LLM, e.g.\n"
                      "# Tweet => Rewrite as a tweet under 280 characters.\n"),
            "Your own cleanup styles, as Name => instruction"),
    Setting("ollama_url", "Ollama address", lambda s: s.ollama_url, edit_ollama_url,
            "The Ollama server for LLM cleanup; another machine receives your cleanup takes"),
    Setting("paste_key", "Paste key", lambda s: PASTE_LABELS[s.paste_key], edit_paste_key,
            "Key used to paste; try Ctrl+V if an app doesn't paste"),
    Setting("sound_volume", "Sound volume", lambda s: f"{s.sound_volume}%", edit_sound_volume,
            "How loud the beeps are", after=lambda: desktop.sound("device-added")),  # a preview
    Setting("mute_others", "Other sounds while recording", lambda s: "Muted" if s.mute_others else "Left playing",
            switch("mute_others"),
            "Mute music, radio or a video while you dictate; back on after. Also mutes a call."),
]


def settings_menu():
    if not (desktop.have_yad() or shutil.which("zenity")):
        desktop.notify("The settings menu needs yad or zenity", level="error",
                       body="Install one, e.g. sudo apt install yad")
        sys.exit("The settings menu needs yad or zenity (e.g. sudo apt install yad).")
    settings_list(SETTINGS)


def settings_list(settings, more=False):
    """Show settings (the main menu, or More settings) until it's closed, editing each pick."""
    fields = {f.name for f in dataclasses.fields(store.Settings)}
    while True:
        s, cfg, mode = store.settings(), store.read_config(), llm.current_mode()
        # The menu can't see the service's environment, so unchanged settings say so.
        rows = [(row.key, row.label.replace("{mode}", mode),
                 row.value(s) + (" (default)" if row.key in fields and row.key not in cfg else ""), row.help)
                for row in settings]
        choice = menu_choice(rows, more)
        if not choice:
            return
        if choice == "quit":
            if quit_daemon():
                return
            continue
        row = next(r for r in settings if r.key == choice)
        changes = row.edit(s)
        if changes is not None:
            store.update_settings(changes)
            if row.after:
                row.after()
