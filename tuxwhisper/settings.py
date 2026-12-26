"""The settings in use, as one typed value: kept out of store, which every key press imports."""
import os
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields
from typing import Any

from tuxwhisper.store import LANGUAGES, PASTE_KEYS


def server_url(text: str) -> str | None:
    """An http(s) server address as typed ("http://host:11434/"), without the trailing slash;
    None if it isn't one."""
    from urllib.parse import urlsplit
    url = text.strip().rstrip("/")
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises on a port that isn't a number
    except ValueError:
        return None
    return url if parts.scheme in ("http", "https") and parts.hostname and not parts.query else None


def on_this_machine(url: str) -> bool:
    """Whether a server address is this computer, so what's sent to it stays here."""
    import ipaddress
    from urllib.parse import urlsplit
    host = urlsplit(url).hostname or ""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class Settings:
    """The settings in use: environment defaults (ASR_*) overridden by the config file."""
    sounds: bool = True  # beep on start and stop
    # Percent of the system volume, so the beeps never get louder than your other sounds.
    sound_volume: int = 40
    language: str = ""  # e.g. "en"; "" = auto-detect
    # Shift+Insert pastes in browsers, editors and terminals alike, and unlike Ctrl+V it doesn't
    # depend on the keyboard layout (keys are sent by position, so Ctrl+V is Ctrl+K on Dvorak).
    paste_key: str = "shift+insert"
    rewrite_model: str = "llama3.2"
    mode: str = "Clean up"
    asr_model: str = ""  # "" = the engine's default
    # Minutes idle before freeing GPU memory: speech model 0 = never, LLM -1 = never.
    asr_unload_minutes: int = 30
    llm_unload_minutes: int = 30
    mode_models: dict[str, str] = field(default_factory=dict)  # cleanup style -> its own LLM
    # Transcribe takes over 20 s in parts while they're still being recorded, so the text comes
    # sooner after the key's release.
    stream_long_takes: bool = True
    # Type the dictation key's words while you speak, and correct each sentence once it ends.
    # Off by default: it pastes many times a take, and a correction erases with BackSpace,
    # so the cursor has to stay put until the take ends.
    live_typing: bool = False
    # Minutes the mic stays open after a take, so the next one starts recording at once instead
    # of after the 0.1-0.5 s it takes to open; 0 releases it after every take. Audio between
    # takes is dropped as it arrives, but the desktop's mic indicator stays on.
    mic_open_minutes: int = 0
    # Mute what other apps are playing (music, radio, a video) while a take records, and put
    # it back after. Off by default: it would also mute a call you're dictating into.
    mute_others: bool = False
    # The Ollama server for LLM cleanup. Another machine's address sends it your transcripts.
    ollama_url: str = "http://localhost:11434"

    @classmethod
    def from_config(cls, raw: Mapping[str, Any], env: Mapping[str, str] = os.environ) -> "Settings":
        """The config file's raw values over the environment's, each checked: a bad or
        wrong-typed value (e.g. from a hand-edited file) falls back to its default."""
        default = cls.defaults()
        def flag(name, key):  # "0" turns a setting off, anything else on
            return env[name] != "0" if name in env else default[key]
        s = {**default, "sounds": flag("ASR_SOUNDS", "sounds"),
             "sound_volume": env.get("ASR_SOUND_VOLUME", default["sound_volume"]),
             "language": env.get("ASR_LANGUAGE") or default["language"],
             "paste_key": env.get("ASR_PASTE_KEY", default["paste_key"]),
             "rewrite_model": env.get("ASR_REWRITE_MODEL", default["rewrite_model"]),
             "asr_model": env.get("ASR_MODEL", default["asr_model"]),
             "stream_long_takes": flag("ASR_STREAM", "stream_long_takes"),
             "ollama_url": env.get("OLLAMA_URL", default["ollama_url"])}
        s.update({k: v for k, v in raw.items() if k in s and cls._fits(k, v)})
        try:
            s["sound_volume"] = min(max(int(s["sound_volume"]), 0), 100)
        except (TypeError, ValueError):
            s["sound_volume"] = default["sound_volume"]
        if s["paste_key"] not in PASTE_KEYS:
            s["paste_key"] = default["paste_key"]
        s["mode_models"] = {k: v for k, v in s["mode_models"].items() if isinstance(v, str)}
        for key, low in (("asr_unload_minutes", 0), ("llm_unload_minutes", -1)):
            if not isinstance(s[key], int) or isinstance(s[key], bool) or s[key] < low:
                s[key] = default[key]
        s["mic_open_minutes"] = max(s["mic_open_minutes"], 0)
        for key in ("stream_long_takes", "live_typing"):
            if not isinstance(s[key], bool):
                s[key] = default[key]
        if s["language"] not in LANGUAGES:  # also catches a wrong type from a hand-edited config
            s["language"] = default["language"]
        s["ollama_url"] = server_url(s["ollama_url"]) or default["ollama_url"]
        return cls(**s)

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        """Each setting's default, from the fields above: the one place they're written."""
        return {f.name: f.default if f.default_factory is MISSING else f.default_factory() for f in fields(cls)}

    @classmethod
    def _fits(cls, name: str, value: Any) -> bool:
        """Whether a config value has its setting's type (a bool isn't an int here)."""
        kind: Any = cls.__dataclass_fields__[name].type
        if kind is int:
            return isinstance(value, int) and not isinstance(value, bool)
        return isinstance(value, dict if kind == dict[str, str] else kind)
