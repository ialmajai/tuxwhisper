"""Speech models: faster-whisper, whisper.cpp or Parakeet, loading them and fitting them in GPU memory."""
import contextlib
import hashlib
import importlib.util
import logging
import os
import shutil
import subprocess
import threading
import time
import types
import urllib.request
from collections.abc import Iterable
from typing import Any, Protocol

from tuxwhisper import desktop, store
from tuxwhisper.desktop import Notice
from tuxwhisper.guards import (
    MADE_UP_RATE,
    MIN_SOUND,
    guessed,
    plausible,
    sound_seconds,
    stock_phrase,
)

log = logging.getLogger(__name__)

DEVICE = os.environ.get("ASR_DEVICE", "cuda")  # "cuda", "vulkan" (AMD/Intel GPUs) or "cpu"
GPU_MODEL = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
CPU_MODEL = "small"  # large models are too slow for live dictation on most CPUs
VULKAN_MODEL = "large-v3-turbo"  # whisper.cpp's name for the same model
PARAKEET = "parakeet-v3"  # NVIDIA's Parakeet TDT 0.6b v3, not a Whisper model: see the Parakeet class
# Speech models offered in the settings menu: name, what it's good for, download size. Both
# Whisper engines download them by these names; the distil model exists only for faster-whisper.
ASR_MODELS = [
    ("large-v3-turbo", "Best balance of speed and accuracy (GPU default)", "1.6 GB"),
    ("large-v3", "Most accurate, about twice as slow; needs about 4 GB of GPU memory", "3.1 GB"),
    ("distil-large-v3.5", "English only: fast and accurate", "1.5 GB"),
    ("medium", "Good accuracy, lighter", "1.5 GB"),
    ("small", "Fast; the CPU default", "0.5 GB"),
    ("base", "Very fast, less accurate", "0.15 GB"),
    ("tiny", "Fastest, least accurate", "0.08 GB"),
    (PARAKEET, "Runs on the CPU, faster than Whisper there; 25 European languages, ignores your vocabulary", "0.7 GB"),
]
# Where faster-whisper downloads each menu model from, to check the cache without importing it.
ASR_REPOS = {
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "distil-large-v3.5": "distil-whisper/distil-large-v3.5-ct2",
    **{n: f"Systran/faster-whisper-{n}" for n in ("large-v3", "medium", "small", "base", "tiny")},
}
PARAKEET_REPO = "istupakov/parakeet-tdt-0.6b-v3-onnx"
PARAKEET_FILES = ["config.json", "vocab.txt", "encoder-model.int8.onnx", "decoder_joint-model.int8.onnx"]
PARAKEET_LANGUAGES = frozenset({"bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv",
                                "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk"})
# Silero voice activity detection for whisper.cpp; faster-whisper ships its own copy.
VAD_MODEL_URL = "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin"
VAD_MODEL_SHA256 = "29940d98d42b91fbd05ce489f3ecf7c72f0a42f027e4875919a28fb4c04ea2cf"
# Whisper imitates the style of its prompt. large-v3-turbo often drops capitals and
# punctuation on casual speech; a punctuated prompt brings them back. Set to "" to disable.
PROMPT = os.environ.get("ASR_PROMPT", "Hello. This is a sentence, with punctuation and capitals.") or None


class SpeechModel(Protocol):
    """What dictation needs from a speech engine. Segments have .text; info has .language,
    which is "" when the engine can't tell."""

    # Whether segments carry .words with .word, .start and .end (seconds) when asked for them,
    # which transcribing long takes in parts while they're recorded needs.
    word_timestamps: bool
    # Whether vad_filter=False really turns the voice filter off, which retrying a whispered
    # take needs; otherwise the retry would only run the same transcription again.
    vad_optional: bool
    # Whether it reads prompt and hotwords. If so, it may say the style prompt back, and a wrong
    # guess of the language (the prompt is English) needs another run; otherwise neither can happen.
    takes_prompt: bool
    # Whether it runs on the CPU: it then holds no GPU memory to free, and is too slow for
    # typing a take while it's spoken.
    on_cpu: bool

    def transcribe(self, audio: Any, *, language: str | None = None, prompt: str | None = None,
                   hotwords: str | None = None, vad_filter: bool = True,
                   word_timestamps: bool = False, fallback: bool = True) -> tuple[Iterable[Any], Any]:
        """fallback: decode again, sampling, when the text looks wrong (repeats itself, or is
        unlikely), as Whisper does; each try can take as long as the first, or longer."""
        ...

    def detect_language(self, audio: Any) -> tuple[str, float]: ...

    def loaded(self) -> bool: ...

    def load(self) -> None: ...

    def unload(self, to_cpu: bool = True) -> None:
        """Free its GPU memory; to_cpu parks it in RAM for a quick reload, where the engine can."""


class FasterWhisperModel:
    """faster-whisper (CTranslate2) on an NVIDIA GPU or the CPU."""
    word_timestamps = True
    vad_optional = True
    takes_prompt = True

    def __init__(self, name: str, device: str | None = None):
        from faster_whisper import WhisperModel
        self.on_cpu = (device or DEVICE) == "cpu"
        # A model already on disk is loaded without asking huggingface.co for its latest
        # revision, which it otherwise does at every load: offline once it's downloaded.
        self.model = WhisperModel(name, device="cpu" if self.on_cpu else "cuda",
                                  compute_type="int8" if self.on_cpu else "float16",
                                  local_files_only=model_downloaded(name))

    def transcribe(self, audio, *, language=None, prompt=None, hotwords=None, vad_filter=True,
                   word_timestamps=False, fallback=True):
        return self.model.transcribe(audio, language=language, beam_size=1, vad_filter=vad_filter,
                                     initial_prompt=prompt, hotwords=hotwords, word_timestamps=word_timestamps,
                                     **({} if fallback else {"temperature": 0.0}))

    def detect_language(self, audio):
        return self.model.detect_language(audio, vad_filter=True)

    def loaded(self):
        return self.model.model.model_is_loaded

    def load(self):
        self.model.model.load_model()

    def unload(self, to_cpu=True):
        if not self.on_cpu:  # a CPU model has no GPU memory to free
            self.model.model.unload_model(to_cpu=to_cpu)


class WhisperCpp:
    """whisper.cpp on a Vulkan GPU (AMD, Intel or NVIDIA)."""
    word_timestamps = False  # pywhispercpp's segments have none: long takes are transcribed whole
    vad_optional = False  # it always runs its voice filter (see transcribe)
    takes_prompt = True
    on_cpu = False
    model: Any  # pywhispercpp's Model; None while unloaded

    def __init__(self, name: str):
        from pywhispercpp.constants import MODELS_DIR
        from pywhispercpp.utils import redirect_stderr
        self.name = name
        self.quiet: Any = lambda: redirect_stderr(to=None)  # whisper.cpp logs every call to stderr
        self.load()
        # Without VAD, silence comes out as "." or invented phrases, which would be pasted.
        self.vad_model = os.path.join(MODELS_DIR, os.path.basename(VAD_MODEL_URL))
        if not os.path.exists(self.vad_model):
            download_verified(VAD_MODEL_URL, self.vad_model, VAD_MODEL_SHA256)

    def load(self):
        from pywhispercpp.model import Model
        download_ggml(self.name)  # not pywhispercpp's download, which can keep a broken file
        self.model = Model(self.name, print_progress=False, print_realtime=False,
                           redirect_whispercpp_logs_to=None)

    def loaded(self):
        return self.model is not None

    def unload(self, to_cpu=True):  # whisper.cpp can't park a model in RAM, so it reloads from disk later
        self.model = None

    def detect_language(self, audio):
        with self.quiet():
            return self.model.auto_detect_language(audio)[0]

    def transcribe(self, audio, *, language=None, prompt=None, hotwords=None, vad_filter=True,
                   word_timestamps=False, fallback=True):
        # whisper.cpp always runs its voice filter (vad_filter is accepted for the shared call):
        # without it, silence comes out as "." or invented phrases.
        # whisper.cpp has no hotwords; the vocabulary joins the prompt instead.
        prompt = " ".join(p for p in (prompt, hotwords) if p)
        params: dict[str, Any] = {"vad": True, "vad_model_path": self.vad_model}
        if prompt:
            params["initial_prompt"] = prompt
        with self.quiet():
            # Detected here so the caller gets it like faster-whisper's info.language.
            language = language or self.model.auto_detect_language(audio)[0][0]
            params["language"] = language
            return self.model.transcribe(audio, **params), types.SimpleNamespace(language=language)


class Parakeet:
    """NVIDIA's Parakeet (ONNX Runtime, 8-bit) on the CPU, whatever DEVICE says: about six times
    as fast as Whisper small there. It takes no prompt, so the vocabulary has no effect, and it
    finds the language by itself without saying which."""
    # It could give them, but long takes come out better whole: hearing the overlap between two
    # passes again, it spells names differently and they'd be typed twice ("Al Magi AlMaji").
    # Whole costs about 2 s a minute of speech.
    word_timestamps = False
    vad_optional = False  # it has no voice filter: silence and noise come out as no text
    takes_prompt = False
    on_cpu = True
    # Longest part transcribed at once, in seconds. Its memory grows with the square of the
    # length: 1.7 GB for 1 minute, 10 GB for 6, and 10 minutes fail.
    PART = 30

    def __init__(self):
        import onnx_asr
        # From the folder on disk: given only a name, it asks huggingface.co at every load.
        self.model: Any = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", fetch_parakeet(), quantization="int8",
                                              providers=["CPUExecutionProvider"])

    def transcribe(self, audio, *, language=None, prompt=None, hotwords=None, vad_filter=True,
                   word_timestamps=False, fallback=True):
        segments, start = [], 0
        for end in [*self.cuts(audio), len(audio)]:
            segments.append(types.SimpleNamespace(text=self.model.recognize(audio[start:end], sample_rate=store.RATE)))
            start = end
        return segments, types.SimpleNamespace(language=language or "")

    def cuts(self, audio) -> list[int]:
        """Where to split audio into parts of at most PART seconds: at the quietest 0.1 s in the
        second half of each, so as not to cut a word."""
        import numpy as np
        part, frame, cuts, start = self.PART * store.RATE, store.RATE // 10, [], 0
        while len(audio) - start > part:
            half = start + part // 2
            level = (audio[half:start + part].reshape(-1, frame) ** 2).mean(axis=1)
            start = half + int(np.argmin(level)) * frame + frame // 2
            cuts.append(start)
        return cuts

    def detect_language(self, audio):
        return "", 0.0

    def loaded(self):
        return True

    def load(self):
        pass

    def unload(self, to_cpu=True):
        pass  # no GPU memory to free


def fetch_parakeet() -> str:
    """Parakeet's folder on disk, downloaded unless it's there."""
    from huggingface_hub import snapshot_download
    return snapshot_download(PARAKEET_REPO, allow_patterns=PARAKEET_FILES, local_files_only=model_downloaded(PARAKEET))


class DownloadError(OSError):
    """A download that came out wrong: cut off, or not matching its checksum."""


def download_failed(e: BaseException) -> bool:
    """Whether e is a failed download (no network, a server error, a bad file), not a GPU or
    library problem, which also show up as OSErrors (e.g. a CUDA library that won't load)."""
    import urllib.error
    kinds: list[type] = [DownloadError, urllib.error.URLError, TimeoutError]
    # huggingface_hub has used requests, then httpx, then httpx2; a cut-off download raises the
    # client's own error, unwrapped.
    for module, name in [("requests", "RequestException"), ("httpx", "TransportError"),
                         ("httpx2", "TransportError"), ("huggingface_hub.errors", "LocalEntryNotFoundError")]:
        with contextlib.suppress(ImportError, AttributeError):
            kinds.append(getattr(importlib.import_module(module), name))
    # hub's size check on a finished download; hf_xet (the default for large files) raises a
    # bare RuntimeError naming its storage client when that can't be reached.
    return isinstance(e, tuple(kinds)) or str(e).startswith("Consistency check failed") or (
        isinstance(e, RuntimeError) and "CAS Client Error" in str(e))


def download_ggml(name: str) -> None:
    """Fetch whisper.cpp model name unless it's there. It goes to a .part file, renamed only
    once complete: pywhispercpp's own download saves under the final name, error page or cut
    off (logout, out-of-memory kill), and a file there counts as the model from then on."""
    from pywhispercpp.constants import (
        AVAILABLE_MODELS,
        MODELS_BASE_URL,
        MODELS_DIR,
        MODELS_PREFIX_URL,
    )
    if name not in AVAILABLE_MODELS:
        raise ValueError(f"unknown model {name}")
    path = os.path.join(MODELS_DIR, f"ggml-{name}.bin")
    if os.path.exists(path):
        return
    os.makedirs(MODELS_DIR, exist_ok=True)
    # urlopen raises on an HTTP error status, so an error page is never saved.
    with (urllib.request.urlopen(f"{MODELS_BASE_URL}/{MODELS_PREFIX_URL}-{name}.bin", timeout=60) as r,
          open(path + ".part", "wb") as f):
        expected = int(r.headers.get("Content-Length") or 0)
        shutil.copyfileobj(r, f, 1 << 20)
        got = f.tell()
    if expected and got != expected:
        os.remove(path + ".part")
        raise DownloadError(f"the download of {name} stopped at {got} of {expected} bytes")
    os.replace(path + ".part", path)


def download(name: str) -> None:
    """Fetch speech model name for the engine in use, without loading it."""
    if name == PARAKEET:
        fetch_parakeet()
    elif DEVICE == "vulkan":
        download_ggml(name)
    else:
        from faster_whisper.utils import download_model
        download_model(name)


def download_verified(url: str, path: str, sha256: str, timeout: float = 60) -> None:
    """Download url to path, refusing a file whose SHA-256 doesn't match: it's loaded as native
    code's input, so a corrupted or swapped file must not be used."""
    with urllib.request.urlopen(url, timeout=timeout) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise DownloadError(f"{url} didn't match its checksum; not using it")
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)


def default_asr_model() -> str:
    return {"cpu": CPU_MODEL, "vulkan": VULKAN_MODEL}.get(DEVICE, GPU_MODEL)


def asr_model() -> str:
    """The speech model picked in the settings menu, else ASR_MODEL, else the engine's default."""
    return store.settings().asr_model or default_asr_model()


def asr_models() -> list[tuple[str, str, str]]:
    """The menu's models this engine can run. Parakeet's library is missing from a git clone
    updated without running ./install.sh again."""
    return [m for m in ASR_MODELS if (DEVICE != "vulkan" or not m[0].startswith("distil"))
            and (m[0] != PARAKEET or importlib.util.find_spec("onnx_asr"))]


def model_languages(name: str) -> frozenset[str] | None:
    """The only languages a speech model understands, or None for all of Whisper's."""
    if name == PARAKEET:
        return PARAKEET_LANGUAGES
    return frozenset({"en"}) if short_name(name).startswith("distil") else None


def model_downloaded(name: str) -> bool:
    if os.path.isdir(name):  # ASR_MODEL can be a model's folder; not a repo name to look up
        return True
    if name == PARAKEET:
        from huggingface_hub import try_to_load_from_cache
        return all(isinstance(try_to_load_from_cache(PARAKEET_REPO, f), str) for f in PARAKEET_FILES)
    if DEVICE == "vulkan":
        from pywhispercpp.constants import MODELS_DIR
        return os.path.exists(os.path.join(MODELS_DIR, f"ggml-{name}.bin"))
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(ASR_REPOS.get(name, name), "model.bin"), str)


GPU_MARGIN_GB = 0.4  # room for the model's working memory on top of its weights


def out_of_memory(e: BaseException) -> bool:
    """Whether e is the GPU running out of memory: CUDA says so; cuBLAS and cuDNN, when their
    working memory doesn't fit on a nearly full GPU, report an allocation failure instead. After
    any of these, CTranslate2's next run on that model fails too, naming an invalid device."""
    return any(sign in str(e).lower() for sign in ("out of memory", "alloc_failed", "cudaerrorinvaliddevice"))


def short_name(name: str) -> str:
    """The menu name of a model given by repo, e.g. large-v3-turbo for the GPU default."""
    return name.split("faster-whisper-")[-1]


def download_size(name: str) -> str | None:
    """A menu model's download size as the menu shows it ("1.6 GB"), or None for one it doesn't know."""
    return next((m[2] for m in ASR_MODELS if m[0] == short_name(name)), None)


def model_size(name: str) -> float:
    """A menu model's size in GB, or infinity for one the menu doesn't know."""
    size = download_size(name)
    return float(size.split()[0]) if size else float("inf")


def free_gpu_gb() -> float | None:
    """Free memory on the NVIDIA GPU, or None if nvidia-smi can't tell."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=3)
        return int(r.stdout.split()[0]) / 1024
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):  # e.g. no memory to run it
        return None


def room_short(name: str) -> float:
    """How many GB the GPU is short of loading menu model name, to one decimal; 0 if it fits,
    or when that can't be told (no nvidia-smi, or a model the menu doesn't know)."""
    free, size = free_gpu_gb(), model_size(name)
    if free is None or size == float("inf"):
        return 0.0
    return max(0.0, round(size + GPU_MARGIN_GB - free, 1))


def load_smaller(name: str, tried: list[str] | None = None) -> tuple[SpeechModel, str] | None:
    """Try each downloaded model smaller than name, largest first, and return the first that
    loads on the GPU as (model, its name); if none fits, the CPU model, or None. Names tried
    are added to tried. English-only models are tried only when English is set, and Parakeet
    never: it's no Whisper model, and doesn't use the GPU."""
    english = store.settings().language == "en"
    for cand, _, _ in sorted(asr_models(), key=lambda m: -model_size(m[0])):
        if (cand == PARAKEET or model_size(cand) >= model_size(name) or not model_downloaded(cand)
                or (cand.startswith("distil") and not english)):
            continue
        if tried is not None:
            tried.append(cand)
        try:
            return load_whisper(cand), cand
        except Exception as e:
            if out_of_memory(e):
                log.info(f"{cand} doesn't fit either")
            else:  # e.g. a damaged download: the next one down, or the CPU, may still work
                log.exception(f"couldn't load {cand}; trying the next one")
    return load_on_cpu(tried)


def load_on_cpu(tried: list[str] | None = None) -> tuple[SpeechModel, str] | None:
    """The CPU model (int8) when nothing fits on the GPU: slower, but it dictates. Only for the
    CUDA engine, which also runs on the CPU; None if that fails too."""
    if DEVICE != "cuda":
        return None
    name = f"{CPU_MODEL} (CPU)"
    if tried is not None:
        tried.append(name)
    try:
        return load_whisper(CPU_MODEL, "cpu"), name  # it says so if it has to download the model
    except Exception as e:  # noqa: BLE001 - the last resort failing is reported, not raised into a take
        log.info(f"couldn't load {CPU_MODEL} on the CPU ({e})")
        return None


def no_memory_notice(tried: list[str] | None = None) -> Notice:
    """No speech model fits in GPU memory; tried names the ones that didn't."""
    advice = f"Close other GPU programs, or switch to the CPU: {store.cli()} setup --engine=cpu"
    return Notice("Not enough GPU memory to dictate", f"Tried {', '.join(tried)}. {advice}" if tried else advice,
                  "error")


def say_no_memory(tried: list[str] | None = None) -> None:
    """Show no_memory_notice at most once per 10 s: once per take, not per thread or retry."""
    n = no_memory_notice(tried)
    desktop.notify_once("no-gpu-memory", n.title, every=10, body=n.body, level=n.level)


def fallback_notice(name: str, preferred: str) -> Notice:
    # Without nvidia-smi (whisper.cpp) free memory can't be watched, so there's no going back.
    back = (f"Back to {preferred} once there's room." if free_gpu_gb() is not None
            else f"Until TuxWhisper restarts: choose {preferred} in the settings menu to try it again.")
    return Notice(f"Using {name} for now", f"Not enough GPU memory for {preferred}. {back}", "warn")


def load_whisper(name: str, device: str | None = None) -> SpeechModel:
    """Load a speech model (on DEVICE, or device) and run it once. Running needs working memory
    beyond the weights, and on a nearly full GPU that's where it runs out, so the out-of-memory
    fallbacks must see it here, at load time, rather than crash the daemon's start or a take."""
    import numpy as np
    device = "cpu" if name == PARAKEET else device or DEVICE
    if device == "cuda" and (short := room_short(name)):
        # Known not to fit: don't read the whole model from disk (3-17 s) to be told so.
        raise RuntimeError(f"CUDA out of memory: {name} needs about {short} GB more than is free")
    log.info(f"loading {name} on {device} ...")
    fetching = not model_downloaded(name)
    downloading = download_notice(name) if fetching else None
    try:
        model: SpeechModel = (Parakeet() if name == PARAKEET else WhisperCpp(name) if device == "vulkan"
                              else FasterWhisperModel(name, device))
    except Exception:
        desktop.close_notification(downloading)
        raise
    if fetching:
        desktop.close_notification(downloading)
        desktop.notify(f"Speech model {name} is ready")
    try:
        segments, _ = model.transcribe(np.zeros(store.RATE, dtype=np.float32), vad_filter=False)  # warm-up
        list(segments)  # faster-whisper decodes lazily: the decoder's memory is only taken here
    except Exception:
        # Free its GPU memory before a caller tries a smaller one. `del` isn't enough: the
        # traceback being raised keeps the model alive.
        with contextlib.suppress(Exception):
            model.unload(to_cpu=False)
        raise
    return model


def download_notice(name: str, then: str = "Dictation starts when it's ready.") -> str | None:
    """The persistent "Downloading…" notification for a model not on disk yet, with its size
    and what happens then; its ID. By default the download runs inside a load, which can be
    a take's."""
    size = download_size(name)
    about = f"About {size}. " if size else ""
    return desktop.notify(f"Downloading the speech model {name}…", persistent=True,
                          body=f"<i>{about}{then}</i>")


class ModelUnavailable(Exception):
    """No speech model can run at all (a missing library, or no usable GPU); the daemon exits
    with this message rather than retry, after showing notice (what the user can do)."""

    def __init__(self, message: str, notice: Notice | None = None):
        super().__init__(message)
        self.notice = notice


def load_model() -> tuple[SpeechModel | None, str | None, str | None]:
    """Whisper on an NVIDIA GPU (default), on another GPU with ASR_DEVICE=vulkan, or on the CPU
    with ASR_DEVICE=cpu (int8, smaller model). A first use downloads the model; a model that
    won't load falls back to the engine's default instead of failing at every start, and one
    that doesn't fit in GPU memory to a smaller one, or the CPU. Returns (model, its name, the model it
    replaced); the model and its name are None when none fits in GPU memory yet."""
    name, default = asr_model(), default_asr_model()
    # The menu's name for the default is the same model: don't try (and report) it twice.
    attempts = [name] if short_name(name) == short_name(default) else [name, default]
    for attempt in attempts:
        short_of_memory = False
        try:
            model = load_whisper(attempt)
        except ImportError as e:
            raise ModelUnavailable(f"{e.name or 'a speech library'} is missing ({e}); run `tuxwhisper setup` "
                                   "(or ./install.sh in a git clone) again") from e
        except Exception as e:
            if DEVICE != "cpu" and out_of_memory(e):
                log.info(f"no GPU memory for {attempt} ({e})")
                short_of_memory = True
            elif attempt != attempts[-1]:
                log.info(f"couldn't load {attempt} ({e}); using {default}")
                desktop.notify(f"Couldn't load the speech model {attempt}", level="warn",
                               body=f"Using {default} instead. {store.SEE_LOG}")
                continue
            elif download_failed(e):  # e.g. a first start offline: not the GPU's fault
                raise ModelUnavailable(f"couldn't download {attempt} ({e})", Notice(
                    "Couldn't download the speech model",
                    "Check the internet connection, then: systemctl --user restart tuxwhisper", "error")) from e
            elif DEVICE != "cpu":
                raise ModelUnavailable(f"{DEVICE} unavailable ({e}); set ASR_DEVICE=cpu to run on the CPU", Notice(
                    "Dictation can't use the GPU",
                    f"{store.SEE_LOG}. Or switch to the CPU: {store.cli()} setup --engine=cpu", "error")) from e
            else:
                raise
        if short_of_memory:  # out of the except block, whose traceback keeps the failed model alive
            tried = [short_name(attempt)]
            if found := load_smaller(attempt, tried):
                desktop.show(fallback_notice(found[1], tried[0]))
                return found[0], found[1], tried[0]
            # Exiting would restart the daemon every few seconds; wait for a take instead.
            log.info("no GPU memory for any speech model; retrying on the next take")
            say_no_memory(tried)
            return None, None, tried[0]
        return model, short_name(attempt), None
    raise AssertionError("the last attempt returns or raises")  # for type checkers


RETRY_MAX_SECONDS = 30  # takes longer than this aren't transcribed again when their text is in doubt
# Seconds after no model fitted in GPU memory before a take tries loading one again: each try
# of the ladder costs seconds of failing CUDA allocations, and the user has been told.
NO_ROOM_BACKOFF = 30
# Seconds before trying the chosen model again after it failed to load other than for memory
# (a broken download, say): the idle watcher would otherwise retry it every tick.
RESTORE_BACKOFF = 600


def text_of(segments: Iterable[Any]) -> str:
    """A transcription's text: its segments' on one line."""
    return " ".join(s.text.strip() for s in segments).strip()


class ModelManager:
    """The speech model in use and what keeps it usable: loading it back after an idle unload,
    stepping down to a smaller model (or the CPU) when the GPU runs out of memory (loading or
    running), and going back to the chosen one once there's room."""

    def __init__(self, model: SpeechModel | None, name: str | None = None, fallback_from: str | None = None):
        """model: loaded and warmed up, or None if none fit in GPU memory yet; name: its name;
        fallback_from: the chosen model it stands in for, if it's a smaller one."""
        self.model, self.fallback_from = model, fallback_from
        # The model in use, which may be a smaller one than chosen: out of memory, step down from it.
        self.name = name or short_name(asr_model())
        self.lock = threading.Lock()  # held while the speech model is used, loaded or freed
        self.no_room_until = 0.0  # no loads tried before this, after none fitted (NO_ROOM_BACKOFF)
        self.no_restore_until = 0.0  # no going back to the chosen model before this (RESTORE_BACKOFF)
        self.last_lang = "en"  # the last take's language: the guess for the next one's prompt
        self.last_used = time.monotonic()  # when a take last started or was transcribed

    @classmethod
    def load(cls) -> "ModelManager":
        return cls(*load_model())

    def preferred_model(self) -> str:
        """The model to load when there's room: the one the fallback stands in for. That's the
        chosen one, or the default when the chosen one wouldn't load at all (a broken download)."""
        if not self.fallback_from:
            return asr_model()
        return next((name for name in (asr_model(), default_asr_model()) if short_name(name) == self.fallback_from),
                    self.fallback_from)

    def ensure_loaded(self) -> bool:
        """Load the speech model back onto the GPU if it was freed (under a second from RAM).
        Without enough GPU memory, use the largest smaller model that fits; False if none does."""
        with self.lock:
            return self._ensure_loaded()

    def _ensure_loaded(self) -> bool:
        """ensure_loaded(), under self.lock."""
        if self.model is None:  # none fitted at startup: the chosen one may fit by now
            if time.monotonic() < self.no_room_until:  # a round of loads just failed
                say_no_memory()
                return False
            preferred = self.preferred_model()
            try:
                self.model = load_whisper(preferred)
            except RuntimeError as e:
                if not out_of_memory(e):
                    raise
                return self._step_down(short_name(preferred))
            self.name, self.fallback_from = short_name(preferred), None
            log.info(f"{self.name} fits in GPU memory now")
            return True
        if self.model.loaded():
            return True
        t0 = time.time()
        try:
            self.model.load()
        except RuntimeError as e:
            if not out_of_memory(e):
                raise
            log.info(f"no GPU memory to reload the speech model ({e})")
            return self._step_down(self.fallback_from or self.name, self.name)
        log.info(f"speech model reloaded in {time.time() - t0:.2f}s")
        return True

    def _step_down(self, preferred: str, current: str | None = None) -> bool:
        """Swap in the largest model smaller than current (default: preferred, the chosen one)
        that fits in free GPU memory."""
        tried = [current or preferred]
        found = load_smaller(tried[0], tried)
        if not found:
            self.no_room_until = time.monotonic() + NO_ROOM_BACKOFF
            say_no_memory(tried)
            return False
        self.model, self.name = found
        self.fallback_from = preferred
        desktop.show(fallback_notice(self.name, preferred))
        return True

    def restore_if_room(self) -> None:
        """Go back to the chosen model once the GPU has room for it again; not while the model
        is in use."""
        if (self.fallback_from and time.monotonic() >= self.no_restore_until
                and self.lock.acquire(blocking=False)):
            try:
                free = free_gpu_gb()
                if free is None or free < model_size(self.fallback_from) + GPU_MARGIN_GB:
                    return
                preferred = self.preferred_model()
                try:
                    self.model = load_whisper(preferred)
                except Exception as e:
                    if out_of_memory(e):  # nvidia-smi said it fits, but another program's use moved
                        log.info(f"no GPU memory for {self.fallback_from} after all; trying again in {NO_ROOM_BACKOFF} s")
                        self.no_restore_until = time.monotonic() + NO_ROOM_BACKOFF
                    else:
                        log.exception(f"couldn't load {self.fallback_from}; trying again in {RESTORE_BACKOFF} s")
                        self.no_restore_until = time.monotonic() + RESTORE_BACKOFF
                    return
                self.name = short_name(preferred)
                desktop.notify(f"Back to {self.fallback_from}", body="The GPU has room for it again.")
                self.fallback_from = None
            finally:
                self.lock.release()

    def touch(self) -> None:
        """Note the model was just used, or is about to be: it isn't idle."""
        self.last_used = time.monotonic()

    def unload_if_idle(self, minutes: int, idle: bool) -> None:
        """Free the model's GPU memory once unused for minutes (0 = never); idle: nothing is
        being recorded."""
        if (minutes and DEVICE != "cpu" and idle
                and time.monotonic() - self.last_used > minutes * 60
                and self.lock.acquire(blocking=False)):  # not while one is transcribing
            try:
                if self.model is not None and self.model.loaded() and not self.model.on_cpu:
                    self.model.unload()  # not a CPU fallback: it holds no GPU memory
                    log.info(f"speech model unloaded after {minutes} min idle")
            finally:
                self.lock.release()

    def can_stream(self) -> bool:
        """Whether long takes can be transcribed in parts while they're recorded: the model in use
        gives word timestamps, which say where agreed words end."""
        return self.model is not None and self.model.word_timestamps

    def can_type_live(self) -> bool:
        """Whether takes can be typed while they're spoken: passes every second need a GPU (a
        CPU pass over a few seconds of audio can take longer than saying them)."""
        return self.model is not None and self.model.word_timestamps and not self.model.on_cpu

    def transcribe_part(self, audio: Any, settings: "store.Settings", lang: str | None,
                        context: str = "", fallback: bool = True) -> tuple[list[tuple[str, float, float]], str] | None:
        """One pass over part of a long take, with word timestamps: ([(word, start, end)], language),
        times in seconds from the part's start and words as Whisper spells them (with their
        leading space). lang None picks the language and prompt as for a whole take; otherwise
        context, the take's text so far, is the prompt (Whisper continues its style and
        vocabulary), else the take's usual one. fallback: see SpeechModel.transcribe. None if it
        can't run: no model loaded, or no GPU memory, where the whole take is transcribed instead
        (and steps down to a smaller model); nothing is said here, as the user isn't waiting on
        it. No retry without the voice filter: that's for short whispered takes."""
        with self.lock:
            if self.model is None or not self.model.loaded():
                return None
            try:
                if lang is None:
                    segments, lang, _ = self._first_pass(audio, settings, word_timestamps=True, fallback=fallback)
                else:
                    english = lang == "en"
                    segments, _ = self.model.transcribe(
                        audio, language=lang, vad_filter=True, word_timestamps=True, fallback=fallback,
                        prompt=context or (PROMPT if english else None),
                        hotwords=store.vocab() if english else None)
                words = [(w.word, w.start, w.end) for s in segments for w in (s.words or [])]
            except RuntimeError as e:
                if not out_of_memory(e):
                    raise
                log.info(f"  no GPU memory for a part ({e}); the take will be transcribed whole")
                return None
        self.touch()
        return words, lang

    def transcribe(self, audio: Any, settings: "store.Settings") -> tuple[str, str] | None:
        """The take's (text, language); None if the GPU has no memory for any model (the user
        has been told). Out of memory while running, it steps down to a smaller model once."""
        with self.lock:
            # Loaded again here: the idle unload can free it after the take's ensure_loaded(),
            # if the take outlasted the idle time (one long take, not transcribed in parts).
            if not self._ensure_loaded():
                return None
            try:
                return self._transcribe(audio, settings)
            except RuntimeError as e:
                if not out_of_memory(e):
                    raise
                # The model is loaded, but another program took the GPU memory it needs to run.
                log.info(f"no GPU memory to transcribe ({e})")
            # Out of the except block, whose traceback holds the model's memory.
            assert self.model is not None  # _ensure_loaded() loaded it
            self.model.unload()
            if not self._step_down(self.fallback_from or self.name, self.name):
                return None  # it said so; "Didn't catch that" on top would mislead
            try:
                return self._transcribe(audio, settings)
            except RuntimeError as e:
                if not out_of_memory(e):
                    raise
                log.info(f"no GPU memory to transcribe with {self.name} either ({e})")
                desktop.show(no_memory_notice())
                return None

    def _in_use(self) -> SpeechModel:
        """The model, for code that runs once there is one (under self.lock, after
        _ensure_loaded())."""
        assert self.model is not None
        return self.model

    def _transcribe(self, audio, settings):
        """(text, language) (under self.lock), with whispered takes retried without the voice
        filter."""
        model = self._in_use()
        segments, lang, english = self._first_pass(audio, settings)
        text = text_of(segments)
        vad = True
        # Not for long takes: the ones in doubt are short, and a long retry would cost seconds.
        retryable = len(audio) <= RETRY_MAX_SECONDS * store.RATE
        if not text and retryable and model.vad_optional and sound_seconds(audio, store.RATE) >= MIN_SOUND:
            # The filter heard no voice in a take with sound: likely whispered. Try without
            # it, keeping the result only if it fits the sound (Whisper may invent a phrase).
            segments, _ = self._run(audio, lang, english, vad_filter=False)
            retry = text_of(segments)
            ok = plausible(retry, audio, store.RATE, prompt=PROMPT)
            log.info(f"  no voice found; without the filter: {store.logged(retry)} ({'kept' if ok else 'dropped'})")
            text, vad = (retry if ok else ""), False
        elif (text and english and PROMPT and model.takes_prompt and retryable
                and not plausible(text, audio, store.RATE, MADE_UP_RATE, PROMPT)):
            # More words than the sound could hold: Whisper made up a sentence, typically a
            # rewording of its style prompt on a short or unclear take. Retry without the prompt.
            segments, _ = self._run(audio, lang, False, vad_filter=True)
            retry = text_of(segments)
            ok = plausible(retry, audio, store.RATE, MADE_UP_RATE, PROMPT)  # as doubting it: fast speech is real
            log.info(f"  {store.logged(text)} doesn't fit the sound; without the prompt: {store.logged(retry)} "
                     f"({'kept' if ok else 'dropped'})")
            text = retry if ok else ""
            english = False
        if stock_phrase(text) and retryable and model.word_timestamps:
            # Whisper finishes a cut-off "than" into "Thank you.", prompt or not; only its doubt
            # about the first word gives it away. Word confidence needs word timings: a second
            # pass, but only for these phrases.
            segments, _ = self._run(audio, lang, english, vad_filter=vad, word_timestamps=True)
            if guessed(segments):
                log.info(f"  {store.logged(text)}: Whisper guessed it from a cut-off word (dropped)")
                text = ""
        return text, lang

    def _first_pass(self, audio, settings, **kw):
        """(segments, language, English or not) with the language set, or detected (under
        self.lock); kw goes to the model."""
        lang = settings.language or None  # "" is automatic
        # The English prompt and vocabulary make Whisper translate other languages into English.
        # With no language set, guess the prompt from the last take's language and let Whisper
        # detect it in the same pass: one transcription instead of a detection and then one.
        english = (lang or self.last_lang) == "en"
        segments, info = self._run(audio, lang, english, vad_filter=True, **kw)
        if not lang:
            lang = getattr(info, "language", None)
            if lang is None:  # a model that doesn't report it: detect, as a separate pass
                lang = self._in_use().detect_language(audio)[0]
            if (lang == "en") != english and self._in_use().takes_prompt:  # guessed the wrong prompt: redo with the right one
                english = lang == "en"
                segments, _ = self._run(audio, lang, english, vad_filter=True, **kw)
            self.last_lang = lang
        return segments, lang, english

    def _run(self, audio, lang, english, vad_filter, **kw):
        """(segments, info) from the model; lang None detects the language."""
        return self._in_use().transcribe(audio, language=lang, vad_filter=vad_filter,
                                         prompt=PROMPT if english else None,
                                         hotwords=store.vocab() if english else None, **kw)
