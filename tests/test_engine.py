"""Tests for the speech models: whispered words, GPU memory and language detection."""
import io
import sys
import types
import urllib.error

import httpx2
import numpy as np
import pytest
from conftest import (
    FakeModel,
    LanguageModel,
    OOMModel,
    burst,
    denied,
    fake_gpu,
    make_dictation,
    notified,
)

from tuxwhisper import desktop, engine, store


@pytest.mark.parametrize("free, expected, tried", [
    (2.0, "medium", ["medium"]),
    (1.2, "small", ["medium", "small"]),
    (0.3, "base", ["medium", "small", "base"]),
    (0.1, "tiny", ["medium", "small", "base", "tiny"]),
    (0.05, "small (CPU)", ["medium", "small", "base", "tiny", "small (CPU)"]),
])
def test_load_smaller_tries_each_smaller_model_largest_first(monkeypatch, free, expected, tried):
    fake_gpu(monkeypatch, [free], [])
    names = []
    found = engine.load_smaller("large-v3-turbo", names)
    assert (found[1] if found else None) == expected
    assert names == tried


def test_load_smaller_uses_english_only_models_only_for_english(monkeypatch):
    loads = []
    fake_gpu(monkeypatch, [3.0], loads)
    assert engine.load_smaller("large-v3")[1] == "large-v3-turbo"
    store.save_settings({"language": "en"})
    assert engine.load_smaller("large-v3-turbo")[1] == "distil-large-v3.5"


def test_chosen_model_is_loaded_once_it_fits_after_none_did_at_startup(monkeypatch):
    loads, free = [], [0.05]
    fake_gpu(monkeypatch, free, loads, cpu=False)
    models = engine.ModelManager(*engine.load_model())  # nothing fits: no model yet
    assert models.model is None and not models.ensure_loaded()
    free[0] = 3.0  # another program freed the GPU
    monkeypatch.setattr(engine, "free_gpu_gb", lambda: None)  # e.g. Vulkan: no memory figure
    models.no_room_until = 0.0  # the backoff after the failed loads has passed
    assert models.ensure_loaded()
    assert loads == [engine.asr_model()] and models.name == "large-v3-turbo" and not models.fallback_from


def test_no_room_is_not_retried_on_every_take(monkeypatch):
    """A round of failing loads costs seconds; takes soon after one skip it (the idle watcher
    checks for room meanwhile), and the user is still told."""
    fake_gpu(monkeypatch, [0.05], [], cpu=False)
    attempts = []
    load = engine.load_whisper
    monkeypatch.setattr(engine, "load_whisper", lambda name: attempts.append(name) or load(name))
    models = engine.ModelManager(*engine.load_model())
    attempts.clear()
    assert not models.ensure_loaded()
    tried = len(attempts)
    assert tried > 1  # the whole ladder, once
    desktop._said.clear()  # the next take is more than 10 s later
    notified.clear()
    assert not models.ensure_loaded()
    assert len(attempts) == tried and notified == ["Not enough GPU memory to dictate"]


def test_startup_out_of_memory_falls_back(monkeypatch):
    loads = []
    fake_gpu(monkeypatch, [1.2], loads)
    _, name, replaced = engine.load_model()
    assert loads == ["small"] and name == "small" and replaced == "large-v3-turbo"


def test_startup_with_no_room_waits_instead_of_exiting(monkeypatch):
    fake_gpu(monkeypatch, [0.05], [], cpu=False)
    assert engine.load_model() == (None, None, "large-v3-turbo")
    assert notified == ["Not enough GPU memory to dictate"]


def test_nothing_fits_on_the_gpu_falls_back_to_the_cpu_and_back(monkeypatch):
    free, loads = [0.05], []
    fake_gpu(monkeypatch, free, loads)
    m = engine.ModelManager(*engine.load_model())
    assert m.name == "small (CPU)" and m.fallback_from == "large-v3-turbo"
    assert notified == ["Using small (CPU) for now"]
    assert m.ensure_loaded() and loads == ["small (CPU)"]  # it stays: no reload per take
    free[0] = 4.0
    m.restore_if_room()
    assert m.name == "large-v3-turbo" and m.fallback_from is None
    assert loads == ["small (CPU)", engine.GPU_MODEL]


def test_idle_unload_leaves_a_cpu_fallback_alone(monkeypatch):
    fake_gpu(monkeypatch, [0.05], [])
    m = engine.ModelManager(*engine.load_model())
    m.model.on_cpu = True  # as FasterWhisperModel marks it
    m.last_used = 0.0
    m.unload_if_idle(1, idle=True)
    assert m.model.loaded()  # nothing to free, and no "unloaded" log every 15 s


def test_cpu_fallback_is_only_for_the_cuda_engine(monkeypatch):
    fake_gpu(monkeypatch, [0.05], [])
    monkeypatch.setattr(engine, "DEVICE", "vulkan")
    assert engine.load_smaller("large-v3-turbo") is None


def test_download_verified_refuses_a_wrong_checksum(monkeypatch, tmp_path):
    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass
    monkeypatch.setattr(engine.urllib.request, "urlopen", lambda url, timeout: Resp(b"model"))
    good = engine.hashlib.sha256(b"model").hexdigest()
    engine.download_verified("http://x", str(tmp_path / "ok.bin"), good)
    assert (tmp_path / "ok.bin").read_bytes() == b"model"
    with pytest.raises(OSError):
        engine.download_verified("http://x", str(tmp_path / "bad.bin"), "0" * 64)
    assert not (tmp_path / "bad.bin").exists()


def test_model_known_not_to_fit_is_not_read_from_disk(monkeypatch):
    """A failing CUDA load reads the whole model first (3-17 s each down the ladder, inside a
    take): when nvidia-smi says it can't fit, fail at once, as the same out-of-memory."""
    built = []
    monkeypatch.setattr(engine, "DEVICE", "cuda")
    monkeypatch.setattr(engine, "model_downloaded", lambda name: True)
    monkeypatch.setattr(engine, "FasterWhisperModel", lambda name, device=None: built.append(name))
    monkeypatch.setattr(engine, "free_gpu_gb", lambda: 0.5)
    with pytest.raises(RuntimeError) as e:
        engine.load_whisper("medium")  # 1.5 GB + margin
    assert engine.out_of_memory(e.value) and built == []
    monkeypatch.setattr(engine, "free_gpu_gb", lambda: None)  # can't tell: try, as before
    with pytest.raises(AttributeError):  # the fake model has no transcribe: it got as far as loading
        engine.load_whisper("medium")
    assert built == ["medium"]
    assert engine.room_short("/some/custom/model") == 0.0  # unknown size: never refused


def test_failed_warm_up_frees_the_model(monkeypatch):
    freed = []

    class Broken:
        def transcribe(self, audio, **_):
            raise RuntimeError("CUDA failed with error out of memory")

        def unload(self, to_cpu=True):
            freed.append(True)

    monkeypatch.setattr(engine, "DEVICE", "vulkan")
    monkeypatch.setattr(engine, "model_downloaded", lambda name: True)
    monkeypatch.setattr(engine, "WhisperCpp", lambda name: Broken())
    with pytest.raises(RuntimeError):
        engine.load_whisper("tiny")
    assert freed == [True]


def test_language_is_detected_in_the_same_pass_and_guessed_from_the_last_take(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model = LanguageModel("fr")
    assert d.models.transcribe(burst(1), store.settings()) == ("hi", "fr")
    assert d.models.model.calls == [(None, True), ("fr", False)]  # guessed English: redone without its prompt
    d.models.model.calls.clear()
    assert d.models.transcribe(burst(1), store.settings()) == ("hi", "fr")
    assert d.models.model.calls == [(None, False)]  # guessed right: one pass


def test_set_language_is_used_without_detection(monkeypatch):
    d = make_dictation(monkeypatch)
    store.save_settings({"language": "de"})
    d.models.model = LanguageModel("fr")
    assert d.models.transcribe(burst(1), store.settings()) == ("hi", "de") and d.models.model.calls == [("de", False)]


def test_model_manager_steps_down_and_back_on_its_own(monkeypatch):
    free, loads = [1.2], []
    fake_gpu(monkeypatch, free, loads)
    m = engine.ModelManager(OOMModel())
    assert m.ensure_loaded() and m.name == "small" and m.fallback_from == "large-v3-turbo"
    assert m.transcribe(burst(1), store.settings()) == ("take1", "en")
    free[0] = 4.0
    m.restore_if_room()
    assert loads == ["small", "mobiuslabsgmbh/faster-whisper-large-v3-turbo"]
    assert m.fallback_from is None and m.name == "large-v3-turbo"


def test_missing_speech_library_is_reported_not_exited(monkeypatch):
    monkeypatch.setattr(engine, "model_downloaded", lambda name: True)
    def missing(name):
        raise ImportError("No module named 'faster_whisper'", name="faster_whisper")
    monkeypatch.setattr(engine, "load_whisper", missing)
    with pytest.raises(engine.ModelUnavailable, match="faster_whisper is missing"):
        engine.load_model()


@pytest.fixture
def fake_ggml(monkeypatch, tmp_path):
    """pywhispercpp's constants (its library isn't loaded in tests) and a fake model server;
    the server's reply is set as (status, announced length, body)."""
    import io
    import sys
    import urllib.error
    monkeypatch.setitem(sys.modules, "pywhispercpp.constants", types.SimpleNamespace(
        AVAILABLE_MODELS=["base"], MODELS_BASE_URL="https://hf.example", MODELS_DIR=str(tmp_path),
        MODELS_PREFIX_URL="resolve/main/ggml"))
    reply = {"status": 200, "length": 6, "body": b"ggml.."}
    def urlopen(url, timeout=None):
        if reply["status"] != 200:
            raise urllib.error.HTTPError(url, reply["status"], "error", {}, io.BytesIO(b"<html>"))
        r = io.BytesIO(reply["body"])
        r.headers = {"Content-Length": str(reply["length"])}
        return r
    monkeypatch.setattr(engine.urllib.request, "urlopen", urlopen)
    return reply, tmp_path / "ggml-base.bin"


def test_ggml_download_is_saved_only_once_complete(fake_ggml):
    _, path = fake_ggml
    engine.download_ggml("base")
    assert path.read_bytes() == b"ggml.." and not path.with_suffix(".bin.part").exists()


@pytest.mark.parametrize("status, length", [(200, 1000), (404, 6)])
def test_failed_ggml_download_leaves_no_model_file(fake_ggml, status, length):
    reply, path = fake_ggml
    reply.update(status=status, length=length)  # cut off part-way, or an error page
    with pytest.raises(OSError):
        engine.download_ggml("base")
    assert not path.exists() and not path.with_suffix(".bin.part").exists()


def test_ggml_model_already_there_is_not_downloaded_again(fake_ggml):
    reply, path = fake_ggml
    path.write_bytes(b"old")
    reply["status"] = 500  # would fail if asked
    engine.download_ggml("base")
    assert path.read_bytes() == b"old"


@pytest.mark.parametrize("error, notice", [
    (urllib.error.URLError("no network"), "Couldn't download the speech model"),
    (engine.DownloadError("didn't match its checksum"), "Couldn't download the speech model"),
    (httpx2.ReadError("connection reset mid-download"), "Couldn't download the speech model"),
    (OSError("Consistency check failed: file should be of size 2 but has size 1 (model.bin)."),
     "Couldn't download the speech model"),
    (RuntimeError("Task error: File reconstruction error: CAS Client Error: Request middleware error: "
                  "error sending request for url (https://cas-server.xethub.hf.co/v2/reconstructions/x)"),
     "Couldn't download the speech model"),
    (RuntimeError("CUDA driver version is insufficient for CUDA runtime version"), "Dictation can't use the GPU"),
    (OSError("libcublas.so.12: cannot open shared object file"), "Dictation can't use the GPU"),
])
def test_failed_download_at_startup_isn_t_called_a_gpu_problem(monkeypatch, error, notice):
    monkeypatch.setattr(engine, "DEVICE", "vulkan")
    monkeypatch.setattr(engine, "model_downloaded", lambda name: True)
    def load(name):
        raise error
    monkeypatch.setattr(engine, "load_whisper", load)
    with pytest.raises(engine.ModelUnavailable) as raised:
        engine.load_model()
    assert raised.value.notice.title == notice and raised.value.notice.level == "error"
    assert notified == []  # the daemon shows it, as it exits


def test_cublas_allocation_failure_counts_as_out_of_memory():
    """On a nearly full GPU the weights load, then the warm-up's cuBLAS workspace doesn't:
    that must step down or wait like any out-of-memory, not exit the daemon."""
    assert engine.out_of_memory(RuntimeError("cuBLAS failed with status CUBLAS_STATUS_ALLOC_FAILED"))
    assert engine.out_of_memory(RuntimeError("CUDA failed with error out of memory"))
    assert engine.out_of_memory(RuntimeError("parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal"))
    assert not engine.out_of_memory(RuntimeError("CUDA driver version is insufficient"))


def test_fallback_notice_promises_no_return_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(engine, "free_gpu_gb", lambda: None)
    body = engine.fallback_notice("base", "large-v3-turbo").body
    assert "once there's room" not in body and "settings menu" in body


def test_warm_up_runs_the_decoder_too(monkeypatch):
    """faster-whisper transcribes lazily: the memory its decoder needs is only taken when the
    segments are read, so an out-of-memory there must show at load time too."""
    freed = []

    class Lazy:
        def transcribe(self, audio, **_):
            def segments():
                raise RuntimeError("CUDA failed with error out of memory")
                yield
            return segments(), None

        def unload(self, to_cpu=True):
            freed.append(True)

    monkeypatch.setattr(engine, "DEVICE", "vulkan")
    monkeypatch.setattr(engine, "model_downloaded", lambda name: True)
    monkeypatch.setattr(engine, "WhisperCpp", lambda name: Lazy())
    with pytest.raises(RuntimeError, match="out of memory"):
        engine.load_whisper("tiny")
    assert freed == [True]


def test_model_fetched_during_a_load_is_announced(monkeypatch):
    """A model the ladder couldn't try at startup is downloaded by the first take that has
    room for it: that can take minutes, so the user is told, as at startup."""
    monkeypatch.setattr(engine, "DEVICE", "vulkan")
    monkeypatch.setattr(engine, "model_downloaded", lambda name: False)
    monkeypatch.setattr(engine, "WhisperCpp", lambda name: types.SimpleNamespace(transcribe=lambda *a, **k: ([], None)))
    engine.load_whisper("tiny")
    assert notified[-2:] == ["Downloading the speech model tiny…", "Speech model tiny is ready"]


def test_default_model_under_its_menu_name_is_tried_once(monkeypatch):
    """large-v3-turbo in the menu is the GPU default's repo: a failure is one failure."""
    monkeypatch.setattr(engine, "DEVICE", "cuda")
    store.save_settings({"asr_model": "large-v3-turbo"})
    attempts = []
    def broken(name):
        attempts.append(name)
        raise RuntimeError("cuBLAS is broken")
    monkeypatch.setattr(engine, "load_whisper", broken)
    with pytest.raises(engine.ModelUnavailable):
        engine.load_model()
    assert attempts == ["large-v3-turbo"] and "Couldn't load the speech model large-v3-turbo" not in notified


def test_chosen_model_that_fails_to_load_is_not_retried_every_tick(monkeypatch):
    free, loads = [1.2], []
    fake_gpu(monkeypatch, free, loads)
    m = engine.ModelManager(OOMModel())
    assert m.ensure_loaded() and m.name == "small"
    free[0] = 4.0
    tries = []
    def broken(name, device="cuda"):
        tries.append(name)
        raise OSError("model.bin is corrupt")
    monkeypatch.setattr(engine, "load_whisper", broken)
    m.restore_if_room()
    m.restore_if_room()  # the next tick: backing off
    assert len(tries) == 1 and m.name == "small" and m.model is not None
    m.no_restore_until = 0.0  # the back-off is over
    m.restore_if_room()
    assert len(tries) == 2


def test_chosen_model_out_of_memory_despite_nvidia_smi_backs_off(monkeypatch):
    free, loads = [1.2], []
    fake_gpu(monkeypatch, free, loads)
    m = engine.ModelManager(OOMModel())
    assert m.ensure_loaded() and m.name == "small"
    free[0] = 4.0  # nvidia-smi says it fits, but another program takes the memory first
    tries = []
    def full(name, device="cuda"):
        tries.append(name)
        raise RuntimeError("CUDA failed with error out of memory")
    monkeypatch.setattr(engine, "load_whisper", full)
    m.restore_if_room()
    m.restore_if_room()  # the next tick: backing off
    assert len(tries) == 1 and m.name == "small"
    m.no_restore_until = 0.0
    m.restore_if_room()
    assert len(tries) == 2


def test_step_down_skips_a_smaller_model_that_won_t_load(monkeypatch):
    loads = []
    fake_gpu(monkeypatch, [1.2], loads)
    fitting, broken = engine.load_whisper, []
    def load(name, device="cuda"):
        if device == "cuda" and engine.model_size(name) <= 1.2 and not broken:
            broken.append(name)
            raise OSError("model.bin is corrupt")
        return fitting(name, device)
    monkeypatch.setattr(engine, "load_whisper", load)
    tried = []
    found = engine.load_smaller("large-v3-turbo", tried)
    assert found is not None and found[1] != broken[0] and broken[0] in tried


def test_take_reloads_a_model_the_idle_unload_freed_after_it_was_loaded():
    class StrictModel(FakeModel):
        def transcribe(self, audio, **kw):
            assert self.is_loaded, "transcribing with the model unloaded"
            return super().transcribe(audio, **kw)
    m = engine.ModelManager(StrictModel())
    assert m.ensure_loaded()
    m.model.unload()  # the idle unload, between the take's ensure_loaded() and its transcription
    assert m.transcribe(burst(1), store.settings()) == ("take1", "en")


def test_downloaded_model_loads_without_asking_hugging_face(monkeypatch, tmp_path):
    import faster_whisper
    seen = []
    monkeypatch.setattr(faster_whisper, "WhisperModel", lambda name, **kw: seen.append(kw["local_files_only"]))
    monkeypatch.setattr(engine, "model_downloaded", lambda name: name == "small")
    engine.FasterWhisperModel("small", "cpu")
    engine.FasterWhisperModel("medium", "cpu")  # not on disk yet: it's downloaded
    assert seen == [True, False]


def test_model_folder_counts_as_downloaded(tmp_path):
    assert engine.model_downloaded(str(tmp_path))  # ASR_MODEL as a path: no repo lookup, which would raise


def test_nvidia_smi_that_can_t_run_counts_as_can_t_tell(monkeypatch):
    import subprocess

    monkeypatch.setattr(subprocess, "run", denied)
    assert engine.free_gpu_gb() is None
    assert engine.room_short("large-v3-turbo") == 0.0  # so the model is loaded, as with no nvidia-smi


@pytest.mark.parametrize("free", [None, 1.0])  # nvidia-smi can't tell (AMD, Intel), or too little room
def test_no_going_back_to_the_chosen_model_without_room_for_it(monkeypatch, free):
    fake_gpu(monkeypatch, [free], [])
    tried = []
    monkeypatch.setattr(engine, "load_whisper", lambda name, device="cuda": tried.append(name))
    m = engine.ModelManager(FakeModel(), name="small", fallback_from="large-v3-turbo")
    m.restore_if_room()
    assert tried == [] and m.name == "small" and m.fallback_from == "large-v3-turbo"  # not even tried


def test_long_take_part_out_of_gpu_memory_is_left_to_the_whole_take(monkeypatch):
    class FullDuringRun(FakeModel):
        word_timestamps = True

        def transcribe(self, audio, **kw):
            raise RuntimeError("CUDA failed with error out of memory")
    model = FullDuringRun()
    m = engine.ModelManager(model, name="large-v3-turbo")
    assert m.transcribe_part(burst(1), store.settings(), "en") is None
    assert m.model is model and model.loaded()  # kept: the whole take is transcribed with it


def test_take_survives_the_error_left_by_a_part_out_of_gpu_memory(monkeypatch):
    """After a run fails for memory, CTranslate2's next one on that model fails with another error."""
    errors = iter(["CUDA failed with error out of memory",
                   "parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal"])
    class FullThenConfused(FakeModel):
        word_timestamps = True

        def transcribe(self, audio, **kw):
            raise RuntimeError(next(errors))
    loads = []
    fake_gpu(monkeypatch, [1.2], loads)
    m = engine.ModelManager(FullThenConfused(), name="large-v3-turbo")
    assert m.transcribe_part(burst(1), store.settings(), "en") is None
    assert m.transcribe(burst(1), store.settings()) == ("take1", "en")
    assert loads == ["small"] and m.fallback_from == "large-v3-turbo"


def test_going_back_after_a_broken_choice_loads_the_default(monkeypatch):
    """The chosen model won't load at all and the default didn't fit: the step-down stands in
    for the default, so going back must load that, not the broken choice again."""
    free = [1.0]
    fake_gpu(monkeypatch, free, [])
    fits = engine.load_whisper
    def load(name, device="cuda"):
        if name == "medium":
            raise ValueError("model.bin is corrupt")
        return fits(name, device)
    monkeypatch.setattr(engine, "load_whisper", load)
    monkeypatch.setattr(engine, "asr_model", lambda: "medium")
    m = engine.ModelManager(*engine.load_model())
    assert m.fallback_from == engine.short_name(engine.default_asr_model())
    tried = []
    free[0] = 40.0
    monkeypatch.setattr(engine, "load_whisper", lambda name, device="cuda": tried.append(name) or load(name, device))
    m.restore_if_room()
    assert tried == [engine.default_asr_model()] and m.fallback_from is None
    assert m.name == engine.short_name(engine.default_asr_model())


def test_take_after_none_fitted_loads_the_default_not_a_broken_choice(monkeypatch):
    fake_gpu(monkeypatch, [0.1], [], cpu=False)
    monkeypatch.setattr(engine, "asr_model", lambda: "medium")
    m = engine.ModelManager(None, None, engine.short_name(engine.default_asr_model()))
    tried = []
    monkeypatch.setattr(engine, "free_gpu_gb", lambda: 40.0)
    monkeypatch.setattr(engine, "load_whisper", lambda name, device="cuda": tried.append(name) or FakeModel())
    assert m.ensure_loaded()
    assert tried == [engine.default_asr_model()]


def test_cpu_fallback_that_downloads_its_model_says_so_once(monkeypatch):
    shown = []
    monkeypatch.setattr(desktop, "notify", lambda msg, **kw: shown.append(msg) or str(len(shown)))
    monkeypatch.setattr(engine, "model_downloaded", lambda name: False)
    monkeypatch.setattr(engine, "FasterWhisperModel", lambda name, device=None: FakeModel())
    monkeypatch.setattr(engine, "DEVICE", "cuda")
    assert engine.load_on_cpu() is not None
    assert [m for m in shown if m.startswith("Downloading")] == ["Downloading the speech model small…"]


def fake_parakeet(monkeypatch):
    """engine.Parakeet over a fake onnx_asr, and the list of the parts it's given."""
    parts = []
    model = types.SimpleNamespace(recognize=lambda audio, sample_rate: parts.append(audio) or "One two.")
    monkeypatch.setitem(sys.modules, "onnx_asr", types.SimpleNamespace(load_model=lambda *a, **k: model))
    monkeypatch.setattr(engine, "fetch_parakeet", lambda: "/models/parakeet")
    return engine.Parakeet(), parts


def test_parakeet_splits_a_long_take_at_its_quietest_spots(monkeypatch):
    """Its memory grows with the square of the length (10 GB for 6 minutes)."""
    model, parts = fake_parakeet(monkeypatch)
    audio = np.full(70 * store.RATE, 0.1, dtype=np.float32)
    audio[20 * store.RATE:int(20.3 * store.RATE)] = 0  # the pauses
    audio[45 * store.RATE:int(45.3 * store.RATE)] = 0
    segments, _ = model.transcribe(audio)
    assert [round(len(p) / store.RATE, 2) for p in parts] == [20.05, 25.05, 24.9]
    assert np.array_equal(np.concatenate(parts), audio)  # nothing lost or said twice
    assert engine.text_of(segments) == "One two. One two. One two."


def test_parakeet_runs_on_the_cpu_with_a_full_gpu(monkeypatch):
    monkeypatch.setattr(engine, "DEVICE", "cuda")
    monkeypatch.setattr(engine, "free_gpu_gb", lambda: 0.0)
    monkeypatch.setattr(engine, "model_downloaded", lambda name: True)
    fake, _ = fake_parakeet(monkeypatch)
    store.save_settings({"asr_model": engine.PARAKEET})
    model, name, replaced = engine.load_model()
    assert type(model) is type(fake) and (name, replaced) == (engine.PARAKEET, None)


def test_parakeet_never_stands_in_for_a_whisper_model(monkeypatch):
    """It's as small as `small`, but wouldn't know the user's vocabulary or, maybe, language."""
    fake_gpu(monkeypatch, [0.0], [])
    tried = []
    engine.load_smaller("large-v3", tried)
    assert "small" in tried and engine.PARAKEET not in tried


def test_parakeet_take_with_no_language_set_is_heard_once(monkeypatch):
    """It can't say which language it heard; the cleanup is then told to keep the transcript's."""
    model, parts = fake_parakeet(monkeypatch)
    models = engine.ModelManager(model, engine.PARAKEET)
    audio = np.full(2 * store.RATE, 0.1, dtype=np.float32)
    store.save_settings({"language": ""})
    assert models.transcribe(audio, store.settings()) == ("One two.", "")
    assert len(parts) == 1  # the first take too, whose prompt is guessed to be English


def test_parakeet_is_offered_only_with_its_library(monkeypatch):
    assert engine.PARAKEET in [m[0] for m in engine.asr_models()]
    monkeypatch.setattr(engine.importlib.util, "find_spec", lambda name: None)
    assert engine.PARAKEET not in [m[0] for m in engine.asr_models()]


@pytest.mark.parametrize("missing", [None, "encoder-model.int8.onnx"])
def test_parakeet_counts_as_downloaded_with_all_its_files(monkeypatch, missing):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo, f: None if f == missing else f"/x/{f}")
    assert engine.model_downloaded(engine.PARAKEET) is (missing is None)


def test_words_of_the_style_prompt_are_kept_from_a_model_that_never_saw_it(monkeypatch):
    """Whisper says its prompt back on near-silence; Parakeet gets none, so they were spoken."""
    model, parts = fake_parakeet(monkeypatch)
    model.model.recognize = lambda audio, sample_rate: parts.append(audio) or "This is a sentence."
    store.save_settings({"language": "en"})
    audio = np.full(2 * store.RATE, 0.1, dtype=np.float32)
    assert engine.ModelManager(model, engine.PARAKEET).transcribe(audio, store.settings()) == ("This is a sentence.", "en")
    assert len(parts) == 1  # nor run again without a prompt it doesn't have
