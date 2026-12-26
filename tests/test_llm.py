"""Tests for the LLM cleanup."""
import http.server
import io
import threading
import urllib.error

import pytest
from conftest import notified

from tuxwhisper import llm, store


@pytest.mark.parametrize("minutes, keep_alive", [(30, "30m"), (0, "0m"), (-1, -1)])
def test_llm_keep_alive(minutes, keep_alive):
    with open(store.CONFIG, "w") as f:
        f.write(f"llm_unload_minutes = {minutes}\n")
    assert llm.llm_keep_alive() == keep_alive


@pytest.mark.parametrize("minutes", [0, 30])
def test_loading_keeps_the_model_for_the_cleanup_even_when_unloading_right_after_use(monkeypatch, minutes):
    with open(store.CONFIG, "w") as f:
        f.write(f"llm_unload_minutes = {minutes}\n")
    loaded = []
    def ollama(path, payload=None, timeout=30):  # like Ollama: keep_alive "0m" unloads at once
        if path == "/api/ps":
            return {"models": [{"name": "llama3.2:latest", "size": 2, "size_vram": 2}] if loaded else []}
        if payload.get("keep_alive") not in (0, "0m"):
            loaded.append(payload["keep_alive"])
        return {}
    monkeypatch.setattr(llm, "ollama", ollama)
    assert llm.rewrite_model_on_gpu()  # loaded and on the GPU, not "not enough GPU memory"
    assert loaded == ["5m" if minutes == 0 else f"{minutes}m"]


@pytest.mark.parametrize("text, cued", [
    ("let's meet on tuesday no wait wednesday", True),
    ("send it to john sorry i mean mike", True),
    ("at four actually make that five", True),
    ("call you tomorrow or rather friday", True),
    ("book six scratch that eight", True),
    ("report dot txt no no report dot md", True),
    ("what i mean is that the tests are flaky", False),
    ("is it tuesday or wednesday", False),
    ("there are no errors in the log", False),
    ("i actually liked the first version", False),
    ("send it to John, sorry, Jim.", True),
    ("Meet at four, make that five.", True),
    ("Tuesday, I meant Wednesday.", True),
    ("Can you make that call tomorrow?", False),
    ("I meant to tell you about the release.", False),
    ("Tell her I'm sorry about the delay.", False),
    ("I mean it, the tests are flaky.", False),
])
def test_self_correction_rule_only_for_correction_cues(text, cued):
    assert (llm.SELF_CORRECTION in llm.rewrite_task(text)) is cued
    assert llm.rewrite_task(text).startswith(llm.modes()[llm.current_mode()])


def test_context_size_grows_with_the_transcript():
    assert llm.context_size("x" * 1500, "word " * 50) == 4096
    assert llm.context_size("x" * 1500, "word " * 700) == 4096
    assert llm.context_size("x" * 1500, "word " * 1100) == 8192
    assert llm.context_size("x" * 1500, "word " * 3000) is None


@pytest.mark.parametrize("reply", [
    {"done_reason": "length", "prompt_eval_count": 10, "eval_count": 10},
    {"done_reason": "stop", "prompt_eval_count": 4070, "eval_count": 30},  # input was trimmed
])
def test_cleanup_that_ran_out_of_room_pastes_the_plain_transcript(monkeypatch, reply):
    monkeypatch.setattr(llm, "rewrite_model_on_gpu", lambda: True)
    monkeypatch.setattr(llm, "ollama", lambda path, payload, timeout=30: {
        **reply, "message": {"content": '{"cleaned": "half of it"}'}})
    assert llm.llm_cleanup("um the whole take", "en") == ("um the whole take", llm.TOO_LONG)
    assert notified == []  # the take decides whether to show it


def test_cleanup_without_token_counts_is_kept(monkeypatch):
    monkeypatch.setattr(llm, "rewrite_model_on_gpu", lambda: True)
    monkeypatch.setattr(llm, "ollama", lambda path, payload, timeout=30: {
        "done_reason": "stop", "prompt_eval_count": 0, "message": {"content": '{"cleaned": "The take."}'}})
    assert llm.llm_cleanup("um the take", "en") == ("The take.", None)


def test_far_too_long_take_skips_cleanup(monkeypatch):
    monkeypatch.setattr(llm, "rewrite_model_on_gpu", lambda: True)
    monkeypatch.setattr(llm, "ollama", lambda *a, **k: pytest.fail("should not be called"))
    text = "word " * 5000
    assert llm.llm_cleanup(text, "en") == (text, llm.TOO_LONG)


def test_warm_up_and_cleanup_use_the_same_context():
    assert llm.OLLAMA_OPTIONS["num_ctx"] == llm.context_size("x" * 1500, "word " * 300)


def test_cleanup_trusts_the_warm_up(monkeypatch):
    def checked():
        raise AssertionError("checked the GPU again")
    monkeypatch.setattr(llm, "rewrite_model_on_gpu", checked)
    monkeypatch.setattr(llm, "ollama", lambda path, payload, timeout=30: {
        "done_reason": "stop", "message": {"content": '{"cleaned": "The take."}'}})
    assert llm.llm_cleanup("um the take", "en", on_gpu=True) == ("The take.", None)


def test_modes_file_skips_comments_and_half_written_lines():
    with open(store.MODES_FILE, "w") as f:
        f.write("  # Indented => comment\n=> no name\nNo task =>\nTweet => Rewrite as a tweet.\n")
    found = llm.modes()
    assert found["Tweet"] == "Rewrite as a tweet."
    assert not {"# Indented", "", "No task"} & found.keys()


@pytest.mark.parametrize("model, listed", [
    ("llama3.2", "llama3.2:latest"),
    ("qwen3:8b", "qwen3:8b"),
    ("localhost:5000/team/m", "localhost:5000/team/m:latest"),  # a registry's port isn't a tag
])
def test_gpu_check_finds_the_model_ollama_lists(monkeypatch, model, listed):
    with open(store.CONFIG, "w") as f:
        f.write(f'rewrite_model = "{model}"\n')
    def ollama(path, payload=None, timeout=30):
        assert path == "/api/ps", "already loaded: nothing to load or unload"
        return {"models": [{"name": listed, "size": 2, "size_vram": 2}]}
    monkeypatch.setattr(llm, "ollama", ollama)
    assert llm.rewrite_model_on_gpu()


def test_context_size_allows_for_scripts_that_take_more_tokens_a_character():
    system = "x" * 1500
    assert llm.context_size(system, "word " * 600) == 4096   # 3000 letters of English
    assert llm.context_size(system, "字" * 3000) == 8192     # about a token a character


@pytest.mark.parametrize("body, notice", [
    (b'{"error":"model requires more system memory... cudaMalloc failed: out of memory"}',
     "Not enough GPU memory for LLM cleanup; pasted the plain transcript"),
    (b'{"error":"something else"}', "LLM cleanup failed"),
])
def test_cleanup_out_of_memory_says_so(monkeypatch, body, notice):
    import io
    import urllib.error
    monkeypatch.setattr(llm, "rewrite_model_on_gpu", lambda: True)
    def ollama(path, payload=None, timeout=30):
        raise urllib.error.HTTPError(path, 500, "error", {}, io.BytesIO(body))
    monkeypatch.setattr(llm, "ollama", ollama)
    text, why = llm.llm_cleanup("hello there", "en")
    assert text == "hello there" and why.title == notice and why.level == "warn"


def test_modes_file_that_is_not_utf8_still_gives_the_modes():
    with open(store.MODES_FILE, "wb") as f:
        f.write(b"Caf\xe9 => Rewrite in French.\nTweet => Rewrite as a tweet.\n")
    assert llm.modes()["Tweet"] == "Rewrite as a tweet."


def test_ollama_ignores_proxy_settings(monkeypatch):
    """A proxy in the environment must not see transcripts bound for Ollama."""
    class Ollama(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"models": []}')

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Ollama)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()  # quick to shut down
    try:
        store.save_settings({"ollama_url": f"http://127.0.0.1:{server.server_port}"})
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")  # nothing listens: a proxied request fails
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(name, raising=False)
        assert llm.ollama("/api/tags", timeout=5) == {"models": []}
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("failure, hint", [
    (urllib.error.URLError(ConnectionRefusedError(111, "Connection refused")), "is Ollama running?"),
    (urllib.error.HTTPError("/api/generate", 404, "Not Found", {}, io.BytesIO(b'{"error":"model not found"}')),
     "run: ollama pull llama3.2"),
])
def test_cleanup_failure_says_what_to_do(monkeypatch, failure, hint):
    def ollama(path, payload=None, timeout=30):
        raise failure
    monkeypatch.setattr(llm, "ollama", ollama)
    text, why = llm.llm_cleanup("hello there", "en")
    assert text == "hello there" and why.title == "LLM cleanup failed" and why.body.endswith(hint)


def test_ollama_address_is_read_on_each_request(monkeypatch):
    """Changed in the menu, it's used from the next cleanup: no restart."""
    asked = []
    class Reply:
        def __enter__(self):
            return io.BytesIO(b"{}")
        def __exit__(self, *exc):
            return False
    monkeypatch.setattr(llm.DIRECT, "open", lambda req, timeout: asked.append(req.full_url) or Reply())
    monkeypatch.setenv("OLLAMA_URL", "http://localhost:11434")
    llm.ollama("/api/tags")
    store.update_settings({"ollama_url": "http://gpu-box:11434"})
    llm.ollama("/api/tags")
    assert asked == ["http://localhost:11434/api/tags", "http://gpu-box:11434/api/tags"]


class FakeOllama:
    """Ollama's /api/ps and /api/generate for the warm-up: loading a model puts it in ps,
    with vram of its size on the GPU; generate_error makes loading fail instead."""

    def __init__(self, loaded=(), vram=1.0, generate_error=None):
        self.models = [{"name": n, "size": 1.0, "size_vram": vram} for n in loaded]
        self.vram, self.generate_error, self.generated = vram, generate_error, []

    def __call__(self, path, payload=None, timeout=30):
        if path == "/api/ps":
            return {"models": list(self.models)}
        assert path == "/api/generate"
        self.generated.append(payload)
        if payload.get("keep_alive") == 0:  # unload
            self.models = [m for m in self.models if not m["name"].startswith(payload["model"])]
            return {}
        if self.generate_error:
            raise self.generate_error
        name = payload["model"] if ":" in payload["model"].rsplit("/", 1)[-1] else payload["model"] + ":latest"
        self.models.append({"name": name, "size": 1.0, "size_vram": self.vram})
        return {}


@pytest.mark.parametrize(("model", "listed"), [
    ("llama3.2", "llama3.2:latest"),         # no tag: Ollama lists it as :latest
    ("qwen3:8b", "qwen3:8b"),
    ("registry.lan:5000/me/tiny", "registry.lan:5000/me/tiny:latest"),  # a port isn't a tag
])
def test_warm_up_finds_a_loaded_model_by_its_listed_name(monkeypatch, model, listed):
    store.save_settings({"rewrite_model": model})
    fake = FakeOllama(loaded=[listed])
    monkeypatch.setattr(llm, "ollama", fake)
    assert llm.rewrite_model_on_gpu() is True and fake.generated == []  # already there: not loaded again


def test_warm_up_loads_the_model_and_keeps_it_for_the_cleanup(monkeypatch):
    fake = FakeOllama()
    monkeypatch.setattr(llm, "ollama", fake)
    assert llm.rewrite_model_on_gpu() is True
    assert [p["keep_alive"] for p in fake.generated] == ["30m"]
    store.save_settings({"llm_unload_minutes": 0, "rewrite_model": "qwen3:8b"})  # unload right after use
    assert llm.rewrite_model_on_gpu() is True
    assert fake.generated[-1]["keep_alive"] == "5m"  # not 0: the cleanup that follows needs it


def test_model_that_spills_onto_the_cpu_is_unloaded_and_not_used(monkeypatch):
    fake = FakeOllama(vram=0.6)  # 60% on the GPU, the rest on the CPU: slow
    monkeypatch.setattr(llm, "ollama", fake)
    assert llm.rewrite_model_on_gpu() is False
    assert fake.generated[-1] == {"model": "llama3.2", "keep_alive": 0} and fake.models == []


def test_model_that_runs_out_of_gpu_memory_loading_is_not_used(monkeypatch):
    oom = urllib.error.HTTPError("/api/generate", 500, "error", {}, io.BytesIO(b'{"error":"out of memory"}'))
    monkeypatch.setattr(llm, "ollama", FakeOllama(generate_error=oom))
    assert llm.rewrite_model_on_gpu() is False


def test_warm_up_that_fails_otherwise_is_left_to_the_cleanup(monkeypatch):
    """The cleanup checks again and says what went wrong; the warm-up only logs it."""
    broken = urllib.error.HTTPError("/api/generate", 500, "error", {}, io.BytesIO(b'{"error":"bad model file"}'))
    monkeypatch.setattr(llm, "ollama", FakeOllama(generate_error=broken))
    with pytest.raises(urllib.error.HTTPError):
        llm.rewrite_model_on_gpu()
    assert llm.warm_rewrite_model() is None and notified == []


def test_cleanup_model_that_does_not_fit_on_the_gpu_is_not_asked(monkeypatch):
    monkeypatch.setattr(llm, "rewrite_model_on_gpu", lambda: False)
    monkeypatch.setattr(llm, "ollama", lambda *a, **k: pytest.fail("a model that doesn't fit was asked"))
    assert llm.llm_cleanup("hello there", "en") == ("hello there", llm.NO_GPU_MEMORY)


def test_cleanup_reply_that_is_not_json_pastes_the_plain_transcript(monkeypatch):
    monkeypatch.setattr(llm, "rewrite_model_on_gpu", lambda: True)
    monkeypatch.setattr(llm, "ollama", lambda *a, **k: {"message": {"content": "Sure! Here it is:"}})
    text, why = llm.llm_cleanup("hello there", "en")
    assert text == "hello there" and why.title == "LLM cleanup failed" and why.body.endswith(store.SEE_LOG)


def test_error_reply_that_can_t_be_read_still_gives_the_plain_text(monkeypatch):
    import io
    import urllib.error

    class Cut(io.BytesIO):
        def read(self, *a):
            raise ConnectionResetError(104, "Connection reset by peer")  # Ollama died mid-reply
    monkeypatch.setattr(llm, "rewrite_model_on_gpu", lambda: True)
    def ollama(path, payload=None, timeout=30):
        raise urllib.error.HTTPError(path, 500, "error", {}, Cut())
    monkeypatch.setattr(llm, "ollama", ollama)
    text, why = llm.llm_cleanup("hello there", "en")
    assert text == "hello there" and why.title == "LLM cleanup failed"


@pytest.mark.parametrize("lang, said", [("fr", "in French,"), ("", "in the same language,")])
def test_cleanup_names_the_language_or_keeps_the_transcript_s(monkeypatch, lang, said):
    """Parakeet doesn't say which language it heard."""
    sent = []
    def ollama(path, payload=None, timeout=5):
        sent.append(payload)
        return {"message": {"content": '{"cleaned": "Bonjour."}'}, "done_reason": "stop"}
    monkeypatch.setattr(llm, "ollama", ollama)
    llm.llm_cleanup("bonjour", lang, on_gpu=True)
    assert said in sent[0]["messages"][0]["content"]
