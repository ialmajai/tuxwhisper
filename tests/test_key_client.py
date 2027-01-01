"""Tests for the Rust key-press client (client-rs), run against a fake daemon socket."""
import os
import socket
import subprocess
import threading
import time

import pytest

from tuxwhisper import store

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = os.path.join(ROOT, "client-rs", "target", "release", "tuxwhisper-key")
pytestmark = pytest.mark.skipif(not os.access(KEY, os.X_OK), reason="client-rs isn't built (cargo build --release)")


@pytest.fixture
def fake_daemon(tmp_path):
    """Starts a listener on the daemon's socket in tmp_path, which returns the list each received
    command goes to; it stops with the test, also when no key reached it."""
    stop = threading.Event()
    def start(reply_after=0.0):
        got = []
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(os.path.join(tmp_path, f"{store.APP}.sock"))  # where the Python client looks
        server.listen()
        server.settimeout(0.05)
        def serve():
            with server:
                while not stop.is_set():
                    try:
                        conn, _ = server.accept()
                    except TimeoutError:
                        continue
                    with conn:
                        got.append(conn.recv(64).decode())
                        time.sleep(reply_after)  # the daemon closes the connection to answer
                    return
        threading.Thread(target=serve, daemon=True).start()
        return got
    yield start
    stop.set()


def python_client(tmp_path):
    """A stand-in for the Python client: notes how it was run, in tmp_path/fallback."""
    script = tmp_path / "python-client"
    script.write_text('#!/bin/sh\necho "$TUXWHISPER_SLOW $*" > "$(dirname "$0")/fallback"\n')
    script.chmod(0o755)
    return str(script)


def run(args, tmp_path, cwd=None, **env):
    return subprocess.run(args, env={"PATH": os.environ["PATH"], "XDG_RUNTIME_DIR": str(tmp_path),
                                     "TUXWHISPER_CMD": python_client(tmp_path), **env},
                          cwd=cwd, capture_output=True, text=True, timeout=10)


@pytest.mark.parametrize("cmd", ["toggle", "rewrite", "save"])
def test_key_reaches_the_daemon_without_python(tmp_path, fake_daemon, cmd):
    got = fake_daemon()
    r = run([KEY, cmd], tmp_path)
    assert r.returncode == 0 and got == [cmd]
    assert not (tmp_path / "fallback").exists()


def test_stays_long_enough_for_systemd_to_see_it(tmp_path, fake_daemon):
    fake_daemon()
    start = time.monotonic()
    run([KEY, "toggle"], tmp_path)
    assert time.monotonic() - start >= 0.25  # one that exits at once leaves an empty scope behind


def test_no_daemon_hands_the_key_to_the_python_client(tmp_path):
    r = run([KEY, "toggle"], tmp_path)  # no socket: the Python client starts the daemon or says why
    assert r.returncode == 0
    assert (tmp_path / "fallback").read_text().strip() == "1 toggle"


def test_empty_runtime_dir_goes_to_the_python_client(tmp_path, fake_daemon):
    got = fake_daemon()  # a socket in the current folder must not be used
    r = run([KEY, "toggle"], tmp_path, cwd=tmp_path, XDG_RUNTIME_DIR="")
    assert r.returncode == 0 and got == []
    assert (tmp_path / "fallback").read_text().strip() == "1 toggle"


def test_daemon_that_stopped_accepting_goes_to_the_python_client(tmp_path):
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(os.path.join(tmp_path, f"{store.APP}.sock"))
    server.listen(1)  # never accepts, as when the daemon is frozen
    queued = []
    with server:
        while True:  # fill its queue, so a further connect has to wait for room
            c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            c.setblocking(False)
            try:
                c.connect(server.getsockname())
            except BlockingIOError:
                c.close()
                break
            queued.append(c)
        start = time.monotonic()
        r = run([KEY, "toggle"], tmp_path)
        took = time.monotonic() - start
        for c in queued:
            c.close()
    assert r.returncode == 0 and took < 5
    assert (tmp_path / "fallback").read_text().strip() == "1 toggle"


def test_slow_reply_is_not_followed_by_a_second_send(tmp_path, fake_daemon):
    got = fake_daemon(reply_after=0.5)
    r = run([KEY, "toggle"], tmp_path)
    assert r.returncode == 0 and got == ["toggle"]  # a second toggle would undo the first
    assert not (tmp_path / "fallback").exists()


def test_other_commands_go_to_the_python_client(tmp_path, fake_daemon):
    got = fake_daemon()
    run([KEY, "settings"], tmp_path)
    assert got == [] and (tmp_path / "fallback").read_text().strip() == "1 settings"


def test_argument_that_isn_t_utf8_goes_to_the_python_client(tmp_path):
    r = run([KEY, b"a\xffb"], tmp_path)
    assert r.returncode == 0 and (tmp_path / "fallback").exists()  # no panic


def test_wrapper_sends_key_presses_through_the_rust_client(tmp_path, fake_daemon):
    got = fake_daemon()
    r = run([os.path.join(ROOT, "asr"), "toggle"], tmp_path, TUXWHISPER_CMD="")
    assert r.returncode == 0 and got == ["toggle"]
