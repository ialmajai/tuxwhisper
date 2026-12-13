"""Tests for the daemon's socket server: starting once, its socket, and serving key presses."""
import contextlib
import fcntl
import os
import shutil
import socket
import stat
import tempfile
import threading
import time
import types

import pytest
from conftest import make_dictation, notified, wait_until

from tuxwhisper import desktop, engine, server, store


class Served(Exception):
    """Raised after the first connection, to end serve()'s accept loop."""


@pytest.fixture
def runtime(monkeypatch):
    """A short runtime dir: a Unix socket's path must fit in 108 bytes, and pytest's don't."""
    path = tempfile.mkdtemp(prefix="tw-")
    monkeypatch.setenv("XDG_RUNTIME_DIR", path)
    monkeypatch.setattr(server, "setup_logging", lambda: None)  # no handler piling up per test
    yield path
    shutil.rmtree(path, ignore_errors=True)


def serve_one(monkeypatch, d, send=b"toggle"):
    """Run serve() with d as the dictation until it has handled one connection that sends send."""
    monkeypatch.setattr(server.Dictation, "create", classmethod(lambda cls: d))

    class OneConnection:  # each connection's thread, run in place, then the loop is ended
        def __init__(self, target, args, daemon):
            self.target, self.args = target, args

        def start(self):
            self.target(*self.args)
            raise Served

    monkeypatch.setattr(server, "threading", types.SimpleNamespace(Thread=OneConnection))
    sock = server.sock_path()

    def press():
        with connect(sock) as c:
            c.sendall(send)
    threading.Thread(target=press, daemon=True).start()
    with pytest.raises(Served):
        server.serve()
    return sock


def connect(sock: str) -> socket.socket:
    """A key press's connection, once serve() listens. The socket file appears at bind(), a
    moment before listen(): a connect in between is refused, and the test would then wait in
    accept() forever."""
    found = []
    def connected():
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            c.connect(sock)
        except (FileNotFoundError, ConnectionRefusedError):
            c.close()
            return False
        found.append(c)
        return True
    wait_until(connected)
    return found[0]


def command(d, word: bytes) -> bytes:
    """Run handle() on one connection that sends word, as a key's client does; the reply."""
    a, b = socket.socketpair()
    with b:
        b.sendall(word)
        b.shutdown(socket.SHUT_WR)
        server.handle(d, a)
        return b.recv(16)


def test_serve_takes_key_presses_on_a_socket_only_the_user_can_open(monkeypatch, runtime):
    d = types.SimpleNamespace(presses=[])
    d.press = lambda rewrite=False: d.presses.append(rewrite)
    sock = server.sock_path()
    with open(sock, "w"):  # left by a daemon that crashed: replaced, not an error
        pass
    sock = serve_one(monkeypatch, d)
    assert d.presses == [False]
    assert stat.S_IMODE(os.stat(sock).st_mode) == 0o600


def test_serve_says_ready_to_a_user_who_pressed_while_it_started(monkeypatch, runtime):
    with open(store.waiting_path(), "w"):  # a key press found it down a moment ago
        pass
    d = types.SimpleNamespace(press=lambda rewrite=False: None)
    serve_one(monkeypatch, d)
    assert notified == ["TuxWhisper is ready"] and not os.path.exists(store.waiting_path())


def test_second_daemon_exits_while_the_first_holds_the_lock(monkeypatch, runtime):
    """The first one may still be loading its model, with no socket yet."""
    monkeypatch.setattr(server.Dictation, "create", classmethod(lambda cls: pytest.fail("loaded a second model")))
    with open(f"{server.sock_path()}.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="already running"):
            server.serve()


def test_live_daemon_s_socket_is_not_stolen(monkeypatch, runtime):
    monkeypatch.setattr(server.Dictation, "create", classmethod(lambda cls: pytest.fail("loaded a second model")))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as live:
        live.bind(server.sock_path())
        live.listen()
        with pytest.raises(SystemExit, match="already running"):
            server.serve()


def test_no_usable_model_says_what_to_do_then_exits(monkeypatch, runtime):
    def unavailable(cls):
        raise engine.ModelUnavailable("cuda unavailable (no driver)", desktop.Notice(
            "Dictation can't use the GPU", "Switch to the CPU", "error"))
    monkeypatch.setattr(server.Dictation, "create", classmethod(unavailable))
    with pytest.raises(SystemExit, match="cuda unavailable"):
        server.serve()
    assert notified == ["Dictation can't use the GPU"]
    assert not os.path.exists(server.sock_path())  # no socket for key presses to wait on


def test_connection_command_runs(monkeypatch):
    d = types.SimpleNamespace(presses=[])
    d.press = lambda rewrite=False: d.presses.append(rewrite)
    command(d, b"rewrite")
    assert d.presses == [True]


def test_unknown_command_is_logged_not_dropped_silently(monkeypatch, caplog):
    d = types.SimpleNamespace(press=lambda rewrite=False: pytest.fail("not a key command"))
    with caplog.at_level("INFO", logger="tuxwhisper"):
        command(d, b"togle")
    assert "unknown command 'togle'" in caplog.text


def test_connection_closed_without_a_command_is_not_logged_as_unknown(caplog):
    d = types.SimpleNamespace(press=lambda rewrite=False: pytest.fail("no command was sent"))
    with caplog.at_level("INFO", logger="tuxwhisper"):
        command(d, b"")  # e.g. daemon_running()'s probe
    assert "unknown command" not in caplog.text and notified == []


def test_failed_accept_or_thread_start_loses_one_press_not_the_daemon(monkeypatch, runtime, caplog):
    d = types.SimpleNamespace(presses=[])
    d.press = lambda rewrite=False: d.presses.append(rewrite)
    monkeypatch.setattr(server.Dictation, "create", classmethod(lambda cls: d))
    monkeypatch.setattr(server, "ACCEPT_PAUSE", 0)
    real_accept = socket.socket.accept
    accepts = []

    def accept(self):
        accepts.append(1)
        if len(accepts) == 1:
            raise OSError(24, "Too many open files")
        return real_accept(self)
    monkeypatch.setattr(socket.socket, "accept", accept)
    starts = []

    class Thread:  # the first handler can't start; the second runs, then the loop is ended
        def __init__(self, target, args, daemon):
            self.target, self.args = target, args

        def start(self):
            starts.append(1)
            if len(starts) == 1:
                raise RuntimeError("can't start new thread")
            self.target(*self.args)
            raise Served
    monkeypatch.setattr(server, "threading", types.SimpleNamespace(Thread=Thread))
    sock = server.sock_path()

    def press_twice():
        # The first waits out the failed accept and is dropped by the failed thread start: on a
        # busy CPU the server can close it before its send, which then fails. The second is
        # served. A third could reach a socket already closed.
        with connect(sock) as c, contextlib.suppress(OSError):
            c.sendall(b"toggle")
        with connect(sock) as c:
            c.sendall(b"toggle")
    presser = threading.Thread(target=press_twice, daemon=True)
    presser.start()
    with caplog.at_level("WARNING", logger="tuxwhisper"), pytest.raises(Served):
        server.serve()
    presser.join(5)
    assert d.presses == [False]
    assert "couldn't accept" in caplog.text and "couldn't handle" in caplog.text


def test_connection_that_sends_nothing_is_not_a_failed_command(monkeypatch):
    monkeypatch.setattr(server, "COMMAND_TIMEOUT", 0.05)
    d = types.SimpleNamespace(press=lambda rewrite=False: pytest.fail("no command was sent"))
    a, b = socket.socketpair()
    server.handle(d, a)
    assert notified == []
    b.close()


@pytest.mark.parametrize(("age", "said"), [(5, True), (server.READY_WAIT + 5, False)])
def test_start_says_ready_to_a_user_who_pressed_while_it_was_down(age, said):
    path = store.waiting_path()
    open(path, "w").close()
    os.utime(path, (time.time() - age,) * 2)
    server.say_ready()
    assert notified == (["TuxWhisper is ready"] if said else []) and not os.path.exists(path)
    server.say_ready()  # nobody waiting: nothing to say
    assert len(notified) == int(said)


def test_busy_while_a_take_records_or_waits_to_paste(monkeypatch):
    d = make_dictation(monkeypatch)
    def ask():
        return command(d, b"busy")
    assert ask() == b"no"
    d.toggle()
    assert ask() == b"yes"  # recording
    d.toggle()
    assert ask() == b"no"
    d.next_ticket += 1  # a stopped take waiting its turn to paste
    assert ask() == b"yes"


@pytest.mark.parametrize(("done", "reply"), [(True, b"ok"), (False, b"no")])
def test_retype_tells_the_correction_whether_it_was_typed(done, reply):
    assert command(types.SimpleNamespace(retype=lambda: done), b"retype") == reply


def test_command_that_fails_says_so_and_the_daemon_keeps_serving(monkeypatch):
    d = make_dictation(monkeypatch)
    def broken(rewrite=False):
        raise RuntimeError("boom")
    d.press = broken
    command(d, b"toggle")
    assert notified == ["TuxWhisper command failed"]
    assert command(d, b"busy") == b"no"


def test_save_command_runs(monkeypatch):
    d = types.SimpleNamespace(saves=[])
    d.save = lambda: d.saves.append(1)
    command(d, b"save")
    assert d.saves == [1]
