"""Tests for the key commands' side of the socket, and the key commands listed everywhere."""
import os
import subprocess
import sys
import types

import pytest
from conftest import notified

from tuxwhisper import client


def fake_systemctl(monkeypatch, state):
    """The daemon isn't answering and systemd reports it as state; the commands run are returned."""
    monkeypatch.setattr(client, "request", lambda cmd, timeout=5: None)
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: ran.append(cmd) or types.SimpleNamespace(
        returncode=0, stdout=state + "\n"))
    with pytest.raises(SystemExit):
        client.send("toggle")
    return ran


@pytest.mark.parametrize("state", ["failed", "inactive"])
def test_key_starts_the_daemon_when_it_is_not_running(monkeypatch, state):
    assert fake_systemctl(monkeypatch, state)[1:] == [["systemctl", "--user", "reset-failed", "tuxwhisper"],
                                                      ["systemctl", "--user", "start", "--no-block", "tuxwhisper"]]
    assert notified == ["Starting TuxWhisper…"]


@pytest.mark.parametrize("state", ["activating", "active"])
def test_key_does_not_restart_a_daemon_still_loading(monkeypatch, state):
    assert fake_systemctl(monkeypatch, state) == [["systemctl", "--user", "is-active", "tuxwhisper"]]
    assert notified == ["TuxWhisper is still starting"]


def test_cli_key_commands_import_only_the_socket_client():
    code = ("import sys; from tuxwhisper import asr, client; "
            "print([m for m in ('tuxwhisper.engine', 'tuxwhisper.llm', 'tuxwhisper.menu', "
            "'tuxwhisper.daemon', 'tuxwhisper.settings', 'tuxwhisper.desktop', 'dataclasses', 'subprocess', "
            "'urllib.request', 'http.client', 'tomllib', 'json', 'csv', 're', 'shutil') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_command_delivered_but_unanswered_in_time_is_not_a_daemon_that_is_down(tmp_path):
    """The daemon took the word (e.g. a long retype): the key must not report it as not running
    or start it again, as the Rust client doesn't."""
    import socket
    import threading
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(client.sock_path())
    srv.listen()
    held = []
    threading.Thread(target=lambda: held.append(srv.accept()[0]), daemon=True).start()  # never answers
    try:
        assert client.request("retype", timeout=0.1) == ""
    finally:
        srv.close()
        for c in held:
            c.close()


def test_held_key_with_the_daemon_down_says_so_once(monkeypatch):
    ran = fake_systemctl(monkeypatch, "activating")
    for _ in range(5):  # a held key's repeats
        ran += fake_systemctl(monkeypatch, "activating")
    assert ran == [["systemctl", "--user", "is-active", "tuxwhisper"]]
    assert notified == ["TuxWhisper is still starting"]


def test_manual_install_fills_the_launcher_s_placeholder():
    import pathlib
    root = pathlib.Path(__file__).parent.parent
    placeholder = (root / "packaging" / "tuxwhisper-settings.desktop").read_text().split('Exec="', 1)[1].split('"', 1)[0]
    assert f"s|{placeholder}|" in (root / "docs" / "manual-install.md").read_text()


def test_every_key_command_is_listed_everywhere_it_is_handled():
    """The key commands are spelled out in several places; a new one must reach them all."""
    import pathlib
    import re

    from tuxwhisper import asr, desktop
    root = pathlib.Path(__file__).parent.parent
    keys = set(desktop.GNOME_KEYS)
    assert keys == set(desktop.KEY_ACTIONS)
    assert keys == set(re.findall(r'"(\w+)"', re.search(r"COMMANDS = \{(.*)\}", (root / "uninstall.sh").read_text())[1]))
    install = (root / "install.sh").read_text()
    assert all(f'\\"$CMD\\" {cmd}' in install for cmd in keys)  # the list for other desktops
    assert all(f"tuxwhisper {cmd} " in asr.__doc__ for cmd in keys)
    sent = {"toggle", "rewrite", "save"}  # the ones the daemon runs; the others open dialogs
    rust = re.search(r"COMMANDS: \[&str; \d\] = \[(.*)\]", (root / "client-rs/src/main.rs").read_text())[1]
    assert set(re.findall(r'"(\w+)"', rust)) == sent
    server_src = (root / "tuxwhisper/server.py").read_text()
    assert all(f'cmd == "{cmd}"' in server_src for cmd in sent)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.skipif(not os.access(os.path.join(ROOT, ".venv", "bin", "python"), os.X_OK),
                    reason="asr runs the clone's .venv, which this checkout lacks")
def test_stray_module_in_the_current_folder_doesn_t_break_a_key(tmp_path):
    """Keys and the service run in the home folder: a socket.py there mustn't replace Python's."""
    import socket

    from tuxwhisper import store
    asr = os.path.join(ROOT, "asr")
    (tmp_path / "socket.py").write_text('raise SystemExit("imported the stray socket.py")\n')
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(tmp_path / f"{store.APP}.sock"))
        server.listen()
        server.settimeout(5)
        p = subprocess.Popen([asr, "toggle"], cwd=tmp_path, stderr=subprocess.PIPE, text=True,
                             env={"PATH": os.environ["PATH"], "XDG_RUNTIME_DIR": str(tmp_path),
                                  "TUXWHISPER_SLOW": "1"})  # the Python client, not the Rust one
        try:
            conn, _ = server.accept()
            with conn:
                got = conn.recv(64).decode()
        finally:
            _, err = p.communicate(timeout=10)
    assert got == "toggle" and p.returncode == 0, err


def test_nothing_listening_is_a_daemon_that_is_down(tmp_path):
    """So the key press goes on to start it."""
    assert not os.path.exists(client.sock_path())
    assert client.request("toggle", timeout=0.1) is None


@pytest.mark.parametrize("reply", ["", None])
def test_key_stays_long_enough_for_systemd_to_see_it(monkeypatch, reply):
    """Also a held key's repeats while the daemon is down (None)."""
    import time
    monkeypatch.setattr(client, "request", lambda cmd, timeout=5: reply)
    monkeypatch.setattr(client, "repeated_press", lambda: True)
    slept = []
    monkeypatch.setattr(time, "sleep", slept.append)
    try:
        client.send("toggle")
    except SystemExit:
        pass
    assert slept == [0.25]  # one that exits at once leaves an empty scope behind
