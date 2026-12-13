"""Tests for the `tuxwhisper` command: what each subcommand runs, and its start-up chores."""
import os
import sys
import sysconfig

import pytest
from conftest import notified

from tuxwhisper import (
    __version__,
    asr,
    client,
    correct,
    desktop,
    menu,
    model_switch,
    server,
    store,
)


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["tuxwhisper", *args])
    asr.main()


@pytest.fixture
def calls(monkeypatch):
    """Record what each subcommand would start, instead of starting it."""
    got = []
    monkeypatch.setattr(asr, "migrate_old_files", lambda: got.append("migrate"))
    monkeypatch.setattr(asr, "add_library_path", lambda: got.append("libs"))
    monkeypatch.setattr(server, "serve", lambda: got.append("serve"))
    monkeypatch.setattr(client, "send", lambda cmd: got.append(f"send {cmd}"))
    monkeypatch.setattr(menu, "with_service_env", lambda: got.append("service env"))
    monkeypatch.setattr(menu, "settings_menu", lambda: got.append("menu"))
    monkeypatch.setattr(correct, "correct_last", lambda: got.append("correct"))
    monkeypatch.setattr(model_switch, "download_asr_model", lambda name: got.append(f"download {name}"))
    monkeypatch.setattr(desktop, "bind_gnome", lambda: got.append("bind"))
    monkeypatch.setattr(asr, "run_script", lambda name, args: got.append(f"{name} {' '.join(args)}".strip()))
    monkeypatch.setattr(store, "single_instance", lambda name: True)  # no window of it open yet
    return got


@pytest.mark.parametrize(("args", "expected"), [
    (["serve"], ["migrate", "libs", "serve"]),
    (["toggle"], ["send toggle"]),
    (["rewrite"], ["send rewrite"]),
    (["save"], ["send save"]),
    (["settings"], ["migrate", "service env", "menu"]),
    (["correct"], ["correct"]),
    (["bind"], ["bind"]),
    (["download", "medium"], ["download medium"]),
    (["setup", "--engine=cpu"], ["install.sh --engine=cpu"]),
    (["uninstall"], ["uninstall.sh"]),
])
def test_each_command_runs_its_part(monkeypatch, calls, args, expected):
    run(monkeypatch, *args)
    assert calls == expected


@pytest.mark.parametrize("cmd", ["settings", "correct"])
def test_window_already_open_isn_t_opened_again(monkeypatch, calls, cmd):
    """A held key re-runs its shortcut: one window, not one per repeat."""
    monkeypatch.setattr(store, "single_instance", lambda name: False)
    run(monkeypatch, cmd)
    assert calls == (["migrate"] if cmd == "settings" else [])


def test_window_that_fails_to_open_says_so_and_how_to_see_why(monkeypatch, calls):
    def broken():
        raise RuntimeError("yad failed (70)")
    monkeypatch.setattr(menu, "settings_menu", broken)
    with pytest.raises(RuntimeError):
        run(monkeypatch, "settings")
    assert notified == ["Couldn't open the settings menu"]


def test_help_and_version_print_and_succeed(monkeypatch, calls, capsys):
    run(monkeypatch, "--help")
    assert "tuxwhisper setup" in capsys.readouterr().out
    run(monkeypatch, "--version")
    assert capsys.readouterr().out == f"tuxwhisper {__version__}\n"
    assert calls == []


@pytest.mark.parametrize("args", [[], ["dictate"], ["download"]])
def test_unknown_or_incomplete_command_shows_the_usage_and_fails(monkeypatch, calls, args):
    with pytest.raises(SystemExit) as exited:
        run(monkeypatch, *args)
    assert exited.value.code == asr.__doc__ and calls == []


def test_run_script_passes_the_command_and_python_and_its_exit_code(monkeypatch):
    ran = []
    monkeypatch.setattr("subprocess.call", lambda cmd, env: ran.append((cmd, env)) or 3)
    monkeypatch.setenv("TUXWHISPER_CMD", "/clone/asr")
    with pytest.raises(SystemExit) as exited:
        asr.run_script("install.sh", ["--engine=cpu"])
    (cmd, env), = ran
    packaged = os.path.join(os.path.dirname(asr.__file__), "data", "install.sh")
    script = packaged if os.path.exists(packaged) else os.path.join(store.OLD_REPO, "install.sh")
    assert cmd == ["bash", script, "--engine=cpu"] and exited.value.code == 3
    assert env["TUXWHISPER_CMD"] == "/clone/asr" and env["TUXWHISPER_PY"] == sys.executable


def test_old_clone_files_move_once_and_never_overwrite(monkeypatch, tmp_path):
    old, config = tmp_path / "clone", tmp_path / "config"
    old.mkdir()
    (old / "vocab.txt").write_text("Kubernetes\n")
    (old / "modes.txt").write_text("Tweet => short\n")
    config.mkdir()
    (config / "modes.txt").write_text("Mine => kept\n")
    monkeypatch.setattr(store, "OLD_REPO", str(old))
    monkeypatch.setattr(store, "CONFIG_DIR", str(config))
    monkeypatch.setattr(store, "RECORDINGS", str(tmp_path / "recordings"))
    asr.migrate_old_files()
    assert (config / "vocab.txt").read_text() == "Kubernetes\n" and not (old / "vocab.txt").exists()
    assert (config / "modes.txt").read_text() == "Mine => kept\n" and (old / "modes.txt").exists()


@pytest.mark.parametrize(("already", "restarts"), [({}, True), ({"TUXWHISPER_LIBS_SET": "1"}, False)])
def test_cuda_libraries_inside_site_packages_are_put_on_the_library_path(monkeypatch, tmp_path, already, restarts):
    """The dynamic loader reads LD_LIBRARY_PATH only at start: set it and start again, once."""
    for lib in ("nvidia/cudnn/lib", "nvidia/cublas/lib"):
        (tmp_path / lib).mkdir(parents=True)
    monkeypatch.setattr(sysconfig, "get_paths", lambda: {"purelib": str(tmp_path)})
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/lib")
    monkeypatch.delenv("TUXWHISPER_LIBS_SET", raising=False)
    for k, v in already.items():
        monkeypatch.setenv(k, v)
    execs = []
    monkeypatch.setattr(os, "execve", lambda exe, argv, env: execs.append(env))
    asr.add_library_path()
    assert bool(execs) == restarts
    if restarts:
        assert execs[0]["LD_LIBRARY_PATH"] == f"{tmp_path}/nvidia/cudnn/lib:{tmp_path}/nvidia/cublas/lib:/opt/lib"
        assert execs[0]["TUXWHISPER_LIBS_SET"] == "1"


def test_library_path_already_set_doesn_t_restart(monkeypatch, tmp_path):
    (tmp_path / "nvidia/cudnn/lib").mkdir(parents=True)
    monkeypatch.setattr(sysconfig, "get_paths", lambda: {"purelib": str(tmp_path)})
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{tmp_path}/nvidia/cudnn/lib")
    monkeypatch.delenv("TUXWHISPER_LIBS_SET", raising=False)
    monkeypatch.setattr(os, "execve", lambda *a: pytest.fail("restarted"))
    asr.add_library_path()


def test_installed_command_exits_0_for_help_and_version_and_1_for_nonsense():
    """As a real process, the way shortcuts and scripts see it."""
    import subprocess
    def run(*args):
        return subprocess.run([sys.executable, "-m", "tuxwhisper", *args], capture_output=True, text=True)
    help_, version, nonsense = run("--help"), run("--version"), run("nonsense")
    assert help_.returncode == 0 and "tuxwhisper setup" in help_.stdout
    assert version.returncode == 0 and version.stdout.strip() == f"tuxwhisper {__version__}"
    assert nonsense.returncode == 1
