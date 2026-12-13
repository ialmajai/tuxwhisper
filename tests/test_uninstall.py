"""uninstall.sh, run for real with gsettings, systemctl and sudo faked on PATH."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "org.gnome.settings-daemon.plugins.media-keys"

# One TuxWhisper binding and one from another app; writes are logged, and FAIL_SET makes `set` fail.
GSETTINGS = f"""#!/bin/bash
echo "$*" >> "$LOG"
case "$1 $2 $3" in
  "list-schemas  ") echo {SCHEMA} ;;
  "get {SCHEMA} custom-keybindings") echo "['/k/ours/', '/k/other/']" ;;
  "get {SCHEMA}.custom-keybinding:/k/ours/ command") echo "'tuxwhisper toggle'" ;;
  "get {SCHEMA}.custom-keybinding:/k/other/ command") echo "'gnome-terminal'" ;;
  set*) [ -z "$FAIL_SET" ] ;;
esac
"""


def uninstall(tmp_path, **env):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in [("gsettings", GSETTINGS), ("systemctl", "#!/bin/sh\n"), ("sudo", "#!/bin/sh\nexit 1\n")]:
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    home = tmp_path / "home"
    apps = home / ".local/share/applications"
    apps.mkdir(parents=True)
    (apps / "tuxwhisper-settings.desktop").write_text("")
    log = tmp_path / "gsettings.log"
    run = subprocess.run(
        ["bash", str(ROOT / "uninstall.sh")], cwd=home, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=30,
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(home), "LOG": str(log),
             "TUXWHISPER_PY": sys.executable, **env})
    return run, log.read_text(), apps / "tuxwhisper-settings.desktop"


def test_removes_only_our_shortcut_despite_a_stray_module(tmp_path):
    (tmp_path / "home").mkdir()
    (tmp_path / "home/shlex.py").write_text('raise SystemExit("stray shlex.py imported")\n')
    run, log, launcher = uninstall(tmp_path)
    assert run.returncode == 0, run.stderr
    assert "Removed 1 keyboard shortcut(s)." in run.stdout
    assert f"reset-recursively {SCHEMA}.custom-keybinding:/k/ours/" in log
    assert f"set {SCHEMA} custom-keybindings ['/k/other/']" in log
    assert not launcher.exists()


def test_failed_shortcut_removal_still_finishes_the_uninstall(tmp_path):
    run, _, launcher = uninstall(tmp_path, FAIL_SET="1")
    assert run.returncode == 0, run.stderr
    assert "Couldn't remove the keyboard shortcuts" in run.stdout
    assert not launcher.exists()
    assert "Left in place" in run.stdout


def test_lists_the_model_folder_hf_home_points_at(tmp_path):
    run, _, _ = uninstall(tmp_path, HF_HOME="/models/hf")
    assert "/models/hf  (downloaded models" in run.stdout
