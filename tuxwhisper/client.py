"""The key commands' side of the daemon's socket: kept apart from the daemon so a key press
imports only this, not the speech or LLM code (tens of ms on every press). desktop and
subprocess are imported only when something has gone wrong: a press that reaches the daemon
needs neither, and together they cost it 10 ms."""
import os
import socket
import sys

from tuxwhisper import store


def sock_path() -> str:
    # XDG_RUNTIME_DIR is private to the user (0700); a shared fallback like /tmp would let
    # other local users reach the socket, so refuse to run without it.
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime:  # an OSError, so callers such as request() handle it instead of exiting
        from tuxwhisper import desktop
        desktop.notify("TuxWhisper needs a desktop session", body="XDG_RUNTIME_DIR is not set.", level="error")
        raise OSError("XDG_RUNTIME_DIR is not set; run this from a desktop session")
    return os.path.join(runtime, f"{store.APP}.sock")


def request(cmd: str, timeout: float = 60) -> str | None:
    """Send cmd to the daemon and wait for its reply; None if it isn't running."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(sock_path())
            s.sendall(cmd.encode())
            s.shutdown(socket.SHUT_WR)
            try:
                return s.recv(16).decode()
            except TimeoutError:
                return ""  # delivered, but the daemon is busy: not "isn't running" (the Rust client agrees)
    except OSError:
        return None


# Seconds between presses that count as one: a held key repeats about 30 times a second, and
# each repeat would otherwise check systemd and show its own notice.
PRESS_BURST = 3


def repeated_press() -> bool:
    """Whether another press found the daemon down within PRESS_BURST s (and said so)."""
    path = store.waiting_path()
    if not path:
        return False
    import time
    try:
        repeated = time.time() - os.stat(path).st_mtime < PRESS_BURST
    except FileNotFoundError:
        repeated = False
    with open(path, "w"):  # every press: a held key stays one burst
        pass
    return repeated


# Seconds a key command stays after its work is done: one that is gone before systemd has put it
# in the scope GNOME makes for it leaves that scope behind (LINGER in client-rs/src/main.rs).
LINGER = 0.25


def send(cmd: str) -> None:
    """Send a key's command to the daemon; it answers by closing the connection."""
    import time
    if request(cmd, timeout=5) is not None:
        time.sleep(LINGER)
    else:
        if repeated_press():
            time.sleep(LINGER)
            sys.exit(1)
        import subprocess

        from tuxwhisper import desktop
        state = subprocess.run(["systemctl", "--user", "is-active", store.APP],
                               capture_output=True, text=True).stdout.strip()
        if state in ("active", "activating"):  # loading its model: the socket isn't up yet
            desktop.notify("TuxWhisper is still starting", body="Try again in a few seconds.", level="warn")
            sys.exit(1)
        # Not running, e.g. systemd gave up after repeated start failures: start it again
        # rather than leave the key doing nothing.
        subprocess.run(["systemctl", "--user", "reset-failed", store.APP], capture_output=True)
        started = subprocess.run(["systemctl", "--user", "start", "--no-block", store.APP],
                                 capture_output=True).returncode == 0
        desktop.notify("Starting TuxWhisper…" if started else "TuxWhisper isn't running",
                       body="Try again in about 15 seconds." if started
                       else "Start it with: systemctl --user start tuxwhisper",
                       level="info" if started else "error")
        sys.exit(1)
