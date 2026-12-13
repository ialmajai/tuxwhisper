"""The daemon's socket: the key commands reach the running dictation through it."""
import fcntl
import logging
import os
import socket
import sys
import threading
import time

from tuxwhisper import __version__, desktop, engine, store
from tuxwhisper.client import sock_path
from tuxwhisper.daemon import Dictation

log = logging.getLogger(__name__)


def daemon_running(sock: str) -> bool:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(sock)
        return True
    except OSError:
        return False


def setup_logging() -> None:
    """TuxWhisper's log as plain lines on stdout, which journald keeps. Only ours: the speech
    libraries' own info messages would flood it."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    log = logging.getLogger(store.APP)
    log.addHandler(handler)
    log.setLevel(logging.INFO)


# A press or model switch this recent is still waiting for the daemon; an older one gave up.
# Generous: a first start downloads the model (minutes on a slow line).
READY_WAIT = 600


def say_ready() -> None:
    """Tell a user who pressed a key while TuxWhisper was starting that it's up now."""
    path = store.waiting_path()
    if not path:
        return
    try:
        waited = time.time() - os.stat(path).st_mtime < READY_WAIT
        os.unlink(path)
    except OSError:
        return
    if waited:
        desktop.notify("TuxWhisper is ready", body="Press your dictation key to start.")


def serve() -> None:
    setup_logging()
    log.info(
        f"TuxWhisper {__version__}, {engine.DEVICE}, {os.environ.get('XDG_SESSION_TYPE') or 'unknown'} session")
    sock = sock_path()
    # Held for the daemon's lifetime: a second daemon started during the first one's model
    # load (~15 s, before the socket exists) would otherwise steal the socket and orphan it.
    with open(f"{sock}.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"{store.APP} daemon is already running")
        if daemon_running(sock):  # don't steal the socket from a live daemon
            sys.exit(f"{store.APP} daemon is already running")
        desktop.close_stale_notifications()  # left open by a daemon that crashed or restarted mid-recording
        desktop.unmute_stale_streams()  # and other apps' sound, muted for that recording
        try:
            d = Dictation.create()
        except engine.ModelUnavailable as e:
            desktop.show(e.notice)  # the daemon decides: it's about to exit, so say what to do
            sys.exit(str(e))
        if os.path.exists(sock):  # stale socket from a daemon that didn't exit cleanly
            os.unlink(sock)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
            srv.bind(sock)
            os.chmod(sock, 0o600)
            srv.listen()
            say_ready()
            while True:
                try:
                    conn, _ = srv.accept()
                except OSError as e:  # e.g. too many open files: one press lost, not the daemon
                    log.warning(f"couldn't accept a key press: {e}")
                    time.sleep(ACCEPT_PAUSE)
                    continue
                # Each in its own thread: a client that sends nothing, or a long retype, must
                # not hold up the next key press.
                try:
                    threading.Thread(target=handle, args=(d, conn), daemon=True).start()
                except RuntimeError as e:  # can't start a thread (out of memory): drop this one
                    log.warning(f"couldn't handle a key press: {e}")
                    conn.close()
                    time.sleep(ACCEPT_PAUSE)

COMMAND_TIMEOUT = 2  # seconds for a client to send its word
ACCEPT_PAUSE = 0.1  # after a failed accept: a lasting failure must not spin the loop


def handle(d: Dictation, conn: socket.socket) -> None:
    """Run one connection's command."""
    cmd = ""
    try:
        with conn:
            conn.settimeout(COMMAND_TIMEOUT)
            try:
                cmd = conn.recv(64).decode(errors="replace").strip()
            except TimeoutError:
                return  # connected and sent nothing (a probe, not a key): nothing to report
            if not cmd:
                return  # connected and closed (a probe, or a key client that gave up waiting)
            if cmd == "retype":  # the caller waits, so its next dialog can't steal the focus
                conn.settimeout(None)
                conn.sendall(b"ok" if d.retype() else b"no")
                return
            if cmd == "busy":  # a model download waits for this before restarting the daemon
                conn.sendall(b"yes" if d.busy() else b"no")
                return
        if cmd == "toggle":
            d.press()
        elif cmd == "rewrite":
            d.press(rewrite=True)
        elif cmd == "save":
            d.save()
        else:  # e.g. a typo in a hand-made shortcut, which would otherwise do nothing, silently
            log.info(f"unknown command {cmd!r}")
    except Exception:  # one failed command must not stop dictation
        log.exception(f"command {cmd!r} failed")
        desktop.notify("TuxWhisper command failed", body=store.SEE_LOG,
                       level="error")
