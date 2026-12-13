"""Switching the speech model: saving the choice and restarting the daemon with it, or
downloading a new one in the background while dictation goes on, then switching."""
import subprocess
import sys
import time

from tuxwhisper import client, desktop, engine, store


def switch_asr_model(name):
    """Save the speech model and restart the daemon with it (about 15 s); True if it restarted."""
    store.update_settings({"asr_model": name})
    try:
        if subprocess.run(["systemctl", "--user", "is-active", "-q", store.APP]).returncode:
            return False
        if store.waiting_path():  # the restarted daemon says when it's ready
            with open(store.waiting_path(), "w"):
                pass
        subprocess.run(["systemctl", "--user", "restart", store.APP])
    except OSError:  # no systemd (or it can't run): the daemon picks the model up when it's next started
        return False
    return True


# Longest a downloaded model waits for dictation to pause before switching anyway.
BETWEEN_TAKES_WAIT = 30 * 60


def wait_between_takes():
    """Wait until no take is recording or being pasted: restarting the daemon would lose it."""
    deadline = time.monotonic() + BETWEEN_TAKES_WAIT
    while client.request("busy", timeout=5) == "yes" and time.monotonic() < deadline:
        time.sleep(1)


def start_download(name):
    """Download model name in a background process of its own, which switches to it when done
    (see download_asr_model): it outlives the menu, and dictation goes on meanwhile."""
    store.set_pending_model(name)
    subprocess.Popen([sys.executable, "-P", "-m", store.APP, "download", name], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def download_asr_model(name):
    """`tuxwhisper download`: fetch a speech model while the daemon keeps dictating with the
    current one, then switch to it, unless another model was picked in the meantime."""
    size = engine.download_size(name)
    nid = desktop.notify(f"Downloading the speech model {name}…", persistent=True,
                         body="<i>" + (f"About {size}. " if size else "")
                         + "Keep dictating; TuxWhisper switches when it's done.</i>")
    try:
        if engine.DEVICE == "vulkan":
            engine.download_ggml(name)
        else:
            from faster_whisper.utils import download_model
            download_model(name)
    except Exception as e:  # noqa: BLE001 - any failure: say so and keep the current model
        desktop.close_notification(nid)
        if store.pending_model() == name:
            store.set_pending_model(None)
        desktop.notify(f"Couldn't download the speech model {name}", body="Still using the current one.",
                       level="error")
        sys.exit(f"download of {name} failed: {e}")
    desktop.close_notification(nid)
    if store.pending_model() != name:  # the user switched to another model while this downloaded
        return
    store.set_pending_model(None)
    wait_between_takes()
    if switch_asr_model(name):
        desktop.notify(f"Downloaded {name}", body="Switching to it now (about 15 seconds).")
    else:
        desktop.notify(f"Downloaded {name}", body="It's used from the next start of TuxWhisper.")
