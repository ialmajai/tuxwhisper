"""Saving takes for fine-tuning: the save key's last take, its check dialog and the files."""
import contextlib
import csv
import datetime
import errno
import io
import logging
import os
import threading
import time
import wave
from dataclasses import dataclass
from typing import Any

from tuxwhisper import desktop, store

log = logging.getLogger(__name__)


@dataclass
class Take:
    """A transcribed take, kept for the save key: its audio, Whisper's text (matching the
    audio), its history entry once pasted, and its number among the daemon's takes."""
    audio: Any
    text: str
    entry: dict | None = None
    id: int = 0


class Recordings:
    """The last take, until the save key takes it, and writing it to the recordings folder."""

    def __init__(self):
        self.lock = threading.Lock()
        self.last_take: Take | None = None
        self.takes = 0  # counts takes, so a cancelled save can tell whether a newer one came
        self.last_save = 0.0

    def keep(self, audio: Any, text: str) -> Take:
        """Make a new take the one the save key offers."""
        with self.lock:
            self.takes += 1
            take = self.last_take = Take(audio, text, id=self.takes)
        return take

    def save(self, repeat_window: float) -> None:
        """Offer to save the last take for fine-tuning, after the user checks its transcript.
        A press within repeat_window of the last save is the key's auto-repeat."""
        with self.lock:  # each take is saved at most once
            take, self.last_take = self.last_take, None
        now = time.monotonic()
        repeat, self.last_save = now - self.last_save < repeat_window, now
        if take is None:
            if not repeat:  # not the auto-repeat of the key that just saved, or just said this
                desktop.notify("Nothing to save")
            return
        # Ask first, off the socket loop: dictation keys keep working while the dialog is open.
        threading.Thread(target=self.confirm_save, args=(take,), daemon=True).start()

    def confirm_save(self, take: Take) -> None:
        """Show the transcript for checking (a saved one must match the audio exactly), then
        save. Cancelled or failed: nothing is saved, and the take can still be saved with the key."""
        text = take.text
        # Corrected since (Correct last transcript): offer the fix, unless the cleanup or a
        # replacement rule changed the text, which then no longer matches the audio.
        current = store.find_history_entry(take.entry) if take.entry else None
        if current and not current.get("rewritten") and not current.get("replaced"):
            text = current["text"]
        try:
            confirmed = desktop.edit_text(text, "Save for fine-tuning", "Save",
                                          "Check the transcript matches what you said, then Save. "
                                          "Cancel keeps it until your next dictation, to save later.")
        except Exception:  # e.g. no dialog tool: say so rather than seem to ignore the key
            log.exception("save dialog failed")
            desktop.notify("Couldn't open the save dialog", body=store.SEE_LOG,
                           level="error")
            self.restore_take(take)
            return
        if confirmed is None or not confirmed.strip():
            self.restore_take(take)
            return
        try:
            self.write_recording(take.audio, confirmed.strip(), take.entry)
        except Exception as e:  # e.g. a full disk: keep the take for another try
            log.exception("couldn't save the recording")
            desktop.notify("Couldn't save the recording", body=write_error(e), level="error")
            self.restore_take(take)

    def restore_take(self, take: Take) -> None:
        """Let the save key offer take again, unless a newer take came while its dialog was open."""
        with self.lock:
            if self.last_take is None and self.takes == take.id:
                self.last_take = take

    def write_recording(self, audio: Any, text: str, entry: dict | None) -> None:
        """Write the take as recordings/<timestamp>.wav + a row in metadata.csv (Hugging Face
        `audiofolder` layout), and note it on its history entry for Correct last transcript."""
        import numpy as np
        os.makedirs(store.RECORDINGS, mode=0o700, exist_ok=True)
        os.chmod(store.RECORDINGS, 0o700)  # voice data: only you can read it
        stamp, n = datetime.datetime.now().strftime("%Y%m%d-%H%M%S"), 1
        while True:  # two takes saved in the same second get -2, -3...: never overwrite one
            name = f"{stamp}{f'-{n}' if n > 1 else ''}.wav"
            try:
                f = open(os.path.join(store.RECORDINGS, name), "xb")  # noqa: SIM115 - closed by the with below
                break
            except FileExistsError:
                n += 1
        path = os.path.join(store.RECORDINGS, name)
        try:
            with f, wave.open(f, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(store.RATE)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        except BaseException:  # e.g. a full disk: no half-written file without a transcript row
            with contextlib.suppress(OSError):
                os.remove(path)
            raise
        meta = os.path.join(store.RECORDINGS, "metadata.csv")
        with store.file_lock(meta):
            new = not os.path.exists(meta)
            try:  # e.g. an unreadable table: no .wav without its transcript row
                takes, frames = (0, 0) if new else store.dataset_frames(meta)  # before this take's row
                old = ""
                if not new:
                    with open(meta, newline="") as table:
                        old = table.read()
                if old and not old.endswith("\n"):  # saved by an editor without a final newline
                    old += "\r\n"
                rows = io.StringIO()
                out = csv.writer(rows)
                if new:
                    out.writerow(["file_name", "transcription"])
                out.writerow([name, text])
                # Whole or not at all: an append cut off by a full disk would leave half a row,
                # which the next take's row would run on from.
                store.atomic_write(meta, old + rows.getvalue())
            except BaseException:
                with contextlib.suppress(OSError):
                    os.remove(path)
                raise
            takes, frames = takes + 1, frames + len(audio)
        seconds = frames / store.RATE
        total = f"{seconds / 60:.0f} min" if seconds >= 60 else f"{seconds:.0f} s"
        # Linked only to its own transcript: with none (nothing was pasted, or the save came
        # before the cleanup's paste), Correct last transcript would otherwise fix this
        # recording with an earlier take's text.
        if entry:
            try:  # the recording is saved: a history that can't be written mustn't say otherwise
                store.update_history_entry(entry, recording=name, saved=text)
            except Exception:
                log.exception("couldn't note the recording on its transcript")
        saved = f"{desktop.plural(takes, 'recording', 'recordings')}, {total}"
        log.info(f"saved {name} ({saved})")
        desktop.notify(f"Saved ({saved})")


def write_error(e: BaseException) -> str:
    """A failed save in plain words: the common causes said plainly, anything else as is."""
    if isinstance(e, OSError) and e.errno == errno.ENOSPC:
        return "The disk is full."
    if isinstance(e, OSError) and e.errno in (errno.EACCES, errno.EPERM):
        return f"No permission to write to {store.RECORDINGS}."
    return str(e)
