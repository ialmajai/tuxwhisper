"""One stopped take, from audio to text at the cursor: transcription, cleanup and pasting."""
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any

from tuxwhisper import desktop, engine, llm, store
from tuxwhisper.guards import MIN_AUDIO
from tuxwhisper.live import LiveTake
from tuxwhisper.recordings import Recordings
from tuxwhisper.streaming import LongTake

log = logging.getLogger(__name__)

# Clipping: samples at full scale, as when speaking too close to the mic or with the gain too high.
CLIP_LEVEL, CLIP_SHARE, CLIP_WARN_EVERY = 0.99, 0.001, 600  # level, share of samples, seconds
IN_HISTORY = "Find it under Recent transcripts in the settings menu."
COPY_FAILED = ("Couldn't copy the transcript", IN_HISTORY)
MIC_ICON = "audio-input-microphone"


class Status:
    """A take's "Transcribing…" notification: shown in the background, since notify-send -p takes
    a while and the take needn't wait; replaced in place by "Cleaning up…"; closed once."""

    def __init__(self):
        self.nid: str | None = None  # its ID, once shown
        self.thread: threading.Thread | None = None

    def show(self, notify: Callable[[], str | None]) -> None:
        """Run notify, which shows it and returns its ID, in the background."""
        def run():
            self.nid = notify()
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def shown(self) -> str | None:
        """Its ID once it has been shown (waits for that), so it can be replaced or closed."""
        if self.thread is not None:
            self.thread.join()
        return self.nid

    def close(self) -> None:
        """Close it, if it's still open."""
        nid, self.nid = self.shown(), None
        if nid:
            desktop.close_notification(nid)


def cleanup_deadline(text):
    """Seconds to wait for the LLM cleanup, including a cold model load: longer takes take
    longer to rewrite (about 1 s per 60 words once loaded)."""
    return 15 + len(text) // 200


@dataclass
class TakeContext:
    """One take, from the start of its recording to its paste. Everything it needs is its
    own: the next take may start (in another mode) before this one is pasted."""
    chunks: list  # the mic's blocks of samples, which the mic's callback adds to while it records
    excess: int = 0  # samples recorded after the key's release, to drop
    rewrite: bool = False  # clean it up with the LLM
    warming: Future | None = None  # the cleanup model's warm-up, for a cleanup take
    ticket: int = 0  # its turn: takes are pasted in the order they stopped
    indicator: str | None = None  # the "Recording…" notification, which becomes "Transcribing…"
    status: Status = field(default_factory=Status)  # the "Transcribing…" notification
    dropped: int = 0  # times the sound system lost audio while recording (input overflow)
    stopped_at: float = field(default_factory=time.monotonic)  # set at its stop, for the timing log
    long: LongTake | None = None  # its passes while it was recorded, if it may run long
    muted: list = field(default_factory=list)  # other apps' streams muted while it recorded
    unattended: bool = False  # stopped by itself (no speech for a while): don't type it
    text: str = ""  # its text once transcribed, as pasted or kept
    mic_on: threading.Event = field(default_factory=threading.Event)  # set by its first block of audio: the mic is on
    ended: threading.Event = field(default_factory=threading.Event)  # set when its recording stops

    def audio(self, np):
        audio = np.concatenate(self.chunks)[:, 0] if self.chunks else []
        return audio[:-self.excess] if self.excess else audio


class TakePipeline:
    """Turns a stopped take into text at the cursor: transcribe, tell the user when speech was
    missed, clean up, apply replacements, paste, then note it in the history."""

    def __init__(self, models: engine.ModelManager, paster: "Paster", recordings: Recordings,
                 after_paste: Callable[[], None] = lambda: None):
        import numpy as np

        self.np = np
        self.models, self.paster, self.recordings = models, paster, recordings
        self.after_paste = after_paste

    def run(self, take: TakeContext) -> None:
        """Transcribe one take, clean it up if asked, and paste it. take.status holds its
        "Transcribing…" notification, closed once there's a result or a notice to show."""
        audio, status = take.audio(self.np), take.status
        if isinstance(take.long, LiveTake):
            self.run_live(take, audio)
            return
        if len(audio) < MIN_AUDIO * store.RATE:
            return
        tell_dropped(take)
        if not self.models.ensure_loaded():
            return
        t0 = time.time()
        streamed = self.finish_long_take(take, audio)
        result = (streamed, take.long.lang) if streamed and take.long else self.models.transcribe(audio, store.settings())
        if result is None:
            return
        text, lang = result
        self.models.touch()
        log.info(f"[{len(audio) / store.RATE:.1f}s audio (-{take.excess / store.RATE:.2f}s tail), "
                 f"{time.time() - t0:.2f}s asr] {store.logged(text)}")
        self.tell_missed(take, audio, text)
        if not text:
            return
        t_asr = time.time() - t0
        kept = self.recordings.keep(audio, text)  # saved takes keep Whisper's text, matching the audio
        t1 = time.time()
        if take.rewrite:
            text = self.clean_up(text, lang, take.warming, status)
        t_cleanup = time.time() - t1
        text = store.apply_replacements(text)
        if not text.strip():  # a deletion rule took every word ("um =>" on "Um."): nothing to paste
            return
        t2 = time.time()
        take.text = text
        typed = False if take.unattended else self.paster.paste(text + " ")
        # Closed after the paste: closing waits for "Transcribing…" to have been shown, and a
        # slow notification daemon must not hold up the text.
        status.close()
        parts = f" ({take.long.passes} passes while speaking, {take.long.tail:.1f}s tail)" if streamed and take.long else ""
        log.info(f"  timing: transcribe {t_asr:.2f}s{parts}, cleanup {t_cleanup:.2f}s, paste {time.time() - t2:.2f}s;"
                 f" {time.monotonic() - take.stopped_at:.2f}s from stop to pasted")
        # Only a typed take can be retyped; a replaced one's text no longer matches its recording.
        self.note(kept, audio, text, typed=typed, rewritten=take.rewrite, replaced=text != kept.text,
                  spoken=kept.text if take.rewrite and text != kept.text else None)

    def run_live(self, take: TakeContext, audio) -> None:
        """Finish a take typed while it was spoken: its last sentence is transcribed and
        corrected in place (not for a take nobody was there for), then it goes to the history."""
        live = take.long
        assert isinstance(live, LiveTake)
        tell_dropped(take)
        t0 = time.time()
        try:
            spoken, text, typed = live.finish_live(audio, type_rest=not take.unattended)
        except Exception:  # keep what the take had: some of it is typed already
            log.exception("  finishing a take typed while speaking failed")
            live.typer.abort()
            spoken = text = live.text()
            typed = False
        log.info(f"[{len(audio) / store.RATE:.1f}s audio, typed while speaking: {live.passes} passes, "
                 f"{len(live.done)} sentences, {time.time() - t0:.2f}s to finish] {store.logged(text)}")
        self.tell_missed(take, audio, text)
        if not text:
            return
        take.text = text
        take.status.close()
        kept = self.recordings.keep(audio, spoken)
        if not typed and not take.unattended:
            desktop.notify("Couldn't finish typing the text", level="warn", body=IN_HISTORY)
        self.note(kept, audio, text, typed=typed, replaced=text != spoken)

    def note(self, kept, audio, text: str, **entry) -> None:
        """What follows a take's paste: its entry in the history (entry: store.add_history's
        arguments), linked to its audio for the save key, and the clipping warning."""
        try:
            kept.entry = store.add_history(text, **entry)
        except OSError:  # the take was pasted: not a failed dictation
            log.exception("  couldn't add the take to the history")
        self.warn_if_clipped(audio)
        self.after_paste()

    def tell_missed(self, take: TakeContext, audio, text: str) -> None:
        """Say so when Whisper heard far less than was recorded; not for a take stopped for
        hearing nothing, which says so itself."""
        missed = None if take.unattended else missed_speech(len(audio) / store.RATE, text)
        if missed:
            log.info(f"  {missed[0]}: {missed[1]}")
            take.status.close()
            desktop.notify(missed[0], body=missed[1], level="warn")

    def finish_long_take(self, take: TakeContext, audio) -> str | None:
        """The text of a take transcribed in passes while it was recorded; None to transcribe it
        whole, as when it wasn't (a short take) or that failed. Whispered speech, missed speech,
        cleanup and the rest work on the whole take either way."""
        if take.long is None:
            return None
        try:
            return take.long.finish(audio)
        except Exception:  # the whole take is transcribed instead
            log.exception("  last pass failed; transcribing the take whole")
            return None

    def clean_up(self, text, lang, warming, status):
        """The LLM's cleanup of text; the plain text if it fails (llm says so)."""
        t0 = time.time()
        # Say so only when the cleanup is slow (the model is still loading, usually), in place
        # of "Transcribing…": the same notification, so nothing flashes up and away.
        def cleaning():
            status.nid = desktop.notify(f"Cleaning up ({llm.current_mode()})…", persistent=True,
                                        icon=MIC_ICON, replace=status.shown())
        timer = threading.Timer(0.8, cleaning)
        timer.start()
        def run(done):
            try:
                on_gpu = None  # not known: llm_cleanup checks
                if warming:
                    on_gpu = True if warming.result() is True else None  # a failed warm-up is checked again
                done.set_result(llm.llm_cleanup(text, lang, on_gpu=on_gpu))
            except BaseException as e:  # noqa: BLE001 - handed to the waiting take
                done.set_exception(e)
        # Takes paste in order, so a stuck cleanup would hold up every take after it: give up
        # after a deadline and paste the plain text (the request finishes, unused, on its own).
        # Each cleanup has its own thread, so one stuck that way never queues the next.
        done: Future = Future()
        threading.Thread(target=run, args=(done,), daemon=True, name="tuxwhisper-cleanup").start()
        try:
            text, why = done.result(timeout=cleanup_deadline(text))
            desktop.show(why)  # only here: a cleanup given up on below finishes unheard
        except FutureTimeout:
            log.info(f"  rewrite gave up after {cleanup_deadline(text)}s")
            desktop.notify("LLM cleanup took too long; pasted the plain transcript",
                           body="Ollama may still be loading the model. Try again in a moment.", level="warn")
        except Exception:  # a bug in the cleanup costs the cleanup, not the take
            log.exception("  rewrite failed")
            desktop.show(llm.failed(store.SEE_LOG))
        finally:
            timer.cancel()
            timer.join()
        log.info(f"  [{time.time() - t0:.2f}s rewrite] {store.logged(text)}")
        return text

    def warn_if_clipped(self, audio):
        """Tell the user, after the paste, when the mic was too loud; at most every 10 minutes."""
        clipped = float((self.np.abs(audio) >= CLIP_LEVEL).mean())
        if clipped > CLIP_SHARE and desktop.notify_once(
                "clipping", "Your mic is clipping", every=CLIP_WARN_EVERY, level="warn",
                body="Move back a little, or lower its input volume in Settings → Sound."):
            log.info(f"  clipping: {clipped:.2%} of samples")


def tell_dropped(take: TakeContext) -> None:
    """Say so when the sound system lost some of the take's audio."""
    if take.dropped:
        log.info(f"  audio lost {take.dropped} times while recording (input overflow)")
        desktop.notify("Some audio was lost while recording",
                       body="The transcript may be missing words. Try again, or close busy programs.",
                       level="warn")


def missed_speech(seconds: float, text: str) -> tuple[str, str] | None:
    """(title, body) when Whisper heard far less than was recorded, else None. Its silence
    filter drops speech it can't make out (too quiet, whispered, a muted mic), and without a
    notice a long take would just vanish. Under a second is usually a stray key press."""
    hint = "Speak up, or check the mic and its input volume in Settings → Sound."
    words = len(text.split())
    if not words and seconds >= 1:
        return "Didn't catch that", f"No speech found in {seconds:.0f} s of audio. {hint}"
    if seconds >= 10 and words < seconds / 3:  # normal speech is 2–3 words a second
        return ("Only caught a few words",
                f"{desktop.plural(words, 'word', 'words')} from {seconds:.0f} s of audio; some may be missing. {hint}")
    return None


class Paster:
    """Puts text at the cursor through the clipboard and a paste key on the virtual keyboard,
    then gives the clipboard back its old contents."""

    # Seconds before the old clipboard goes back: the app fetches the pasted text after the
    # key, and a busy one (or an XWayland one) can take a few hundred ms.
    RESTORE_AFTER = 0.75

    def __init__(self, kbd: Any, ec: Any):
        """kbd: the virtual keyboard (None: copy instead of typing); ec: evdev's ecodes."""
        self.kbd, self.ec = kbd, ec
        # Held from reading the clipboard until it's restored: the next paste waits, or it
        # would read this paste's text and put that back instead of yours.
        self.clipboard = threading.Lock()

    def paste(self, text: str) -> bool:
        """Type text at the cursor; True if it was typed, False if it was only copied (or not even that).
        The clipboard is read just before, so something copied while the take was transcribed is
        what comes back, and restored in the background a moment after."""
        # Clipboard + a paste shortcut handles any Unicode and works on X11 and Wayland.
        if self.kbd is None:
            if desktop.clipboard_set(text):
                desktop.notify("Copied", body="Paste it with Ctrl+V.")
            else:
                desktop.notify(COPY_FAILED[0], body=COPY_FAILED[1], level="error")
            return False
        paste_key = store.settings().paste_key
        keys = [getattr(self.ec, k) for k in store.PASTE_KEYS[paste_key]]
        selections = paste_selections(paste_key)
        self.clipboard.acquire()
        restoring = False  # the restore thread has the clipboard, and lets go of it when done
        try:
            saved = in_parallel(desktop.clipboard_save, selections)
            # Contents that couldn't be read can't be put back: say so for the clipboard (the
            # primary selection is only the last text highlighted).
            lost = saved.get("clipboard") is desktop.UNREADABLE
            saved = {sel: None if v is desktop.UNREADABLE else v for sel, v in saved.items()}
            written = write_selections({sel: text for sel in selections})
            if not all(written.get(sel) for sel in selections):  # a write that raised has no result
                restore_selections(saved)  # pasting now would paste old text; don't lose yours
                desktop.notify(COPY_FAILED[0], body=COPY_FAILED[1], level="error")
                return False
            time.sleep(0.05)
            try:
                self.press(keys)
            except OSError:
                # The text is on the clipboard already: hand it over like a copy-only paste
                # rather than report a failed take with the clipboard changed.
                log.exception("  couldn't press the paste key; the text is copied")
                desktop.notify("Copied", body="The paste key couldn't be pressed. Paste it with Ctrl+V.", level="warn")
                return False
            threading.Thread(target=self._restore, args=(saved,), daemon=True).start()
            restoring = True
        finally:
            if not restoring:  # every other way out, a thread that can't start included
                self.clipboard.release()
        if lost:
            log.info("  the clipboard's app didn't answer; its contents couldn't be kept")
            desktop.notify("Your clipboard couldn't be kept", level="warn",
                           body="The app holding it didn't answer in time. It now holds the transcript.")
        return True

    def _restore(self, saved):
        try:
            time.sleep(self.RESTORE_AFTER)
            restore_selections(saved)
        finally:
            self.clipboard.release()

    def press(self, keys):
        """Press keys together, then release them in reverse order."""
        ec, k = self.ec, self.kbd
        presses = [(c, 1) for c in keys] + [(c, 0) for c in reversed(keys)]
        for code, val in presses:
            k.write(ec.EV_KEY, code, val)
            k.syn()
            time.sleep(0.01)

    def erase(self, count: int) -> None:
        """Press BackSpace count times, once the last paste has landed (its clipboard is back):
        BackSpace mustn't overtake it."""
        k, ec = self.kbd, self.ec
        with self.clipboard:
            for _ in range(count):
                for val in (1, 0):
                    k.write(ec.EV_KEY, ec.KEY_BACKSPACE, val)
                    k.syn()
                time.sleep(0.004)


def paste_selections(paste_key):
    """The selections a paste key pastes from. Some apps (e.g. terminals) paste the primary
    selection on Shift+Insert, so set both; the Ctrl shortcuts always paste the clipboard."""
    return ("clipboard", "primary") if paste_key == "shift+insert" else ("clipboard",)


def in_parallel(fn, items):
    """{item: fn(item)}, each call in its own thread: the clipboard tools take tens of ms each."""
    out: dict = {}
    threads = [threading.Thread(target=lambda i=i: out.__setitem__(i, fn(i)), daemon=True) for i in items]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def restore_selections(saved):
    """Put back what desktop.clipboard_save() read from each selection (None: it was empty)."""
    in_parallel(lambda sel: desktop.clipboard_restore(saved[sel], sel), [s for s in saved if saved[s]])


def write_selections(texts):
    """Set each selection to its text; {selection: True if it was set}, none for one that raised."""
    return in_parallel(lambda sel: desktop.clipboard_set(texts[sel], sel), texts)
