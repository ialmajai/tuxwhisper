"""The dictation daemon: the mic, key presses and holds, and taking turns to paste."""
import contextlib
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from tuxwhisper import desktop, engine, guards, llm, store
from tuxwhisper.live import LiveTake
from tuxwhisper.pipeline import (
    MIC_ICON,
    Paster,
    Status,
    TakeContext,
    TakePipeline,
)
from tuxwhisper.recordings import Recordings
from tuxwhisper.streaming import LongTake

log = logging.getLogger(__name__)

HINT_EVERY = 300  # seconds between lookups of the settings key shown under "Recording…"


def stopped_body(take) -> str:
    """What became of a take stopped for hearing no speech."""
    where = "Find its text under Recent transcripts in the settings menu."
    if take.long is not None and take.long.typed_so_far():
        return f"What was typed as you spoke stays; its last sentence wasn't typed or corrected. {where}"
    return f"Nothing was typed. {where}" if take.text else "Nothing was typed."


def recording_title(rewrite: bool, seconds: float = 0) -> str:
    """ "Recording…", with the take's length once it runs long ("Recording… 1:30")."""
    title = f"Recording ({llm.current_mode()})…" if rewrite else "Recording…"
    return f"{title} {int(seconds) // 60}:{int(seconds) % 60:02d}" if seconds else title


class Dictation:
    @classmethod
    def create(cls):
        """Load the speech model and open the virtual keyboard, then start dictating."""
        import sounddevice as sd
        from evdev import UInput, ecodes
        from evdev.uinput import UInputError

        models = engine.ModelManager.load()  # warmed up; no model yet if no GPU memory
        # Register every paste key so the menu can switch between them without a restart.
        all_keys = sorted({getattr(ecodes, k) for keys in store.PASTE_KEYS.values() for k in keys}
                          | {ecodes.KEY_BACKSPACE})  # erases a dictation when it's corrected
        try:
            kbd = UInput({ecodes.EV_KEY: all_keys}, name=f"{store.APP}-keyboard")
        except (UInputError, OSError) as e:  # no udev rule for /dev/uinput: copy instead of typing
            kbd = None
            log.info(f"virtual keyboard unavailable ({e}); transcripts go to the clipboard")
            desktop.notify("No virtual keyboard", body="Transcripts are copied instead. Paste them with Ctrl+V.",
                           level="warn")
        d = cls(models, sd, kbd, ecodes)
        d.refresh_hint()
        d.REPEAT_WINDOW = desktop.repeat_window(Dictation.REPEAT_WINDOW)
        d.RELEASE_GAP = desktop.release_gap(Dictation.RELEASE_GAP)
        threading.Thread(target=d._watch_release, daemon=True).start()
        threading.Thread(target=d._watch_idle, daemon=True).start()
        log.info("ready")
        return d

    def __init__(self, models, sd, kbd, ec):
        """Dictation's state around the speech model (an engine.ModelManager), the sounddevice
        module, the virtual keyboard (None: copy instead of typing) and evdev's ecodes. create()
        passes the real ones and starts the watcher threads; tests pass fakes."""
        self.sd = sd
        self.models = models
        self.paster = Paster(kbd, ec)
        self.recordings = Recordings()
        self.pipeline = TakePipeline(models, self.paster, self.recordings, after_paste=self.maybe_refresh_hint)
        self.lock = threading.Lock()
        self.press_lock = threading.Lock()  # presses come from one thread per connection
        # Takes are transcribed and pasted one at a time, in the order they stopped.
        self.turn = threading.Condition()
        self.next_ticket = self.serving = 0
        # The take being recorded, with all that's its own (audio, mode, notification); None
        # between takes, when the mic's blocks are dropped.
        self.take: TakeContext | None = None
        # The mic, which may stay open between takes (mic_open_minutes); audio is dropped then.
        self.mic: Any = None
        self.mic_idle_since = 0.0
        # Held while a take's notification changes: a reminder must not land after "Transcribing…".
        self.indicator_lock = threading.Lock()
        self.hint = None  # the settings key shown under "Recording…"; see refresh_hint()
        self.last_hint: float = -HINT_EVERY
        self.last_press = 0.0
        self.held = False
        self.opening = False  # a press is opening the mic for a new take, which can take 0.4 s
        self.background = ThreadPoolExecutor(max_workers=2, thread_name_prefix=store.APP)

    # GNOME re-runs the shortcut on key auto-repeat (~every 0.1s here, after a 0.5s delay),
    # so a burst of presses means the key is held: treat it as push-to-talk.
    REPEAT_WINDOW = 0.7   # press this soon after the previous one = auto-repeat (set from GNOME)
    RELEASE_GAP = 0.35    # held key with no repeat for this long = released
    RELEASE_TAIL = 0.15   # audio kept after the last repeat (release is within ~0.11s of it)
    FOCUS_RETURN = 0.4    # after the correction dialog closes, before typing into the app again
    # A take left recording (the key tapped and forgotten): "Recording…" shows how long it has
    # run, and a tapped take that hears no speech for SILENCE_STOP stops without typing, as
    # the cursor may well be somewhere else by then.
    REMIND_EVERY = 30     # seconds between updates of "Recording…"
    SILENCE_STOP = 60     # seconds without speech before a tapped take stops by itself
    VOICE_CHECK = 5       # seconds of audio between checks for speech
    WATCH_TICK = 1.0      # seconds between the take watcher's looks
    MIC_WAIT = 1.0        # seconds the start beep waits for the mic's first audio

    def press(self, rewrite=False):
        with self.press_lock:  # two presses at once must not both count as the first
            now = time.monotonic()
            is_repeat = now - self.last_press < self.REPEAT_WINDOW
            self.last_press = now
            if is_repeat:  # also while the mic is still opening: a quick second tap must stop it
                self.held = self.take is not None or self.opening
                return
            self.held = False
            self.opening = self.take is None
        threading.Thread(target=self.toggle, kwargs={"rewrite": rewrite}, daemon=True).start()

    def _watch_release(self):
        while True:
            time.sleep(0.05)
            try:
                self.check_release()
            except Exception:  # a failed check costs one tick, not the watcher (held keys would never stop)
                log.exception("release check failed")

    def check_release(self):
        """Stop a held take once its key stops repeating. The repeat burst ends with it: a press
        right after letting go starts a new take rather than counting as one more repeat."""
        with self.press_lock:
            if not (self.held and time.monotonic() - self.last_press > self.RELEASE_GAP):
                return
            self.held = False
            cut_at = self.last_press + self.RELEASE_TAIL
            self.last_press = 0.0
        threading.Thread(target=self.toggle, args=(cut_at,), daemon=True).start()

    def _watch_idle(self):
        """Free the speech model's GPU memory, and release the mic, after the idle times set
        in the menu."""
        while True:
            time.sleep(15)
            # Each on its own: a GPU hiccup costs that check one tick, not the watcher or the others.
            for check in (self.unload_if_idle, self.restore_preferred_model, self.release_idle_mic):
                try:
                    check()
                except Exception:
                    log.exception("idle check failed")

    def release_idle_mic(self):
        """Close a mic kept open between takes once it has been idle for mic_open_minutes."""
        with self.lock:
            if self.take is None and self.mic is not None:
                minutes = store.settings().mic_open_minutes
                if not minutes or time.monotonic() - self.mic_idle_since > minutes * 60:
                    self._close_mic()
                    log.info(f"microphone released after {minutes} min without a take")

    def _close_mic(self):
        """Stop and close the mic (under self.lock), even if stopping fails."""
        for step in (self.mic.stop, self.mic.close):
            try:
                step()
            except Exception as e:  # noqa: BLE001 - e.g. the mic was unplugged mid-take
                log.info(f"microphone error on stop: {e}")
        self.mic = None

    def restore_preferred_model(self):
        """Go back to the chosen model when there's room, between takes rather than during one."""
        if self.take is None:
            self.models.restore_if_room()

    def unload_if_idle(self):
        self.models.unload_if_idle(store.settings().asr_unload_minutes, idle=self.take is None)

    def _start(self, rewrite):
        """Start recording a take (under self.lock), opening the mic unless it's still open from
        the last one; the take, or None if the mic failed."""
        self.models.touch()
        threading.Thread(target=self.models.ensure_loaded, daemon=True).start()  # overlaps the speech
        # The mode is set by the key that started the take. A cold load of the cleanup model
        # takes seconds, so overlap it with the speech; the cleanup skips its own GPU check
        # when the warm-up confirmed it.
        warming = self.background.submit(llm.warm_rewrite_model) if rewrite else None
        if self.mic is not None and not getattr(self.mic, "active", True):
            self._close_mic()  # dropped out while idle (unplugged, PipeWire restarted): reopen it
        # Before the mic starts: the take keeps audio from the first block (a mic still open
        # records from its next one).
        self.take = take = TakeContext([], rewrite=rewrite, warming=warming)
        mic = None
        try:
            if self.mic is None:
                mic = self.sd.InputStream(
                    samplerate=store.RATE, channels=1, dtype="float32",
                    callback=self._capture)
                mic.start()
                self.mic = mic
        except Exception as e:  # noqa: BLE001 - unplugged, busy or no mic: stay ready
            self.take = None
            if mic is not None:  # opened but not started: don't keep the device
                with contextlib.suppress(Exception):
                    mic.close()
            log.info(f"microphone unavailable: {e}")
            desktop.notify("Microphone unavailable", body="Check that it's connected and not in use.",
                           level="error")
            return None
        finally:
            self.opening = False
        settings = store.settings()
        if self._can_type_live(settings, rewrite):
            take.long = LiveTake(self.models, take.chunks, settings, self.paster, held=lambda: self.held)
        elif settings.stream_long_takes and self.models.can_stream():
            take.long = LongTake(self.models, take.chunks, settings)
        if take.long is not None:
            take.long.start()
        return take

    def _can_type_live(self, settings, rewrite) -> bool:
        """Whether this take is typed while it's spoken (under self.lock): not a cleanup take,
        which is rewritten whole, and not while an earlier take waits to paste, which would
        land in the middle of it."""
        return (settings.live_typing and not rewrite and self.paster.kbd is not None
                and self.models.can_type_live() and self.next_ticket == self.serving)

    def _capture(self, data, frames=None, time_info=None, status=None):
        """The mic's callback: keep each block of a take, and count lost audio, which would
        otherwise only show as a worse transcript. Between takes, with the mic kept open, each
        block is dropped as it arrives: nothing is recorded."""
        take = self.take  # read once: a block caught by a stop goes to that take, not the next one
        if take is None:
            return
        if status and status.input_overflow:
            take.dropped += 1
        take.chunks.append(data.copy())
        take.mic_on.set()

    def _announce(self, take: TakeContext):
        """Beep and show "Recording…" outside self.lock: notify-send -p can take a while, and
        holding the lock would delay a quick stop. A stop that came first closes the notification.
        The beep waits for the mic's first audio (0.1-0.45 s after opening it), so words said
        after it are never lost."""
        take.mic_on.wait(self.MIC_WAIT)
        if self.take is take:
            desktop.sound("device-added")
            if store.settings().mute_others:
                self._mute_others(take)
        nid = desktop.notify(recording_title(take.rewrite), persistent=True, body=self.hint, icon=MIC_ICON)
        with self.lock:
            if self.take is take:
                take.indicator = nid
                threading.Thread(target=self._watch_take, args=(take,),
                                 daemon=True, name=f"{store.APP}-take").start()
                return
        desktop.close_notification(nid)

    def _watch_take(self, take: TakeContext):
        """While take records: show its length every REMIND_EVERY, and stop it once it has
        heard no speech for SILENCE_STOP, unless its key is held (someone's there)."""
        started = heard = time.monotonic()
        reminded, checked = 0, 0  # reminders shown; mic blocks checked for speech
        while not take.ended.wait(self.WATCH_TICK):
            now = time.monotonic()
            if (now - started) // self.REMIND_EVERY > reminded:
                reminded = int((now - started) // self.REMIND_EVERY)
                self._remind(take, now - started)
            new = take.chunks[checked:]  # only the new blocks: a long take mustn't be copied each time
            if new and sum(len(c) for c in new) >= self.VOICE_CHECK * store.RATE:
                if self._heard_speech(new):
                    heard = now
                checked += len(new)
            if now - heard >= self.SILENCE_STOP and not self.held:
                log.info(f"  no speech for {self.SILENCE_STOP} s; stopping the take")
                self.stop_unattended(take, cut_at=heard)
                return

    def _heard_speech(self, chunks) -> bool:
        """Whether the mic blocks have speech; True if that can't be told, so a take is never
        stopped on a failed check. Whispers may not count: the voice filter looks for voiced
        speech (a whispered take stopped this way still has its text in the history)."""
        import numpy as np
        try:
            return guards.has_speech(np.concatenate(chunks)[:, 0], store.RATE)
        except Exception:
            log.exception("  checking for speech failed")
            return True

    def _remind(self, take: TakeContext, seconds: float):
        """Show how long take has been recording, in place of "Recording…"."""
        with self.indicator_lock:
            if self.take is take and take.indicator:
                desktop.notify(recording_title(take.rewrite, seconds), persistent=True, body=self.hint,
                               icon=MIC_ICON, replace=take.indicator)

    def stop_unattended(self, take: TakeContext, cut_at):
        """Stop take, if it's still recording, as one nobody was there for: its text isn't
        typed. Audio after cut_at (the last speech heard) is dropped."""
        with self.lock:
            if self.take is not take:
                return
            self._stop(cut_at)
        take.unattended = True
        self._finish(take)

    def _mute_others(self, take: TakeContext):
        """Mute what other apps are playing, for take; back on when it stops. A take stopped
        meanwhile (a quick tap) gets its sound back here."""
        muted = desktop.playing_streams()
        desktop.mute_streams(muted, True)
        with self.lock:
            if self.take is take:
                take.muted, muted = muted, []
        desktop.mute_streams(muted, False)

    def _stop(self, cut_at) -> TakeContext:
        """Stop recording (under self.lock), closing the mic unless it's kept open between
        takes; the take, which now waits its turn to paste."""
        take, self.take = self.take, None  # from here, the mic's blocks are dropped
        assert take is not None
        # Drop the audio recorded between the key release (cut_at) and now.
        take.excess = int(max(0.0, time.monotonic() - cut_at) * store.RATE) if cut_at else 0
        take.stopped_at = time.monotonic()
        take.ended.set()
        self.mic_idle_since = time.monotonic()
        if not store.settings().mic_open_minutes:
            self._close_mic()
        desktop.sound("device-removed")
        if take.long is not None:
            take.long.stop()  # the take's pipeline waits for a pass under way
        take.ticket, self.next_ticket = self.next_ticket, self.next_ticket + 1
        return take

    def toggle(self, cut_at=None, rewrite=False):
        with self.lock:
            if self.take is None:
                if cut_at is not None:  # a released key; its take never started (the mic failed)
                    return
                started, take = self._start(rewrite), None
            else:
                take = self._stop(cut_at)
        if take is None:  # started (or the mic failed)
            if started is not None:
                self._announce(started)
            return
        self._finish(take)

    def _transcribing(self, take):
        """Swap "Recording…" for "Transcribing…" in place: one notification, not a new popup."""
        with self.indicator_lock:
            return desktop.notify("Transcribing…", persistent=True, icon=MIC_ICON, replace=take.indicator)

    def _finish(self, take):
        """Transcribe and paste a stopped take, in its turn."""
        status = take.status = Status()
        try:  # from here on, the take's ticket must be served whatever fails
            if take.muted:  # other apps' sound back on, off the take's path
                threading.Thread(target=desktop.mute_streams, args=(take.muted, False), daemon=True).start()
            status.show(lambda: self._transcribing(take))
            with self.turn:
                self.turn.wait_for(lambda: self.serving == take.ticket)
            self.pipeline.run(take)
            if take.unattended:
                status.close()
                desktop.notify("Stopped recording: no speech for a minute", level="warn", body=stopped_body(take))
        except Exception:  # a failed take must not pass silently
            log.exception("take failed")
            status.close()
            desktop.notify("Dictation failed", level="error",
                           body=f"Try again. If it keeps failing, see: {store.LOG_CMD}")
        finally:
            status.close()
            self._end_turn()

    def _end_turn(self):
        """Let the next take (or correction) in line paste: every ticket taken must end here."""
        with self.turn:
            self.serving += 1
            self.turn.notify_all()

    def maybe_refresh_hint(self):
        """After a take: look the settings key up again in case it changed, but not every take."""
        if time.monotonic() - self.last_hint > HINT_EVERY:
            self.last_hint = time.monotonic()
            threading.Thread(target=self.refresh_hint, daemon=True).start()

    def refresh_hint(self):
        """The settings key, shown under "Recording…"; looked up off the hot path (about 50 ms)."""
        self.last_hint = time.monotonic()
        key = desktop.settings_shortcut()
        self.hint = f"<i>⚙ {key}</i>" if key else None  # GNOME allows only b/i/u markup

    def busy(self) -> bool:
        """Whether a take is recording, opening the mic, or not yet pasted."""
        with self.turn:
            pasting = self.serving != self.next_ticket
        return self.take is not None or self.opening or pasting

    def save(self):
        """Offer to save the last take for fine-tuning, after the user checks its transcript."""
        self.recordings.save(self.REPEAT_WINDOW)

    def retype(self):
        """Replace the last dictation with its correction (from retype_path()): erase what was
        typed with BackSpace, then paste the fix. False if there's no virtual keyboard."""
        path = store.retype_path()
        if not path:
            return False
        try:
            with open(path) as f:
                job = json.load(f)
            os.remove(path)
        except (OSError, ValueError):
            return False
        with self.lock:
            # Mid-take, the text before the cursor may not be the one to correct.
            if self.paster.kbd is None or self.take is not None or self.next_ticket != self.serving:
                return False
            # A take pasted since the correction opened: the text before the cursor is that one.
            last = store.load_history()[-1:]
            if not last or last[0].get("at") != job.get("at"):
                return False
            # Take a turn like a take: one stopped meanwhile pastes after this, not amid it.
            self.next_ticket += 1
        try:
            time.sleep(self.FOCUS_RETURN)
            self.paster.erase(job["delete"])
            return self.paster.paste(job["text"] + " ")
        finally:
            self._end_turn()
