"""Takes typed while they're spoken: the words two passes agree on are typed as they come, and
each sentence, once it ends, is transcribed again as a whole take would be (style prompt,
retries, the invented-text checks, replacements) and corrected in place. A correction only
ever erases back to the start of the open sentence: finished sentences are never touched, so
a cursor moved mid-take costs at most one sentence."""
import dataclasses
import logging
import re
import threading

from tuxwhisper import desktop, guards, store
from tuxwhisper.streaming import PAUSE, LongTake, joined

log = logging.getLogger(__name__)

LONG_PAUSE = 1.0     # seconds of pause that end a sentence without punctuation
SENTENCE_MAX = 20    # seconds of open sentence after which any pause ends it
# Seconds after the agreed words with no new words agreed and no speech in the voice filter: the
# next pass starts a second back from the end instead, so a silence doesn't make the passes
# give up (see FORCE_AFTER). Decided from the audio, not the passes: a pass can come back empty
# while the user talks (dropped as looping), or invent words in a silence ("Thank you.").
SKIP_SILENCE = 3
# BackSpaces a correction may press. A sentence's corrections are usually a word or two at its
# end; more means the passes and the sentence's transcript differ throughout, and erasing
# that much with the cursor possibly moved isn't worth the risk: the take's text goes to the
# history instead.
MAX_ERASE = 200
ENDS_SENTENCE = re.compile(r"[.?!…。？！][\"'”’)\]]*$")


def join_text(a: str, b: str) -> str:
    """Two pieces of a take's text with a space between (none next to a line break, or to nothing)."""
    if not a or not b:
        return a or b
    return a + ("" if a.endswith("\n") or b.startswith("\n") else " ") + b


def join_all(parts) -> str:
    text = ""
    for part in parts:
        text = join_text(text, part)
    return text


class LiveTake(LongTake):
    """A take's passes, as LongTake, with its text typed at the cursor as it grows."""
    stream_after = 1.0  # a first pass once there's a word or two
    pass_every = 1.0

    def __init__(self, models, chunks: list, settings, paster, held=lambda: False):
        """paster: the pipeline.Paster; held: whether the take's key is being held."""
        super().__init__(models, chunks, settings)
        self.typer = Typer(paster, held)
        self.spoken: list[str] = []  # each finished sentence as Whisper heard it
        self.done: list[str] = []    # the same with replacements: as typed
        self.boundary = 0            # where the open sentence starts, in samples
        self.open_from = 0           # where its words start in self.words

    def start(self) -> None:
        self.typer.start()
        super().start()

    def step(self, audio) -> None:
        if not self.models.can_type_live():  # stepped down to the CPU mid-take: passes would lag
            log.info("  the model in use can't keep up; the rest of the take is transcribed at the stop")
            self.failed = True
            return
        before = len(self.words)
        super().step(audio)
        if len(self.words) == before and (self.failed or not (self.cut_in_pause() or self.skip_silence(audio))):
            return  # nothing new
        if self.sentence_ended():
            self.finish_sentence(audio[self.boundary:self.committed], self.committed)
        self.typer.update(self.text(), self.floor())

    def cut_in_pause(self) -> bool:
        """Move the cut into the pause after the agreed words, once a pass hears the next word
        start; whether it did. They were agreed before that word was said, so the cut stayed
        at their end, and the sentence they finish would stay open until the next one's words
        are agreed too."""
        if not (self.words and self.hypothesis) or self.committed != self.words[-1][2]:
            return False
        last, following = self.words[-1][2], self.hypothesis[0][1]
        if following - last < PAUSE * store.RATE:
            return False
        self.committed = (last + following) // 2
        return True

    def skip_silence(self, audio) -> bool:
        """Start the next pass a second back from the end when there's been no speech since
        the agreed words (see SKIP_SILENCE); whether it did. That also ends the open sentence."""
        end = len(audio) - store.RATE  # the last second may hold a word's start
        if end - self.committed < (SKIP_SILENCE - 1) * store.RATE or self.speech_in(audio[self.committed:end]):
            return False
        self.committed, self.hypothesis, self.fresh = end, [], True
        if self.open_from == len(self.words):  # no sentence open: the next one starts after the silence
            self.boundary = end
        return True

    @staticmethod
    def speech_in(audio) -> bool:
        """Whether the voice filter hears speech; True if it can't run, so no silence is skipped."""
        try:
            return guards.has_speech(audio, store.RATE)
        except Exception:
            log.exception("  the voice filter failed")
            return True

    def sentence_ended(self) -> bool:
        """Whether the open sentence ends where the agreed words do: they end at a pause (the
        cut is mid-pause, past the last word) after a full stop, a long pause, or a long sentence."""
        words = self.words[self.open_from:]
        if not words or self.committed <= words[-1][2]:
            return False
        rate = store.RATE
        pause = 2 * (self.committed - words[-1][2]) / rate  # the cut is halfway through the pause
        return (bool(ENDS_SENTENCE.search(words[-1][0].strip())) or pause >= LONG_PAUSE
                or (self.committed - self.boundary) / rate >= SENTENCE_MAX)

    def finish_sentence(self, audio, end: int) -> None:
        """Transcribe the open sentence's audio as a take of its own and make it final. Its
        agreed words stand if that can't run (no GPU memory, which the user has been told of)."""
        heard = joined(self.words[self.open_from:])
        if len(audio) >= guards.MIN_AUDIO * store.RATE:
            settings = self.settings
            if self.lang and not settings.language:  # one language for the take, as its passes have
                settings = dataclasses.replace(settings, language=self.lang)
            result = self.models.transcribe(audio, settings)
            if result is not None:
                heard = result[0]
        log.info(f"  sentence {len(self.done) + 1}: {store.logged(heard)}")
        self.spoken.append(heard)
        self.done.append(store.apply_replacements(heard).strip(" "))  # a rule's line break stays
        self.boundary, self.open_from = end, len(self.words)

    def text(self) -> str:
        """The take's text as it stands: its finished sentences, then the open one's agreed words."""
        return join_all([*self.done, joined(self.words[self.open_from:])])

    def floor(self) -> int:
        """How much of text() is final: the finished sentences."""
        return len(join_all(self.done))

    def typed_so_far(self) -> str:
        return self.typer.typed

    def finish_live(self, audio, type_rest: bool = True) -> tuple[str, str, bool]:
        """Once the take stopped: the rest of its audio, from the open sentence's start to the
        key's release (audio is the take with the excess dropped), becomes its last sentence.
        Waits for a pass under way. (Whisper's text, the text with replacements, whether the
        text at the cursor is now exactly that). type_rest False types nothing more (the user
        wasn't there: the cursor may be anywhere)."""
        self.stop()
        if self.thread is not None:
            self.thread.join()
        rest = audio[self.boundary:]
        if self.open_from < len(self.words) or len(rest) >= guards.MIN_AUDIO * store.RATE:
            self.finish_sentence(rest, len(audio))
        spoken = " ".join(t for t in self.spoken if t)
        text = self.text()
        if not type_rest:
            self.typer.abort()
            return spoken, text, False
        typed = self.typer.finish(text + " " if text else "")
        return spoken, text, typed


class Typer:
    """Keeps the text typed at the cursor for one take in step with the take's text, on a
    thread of its own (pasting takes time, and passes mustn't wait for it). Only the end can
    change: what differs is erased with BackSpace and the rest pasted. Gives up, typing
    nothing more, if a change would erase final text or more than MAX_ERASE, or a paste fails.

    Nothing is typed while the take's key is held: its auto-repeat may end at the first key
    the virtual keyboard presses (GNOME on Wayland stops repeating on another key's press),
    which would end the take, and a modifier in the shortcut (Super+Space) would be added to
    the paste key and BackSpace. What's held back is typed once the key is let go."""

    WAIT = 0.1  # seconds between looks at whether a held key was let go

    def __init__(self, paster, held=lambda: False):
        self.paster, self.held = paster, held
        self.typed = ""    # what's at the cursor, as far as we know
        self.target = ""   # what should be
        self.floor = 0     # how much of target is final
        # How much of typed is final text: the floor of the last target typed. A sentence just
        # finished is corrected from its start, which the new floor has already passed.
        self.locked = 0
        self.gave_up = False
        self.closing = False
        self.aborted = False
        self.changed = threading.Condition()
        self.thread = threading.Thread(target=self._work, daemon=True, name=f"{store.APP}-typer")

    def start(self) -> None:
        self.thread.start()

    def update(self, target: str, floor: int) -> None:
        with self.changed:
            self.target, self.floor = target, floor
            self.changed.notify()

    def finish(self, target: str) -> bool:
        """Type target, the take's final text, and stop; whether the cursor now has exactly it."""
        self.update(target, len(target))
        self.close()
        return not self.gave_up and self.typed == target

    def close(self) -> None:
        """Type what's still to come, then stop the thread."""
        with self.changed:
            self.closing = True
            self.changed.notify()
        if self.thread.is_alive():
            self.thread.join()

    def abort(self) -> None:
        """Stop the thread without typing anything more (a paste under way finishes)."""
        with self.changed:
            self.aborted = True
        self.close()

    def _work(self):
        while True:
            with self.changed:
                def due():
                    return (self.target != self.typed and not self.gave_up
                            and (self.closing or not self.held()))
                while not (due() or self.closing or self.aborted):
                    self.changed.wait(self.WAIT)  # a timeout: nothing notifies the key's release
                if self.aborted or not due():
                    return  # closing, with nothing (more) to type
                target, floor = self.target, self.floor
            try:
                self.catch_up(target, floor)
            except Exception:
                log.exception("  typing while speaking failed")
                self.gave_up = True

    def catch_up(self, target: str, floor: int) -> None:
        """Change what's typed into target."""
        typed = self.typed
        keep = 0
        while keep < min(len(typed), len(target)) and typed[keep] == target[keep]:
            keep += 1
        if 0 < keep < len(typed) and not (typed[keep - 1].isspace() or typed[keep].isspace()
                                          or keep == len(target) or target[keep].isspace()):
            # The change starts inside a word: redo the whole word (an accent typed apart from
            # its letter erases differently). Not in text without spaces (Chinese, Japanese).
            start = max(typed.rfind(" ", 0, keep), typed.rfind("\n", 0, keep)) + 1
            if start and start >= self.locked:
                keep = start
        erase = desktop.typed_length(typed[keep:])
        if erase and (keep < self.locked or erase > MAX_ERASE):
            log.info(f"  not correcting {erase} characters in place")
            self.gave_up = True
            return
        if erase:
            self.paster.erase(erase)  # waits for the last paste to land
            self.typed = typed[:keep]
        if target[keep:] and not self.paster.paste(target[keep:]):
            self.gave_up = True
            return
        self.typed, self.locked = target, floor
