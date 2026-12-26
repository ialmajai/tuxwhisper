"""Checks for text Whisper made up rather than heard: a stock phrase finished from a cut-off
word, a sentence too long for the sound there is, or its style prompt said back. Pure
functions of the transcript and the audio, tuned on real takes (the numbers say on which)."""
import re
from collections.abc import Iterable
from typing import Any

# Whispered words: the voice-activity filter drops them (it looks for voiced speech), while
# Whisper itself hears them fine. Without the filter, though, Whisper sometimes invents a stock
# phrase ("God bless you" from a whispered "yes") or repeats its prompt; those are caught by
# checking the transcript could have been said in the sound there is.
MIN_SOUND = 0.2       # seconds of sound before a take counts as more than silence
# Seconds of audio below which a take, or a part of one, isn't transcribed: too short to be
# speech, and Whisper invents words for it.
MIN_AUDIO = 0.3
MAX_SYLLABLE_RATE = 8  # syllables per second of sound; fast speech is about 6-7
# A heard take's text is only doubted beyond this: the count is rough, and a fast speaker's
# real words must never be lost. A made-up sentence on a near-silent take is far beyond it.
MADE_UP_RATE = 14
# Frame levels (RMS) bounding the sound threshold. The floor keeps digital silence with a click
# from counting as sound; it sits below a quiet mic's own hiss (about 6e-5 here, three times that
# is the usual threshold), since whispers peak at only 2e-3. The cap keeps a take that is sound
# throughout, whose quietest frames are sound too, from counting as none.
SOUND_FLOOR, SOUND_CAP = 1e-4, 1e-3
# Phrases Whisper finishes a cut-off word into ("than" becomes "Thank you.", once "All right."):
# mostly subtitle sign-offs it has seen countless times. Lowercase, without punctuation.
STOCK_PHRASES = frozenset({"thank you", "thank you very much", "thank you so much", "thanks", "thanks for watching",
                           "thank you for watching", "thanks for listening", "bye", "bye bye", "all right"})
# Whisper's confidence in such a phrase's first word: 0.66-0.89 when the user really said it
# (normal, quiet and whispered), 0.04-0.27 when it finished off a word cut off by letting go of
# the key. Not for other text: a real "One, two, three" starts at 0.19.
MIN_STOCK_CONFIDENCE = 0.45


def sound_seconds(audio: Any, rate: int = 16000) -> float:
    """How long the take contains sound: 20 ms frames well above its own quietest ones (within
    SOUND_FLOOR and SOUND_CAP). Not the first-to-last span, which breaths and clicks stretch."""
    import numpy as np
    n = rate // 50
    frames = np.asarray(audio[: len(audio) // n * n], dtype="float32").reshape(-1, n)
    if not len(frames):
        return 0.0
    level = np.sqrt((frames ** 2).mean(axis=1)) + 1e-6
    threshold = max(SOUND_FLOOR, min(np.percentile(level, 10) * 3, SOUND_CAP))
    return float((level > threshold).sum()) * n / rate


def has_speech(audio: Any, rate: int = 16000) -> bool:
    """Whether Whisper's voice filter (Silero VAD) hears speech in audio."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    return bool(get_speech_timestamps(audio, VadOptions(min_speech_duration_ms=250), sampling_rate=rate))


def stock_phrase(text: str) -> bool:
    return re.sub(r"\W+", " ", text.lower()).strip() in STOCK_PHRASES


def guessed(segments: Iterable[Any]) -> bool:
    """Whether Whisper was unsure of the first word (segments with .words): it guessed a stock
    phrase from a fragment."""
    words = [w for s in segments for w in (getattr(s, "words", None) or [])]
    return bool(words) and words[0].probability < MIN_STOCK_CONFIDENCE


# Han, Hiragana, Katakana and Hangul syllables.
CJK = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")


def syllables(text: str) -> int:
    """Rough syllable count: vowel groups in Latin-script words, one per character in Chinese,
    Japanese and Korean (each is a syllable), about one per 2.5 letters in other scripts.
    Enough to tell "Yes" from "God bless you"."""
    count = 0
    for word in re.findall(r"\w+", text.lower()):
        cjk = len(CJK.findall(word))
        if cjk:
            count += cjk
            word = CJK.sub("", word)
            if not word:
                continue
        if word.isascii():
            count += max(1, len(re.findall(r"[aeiouy]+", word.removesuffix("e") or word)))
        else:
            count += max(1, round(len(word) / 2.5))
    return count


# Words of the style prompt in a row that count as Whisper saying it back. Fewer would drop a
# real "Hello." or "And."; on silence those fail the syllable rate anyway.
MIN_ECHO_WORDS = 3


def prompt_echo(text: str, prompt: str | None) -> bool:
    """Whether text only repeats (part of) the style prompt, which Whisper does on near-silence:
    at least MIN_ECHO_WORDS of its words in a row."""
    words, prompt_words = re.findall(r"\w+", text.lower()), re.findall(r"\w+", (prompt or "").lower())
    n = len(words)
    return n >= MIN_ECHO_WORDS and any(prompt_words[i:i + n] == words for i in range(len(prompt_words) - n + 1))


def plausible(text: str, audio: Any, rate: int = 16000, limit: float = MAX_SYLLABLE_RATE,
              prompt: str | None = None) -> bool:
    """Whether text could have been said in the sound the take contains, and isn't just the
    style prompt (the one the take was transcribed with) said back."""
    if not re.search(r"\w", text) or prompt_echo(text, prompt):
        return False
    return syllables(text) / max(sound_seconds(audio, rate), 0.1) <= limit
