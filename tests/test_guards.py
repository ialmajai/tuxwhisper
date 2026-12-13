"""Tests for the checks against text Whisper made up: sound, syllables, stock phrases."""
import numpy as np
import pytest
from conftest import burst

from tuxwhisper import engine, guards


def test_sound_seconds_counts_sound_not_the_whole_take():
    assert guards.sound_seconds(np.zeros(4 * 16000, dtype=np.float32)) == 0.0
    assert guards.sound_seconds(burst(0.5)) == pytest.approx(0.5, abs=0.06)


def test_sound_seconds_counts_a_take_that_is_sound_throughout():
    assert guards.sound_seconds(burst(4.0)) == pytest.approx(4.0, abs=0.06)


@pytest.mark.parametrize("text, stock", [
    ("Thank you.", True), ("thank you very much!", True), ("Thank you, Anna.", False), ("Thanks.", True), ("All right.", True),
])
def test_stock_phrase(text, stock):
    assert guards.stock_phrase(text) is stock


def test_sound_seconds_ignores_a_click_in_digital_silence():
    a = np.zeros(4 * 16000, dtype=np.float32)
    a[30000:30010] = 0.01
    assert guards.sound_seconds(a) <= 0.02  # the click's own frame at most, not the whole take


def test_syllables_count_each_cjk_character():
    assert guards.syllables("你好") == 2
    assert guards.syllables("ありがとう") == 5
    assert guards.syllables("안녕하세요") == 5
    assert guards.syllables("Да") == 1  # other scripts: about one per 2.5 letters


@pytest.mark.parametrize("text, sound, ok", [
    ("Yes.", 0.3, True),
    ("Thank you.", 0.3, True),                 # 6.7 syllables a second: fast but possible
    ("God bless you.", 0.3, False),            # invented from a whispered "yes": 10 a second
    ("This is a sentence, with punctuation and capitals.", 2.0, False),  # the prompt echoed
    ("With punctuation and capitals.", 2.0, False),  # part of it
    ("Hello.", 0.4, True),                     # a word of the prompt, really said
    ("Hello.", 0.0, False),                    # ...or said back on silence
    ("Hi.", 0.3, True),                        # not a word of it: "this" doesn't count
    ("This and that.", 0.6, True),
    (". . . . .", 1.0, False),
])
def test_plausible(text, sound, ok):
    assert guards.plausible(text, burst(sound), prompt=engine.PROMPT) is ok


@pytest.mark.parametrize("text, echo", [
    ("Hello. This is a sentence, with punctuation and capitals.", True),
    ("This is a sentence.", True),
    ("Hello.", False),
    ("Is a.", False),
    ("Sent.", False),
    ("This sentence is a test.", False),  # its words, not in the prompt's order
])
def test_prompt_echo_needs_three_of_its_words_in_a_row(text, echo):
    assert guards.prompt_echo(text, engine.PROMPT) is echo
    assert guards.prompt_echo(text, None) is False
