"""Tests for the dictation core: key presses and holds, takes, the mic, and taking turns to paste."""
import json
import os
import threading
import types
from pathlib import Path

import conftest
import numpy as np
import pytest
from conftest import (
    FakeKeyboard,
    FakeModel,
    FakeStream,
    InlineThread,
    OOMModel,
    RunOOMModel,
    WhisperedModel,
    burst,
    fake_gpu,
    make_dictation,
    notified,
    real_add_history,
    wait_until,
)

from tuxwhisper import daemon, desktop, engine, guards, llm, pipeline, store


def test_overlapping_takes_keep_their_own_mode(monkeypatch):
    """A cleanup take still transcribing must not switch to raw when a plain take starts."""
    d = make_dictation(monkeypatch)
    d.models.model.release_first.clear()
    d.toggle(rewrite=True)                     # take 1: cleanup
    first = threading.Thread(target=d.toggle)  # stop take 1; it transcribes slowly
    first.start()
    assert d.models.model.first_started.wait(5)
    d.toggle(rewrite=False)                    # take 2: plain, starts while take 1 transcribes
    second = threading.Thread(target=d.toggle)
    second.start()
    wait_until(lambda: d.next_ticket == 2)  # take 2 stopped and queued behind take 1
    d.models.model.release_first.set()
    first.join(5)
    second.join(5)
    assert d.pasted == ["CLEANED:take1", "take2"]  # right mode for each, in order


def test_microphone_failure_does_not_wedge(monkeypatch):
    d = make_dictation(monkeypatch)
    FakeStream.fail_start = True
    d.toggle()
    assert d.take is None
    assert any("microphone" in m.lower() for m in notified)
    FakeStream.fail_start = False
    d.toggle()                                 # the next press records normally
    d.toggle()
    assert d.pasted == ["take1"]


def test_speech_model_unloads_when_idle_and_reloads_on_use(monkeypatch):
    monkeypatch.setattr(engine, "DEVICE", "cuda")
    with open(store.CONFIG, "w") as f:
        f.write("asr_unload_minutes = 5\n")
    d = make_dictation(monkeypatch)
    d.unload_if_idle()
    assert d.models.model.loaded()                   # used just now: stays loaded
    d.models.last_used -= 6 * 60
    d.unload_if_idle()
    assert not d.models.model.loaded()               # 6 min idle: freed
    d.toggle()                                # the next take reloads it before transcribing
    d.toggle()
    assert d.models.model.loaded() and d.pasted == ["take1"]


def test_speech_model_kept_when_never_or_cpu(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.last_used -= 120 * 60
    monkeypatch.setattr(engine, "DEVICE", "cuda")
    with open(store.CONFIG, "w") as f:
        f.write("asr_unload_minutes = 0\n")    # never
    d.unload_if_idle()
    assert d.models.model.loaded()
    monkeypatch.setattr(engine, "DEVICE", "cpu")
    with open(store.CONFIG, "w") as f:
        f.write("asr_unload_minutes = 5\n")    # no GPU memory to free on the CPU
    d.unload_if_idle()
    assert d.models.model.loaded()


def test_no_unload_while_transcribing(monkeypatch):
    monkeypatch.setattr(engine, "DEVICE", "cuda")
    with open(store.CONFIG, "w") as f:
        f.write("asr_unload_minutes = 5\n")
    d = make_dictation(monkeypatch)
    d.models.last_used -= 6 * 60
    with d.models.lock:                        # a take is being transcribed
        d.unload_if_idle()
    assert d.models.model.loaded()


def test_reload_out_of_memory_falls_back_and_still_pastes(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model = OOMModel()
    loads = []
    fake_gpu(monkeypatch, [1.2], loads)
    d.toggle()
    d.toggle()
    assert loads == ["small"]
    assert d.pasted == ["take1"]
    assert d.models.fallback_from == "large-v3-turbo"
    assert any("Using small" in n for n in notified)


def test_no_model_fits_notifies_once_and_skips_the_take(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model = OOMModel()
    fake_gpu(monkeypatch, [0.05], [], cpu=False)
    d.toggle()
    d.toggle()
    assert d.pasted == []
    assert sum("Not enough GPU memory" in n for n in notified) == 1


def test_switches_back_when_memory_frees(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model = OOMModel()
    free, loads = [1.2], []
    fake_gpu(monkeypatch, free, loads)
    d.toggle()
    d.toggle()
    free[0] = 4.0
    d.restore_preferred_model()  # the idle thread does this between takes
    assert loads == ["small", engine.asr_model()]
    assert d.models.fallback_from is None
    assert any("Back to large-v3-turbo" in n for n in notified)


def test_take_loads_a_model_once_there_is_room(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model, d.models.fallback_from = None, "large-v3-turbo"
    free, loads = [0.05], []
    fake_gpu(monkeypatch, free, loads, cpu=False)
    d.toggle()
    d.toggle()
    assert d.pasted == [] and loads == []
    free[0] = 1.2
    d.models.no_room_until = 0.0  # the backoff after the failed loads has passed
    d.toggle()
    d.toggle()
    assert loads == ["small"] and d.pasted == ["take1"]


def test_retype_erases_the_dictation_and_pastes_the_fix(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(daemon.time, "sleep", lambda s: None)
    d = make_dictation(monkeypatch)
    d.paster.ec = types.SimpleNamespace(EV_KEY=1, KEY_BACKSPACE=14)
    d.paster.kbd = FakeKeyboard()
    at = real_add_history("Hallo", typed=True)["at"]
    with open(store.retype_path(), "w") as f:
        json.dump({"delete": 6, "text": "Hello", "at": at}, f)
    assert d.retype()
    assert d.paster.kbd.keys == [14] * 6 and d.pasted == ["Hello"]
    assert not os.path.exists(store.retype_path())


def test_retype_refuses_once_a_newer_dictation_was_pasted(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(daemon.time, "sleep", lambda s: None)
    d = make_dictation(monkeypatch)
    d.paster.ec = types.SimpleNamespace(EV_KEY=1, KEY_BACKSPACE=14)
    d.paster.kbd = FakeKeyboard()
    at = real_add_history("Hallo", typed=True)["at"]  # the dictation being corrected
    real_add_history("A newer dictation", typed=True)  # pasted while the correction was open
    with open(store.retype_path(), "w") as f:
        json.dump({"delete": 6, "text": "Hello", "at": at}, f)
    assert not d.retype() and d.paster.kbd.keys == []  # the newer text is left alone


def test_failed_take_is_reported_and_the_next_one_works(monkeypatch):
    d = make_dictation(monkeypatch)
    calls = []
    def transcribe(audio, **_):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return [types.SimpleNamespace(text="fine")], None
    d.models.model.transcribe = transcribe
    d.toggle()
    d.toggle()
    assert "Dictation failed" in notified and d.pasted == []
    d.toggle()
    d.toggle()
    assert d.pasted == ["fine"]


def test_mic_error_on_stop_does_not_wedge(monkeypatch):
    d = make_dictation(monkeypatch)
    d.toggle()
    def broken():
        raise OSError("device unplugged")
    d.mic.stop = broken
    closed = []
    d.mic.close = lambda: closed.append(True)
    d.toggle()
    assert d.take is None and d.mic is None and closed  # its handle isn't leaked


def test_retype_refuses_while_a_take_is_in_flight(monkeypatch):
    monkeypatch.setattr(daemon.time, "sleep", lambda s: None)
    d = make_dictation(monkeypatch)
    d.paster.ec = types.SimpleNamespace(EV_KEY=1, KEY_BACKSPACE=14)
    d.paster.kbd = FakeKeyboard()
    at = real_add_history("Hello", typed=True)["at"]  # the correction is for the last take
    d.next_ticket = 1  # a take stopped but isn't pasted yet
    with open(store.retype_path(), "w") as f:
        f.write(json.dumps({"delete": 6, "text": "Hello", "at": at}))
    assert not d.retype() and d.paster.kbd.keys == []


def test_history_notes_a_take_a_replacement_rule_changed(monkeypatch):
    Path(store.REPLACEMENTS).write_text("take1 => Take one\n")
    d = make_dictation(monkeypatch)
    added = []
    monkeypatch.setattr(store, "add_history", lambda text, **kw: added.append((text, kw["replaced"])))
    d.toggle()
    d.toggle()
    assert added == [("Take one", True)]  # so its recording's transcript isn't "fixed" to this


def test_history_records_whether_the_take_was_typed(monkeypatch):
    d = make_dictation(monkeypatch)
    monkeypatch.setattr(store, "add_history", real_add_history)
    d.paster.paste = lambda text: False  # e.g. the clipboard couldn't be set
    d.toggle()
    d.toggle()
    assert store.load_history()[-1]["typed"] is False


def test_press_right_after_a_hold_ends_starts_a_new_take(monkeypatch):
    d = make_dictation(monkeypatch)
    monkeypatch.setattr(d.models, "can_stream", lambda: False)
    clock = [100.0]
    monkeypatch.setattr(daemon.time, "monotonic", lambda: clock[0])

    d.press()  # the key goes down: a take starts
    wait_until(lambda: d.take is not None)
    for t in (100.5, 100.6, 100.7):  # GNOME's auto-repeat while the key is held
        clock[0] = t
        d.press()
    assert d.held
    clock[0] = 101.1  # no repeat for RELEASE_GAP: the key was let go
    d.check_release()
    wait_until(lambda: d.take is None)
    clock[0] = 101.3  # pressed again within REPEAT_WINDOW of the last repeat
    d.press()
    wait_until(lambda: d.take is not None)  # a new take, not a repeat of the old one
    d.toggle()


def test_held_take_drops_the_audio_recorded_after_the_key_was_let_go(monkeypatch):
    d = make_dictation(monkeypatch)
    monkeypatch.setattr(d.models, "can_stream", lambda: False)
    clock = [100.0]
    monkeypatch.setattr(daemon.time, "monotonic", lambda: clock[0])
    heard = []
    transcribe = d.models.model.transcribe
    monkeypatch.setattr(d.models.model, "transcribe", lambda audio, **k: heard.append(len(audio)) or transcribe(audio, **k))
    d.press()
    # The take is set before the mic starts, and its first second arrives on start: wait for
    # it, or it lands after `recorded` is counted below.
    wait_until(lambda: d.take is not None and sum(len(c) for c in d.take.chunks) >= store.RATE)
    for t in (100.5, 100.6, 100.7):  # auto-repeat while held
        clock[0] = t
        d.press()
    d._capture(np.zeros((store.RATE, 1), dtype=np.float32))
    recorded = sum(len(c) for c in d.take.chunks)
    clock[0] = 101.1  # the release is noticed RELEASE_GAP after the last repeat
    d.check_release()
    wait_until(lambda: d.pasted)
    # The key comes up about 0.11 s after its last repeat: keep that, drop the rest.
    kept_after_last_repeat = (heard[0] - (recorded - 0.4 * store.RATE)) / store.RATE
    assert 0.11 <= kept_after_last_repeat <= 0.2


def test_take_is_pasted_even_if_the_stop_beep_can_t_play(monkeypatch):
    """The beep runs after the mic stops and before the take is queued: failing there lost it."""
    d = make_dictation(monkeypatch)
    d.toggle()
    def no_fork(cmd, **k):
        raise OSError(12, "Cannot allocate memory")
    monkeypatch.setattr(desktop.subprocess, "Popen", no_fork)
    monkeypatch.setattr(desktop, "sound", lambda name: desktop.spawn(["pw-play", name]))  # the real spawn
    d.toggle()
    assert d.pasted == ["take1"]


def test_tap_to_stop_while_the_mic_is_still_opening_stops_the_take(monkeypatch):
    d = make_dictation(monkeypatch)
    monkeypatch.setattr(d.models, "can_stream", lambda: False)
    clock = [100.0]
    monkeypatch.setattr(daemon.time, "monotonic", lambda: clock[0])
    opening, go_on = threading.Event(), threading.Event()
    real_stream = d.sd.InputStream
    def slow_stream(**kw):  # the mic takes a while to open
        opening.set()
        assert go_on.wait(5)
        return real_stream(**kw)
    d.sd = types.SimpleNamespace(InputStream=slow_stream)
    d.press()  # tap: start
    assert opening.wait(5)
    clock[0] = 100.3
    d.press()  # tap again, before the mic is open
    go_on.set()
    wait_until(lambda: d.take is not None)
    clock[0] = 100.7  # no more presses: the watcher ends it
    d.check_release()
    wait_until(lambda: d.take is None)  # stopped, not left recording until the next press
    wait_until(lambda: d.pasted == ["take1"])  # and its take done before the test's stubs go


def test_start_beep_waits_for_the_mic_s_first_audio(monkeypatch):
    d = make_dictation(monkeypatch)
    beeps = []
    monkeypatch.setattr(desktop, "sound", lambda name: beeps.append((name, len(d.take.chunks))))
    d.toggle()
    assert beeps == [("device-added", 1)]  # not before audio arrives: words after it are kept


def test_stop_before_recording_notice_closes_it(monkeypatch):
    d = make_dictation(monkeypatch)
    closed = []
    monkeypatch.setattr(desktop, "close_notification", lambda nid: closed.append(nid))
    def slow_notify(msg, **kw):
        if msg == "Recording…":
            d.toggle()  # the take stops while the notice is still being shown
            return "42"
    monkeypatch.setattr(desktop, "notify", slow_notify)
    d.toggle()
    assert "42" in closed and d.take is None


def test_recording_notice_becomes_transcribing_and_is_closed(monkeypatch):
    d = make_dictation(monkeypatch)
    shown, closed = [], []
    def fake_notify(msg, **kw):
        shown.append((msg, kw.get("replace")))
        return "7" if kw.get("persistent") else None
    monkeypatch.setattr(desktop, "notify", fake_notify)
    monkeypatch.setattr(desktop, "close_notification", lambda nid: closed.append(nid))
    d.toggle()
    d.toggle()
    assert shown[:2] == [("Recording…", None), ("Transcribing…", "7")]  # replaced in place
    assert closed == ["7"] and d.pasted


def test_transcribing_notice_is_closed_when_a_take_fails(monkeypatch):
    d = make_dictation(monkeypatch)
    closed = []
    monkeypatch.setattr(desktop, "notify", lambda msg, **kw: "7" if kw.get("persistent") else None)
    monkeypatch.setattr(desktop, "close_notification", lambda nid: closed.append(nid))
    def boom(*a, **k):
        raise RuntimeError("boom")
    d.models.model.transcribe = boom
    d.toggle()
    d.toggle()
    assert closed == ["7"]


def test_slow_cleanup_replaces_transcribing_in_place(monkeypatch):
    d = make_dictation(monkeypatch)
    shown, closed = [], []
    def fake_notify(msg, **kw):
        shown.append((msg, kw.get("replace")))
        return "7" if kw.get("persistent") else None
    monkeypatch.setattr(desktop, "notify", fake_notify)
    monkeypatch.setattr(desktop, "close_notification", lambda nid: closed.append(nid))
    monkeypatch.setattr(daemon.threading, "Timer", lambda delay, fn: types.SimpleNamespace(
        start=fn, cancel=lambda: None, join=lambda: None))  # the cleanup is slow: fires at once
    d.toggle(rewrite=True)
    d.toggle()
    assert [m for m in shown if m[0].startswith("Cleaning up")] == [(f"Cleaning up ({llm.current_mode()})…", "7")]
    assert closed == ["7"]


def test_no_model_switch_while_recording(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.fallback_from = "large-v3-turbo"
    loads = []
    fake_gpu(monkeypatch, [4.0], loads)
    d.take = pipeline.TakeContext([])
    d.restore_preferred_model()
    assert loads == []


@pytest.mark.parametrize("seconds, text, title", [
    (0.5, "", None),                                     # a stray key press
    (2.7, "", "Didn't catch that"),
    (20.8, "How would it bother how would?", "Only caught a few words"),
    (20.0, " ".join(["word"] * 40), None),               # normal speech with pauses
    (6.0, "Yes.", None),                                 # short takes can be short
])
def test_missed_speech(seconds, text, title):
    missed = pipeline.missed_speech(seconds, text)
    assert (missed[0] if missed else None) == title


def test_empty_take_is_reported(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model.transcribe = lambda audio, **_: ([], None)
    d.toggle()
    d.toggle()
    assert "Didn't catch that" in notified and d.pasted == []


@pytest.mark.parametrize("heard, sound, typed", [
    ("Yes.", 0.4, ["Yes."]),
    ("God bless you.", 0.3, []),
])
def test_whispered_take_is_retried_without_the_voice_filter(monkeypatch, heard, sound, typed):
    d = make_dictation(monkeypatch)
    d.models.model = WhisperedModel(heard)
    d.pipeline.run(pipeline.TakeContext([burst(sound)[:, None]]))
    assert d.pasted == typed
    assert ("Didn't catch that" in notified) is (not typed)


@pytest.mark.parametrize("without_prompt, typed", [
    ("Option one.", ["Option one."]),
    ("", []),
])
def test_made_up_sentence_is_retried_without_the_prompt(monkeypatch, without_prompt, typed):
    d = make_dictation(monkeypatch)
    made_up = "I'm going to start with a sentence, with punctuation and capitals."
    d.models.model.transcribe = lambda audio, prompt=None, **_: (
        [types.SimpleNamespace(text=made_up if prompt else without_prompt)], None)
    d.pipeline.run(pipeline.TakeContext([burst(0.8)[:, None]]))
    assert d.pasted == typed
    assert ("Didn't catch that" in notified) is (not typed)


@pytest.mark.parametrize("said", ["Hello.", "Hi.", "And."])
def test_short_take_with_a_word_of_the_prompt_is_typed(monkeypatch, said):
    d = make_dictation(monkeypatch)
    d.models.model.transcribe = lambda audio, **_: ([types.SimpleNamespace(text=said)], None)
    d.pipeline.run(pipeline.TakeContext([burst(0.6)[:, None]]))
    assert d.pasted == [said]


def test_fast_speech_is_not_retried_without_the_prompt(monkeypatch):
    d = make_dictation(monkeypatch)
    said = "I'll repeat the repository till the very end."  # 15 counted syllables in 1.7 s
    d.models.model.transcribe = lambda audio, prompt=None, **_: (
        [types.SimpleNamespace(text=said if prompt else "repository till the very end.")], None)
    d.pipeline.run(pipeline.TakeContext([burst(1.7)[:, None]]))
    assert d.pasted == [said]


def test_fast_speech_found_by_the_retry_without_the_prompt_is_kept(monkeypatch):
    d = make_dictation(monkeypatch)
    made_up = "I'm going to start with a sentence, with punctuation and capitals, again and again."
    said = "We'll deploy the repository tomorrow."  # 11 counted syllables in 1.2 s: fast, but real
    d.models.model.transcribe = lambda audio, prompt=None, **_: (
        [types.SimpleNamespace(text=made_up if prompt else said)], None)
    d.pipeline.run(pipeline.TakeContext([burst(1.2)[:, None]]))
    assert d.pasted == [said]


def sure_of(*words):
    """Segments whose words Whisper had the given (word, confidence) for."""
    return [types.SimpleNamespace(text=" ".join(w for w, _ in words),
                                  words=[types.SimpleNamespace(word=w, probability=p) for w, p in words])]


@pytest.mark.parametrize("words, typed", [
    ((("Thank", 0.1), ("you.", 0.86)), []),                   # a cut-off "than", finished off
    ((("Thank", 0.7), ("you.", 0.98)), ["Thank you."]),       # really said
    ((("One,", 0.19), ("two.", 0.9)), ["One, two."]),         # not a stock phrase: never doubted
])
def test_stock_phrase_guessed_from_a_cut_off_word_is_dropped(monkeypatch, words, typed):
    d = make_dictation(monkeypatch)
    d.models.model.word_timestamps = True
    d.models.model.transcribe = lambda audio, word_timestamps=False, **_: (
        sure_of(*words) if word_timestamps else [types.SimpleNamespace(text=" ".join(w for w, _ in words))], None)
    d.pipeline.run(pipeline.TakeContext([burst(0.4)[:, None]]))
    assert d.pasted == typed
    assert ("Didn't catch that" in notified) is (not typed)


def test_stock_phrase_is_kept_by_an_engine_without_word_timings(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model.word_timestamps = False  # like whisper.cpp
    d.models.model.transcribe = lambda audio, **_: (sure_of(("Thank", 0.1), ("you.", 0.86)), None)
    d.pipeline.run(pipeline.TakeContext([burst(0.4)[:, None]]))
    assert d.pasted == ["Thank you."]


def test_whispered_take_is_not_retried_by_an_engine_that_always_filters(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model = WhisperedModel("Yes.")
    d.models.model.vad_optional = False  # like whisper.cpp: the retry would be the same pass again
    calls = []
    real = d.models.model.transcribe
    d.models.model.transcribe = lambda audio, **kw: calls.append(kw.get("vad_filter")) or real(audio, **kw)
    d.pipeline.run(pipeline.TakeContext([burst(0.4)[:, None]]))
    assert calls == [True] and d.pasted == []


def test_silence_is_not_retried(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model = WhisperedModel("You")
    d.pipeline.run(pipeline.TakeContext([np.zeros((4 * 16000, 1), dtype=np.float32)]))
    assert d.pasted == [] and "Didn't catch that" in notified


def test_take_that_runs_out_of_gpu_memory_switches_down_and_still_pastes(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model = RunOOMModel()
    loads = []
    fake_gpu(monkeypatch, [1.2], loads)
    d.toggle()
    d.toggle()
    assert loads == ["small"] and d.pasted == ["take1"]
    assert any("Using small" in n for n in notified)


def test_take_that_runs_out_of_memory_again_after_switching_down_is_reported(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model = RunOOMModel()
    fake_gpu(monkeypatch, [1.2], [])
    monkeypatch.setattr(engine, "load_whisper", lambda name, device=None: RunOOMModel())  # loads, then can't run
    d.toggle()
    d.toggle()
    assert d.pasted == [] and notified[-1] == "Not enough GPU memory to dictate"


def test_take_with_no_model_that_fits_shows_only_the_memory_notice(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model = RunOOMModel()
    fake_gpu(monkeypatch, [0.05], [], cpu=False)
    d.toggle()
    d.toggle()
    assert "Not enough GPU memory to dictate" in notified and "Didn't catch that" not in notified


def test_out_of_memory_steps_down_from_the_model_in_use(monkeypatch):
    d = make_dictation(monkeypatch)
    loads = []
    fake_gpu(monkeypatch, [1.6], loads)
    d.models.model, d.models.name, d.models.fallback_from = RunOOMModel(), "medium", "large-v3-turbo"
    d.toggle()
    d.toggle()
    assert loads == ["small"] and d.models.name == "small"  # medium would fit, but just failed
    assert d.models.fallback_from == "large-v3-turbo"  # still back to the chosen model once there's room


def test_long_take_is_not_retried_without_the_voice_filter(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model = WhisperedModel("Yes.")
    audio = np.concatenate([burst(0.4), np.zeros(28 * store.RATE, dtype=np.float32)])
    d.pipeline.run(pipeline.TakeContext([audio[:, None]]))
    assert d.pasted == []


def test_transcribing_notice_does_not_hold_up_the_take(monkeypatch):
    d = make_dictation(monkeypatch)
    shown, closed = threading.Event(), []
    def slow_notify(msg, **kw):
        if msg == "Transcribing…":
            assert d.models.model.first_started.wait(5)  # the take transcribes while this is shown
            shown.set()
            return "7"
    monkeypatch.setattr(desktop, "notify", slow_notify)
    monkeypatch.setattr(desktop, "close_notification", lambda nid: closed.append(nid))
    d.toggle()
    d.toggle()
    assert shown.is_set() and closed == ["7"] and d.pasted == ["take1"]


def test_take_passes_the_warm_up_result_to_the_cleanup(monkeypatch):
    d = make_dictation(monkeypatch)
    monkeypatch.setattr(llm, "warm_rewrite_model", lambda: True)
    got = []
    monkeypatch.setattr(llm, "llm_cleanup", lambda text, lang, on_gpu=None: (got.append(on_gpu) or text, None))
    d.toggle(rewrite=True)
    d.toggle()
    assert got == [True]


def test_take_stopped_during_a_retype_pastes_after_it(monkeypatch):
    d = make_dictation(monkeypatch)
    d.FOCUS_RETURN = 0
    d.paster.ec = types.SimpleNamespace(EV_KEY=1, KEY_BACKSPACE=14)
    d.paster.kbd = FakeKeyboard()
    order = []
    typing, stopped = threading.Event(), threading.Event()
    def paste(text):
        if text == "Hello ":
            typing.set()
            assert stopped.wait(5)  # still typing the fix when the take is stopped
        order.append(text.strip())
        return True
    d.paster.paste = paste
    at = real_add_history("Hallo", typed=True)["at"]
    with open(store.retype_path(), "w") as f:
        json.dump({"delete": 1, "text": "Hello", "at": at}, f)
    retyping = threading.Thread(target=d.retype)
    retyping.start()
    assert typing.wait(5)
    def take():
        d.toggle()
        d.toggle()
    taking = threading.Thread(target=take)  # its paste waits for the fix to be typed
    taking.start()
    wait_until(lambda: d.next_ticket == 2)  # stopped, with the turn after the fix's
    stopped.set()
    for thread in (retyping, taking):
        thread.join(5)
        assert not thread.is_alive()  # a stall fails the test instead of hanging it
    assert order == ["Hello", "take1"]


@pytest.mark.parametrize("job", ["", "{half-writ"])
def test_retype_file_that_is_cut_short_is_refused(monkeypatch, job):
    d = make_dictation(monkeypatch)
    d.paster.kbd = FakeKeyboard()
    real_add_history("Hallo", typed=True)  # a take to correct, so only the file can refuse it
    with open(store.retype_path(), "w") as f:
        f.write(job)
    assert d.retype() is False and d.paster.kbd.keys == []


def test_settings_key_is_looked_up_at_most_every_few_minutes(monkeypatch):
    d = make_dictation(monkeypatch)
    looked = []
    d.refresh_hint = lambda: looked.append(1)
    monkeypatch.setattr(daemon.threading, "Thread", InlineThread)
    for _ in range(3):
        d.pipeline.run(pipeline.TakeContext([burst(1)[:, None]]))
    assert looked == [1]


# --- a stuck cleanup, lost audio, and the take's timing ---------------------------------------

def test_stuck_cleanup_pastes_the_plain_transcript_after_the_deadline(monkeypatch):
    d = make_dictation(monkeypatch)
    release = threading.Event()
    monkeypatch.setattr(llm, "llm_cleanup", lambda text, lang, on_gpu=None: (release.wait(5) and "late", None))
    monkeypatch.setattr(pipeline, "cleanup_deadline", lambda text: 0.2)
    d.toggle(rewrite=True)
    d.toggle()
    release.set()
    assert d.pasted == ["take1"]  # not held up, not cleaned
    assert "LLM cleanup took too long; pasted the plain transcript" in notified


def test_cleanup_given_up_on_shows_no_second_notice(monkeypatch):
    d = make_dictation(monkeypatch)
    release, finished = threading.Event(), threading.Event()
    def stuck(text, lang, on_gpu=None):
        release.wait(5)
        finished.set()
        return text, llm.failed("Nothing answers")  # Ollama gave up too, later
    monkeypatch.setattr(llm, "llm_cleanup", stuck)
    monkeypatch.setattr(pipeline, "cleanup_deadline", lambda text: 0.2)
    d.toggle(rewrite=True)
    d.toggle()
    release.set()
    assert finished.wait(5)
    wait_until(lambda: not any(t.name == "tuxwhisper-cleanup" for t in threading.enumerate()))
    assert "LLM cleanup failed" not in notified  # it returned its notice, unshown: "took too long" said it


def test_cleanup_problem_is_shown_by_the_take(monkeypatch):
    d = make_dictation(monkeypatch)
    monkeypatch.setattr(llm, "llm_cleanup", lambda text, lang, on_gpu=None: (text, llm.TOO_LONG))
    d.toggle(rewrite=True)
    d.toggle()
    assert d.pasted == ["take1"] and llm.TOO_LONG.title in notified


def test_stuck_cleanups_don_t_hold_up_a_later_one(monkeypatch):
    d = make_dictation(monkeypatch)
    release, calls = threading.Event(), []
    def cleanup(text, lang, on_gpu=None):
        calls.append(1)
        if len(calls) <= 2:  # Ollama hangs on the first two
            release.wait(5)
        return f"CLEANED:{text}", None
    monkeypatch.setattr(llm, "llm_cleanup", cleanup)
    monkeypatch.setattr(pipeline, "cleanup_deadline", lambda text: 0.3)
    for _ in range(3):
        d.toggle(rewrite=True)
        d.toggle()
    release.set()
    assert d.pasted == ["take1", "take2", "CLEANED:take3"]  # the third isn't queued behind them


def test_lost_audio_is_counted_and_reported(monkeypatch):
    d = make_dictation(monkeypatch)
    d.toggle()
    d._capture(np.zeros((160, 1), dtype=np.float32), 160, None, types.SimpleNamespace(input_overflow=True))
    d.toggle()
    assert "Some audio was lost while recording" in notified
    assert d.pasted == ["take1"]  # still transcribed and pasted


def test_take_logs_its_stage_timings(monkeypatch, caplog):
    d = make_dictation(monkeypatch)
    with caplog.at_level("INFO", logger="tuxwhisper"):
        d.toggle()
        d.toggle()
    assert any("timing: transcribe" in r.message and "from stop to pasted" in r.message for r in caplog.records)


# --- the mic kept open between takes ------------------------------------------------------------

class CountingStream:
    """A mic that counts how often it's opened and notes when it's closed; audio is fed by hand."""
    opened = 0

    def __init__(self, callback, **_):
        CountingStream.opened += 1
        self.callback, self.closed, self.active = callback, False, True

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        self.closed = True


def kept_open_dictation(monkeypatch, minutes):
    store.save_settings({"mic_open_minutes": minutes})
    d = make_dictation(monkeypatch)
    monkeypatch.setattr(d.models, "can_stream", lambda: False)
    CountingStream.opened = 0
    d.sd = types.SimpleNamespace(InputStream=CountingStream)
    d.MIC_WAIT = 0  # audio is fed by hand, after the beep
    return d


def speak(d, seconds=1.0):
    d._capture(np.full((int(store.RATE * seconds), 1), 0.1, dtype=np.float32))


def test_mic_kept_open_drops_audio_between_takes_and_reuses_the_mic(monkeypatch):
    d = kept_open_dictation(monkeypatch, 30)
    d.toggle()
    speak(d)
    d.toggle()
    mic = d.mic
    assert d.take is None and mic is not None and not mic.closed  # still open after the take
    speak(d)  # between takes: dropped as it arrives
    d.toggle()  # the next take records from the open mic: nothing to wait for
    assert CountingStream.opened == 1 and d.mic is mic and d.take.chunks == []
    speak(d)
    d.toggle()
    assert d.pasted == ["take1", "take2"]


def test_mic_kept_open_is_released_after_its_idle_time(monkeypatch):
    d = kept_open_dictation(monkeypatch, 30)
    d.toggle()
    speak(d)
    d.toggle()
    mic = d.mic
    d.release_idle_mic()
    assert d.mic is mic and not mic.closed  # idle, but not for 30 minutes yet
    d.mic_idle_since -= 31 * 60
    d.release_idle_mic()
    assert d.mic is None and mic.closed


def test_mic_is_released_after_every_take_by_default(monkeypatch):
    d = kept_open_dictation(monkeypatch, 0)
    d.toggle()
    speak(d)
    mic = d.mic
    d.toggle()
    assert d.mic is None and mic.closed
    d.toggle()
    assert CountingStream.opened == 2


def test_kept_open_mic_that_dropped_out_is_opened_again(monkeypatch):
    d = kept_open_dictation(monkeypatch, 30)
    d.toggle()
    speak(d)
    d.toggle()
    old = d.mic
    old.active = False  # e.g. unplugged, or PipeWire restarted, while idle
    d.toggle()
    assert old.closed and d.mic is not old and CountingStream.opened == 2


def test_late_recording_notice_of_an_old_take_does_not_take_over_the_next(monkeypatch):
    d = kept_open_dictation(monkeypatch, 30)
    closed = []
    monkeypatch.setattr(desktop, "close_notification", lambda nid: closed.append(nid))
    monkeypatch.setattr(desktop, "notify", lambda msg, **kw: "old" if msg == "Recording…" else None)
    with d.lock:
        old = d._start(False)
        d._stop(None)
        new = d._start(False)  # the next take, on the same mic object
    d._announce(old)  # the first take's notice, shown late
    assert old.indicator is None and new.indicator is None and closed == ["old"]


class StopsOnTakeRead(daemon.Dictation):
    """A Dictation where the mic's callback is preempted as it reads self.take, and the take
    stops and the next one starts before the callback goes on."""
    swap = False

    @property
    def take(self):
        take = self.__dict__["take"]
        if self.swap:
            self.swap = False
            self.__dict__["take"] = pipeline.TakeContext([])
        return take

    @take.setter
    def take(self, value):
        self.__dict__["take"] = value


def test_block_arriving_as_the_take_stops_goes_to_that_take(monkeypatch):
    d = StopsOnTakeRead(engine.ModelManager(FakeModel()), types.SimpleNamespace(InputStream=FakeStream),
                          kbd=None, ec=None)
    d.refresh_hint = lambda: None
    conftest.dictations.append(d)  # its take is left recording: the fixture ends it
    d.toggle()  # recording: one block so far
    old = d.take
    d.swap = True
    d._capture(np.zeros((160, 1), dtype=np.float32))
    old.ended.set()  # it was swapped out, not stopped: its watcher ends here
    assert len(old.chunks) == 2 and d.take.chunks == []  # the block joined the take that stopped, not the next


def test_text_is_pasted_before_the_transcribing_notice_is_closed(monkeypatch):
    d = make_dictation(monkeypatch)
    order = []
    monkeypatch.setattr(desktop, "notify", lambda msg, **kw: "7" if kw.get("persistent") else None)
    monkeypatch.setattr(desktop, "close_notification", lambda nid: order.append("closed"))
    d.paster.paste = lambda text: order.append("pasted") or True
    d.toggle()
    d.toggle()
    assert order == ["pasted", "closed"]


def test_history_write_failure_is_not_a_failed_dictation(monkeypatch):
    d = make_dictation(monkeypatch)
    def full(text, **kw):
        raise OSError("No space left on device")
    monkeypatch.setattr(store, "add_history", full)
    d.toggle()
    d.toggle()
    assert d.pasted == ["take1"]
    assert not any("failed" in m.lower() for m in notified)


def fake_streams(monkeypatch, playing):
    """Other apps' streams: playing lists their IDs; returns the mute/unmute calls made."""
    calls = []
    monkeypatch.setattr(desktop, "playing_streams", lambda: list(playing))
    monkeypatch.setattr(desktop, "mute_streams",  # with no streams, the real one does nothing
                        lambda ids, mute: calls.append((tuple(ids), mute)) if ids else None)
    return calls


def test_other_sounds_are_muted_while_recording_when_asked(monkeypatch):
    d = make_dictation(monkeypatch)
    calls = fake_streams(monkeypatch, ["7313"])
    d.toggle()
    d.toggle()
    assert calls == []  # off by default: a call being dictated into must keep its sound
    store.save_settings({"mute_others": True})
    d.toggle()
    assert calls == [(("7313",), True)] and d.take.muted == ["7313"]
    d.toggle()
    for t in threading.enumerate():  # the unmute runs off the take's path
        if t is not threading.current_thread() and t.daemon:
            t.join(2)
    assert calls == [(("7313",), True), (("7313",), False)]


def test_a_take_stopped_before_its_streams_were_muted_gets_them_back(monkeypatch):
    """The muting happens after the mic's first audio, off the lock: a quick tap can stop
    the take first, and then the streams must not stay muted."""
    d = make_dictation(monkeypatch)
    calls = fake_streams(monkeypatch, ["7313"])
    stopped = pipeline.TakeContext([])  # no longer d.take: it stopped meanwhile
    d._mute_others(stopped)
    assert calls == [(("7313",), True), (("7313",), False)] and stopped.muted == []


def test_failed_mic_start_closes_the_stream(monkeypatch):
    d = make_dictation(monkeypatch)
    closed = []
    monkeypatch.setattr(FakeStream, "close", lambda self: closed.append(True))
    FakeStream.fail_start = True
    d.toggle()
    assert d.take is None and d.mic is None and closed  # the device isn't kept open


def test_idle_watcher_survives_a_failed_check(monkeypatch):
    d = make_dictation(monkeypatch)
    ticks = iter([None, None])
    monkeypatch.setattr(daemon.time, "sleep", lambda s: next(ticks))  # two ticks, then StopIteration ends the loop
    d.unload_if_idle = lambda: (_ for _ in ()).throw(RuntimeError("CUDA driver version is insufficient"))
    released = []
    d.release_idle_mic = lambda: released.append(True)
    with pytest.raises(StopIteration):
        d._watch_idle()
    assert released == [True, True]  # each tick: the failed check skipped none of the others


def test_release_watcher_survives_a_failed_check(monkeypatch):
    d = make_dictation(monkeypatch)
    ticks = iter([None, None])
    monkeypatch.setattr(daemon.time, "sleep", lambda s: next(ticks))
    checks = []
    def check():
        checks.append(True)
        raise RuntimeError("can't start new thread")
    d.check_release = check
    with pytest.raises(StopIteration):
        d._watch_release()
    assert checks == [True, True]  # the failure didn't end the loop


def test_take_emptied_by_replacements_pastes_nothing(monkeypatch):
    with open(store.REPLACEMENTS, "w") as f:
        f.write("take1 =>\n")
    d = make_dictation(monkeypatch)
    d.toggle()
    d.toggle()
    assert d.pasted == []


def test_log_leaves_out_the_transcript(monkeypatch, caplog):
    monkeypatch.delenv("ASR_LOG_TEXT", raising=False)
    d = make_dictation(monkeypatch)
    with caplog.at_level("INFO", logger="tuxwhisper"):
        d.toggle()
        d.toggle()
    assert d.pasted == ["take1"]
    assert not any("take1" in r.getMessage() for r in caplog.records)


def test_cleaned_take_keeps_the_words_as_spoken(monkeypatch):
    monkeypatch.setattr(store, "add_history", real_add_history)
    d = make_dictation(monkeypatch)
    d.toggle(rewrite=True)
    d.toggle()
    d.toggle()  # a plain take: nothing to keep beside it
    d.toggle()
    first, second = store.load_history()
    assert first["text"] == "CLEANED:take1" and first["spoken"] == "take1"
    assert second["text"] == "take2" and "spoken" not in second




def test_cleanup_that_raises_still_pastes_the_plain_text(monkeypatch):
    d = make_dictation(monkeypatch)
    def broken(text, lang, on_gpu=None):
        raise RuntimeError("a bug in the cleanup")
    monkeypatch.setattr(daemon.llm, "llm_cleanup", broken)
    d.toggle(rewrite=True)
    d.toggle()
    assert d.pasted == ["take1"] and notified[-1] == "LLM cleanup failed"


def test_letting_go_after_the_mic_failed_doesn_t_start_a_take(monkeypatch):
    d = make_dictation(monkeypatch)
    opening, fail = threading.Event(), threading.Event()
    class FailsSlowly(FakeStream):
        def start(self):
            opening.set()
            fail.wait(5)
            raise OSError("Device unavailable")
    d.sd = types.SimpleNamespace(InputStream=FailsSlowly)
    d.press()
    assert opening.wait(5)
    d.press()  # the key's repeat while the mic is still opening: a hold
    fail.set()
    wait_until(lambda: not d.opening)
    d.sd = types.SimpleNamespace(InputStream=FakeStream)  # the device is free again
    monkeypatch.setattr(daemon.threading, "Thread", InlineThread)  # the release runs here
    d.last_press -= d.RELEASE_GAP + 1  # let go
    d.check_release()
    assert d.take is None and not d.held


def watched(monkeypatch, heard, silence_stop=60.0):
    """A dictation whose take watcher looks every 10 ms, checking for speech each time;
    heard(audio) stands in for the voice filter. Its checks are counted in d.checks."""
    d = make_dictation(monkeypatch)
    d.WATCH_TICK, d.VOICE_CHECK, d.SILENCE_STOP = 0.01, 0, silence_stop
    d.checks = []
    def check(audio, rate):
        d.checks.append(len(audio))
        return heard(audio)
    monkeypatch.setattr(guards, "has_speech", check)
    return d


def checked(d, n):
    """Feed d's take audio as the mic would until its watcher has checked it n times."""
    def fed():
        d._capture(np.zeros((160, 1), dtype=np.float32))
        return len(d.checks) >= n
    wait_until(fed)


def test_recording_title_shows_how_long_the_take_has_run():
    assert daemon.recording_title(False) == "Recording…"
    assert daemon.recording_title(False, 90.4) == "Recording… 1:30"
    assert daemon.recording_title(True, 5).endswith(")… 0:05")


def test_long_take_updates_its_recording_notice_in_place(monkeypatch):
    d = watched(monkeypatch, lambda a: True)
    d.REMIND_EVERY = 0.03
    shown = []
    monkeypatch.setattr(desktop, "notify", lambda msg, **kw: shown.append((msg, kw.get("replace"))) or "5")
    d.toggle()
    wait_until(lambda: len(shown) >= 3)
    d.toggle()
    assert shown[0] == ("Recording…", None)
    assert shown[1][0].startswith("Recording… 0:0") and shown[1][1] == "5"  # the same notice, updated


def test_take_with_no_speech_stops_itself_and_types_nothing(monkeypatch):
    d = watched(monkeypatch, lambda a: False, silence_stop=0.05)
    d.toggle()
    wait_until(lambda: "Stopped recording: no speech for a minute" in notified)
    wait_until(lambda: not d.busy())
    assert d.take is None and d.pasted == []  # the cursor may be anywhere by then


def test_take_with_speech_keeps_recording(monkeypatch):
    d = watched(monkeypatch, lambda a: True, silence_stop=1.0)
    d.toggle()
    checked(d, 20)  # well past checks that would have stopped a silent take
    assert d.take is not None
    d.toggle()
    assert d.pasted == ["take1"]


def test_held_take_is_never_stopped_for_silence(monkeypatch):
    d = watched(monkeypatch, lambda a: False, silence_stop=0.0)
    d.held = True  # someone's holding the key
    d.toggle()
    checked(d, 5)
    assert d.take is not None


def test_failed_speech_check_counts_as_speech(monkeypatch):
    def broken(audio):
        raise RuntimeError("no VAD model")
    d = watched(monkeypatch, broken, silence_stop=0.05)
    d.toggle()
    checked(d, 10)
    assert d.take is not None  # never stopped on a check that didn't run


def test_unattended_stop_leaves_a_newer_take_alone(monkeypatch):
    d = make_dictation(monkeypatch)
    d.toggle()
    old = d.take
    d.toggle()
    d.toggle()  # a new take
    d.stop_unattended(old, cut_at=None)
    assert d.take is not None and d.take is not old
