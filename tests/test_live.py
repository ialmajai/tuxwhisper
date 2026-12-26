"""Tests for takes typed while they're spoken: the typer, sentences, and how a take starts."""
import types

from conftest import FakeKeyboard, make_dictation, notified, wait_until
from test_streaming import RATE, STEP, ScriptModel, ramp, record

from tuxwhisper import engine, guards, live, pipeline, store, streaming
from tuxwhisper.live import LiveTake, Typer


class Screen:
    """A text box at the cursor: pastes add to it, BackSpace takes off its end."""

    def __init__(self, paste_ok=True):
        self.text, self.log, self.paste_ok = "", [], paste_ok

    def paste(self, text):
        self.log.append(("paste", text))
        if self.paste_ok:
            self.text += text
        return self.paste_ok

    def erase(self, count):
        self.log.append(("erase", count))
        self.text = self.text[:len(self.text) - count]


def typer(screen=None):
    t = Typer(screen or Screen())
    t.start()
    return t


def test_typer_only_adds_when_the_text_grows():
    t = typer()
    t.update("Hello", 0)
    wait_until(lambda: t.paster.text == "Hello")
    t.update("Hello there", 0)
    assert t.finish("Hello there. ")
    assert t.paster.text == "Hello there. "
    assert all(op == "paste" for op, _ in t.paster.log)


def test_typer_corrects_from_the_start_of_the_changed_word():
    t = typer()
    t.update("Hello wrld", 0)
    wait_until(lambda: t.paster.text == "Hello wrld")
    t.update("Hello world.", 12)  # the sentence is finished: corrected once, from its own start
    assert t.finish("Hello world. ")
    assert t.paster.text == "Hello world. "
    assert ("erase", 4) in t.paster.log  # "wrld" only, not the whole sentence


def test_typer_never_erases_a_finished_sentence():
    t = typer()
    t.update("One. Two", 4)  # "One." is final
    wait_until(lambda: t.paster.text == "One. Two")
    t.update("Uno. Two three", 4)
    assert not t.finish("Uno. Two three ")
    assert t.paster.text == "One. Two"  # left alone, and nothing more typed after giving up


def test_typer_gives_up_on_a_long_correction():
    t = typer()
    long = "word " * 60
    t.update(long, 0)
    wait_until(lambda: t.paster.text == long)
    assert not t.finish("Changed " + long)
    assert t.paster.text == long


def test_typer_gives_up_when_a_paste_fails():
    t = typer(Screen(paste_ok=False))
    assert not t.finish("Hello. ")


def test_join_text_puts_no_space_after_a_line_break():
    assert live.join_text("One.", "Two.") == "One. Two."
    assert live.join_text("One.\n", "Two.") == "One.\nTwo."
    assert live.join_text("", "Two.") == "Two." and live.join_text("One.", "") == "One."


SCRIPT = [("Hello", 0.2, 0.6), ("there.", 0.7, 1.1),  # a full stop, then a long pause
          ("How", 2.3, 2.7), ("are", 2.8, 3.2), ("you", 3.3, 3.7), ("today?", 3.8, 4.2)]


class FinalModel(ScriptModel):
    """As ScriptModel, but a whole-take decode (no word timings) hears some words differently,
    as a sentence's own transcript can differ from its passes."""

    def __init__(self, script, final):
        super().__init__(script)
        self.final = final

    def transcribe(self, audio, word_timestamps=False, **kw):
        segments, info = super().transcribe(audio, word_timestamps=word_timestamps, **kw)
        if not word_timestamps:
            for s in segments:
                for heard, meant in self.final.items():
                    s.text = s.text.replace(heard, meant)
        return segments, info


def live_take(monkeypatch, model, screen=None):
    """A live take with model, its passes run by record() rather than a thread."""
    d = make_dictation(monkeypatch)
    d.models.model = model

    def has_speech(audio, rate=RATE):  # the voice filter hears the script's words
        start = round(float(audio[0]) / STEP)
        return any(int(s * RATE) < start + len(audio) and int(e * RATE) > start for _, s, e in model.script)
    monkeypatch.setattr(guards, "has_speech", has_speech)
    take = LiveTake(d.models, [], store.settings(), screen or Screen())
    take.typer.start()
    return take


def test_words_are_typed_while_speaking_and_each_sentence_is_finished(monkeypatch):
    take = live_take(monkeypatch, ScriptModel(SCRIPT))
    record(take, ramp(3.0))
    wait_until(lambda: take.typer.paster.text.startswith("Hello there."))  # before the take ends
    assert take.done == ["Hello there."]  # the full stop and pause ended it
    spoken, text, typed = take.finish_live(ramp(5.0))
    assert text == spoken == "Hello there. How are you today?"
    assert typed and take.typer.paster.text == text + " "


def test_sentence_ending_in_the_pass_that_agrees_it_is_typed_already_corrected(monkeypatch):
    take = live_take(monkeypatch, FinalModel(SCRIPT, {"there.": "there!"}))
    record(take, ramp(3.0))
    take.typer.close()
    assert take.done == ["Hello there!"] and take.typer.paster.text == "Hello there!"
    assert not [op for op in take.typer.paster.log if op[0] == "erase"]  # no flicker


def test_open_sentence_is_corrected_in_place_from_the_changed_word(monkeypatch):
    take = live_take(monkeypatch, FinalModel(SCRIPT, {"How": "Who"}))
    record(take, ramp(4.5))
    wait_until(lambda: take.typer.paster.text == "Hello there. How")  # typed while the sentence is open
    _, text, typed = take.finish_live(ramp(5.0))
    assert text == "Hello there. Who are you today?"
    assert typed and take.typer.paster.text == text + " "
    assert [op for op in take.typer.paster.log if op[0] == "erase"] == [("erase", 3)]  # "How" only


def test_replacements_apply_to_each_finished_sentence(monkeypatch):
    with open(store.REPLACEMENTS, "w") as f:
        f.write("How are you => How do you do\n")
    take = live_take(monkeypatch, ScriptModel(SCRIPT))
    record(take, ramp(5.0))
    spoken, text, _ = take.finish_live(ramp(5.0))
    assert spoken == "Hello there. How are you today?"  # what Whisper heard, for saved recordings
    assert text == "Hello there. How do you do today?" and take.typer.paster.text == text + " "


def test_take_nobody_was_there_for_types_nothing_more(monkeypatch):
    take = live_take(monkeypatch, ScriptModel(SCRIPT))
    record(take, ramp(3.0))
    wait_until(lambda: take.typer.paster.text == "Hello there.")
    _, text, typed = take.finish_live(ramp(5.0), type_rest=False)
    assert text == "Hello there. How are you today?" and not typed
    assert take.typer.paster.text == "Hello there."


def test_pipeline_says_so_when_the_text_could_not_be_typed(monkeypatch):
    take = live_take(monkeypatch, ScriptModel(SCRIPT), Screen(paste_ok=False))
    record(take, ramp(5.0))
    d = make_dictation(monkeypatch)
    d.models.model = take.models.model
    d.pipeline.run(pipeline.TakeContext(take.chunks, long=take))
    assert "Couldn't finish typing the text" in notified
    assert d.pasted == []  # never pasted whole on top of what was typed


def live_ready(monkeypatch, on_cpu=False):
    """A dictation that could type live: the setting on, a keyboard, a GPU model with word timings."""
    store.update_settings({"live_typing": True})
    d = make_dictation(monkeypatch)
    d.paster.kbd = FakeKeyboard()
    d.models.model = ScriptModel(SCRIPT)
    d.models.model.on_cpu = on_cpu
    return d


def test_dictation_key_takes_are_live_with_the_setting_on(monkeypatch):
    d = live_ready(monkeypatch)
    d.toggle()
    assert isinstance(d.take.long, LiveTake)
    d.toggle()


def test_cleanup_takes_cpu_models_and_queued_takes_are_never_live(monkeypatch):
    d = live_ready(monkeypatch)
    s = store.settings()
    assert d._can_type_live(s, rewrite=False)
    assert not d._can_type_live(s, rewrite=True)  # rewritten whole by the LLM
    d.next_ticket += 1  # an earlier take still waiting to paste: it would land mid-take
    assert not d._can_type_live(s, rewrite=False)
    d.next_ticket -= 1
    d.paster.kbd = None  # no virtual keyboard: takes are copied, not typed
    assert not d._can_type_live(s, rewrite=False)
    assert not live_ready(monkeypatch, on_cpu=True)._can_type_live(s, rewrite=False)


def test_live_typing_setting_is_off_and_checked(monkeypatch):
    assert store.Settings.from_config({}).live_typing is False
    assert store.Settings.from_config({"live_typing": "yes"}).live_typing is False
    assert store.Settings.from_config({"live_typing": True}).live_typing is True


def test_model_on_the_cpu_cannot_type_live(monkeypatch):
    d = make_dictation(monkeypatch)
    d.models.model = types.SimpleNamespace(word_timestamps=True, on_cpu=True)
    assert d.models.can_stream() and not d.models.can_type_live()


def test_typer_types_nothing_while_the_key_is_held():
    key = [True]
    t = Typer(Screen(), held=lambda: key[0])
    t.start()
    t.update("Hello there", 0)
    t.update("Hello there you", 0)
    assert t.paster.log == []  # the virtual keyboard would end the key's repeats, or add its modifier
    key[0] = False  # let go
    wait_until(lambda: t.paster.text == "Hello there you")
    assert t.finish("Hello there you. ")
    assert t.paster.log[0] == ("paste", "Hello there you")  # all at once, after the release


def test_typer_types_everything_at_the_stop_even_if_the_key_looks_held():
    t = Typer(Screen(), held=lambda: True)
    t.start()
    assert t.finish("Hello. ") and t.paster.text == "Hello. "


def test_typer_erases_a_sentence_that_came_back_empty():
    t = typer()
    t.update("A. Thank you.", 2)  # "A." is final; "Thank you." was invented
    wait_until(lambda: t.paster.text == "A. Thank you.")
    assert t.finish("A. ")
    assert t.paster.text == "A. " and t.paster.log[-1] == ("erase", 10)  # "Thank you." only


def test_typer_erases_only_the_dropped_words_at_the_end():
    t = typer()
    t.update("Hello world", 0)
    wait_until(lambda: t.paster.text == "Hello world")
    assert t.finish("Hello ")
    assert t.paster.log[-1] == ("erase", 5)


def test_typer_corrects_text_without_spaces_by_the_character():
    t = typer()
    t.update("你好世界", 0)
    wait_until(lambda: t.paster.text == "你好世界")
    assert t.finish("你好世间")
    assert t.paster.log[-2:] == [("erase", 1), ("paste", "间")]


def test_typer_abort_types_nothing_more():
    key = [True]
    t = Typer(Screen(), held=lambda: key[0])
    t.start()
    t.update("Hello", 0)
    t.abort()
    assert t.paster.text == "" and not t.thread.is_alive()


def test_sentence_that_comes_back_empty_is_erased(monkeypatch):
    take = live_take(monkeypatch, FinalModel(SCRIPT, {"How are you today?": ""}))
    record(take, ramp(4.5))
    wait_until(lambda: take.typer.paster.text == "Hello there. How")
    _, text, typed = take.finish_live(ramp(5.0))
    assert text == "Hello there." and typed and take.typer.paster.text == "Hello there. "


class BrokenModel(ScriptModel):
    """Passes work; transcribing a sentence whole fails (not out of memory)."""

    def transcribe(self, audio, word_timestamps=False, **kw):
        if not word_timestamps:
            raise RuntimeError("CUDA error: an illegal memory access")
        return super().transcribe(audio, word_timestamps=word_timestamps, **kw)


def test_failure_at_the_stop_keeps_the_take_in_the_history(monkeypatch):
    take = live_take(monkeypatch, BrokenModel(SCRIPT))
    record(take, ramp(2.0))  # agreed words, no finished sentence yet
    wait_until(lambda: take.typer.paster.text == "Hello")
    d = make_dictation(monkeypatch)
    added = []
    monkeypatch.setattr(store, "add_history", lambda text, **kw: added.append((text, kw["typed"])))
    d.pipeline.run(pipeline.TakeContext(take.chunks, long=take))
    assert added == [("Hello", False)]  # not lost; not claimed as typed
    assert "Couldn't finish typing the text" in notified and d.pasted == []


def test_passes_stop_if_the_model_steps_down_to_the_cpu(monkeypatch):
    take = live_take(monkeypatch, ScriptModel(SCRIPT))
    take.models.model.on_cpu = True
    record(take, ramp(3.0))
    take.typer.close()
    assert take.failed and take.passes == 0


def test_stop_notice_says_what_became_of_the_take():
    from tuxwhisper import daemon
    nothing = types.SimpleNamespace(long=None, text="")
    kept = types.SimpleNamespace(long=None, text="Hi.")
    assert daemon.stopped_body(nothing) == "Nothing was typed."
    assert daemon.stopped_body(kept).startswith("Nothing was typed. Find its text")
    typing = LiveTake.__new__(LiveTake)
    typing.typer = types.SimpleNamespace(typed="Hello there.")
    assert "stays" in daemon.stopped_body(types.SimpleNamespace(long=typing, text="Hello there."))


class EchoModel(ScriptModel):
    """As ScriptModel, but a pass given the text so far as its prompt says it back first,
    squeezed into the overlap before the new audio, as Whisper did on short passes."""

    def transcribe(self, audio, prompt=None, word_timestamps=False, **kw):
        segments, info = super().transcribe(audio, prompt=prompt, word_timestamps=word_timestamps, **kw)
        if word_timestamps and prompt and prompt != engine.PROMPT:
            echo = [types.SimpleNamespace(word=f" {w}", start=0.01 * i, end=0.01 * i)
                    for i, w in enumerate(prompt.split())]
            segments[0].words = echo + segments[0].words
        return segments, info


def test_prompt_said_back_by_a_pass_is_not_typed_again(monkeypatch):
    take = live_take(monkeypatch, EchoModel(SCRIPT))
    record(take, ramp(5.0))
    _, _, typed = take.finish_live(ramp(5.0))
    assert streaming.joined(take.words).count("Hello") == 1  # each word agreed once
    assert typed and take.typer.paster.text == "Hello there. How are you today? "


def test_silence_ends_the_sentence_and_passes_carry_on_after_it(monkeypatch):
    script = [*SCRIPT, ("Later", 40.2, 40.6), ("on.", 40.7, 41.1)]  # after 36 s of silence
    take = live_take(monkeypatch, ScriptModel(script))
    record(take, ramp(12.0))
    assert take.done == ["Hello there.", "How are you today?"]  # the silence ended it
    record(take, ramp(43.0)[len(ramp(12.0)):])
    assert not take.failed  # a silence longer than FORCE_AFTER didn't stop the passes
    wait_until(lambda: "Later" in take.typer.paster.text)  # typed while speaking, as before
    _, text, typed = take.finish_live(ramp(43.0))
    assert text == "Hello there. How are you today? Later on." and typed


class SilentModel(ScriptModel):
    """Hears nothing at all, as a pass dropped for looping does."""
    def transcribe(self, audio, **kw):
        segments, info = super().transcribe(audio, **kw)
        segments[0].words, segments[0].text = [], ""
        return segments, info


def test_empty_passes_while_talking_dont_end_the_sentence(monkeypatch):
    talk = [(f"w{i}", 0.2 + 0.5 * i, 0.6 + 0.5 * i) for i in range(20)]
    take = live_take(monkeypatch, SilentModel(talk))
    record(take, ramp(10.0))
    take.typer.close()
    assert take.committed == 0 and take.done == []  # the voice filter heard speech: no skip


class InventingModel(ScriptModel):
    """Invents a different word in every pass over silence, as Whisper can ("Thank you.")."""
    def transcribe(self, audio, **kw):
        segments, info = super().transcribe(audio, **kw)
        if kw.get("word_timestamps") and not segments[0].words and len(audio) > RATE:
            segments[0].words = [types.SimpleNamespace(word=f" Thanks{len(self.calls)}.", start=0.6,
                                                       end=1.0, probability=0.9)]
        return segments, info


def test_words_invented_in_a_silence_dont_stop_it_being_skipped(monkeypatch):
    take = live_take(monkeypatch, InventingModel(SCRIPT))
    record(take, ramp(40.0))
    take.typer.close()
    assert not take.failed and "Thanks" not in take.typer.paster.text
    assert take.done == ["Hello there.", "How are you today?"]


def test_word_said_again_after_a_silence_is_typed(monkeypatch):
    # The second starts just after the cut the silence skip made, and the pass then doesn't
    # hear it yet: it's not whole in the audio.
    take = live_take(monkeypatch, ScriptModel([("Yes.", 0.2, 0.6), ("Yes.", 6.1, 7.2)]))
    record(take, ramp(9.0))
    _, text, typed = take.finish_live(ramp(9.0))
    assert text == "Yes. Yes." and typed


def test_line_break_rule_at_a_sentence_s_end_is_kept(monkeypatch):
    with open(store.REPLACEMENTS, "w") as f:
        f.write("new line => \\n\n")
    script = [("Hello.", 0.2, 0.6), ("New", 5.0, 5.3), ("line.", 5.4, 5.8), ("World.", 10.0, 10.4)]
    take = live_take(monkeypatch, ScriptModel(script))
    record(take, ramp(14.0))
    _, text, typed = take.finish_live(ramp(14.0))
    assert text == "Hello.\nWorld." and typed  # as when the take is transcribed whole
    assert take.typer.paster.text == "Hello.\nWorld. "


def test_sentence_followed_by_a_pause_is_finished_when_the_next_word_is_heard(monkeypatch):
    """Its last word was agreed before the next was said, so the cut was at its end, not in the pause."""
    take = live_take(monkeypatch, ScriptModel([("One.", 0.2, 0.6), ("Two.", 2.6, 3.0), ("Three.", 5.0, 5.4)]))
    record(take, ramp(3.0))
    take.typer.close()
    assert take.done == ["One."]  # not held open until "Two." is agreed as well


def test_sentence_after_a_silence_is_transcribed_without_the_silence(monkeypatch):
    model = ScriptModel([*SCRIPT, ("Later", 40.2, 40.6), ("on.", 40.7, 41.1)])
    take = live_take(monkeypatch, model)
    record(take, ramp(43.0))
    take.finish_live(ramp(43.0))
    whole = [c for c in model.calls if not c.words]  # each sentence's own transcription
    assert whole[-1].start > 30 * RATE  # the last one starts after the silence, not at the sentence before
