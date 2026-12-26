"""Correcting the last transcript: retyping the fix in place, and learning from it as
replacement rules, vocabulary or a saved recording's transcript."""
import difflib
import json
import os
import re
import time

from tuxwhisper import client, desktop, store

WORD_EDGES = ".,!?;:\"'()[]“”‘’"


def suggest_learning(before, after, vocabulary=()):
    """What a correction can teach, as (kind, spoken, written, ticked) with kind "rule" (a
    replacement) or "vocab". Only short changed phrases count: a longer edit is a rewrite, not
    a mishearing. Names and jargon are ticked; plain-word rules start unticked, because a
    one-off fix like "two" -> "three" would be wrong as a rule."""
    a = [w.strip(WORD_EDGES) for w in before.split()]
    b = [w.strip(WORD_EDGES) for w in after.split()]
    a, b = [w for w in a if w], [w for w in b if w]
    known = {v.lower() for v in vocabulary}
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op != "replace" or i2 - i1 > 4 or j2 - j1 > 4:
            continue
        old, new = " ".join(a[i1:i2]), " ".join(b[j1:j2])
        special = any(c.isupper() or c.isdigit() for c in new)
        out.append(("rule", old.lower(), new, special))
        for i, w in enumerate(b[j1:j2], start=j1):
            if i > 0 and any(c.isupper() for c in w) and w.lower() not in known:
                known.add(w.lower())
                out.append(("vocab", w, w, True))
    return out


def append_line(path, line, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "ab+") as f:
        # An editor may save it without a final newline: don't glue onto the last line.
        end = f.seek(0, os.SEEK_END)
        if end:
            f.seek(end - 1)
            if f.read(1) != b"\n":
                line = "\n" + line
        f.write(((header if new else "") + line + "\n").encode())


RETYPE_WITHIN = 600  # seconds after a dictation during which a correction retypes it in place


def correct_last_once():
    """correct_last() from the menu, unless F6 has a correction open: two at once would both
    retype the same fix. The lock is let go when it closes, since the menu stays open."""
    lock = store.instance_lock("correct")
    if lock is False:
        desktop.notify("A correction is already open")
        return
    try:
        correct_last()
    finally:
        if lock:
            lock.close()


def correct_last():
    """Edit the last transcript, copy the fix, and offer to learn from it."""
    items = store.load_history()
    if not items:
        desktop.zenity("--info", "--title=Correct last transcript", "--text=Nothing dictated this session yet.")
        return
    last = items[-1]
    # Erase the dictation (it was typed with a trailing space) and type the fix in its place,
    # but only if it was really typed and recently: after a while the cursor has likely moved.
    def fresh():
        return last.get("typed") and time.time() - last.get("at", 0) < RETYPE_WITHIN
    retype = fresh()
    fixed = desktop.edit_text(
        last["text"], "Correct last transcript", "Replace" if retype else "Copy",
        "Fix the words, then Replace: TuxWhisper retypes it where you dictated it." if retype
        else "Fix the words, then Copy, and paste the corrected text where you need it.")
    if fixed is None or fixed.strip() == last["text"].strip():
        return
    fixed, before = fixed.strip(), last["text"]
    replaced = False
    path = store.retype_path()
    if retype and path and fresh():  # checked again: the dialog may have stayed open a long time
        with open(path, "w") as f:
            json.dump({"delete": desktop.typed_length(before) + 1, "text": fixed, "at": last.get("at")}, f)
        replaced = client.request("retype") == "ok"
    copied = replaced or desktop.clipboard_set(fixed)  # else hand the fix over to paste by hand
    store.update_history_entry(last, text=fixed, typed=replaced, at=time.time())
    done = ("Replaced the dictated text." if replaced else "The corrected text is copied. Paste it with Ctrl+V."
            if copied else "Couldn't copy the corrected text (is xclip or wl-clipboard installed?).")

    choices = [(f'Always write "{spoken}" as "{written}"' if kind == "rule"
                else f'Add "{written}" to the vocabulary', kind, spoken, written, ticked)
               for kind, spoken, written, ticked in suggest_learning(before, fixed, (store.vocab() or "").split(", "))]
    # Only when the text is still Whisper's: a saved recording's transcript must match its audio.
    # And only from the transcript that was saved: one fixed in the save dialog would be undone.
    if (last.get("recording") and not last.get("rewritten") and not last.get("replaced")
            and last.get("saved", before) == before):
        choices.append(("Fix the saved recording's transcript (for fine-tuning)", "recording",
                        last["recording"], fixed, True))
    picked = set()
    if choices:
        rows = [x for i, c in enumerate(choices) for x in ("TRUE" if c[4] else "FALSE", str(i), c[0])]
        out = desktop.zenity("--list", "--checklist", "--title=Learn from this correction",
                     *desktop.fit(("", "Change"), [("", c[0]) for c in choices]),
                     f"--text={done}\nTick what TuxWhisper should remember:",
                     "--column=", "--column=i", "--column=Change", "--hide-column=2",
                     "--print-column=2", "--separator= ", "--ok-label=Remember",
                     "--cancel-label=Skip", *rows)
        picked = {int(i) for i in re.findall(r"\d+", out or "")}
    learned = []
    for i in sorted(picked):
        _, kind, spoken, written, _ = choices[i]
        if kind == "rule":
            append_line(store.REPLACEMENTS, f"{spoken} => {written}",
                        store.REPLACEMENTS_HEADER)
        elif kind == "vocab":
            append_line(store.VOCAB, written, store.VOCAB_HEADER)
        else:
            store.fix_recording_text(spoken, written)
            store.update_history_entry(last, saved=written)
        learned.append(kind)
    remembered = f"Remembered {desktop.plural(len(learned), 'change', 'changes')}." if learned else ""
    if not copied:
        desktop.notify("Couldn't copy the corrected text", level="error",
                       body=f"Is xclip or wl-clipboard installed? {remembered}".strip())
        return
    desktop.notify("Replaced the dictated text" if replaced else "Corrected text copied",
                   body=(remembered if replaced else f"Paste it with Ctrl+V. {remembered}").strip() or None)
