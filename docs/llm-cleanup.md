# LLM cleanup

The cleanup key sends the transcript to a local Ollama model (`llama3.2` by default). The model fixes
punctuation and capitalization and removes filler words ("um", "uh", "like"), repeated words
and false starts.

```text
Whisper:  um so can you like uh explain how the the attention mechanism works
Pasted:   So can you explain how the attention mechanism works?
```

- **Questions stay questions.** Dictate "what is a closure" and it pastes "What is a
  closure?" with no answer attached.
- **Self-corrections:** say "meet on Tuesday, no wait, Wednesday" and it pastes "Meet on
  Wednesday." It acts on clear cues (no wait, sorry, I mean, make that, or rather, scratch
  that) and leaves other sentences alone. A bare "no" isn't treated as a correction.
- **Same language out:** it answers in the language you spoke, in every style. `llama3.2` is
  weak outside English (it garbles Arabic, for example). For other languages, `ollama pull
  qwen3:8b` (about 5 GB of GPU memory) and pick it under **More settings → Cleanup model** in the menu.
- **Speed:** about 0.2–1 s once the model has loaded. By default the model unloads after 30
  minutes idle to free GPU memory, so the next cleanup takes a few seconds longer; change it
  under **More settings → LLM in memory** in the settings menu.
- **Always pastes something:** if Ollama is unreachable, or the model doesn't fit in free
  GPU memory, it pastes the plain transcript and a notification tells you why.
- **Not perfect:** it sometimes drops real words. Use the dictation key when the exact wording matters.

## Install

LLM cleanup needs about 2 GB of free GPU memory for Llama 3.2, on top of Whisper's 1.5 GB. Without
that, or in CPU mode, it pastes the plain transcript. You can also point **More settings → Ollama address** at another
machine that has the memory.

Install [Ollama](https://docs.ollama.com/linux) and the cleanup model. The official install
script:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2
```

## Cleanup styles

Pick what the cleanup key does in the settings menu (**Cleanup style**). The "Recording…" notification shows the
active style.

| Style | What you get |
|---|---|
| Clean up (default) | Your words, with punctuation fixed and fillers removed |
| Fix grammar only | Grammar and punctuation fixed, your wording kept |
| Formal | A professional rewrite |
| Email | A short, polite email |
| Bullet points | A concise bullet list |

Add your own under **More settings → Custom cleanup styles** in the menu, one `Name => instruction` per line:

```text
Tweet => Rewrite as a tweet under 280 characters.
Commit message => Rewrite as a one-line git commit message.
```

A custom style with a built-in name replaces it. The styles that rewrite change your wording, so
check the result before sending it.

Each style can use its own model: pick the style in the menu, then **More settings → Model for …**. For
example, keep the fast default for Clean up and use a bigger model for Email. Styles without
their own model use **Cleanup model**, also under **More settings**. A bigger model needs more GPU memory and takes longer.

Ollama can run on another machine; enter its address under **More settings → Ollama address**,
which asks before using an address that isn't this computer (or set `OLLAMA_URL`: see
[Configuration](configuration.md)). The transcripts of cleanup takes then travel to it over plain
HTTP: see [Network](security.md#network).
