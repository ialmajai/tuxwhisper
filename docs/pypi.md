# TuxWhisper

**Private, offline dictation for Linux.** Press a key, speak, and TuxWhisper types your words
wherever your cursor is: a browser text box, an LLM chat prompt, your editor or your
terminal. It runs on your own machine with free, open models: OpenAI's Whisper by default
([faster-whisper](https://github.com/SYSTRAN/faster-whisper)), or NVIDIA's
[Parakeet](https://github.com/ialmajai/tuxwhisper/blob/main/docs/configuration.md#parakeet), a
fast choice for computers without a supported GPU. An optional LLM cleanup runs locally too,
through [Ollama](https://ollama.com).

No account, API key or telemetry. TuxWhisper goes online only to download a speech model from
Hugging Face, then works offline, unless you choose to run LLM cleanup on another machine.

![TuxWhisper demo](https://raw.githubusercontent.com/ialmajai/tuxwhisper/main/docs/demo.gif)

## Install

```bash
uv tool install --python 3.12 tuxwhisper
tuxwhisper setup
```

`--python 3.12` stops uv picking a Python too new for TuxWhisper's speech libraries.

`tuxwhisper setup` installs the system packages it needs (Debian, Ubuntu, Fedora, Arch and
openSUSE), sets up the background service and, on GNOME, binds the keys. It says what each step
does and asks before anything that needs your password.

It also detects your GPU and adds what it needs. On NVIDIA, it downloads about 2 GB of CUDA
libraries. On AMD or Intel graphics, it compiles the Vulkan engine, which takes a few minutes. Integrated
Intel graphics may be slower than the CPU; `tuxwhisper setup --engine=cpu` uses the CPU instead.

**Virtual keyboard:** to type for you, TuxWhisper needs one. The rule that allows it lets any
program you run send keystrokes, not only TuxWhisper
([Security](https://github.com/ialmajai/tuxwhisper/blob/main/docs/security.md)). Setup asks first.
If you answer no, TuxWhisper copies each transcript for you to paste with Ctrl+V. Uninstall offers to remove the rule again.

Then click into any text box, press the dictation key (F5 on GNOME), wait for the start sound, speak, and press
it again.

| Key | Action |
|-----|--------|
| **Dictation key** | Tap to start and stop, or hold to talk (not on KDE) |
| **Cleanup key** | The same, with local LLM cleanup |
| **Save key** | Check and save the last recording for fine-tuning |
| **Correct key** | Fix the last transcript in place |
| **Settings key** | Settings menu |

On GNOME, setup binds them to F5, F3, F4, F6 and Alt+F9; change them under **Keys** in the settings
menu. On other desktops,
[bind them yourself](https://github.com/ialmajai/tuxwhisper/blob/main/docs/other-desktops.md) first.

Documentation, other desktops and troubleshooting: <https://github.com/ialmajai/tuxwhisper>
