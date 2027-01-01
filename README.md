# <img src="docs/tuxwhisper.png" alt="" width="44" align="top"> TuxWhisper

**Private, offline dictation for Linux.** Press a key, speak, and TuxWhisper types your words
wherever your cursor is: a browser text box, an LLM chat prompt, your editor or your
terminal. It runs on your own machine with free, open models, and your voice never reaches a
cloud service.

No account, API key or telemetry. TuxWhisper goes online only to download a speech model from
Hugging Face, then works offline, unless you choose to run LLM cleanup on another machine
([what uses the network](docs/security.md#network)).

An alternative to Wispr Flow and superwhisper for Ubuntu, Fedora, Arch and other Linux
distros.

[![CI](https://github.com/ialmajai/tuxwhisper/actions/workflows/ci.yml/badge.svg)](https://github.com/ialmajai/tuxwhisper/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Install](#install) · [Keys](#keys) · [Other desktops](docs/other-desktops.md) · [Security](docs/security.md) · [Troubleshooting](docs/troubleshooting.md)

![Animated re-enactment of TuxWhisper: tap the dictation key, speak, tap again, and the sentence is typed into Google's search box in Chrome; in a terminal running Claude Code, the cleanup key also removes filler words; the settings key opens the settings menu](docs/demo.gif)

<sub>Re-enactment over real screenshots; the cleaned-up sentence is a local LLM's actual output.</sub>

## Features

- **Open speech models, on your machine:** OpenAI's Whisper by default, or NVIDIA's
  [Parakeet](docs/configuration.md#parakeet), a fast choice for computers without a supported
  GPU. Switch between them in the settings menu.
- **Fast:** with Whisper ([faster-whisper](https://github.com/SYSTRAN/faster-whisper)) on an
  NVIDIA GPU, your words appear about half a second after you release the key. On a GPU or the
  CPU, it transcribes long dictations while you speak, so a minute-long one appears a few
  seconds after you stop.
- **Types anywhere:** browsers, editors and terminals, on X11 and Wayland, including GNOME. It
  types by pasting, then puts back what you had copied.
- **Optional LLM cleanup:** a local [Ollama](https://ollama.com) model removes "um"s, fixes
  punctuation and applies self-corrections ("Tuesday, no wait, Wednesday" becomes
  "Wednesday"). It can also rewrite your words as an email, bullet points or your own style.
- **Many languages:** any of Whisper's 100, or Parakeet's 25 European ones (we've tested Parakeet in
  English only), and cleanup replies in the language you spoke. Outside English,
  [pick a stronger cleanup model](docs/llm-cleanup.md) than the default, Meta's Llama 3.2.

<details>
<summary><b>More features</b></summary>

- **Learns your words:** a custom vocabulary for names and jargon (with Whisper, in English), replacements
  such as "new line" → line break, and corrections it remembers for next time.
- **Doesn't make things up:** drops most of the phrases Whisper invents on silence or a
  cut-off word, such as "Thank you.", instead of pasting them.
- **Shares the GPU:** frees its memory after 30 idle minutes (you can change it), and uses a
  smaller speech model while another program holds the memory. On NVIDIA, it goes back to
  yours once there's room.
- **Whispering and history:** it picks up whispered words, and keeps your last 20 transcripts in
  the settings menu.
- **Fine-tune it to your voice:** [save recordings](docs/saving-takes.md) with their
  checked transcripts.

</details>

Tested on GNOME (Wayland) with an NVIDIA GPU and in CPU mode, and on
[Sway 1.12, i3 4.25 and KDE Plasma 6.8](docs/other-desktops.md) in containers. On KDE, tap to
start and stop; holding the key to talk doesn't work there. Hyprland is untested.

## Install

You need:

- Linux with systemd, and a microphone
- [uv](https://docs.astral.sh/uv/), which installs Python tools
- Disk space: about 1.6 GB for the speech model, plus about 2 GB of CUDA libraries on NVIDIA.
  The CPU model is smaller. TuxWhisper downloads the model on the first start, then uses it
  offline.
- A GPU with about 1.5 GB of free memory: NVIDIA (CUDA), or AMD or Intel
  ([Vulkan](docs/configuration.md#amd-and-intel-gpus-vulkan), not yet tested on those).
  No GPU? TuxWhisper runs on the CPU too, at lower speed; [Parakeet](docs/configuration.md#parakeet)
  is a faster model for it.

<details>
<summary>No uv yet?</summary>

Its official installer:

```bash
curl -LsSf https://astral.sh/uv/install.sh \
  | sh
```

Then open a new terminal, so it finds `uv`. Some distros also package uv.

</details>

Install TuxWhisper from [PyPI](https://pypi.org/project/tuxwhisper/) and set it up:

```bash
uv tool install --python 3.12 tuxwhisper
tuxwhisper setup
```

`--python 3.12` stops uv picking a Python too new for TuxWhisper's speech libraries.

Setup explains each step and asks before anything that needs your password. It installs the
system packages (Debian, Ubuntu, Fedora, Arch and openSUSE), the background service and, on
GNOME, the keys. It's safe to run again, and you can [read it](install.sh) first.

It also detects your GPU and adds what it needs. On NVIDIA, it downloads the CUDA libraries. On
AMD or Intel graphics, it compiles the Vulkan engine, which takes a few minutes. Integrated
Intel graphics may be slower than the CPU; `tuxwhisper setup --engine=cpu` uses the CPU instead.

> [!IMPORTANT]
> To type for you, TuxWhisper needs a virtual keyboard. The rule that allows it lets any program
> you run send keystrokes, not only TuxWhisper ([Security](docs/security.md)). Setup asks first.
> If you answer no, TuxWhisper copies each transcript for you to paste with Ctrl+V. Uninstall
> offers to remove the rule again.

Not on GNOME? Setup doesn't bind the keys on KDE, Hyprland, Sway or i3, so
[bind them yourself](docs/other-desktops.md) before you try it.

### Try it

Click into any text box, tap the dictation key (F5 on GNOME), wait for the start sound or the
"Recording…" notification, speak, and tap it again. Nothing typed? See
[Troubleshooting](docs/troubleshooting.md), or
[open an issue](https://github.com/ialmajai/tuxwhisper/issues).

## Keys

| Key | On GNOME | What it does |
|-----|----------|--------------|
| **Dictation** | F5 | Tap to start and stop, or hold to talk. |
| **Cleanup** | F3 | The same, with [LLM cleanup](#llm-cleanup-optional). |
| **Save** | F4 | [Save the last recording](docs/saving-takes.md) for fine-tuning. |
| **Correct** | F6 | Fix the last transcript in place. |
| **Settings** | Alt+F9 | Open the [settings menu](docs/configuration.md#settings-menu). |

Save shows you the transcript to check first. Correct can remember your fix for next time;
after 10 minutes, it copies the fix for you to paste instead.

On GNOME, change any key under **Keys** in the settings menu. On other desktops, change them in
[the desktop's own settings](docs/other-desktops.md).

> [!TIP]
> F5, F3 and F6 replace page refresh, find-next and jump-to-address-bar in browsers, and F5
> starts debugging in editors such as VS Code. Ctrl+R, Ctrl+G and Ctrl+L still do the browser
> ones, or pick other keys under **Keys**.

## LLM cleanup (optional)

The cleanup key needs [Ollama](https://ollama.com) and about 2 GB more GPU memory
([set it up](docs/llm-cleanup.md#install)). Without them, it pastes the plain transcript.

Ollama can also run on another machine: enter its address under **More settings → Ollama
address** in the settings menu. TuxWhisper then sends the transcript of each dictation made with
the cleanup key to that machine ([Security](docs/security.md#network)).

## Other ways to install

- **Other distros, or every step by hand:** [Manual install](docs/manual-install.md)
- **i3 and some Sway setups:** you also start TuxWhisper from the window manager's config
  ([Other desktops](docs/other-desktops.md)).
- **From a git clone:**

  ```bash
  git clone https://github.com/ialmajai/tuxwhisper.git
  cd tuxwhisper && ./install.sh
  ```

## Upgrade

```bash
uv tool upgrade tuxwhisper
systemctl --user restart tuxwhisper
```

In a git clone, run `git pull` in place of the first line. If you start TuxWhisper from your
window manager's config, restart it there.

If uv finds nothing to upgrade although a newer release is out, an older setup pinned the
version. This reinstalls the latest with your GPU's build:

```bash
uv tool install --python 3.12 --reinstall tuxwhisper
tuxwhisper setup
```

## Uninstall

```bash
tuxwhisper uninstall
uv tool uninstall tuxwhisper
```

The second line removes the command itself. In a git clone, run `./uninstall.sh` and skip both.

`tuxwhisper uninstall` asks before removing the virtual keyboard rule. It keeps your settings, saved recordings
and downloaded models, and lists where they are.

## Documentation

- **Set up:** [Manual install](docs/manual-install.md) · [Other desktops](docs/other-desktops.md)
- **Use:** [Configuration](docs/configuration.md) · [LLM cleanup](docs/llm-cleanup.md) ·
  [Saving recordings for fine-tuning](docs/saving-takes.md)
- **Understand:** [How it works](docs/how-it-works.md) · [Security](docs/security.md)
- **Fix:** [Troubleshooting](docs/troubleshooting.md) ·
  [report a problem](https://github.com/ialmajai/tuxwhisper/issues)

## License

[MIT](LICENSE) © 2026 Ibrahim Almajai.
