# How it works

```text
 keys ──────────▶ asr toggle|rewrite|save ──▶ Unix socket ──▶ asr serve (daemon)
                                                                 │
     mic ──▶ record ──▶ speech model ──▶ (Ollama cleanup) ───────┤
                                                                 ▼
        your app ◀── Shift+Insert (virtual keyboard) ◀── clipboard
```

- **Daemon:** `asr serve` keeps the speech model loaded and listens on a Unix socket in
  `$XDG_RUNTIME_DIR`, which only your user can access.
- **Speech model:** Whisper runs through faster-whisper on NVIDIA GPUs and the CPU, and through
  whisper.cpp (Vulkan) on AMD and Intel GPUs. [Parakeet](configuration.md#parakeet), if you pick
  it, always runs on the CPU.
- **Key presses:** each press runs `asr toggle` (or `rewrite`, `save`), which only passes the
  word to the daemon. In a git clone with [Rust](https://rustup.rs) installed, `install.sh`
  builds a small client for this in `client-rs/`: it takes about 1 ms where starting Python
  takes 15 to 50. Without it, or when the daemon isn't running, the Python client does it.
- **Typing:** Wayland doesn't let apps type into other windows, so TuxWhisper puts the
  text on the clipboard (`xclip` on X11 and GNOME, `wl-clipboard` on other Wayland desktops) and presses the paste
  key through a virtual keyboard (`/dev/uinput`). Shortly after, it restores your previous
  clipboard, images included (rich text comes back as plain text).
- **Hold detection:** while you hold a key, the desktop re-runs the shortcut on auto-repeat.
  TuxWhisper treats a burst of presses as a held key and stops recording when the repeats end.
  On GNOME it reads your keyboard's repeat delay and speed when it starts, so restart it
  (`systemctl --user restart tuxwhisper`) after changing them. Elsewhere it expects the first
  repeat within 0.7 s and the rest at least every 0.35 s; with slower repeats, tap to start
  and tap to stop.
- **A take left recording:** after 30 s, "Recording…" shows how long the take has run, every
  30 s. A tapped take that hears no speech for a minute stops by itself and types nothing
  more, as the cursor may be in another window by then; its text is under Recent
  transcripts. A held key is never stopped this way. The check uses Whisper's voice filter,
  which can miss whispering: a whispered take over a minute long may stop too.

## Commands

The keys run small commands, which you can also use from a terminal or script. From PyPI the
command is `tuxwhisper`; in a git clone, `./asr` runs the same commands:

```bash
tuxwhisper toggle     # start / stop dictation
tuxwhisper rewrite    # start / stop dictation with LLM cleanup
tuxwhisper save       # save the last recording
tuxwhisper settings   # open the settings menu
tuxwhisper bind       # bind the default keys on GNOME
tuxwhisper correct    # fix the last transcript and learn from it
tuxwhisper serve      # run the daemon in the foreground (systemd does this at login)
tuxwhisper setup      # install packages, service, shortcuts (same as ./install.sh)
tuxwhisper uninstall  # remove what setup added (same as ./uninstall.sh)
```

TuxWhisper ignores clips under 0.3 s; Whisper invents text on near-silence.
