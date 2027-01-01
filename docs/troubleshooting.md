# Troubleshooting

```bash
systemctl --user status tuxwhisper    # is the daemon running?
journalctl --user -u tuxwhisper -f    # live log: each take's timings and errors
systemctl --user restart tuxwhisper   # restart (the model takes ~15 s to load)
```

<details>
<summary><b>"Your mic is clipping"</b></summary>

The recording was louder than the microphone can capture, so peaks were cut off, which makes
transcripts less accurate. TuxWhisper still pastes the text, and warns at most every 10 minutes.
Move the mic a little further from your mouth, or lower its input volume in Settings → Sound.
</details>

<details>
<summary><b>"Your clipboard couldn't be kept"</b></summary>

TuxWhisper pastes through the clipboard and then puts back what you had copied. This time the
app holding the clipboard didn't answer in time (it was busy or frozen), or the clipboard tool
couldn't run, so what you had copied couldn't be read, and the clipboard now holds the transcript. Copy it again from that app.
</details>

<details>
<summary><b>"Couldn't copy the transcript"</b></summary>

TuxWhisper couldn't put the text on the clipboard, so it pasted nothing. Copy it from
**Recent transcripts** in the settings menu. If it happens every time, the clipboard tool is
missing or can't run: run `tuxwhisper setup` (in a git clone: `./install.sh`) again, which
installs `xclip` and `wl-clipboard`, and check the log for the error.
</details>

<details>
<summary><b>"Settings file is unreadable; using defaults"</b></summary>

`~/.config/tuxwhisper/config.toml` couldn't be read or isn't valid TOML, often after editing it
by hand, so TuxWhisper uses its default settings. The log says what's wrong. Fix the file, or
change a setting in the menu: TuxWhisper then keeps the old file as
`config.toml.unreadable-<date>` and starts a new one with your change.
</details>

<details>
<summary><b>"Couldn't read vocab.txt" (or replacements.txt, modes.txt)</b></summary>

The file is in `~/.config/tuxwhisper/` but TuxWhisper couldn't open it, for example because of its
permissions. Dictation goes on without it until TuxWhisper can read it; the notice shows once per
session. Check it with `ls -l ~/.config/tuxwhisper/`.
</details>

<details>
<summary><b>"Dictation failed"</b></summary>

Something went wrong between the end of the recording and the paste, and that take is lost.
Dictate it again. If it happens every time, the log says why:
`journalctl --user -u tuxwhisper -n 30`; restarting the daemon often clears it.
</details>

<details>
<summary><b>"Microphone unavailable"</b></summary>

TuxWhisper couldn't open your default input device. Check that the mic is plugged in and chosen
as the input in Settings → Sound, and that no other program holds it exclusively.
</details>

<details>
<summary><b>"Some audio was lost while recording"</b></summary>

The computer was too busy to take the mic's audio in time, so the transcript may be missing
words. It's still pasted. Dictate it again, or close programs that keep the CPU busy.
</details>

<details>
<summary><b>Nothing happens when I press the key</b></summary>

Check `systemctl --user status tuxwhisper`. Right after login, the model may still be loading
(watch for `ready` in the log). If the daemon isn't running, pressing a dictation key starts it
("Starting TuxWhisper…"), and "TuxWhisper is ready" shows once it can dictate. If it keeps stopping, the log says
why: `journalctl --user -u tuxwhisper -n 30`. Also check that the shortcut command uses the full
path.

On GNOME, if the daemon is running but none of TuxWhisper's keys work (F5, F3, Alt+F9), and
pressing them adds nothing to the log, GNOME's own shortcut service may have stopped, for example
after the computer ran out of memory. Start it again, or log out and back in:

```bash
systemctl --user start org.gnome.SettingsDaemon.MediaKeys.target
```
</details>

<details>
<summary><b>"No virtual keyboard: transcripts are copied"</b></summary>

TuxWhisper couldn't open `/dev/uinput`, so it copies each transcript for you to paste with
Ctrl+V. To have it type again, run `getfacl /dev/uinput`; it should list `user:<you>:rw-`. If
not, run `tuxwhisper setup` (in a git clone: `./install.sh`) again and allow the virtual keyboard, or check the rule from step 2 of
the [manual install](manual-install.md#2-allow-the-virtual-keyboard), including the file name
(it must start with a number below 73). Then restart the daemon.
</details>

<details>
<summary><b>It doesn't paste in one app</b></summary>

That app may not treat Shift+Insert as paste. Set **More settings → Paste key** to Ctrl+V in the
settings menu.
</details>

<details>
<summary><b>It pastes my old clipboard instead of the transcript</b></summary>

The app read the clipboard after TuxWhisper had restored it, 0.75 s after pasting. To get the
transcript, pick it under **Recent transcripts** in the settings menu, which copies it again, and
paste it yourself.

There's no setting for the delay. In a git clone, you can increase `RESTORE_AFTER` in
`tuxwhisper/pipeline.py` and restart TuxWhisper. Otherwise,
[open an issue](https://github.com/ialmajai/tuxwhisper/issues) naming the app.
</details>

<details>
<summary><b>"Dictation can't use the GPU"</b></summary>

TuxWhisper couldn't use the GPU or the CUDA libraries (the log says `cuda unavailable`). Check
that `nvidia-smi` works and run `tuxwhisper setup` (in a git clone: `./install.sh`) again, which
adds the CUDA libraries, or switch to [CPU mode](configuration.md#cpu-mode):
`tuxwhisper setup --engine=cpu`.
</details>

<details>
<summary><b>"Not enough GPU memory" for the speech model</b></summary>

Another program is using the GPU (`nvidia-smi` shows which). TuxWhisper then uses the largest
downloaded speech model that fits, says so, and goes back to yours once there's room again
(on AMD and Intel GPUs it can't watch for room: pick your model in the settings menu to retry). If
not even the smallest fits, it runs the `small` model on the CPU meanwhile (slower, and
downloaded first if you don't have it). This notice means even that failed: see the log. Free
some memory, switch to [CPU mode](configuration.md#cpu-mode), or run Ollama for LLM cleanup on
another machine under **More settings → Ollama address** (your transcripts then cross the network: see
[Security](security.md#network)).
</details>

<details>
<summary><b>LLM cleanup pastes the plain transcript</b></summary>

- **"Not enough GPU memory for LLM cleanup":** the cleanup model doesn't fit in free GPU
  memory, which is always the case in CPU mode. Close other GPU programs, pick a smaller model
  under **More settings → Cleanup model**, or point **More settings → Ollama address** at a machine with more memory ([Security](security.md#network)
  says what that sends).
- **"LLM cleanup failed":** the notice says why. "Nothing answers": Ollama isn't running, or
  **More settings → Ollama address** is wrong. "The model isn't installed": run the `ollama pull` it shows. Anything
  else is in the log (`journalctl --user -u tuxwhisper -n 20`).
- **"Too long for LLM cleanup":** the take is too long to rewrite in one go (well over 1,000
  words). TuxWhisper pastes it whole rather than a rewrite with words missing; dictate in
  shorter takes.
</details>

<details>
<summary><b>"Didn't catch that" or "Only caught a few words"</b></summary>

Whisper found no speech, or much less than you recorded: too quiet, or a muted or wrong
microphone. Speak up, check the input device and its volume in Settings → Sound, and wait for
the start sound before speaking.

Whispering works for short words: the voice filter skips whispers, so when it finds nothing in
a take that has sound, TuxWhisper listens again without it. It keeps that result only if it
could have been said in the sound there is, since Whisper sometimes invents a phrase ("God
bless you" from a whispered "yes"); otherwise you see this notice.

A word cut off by releasing the key too soon can show it too. Whisper finishes a half-said
"than" into "Thank you."; when a short take comes out as such a stock phrase and Whisper was
unsure of its first word, TuxWhisper drops it rather than paste words you didn't say.
</details>
