//! TuxWhisper's key-press client. GNOME runs a command on every key press, and starting
//! Python for it takes 15-50 ms; this sends the key's command to the daemon's socket in
//! about a millisecond. Anything else (the daemon isn't running or still starting, no
//! desktop session) goes to the Python client, which knows what to do and say:
//! `$TUXWHISPER_CMD <command>`, with TUXWHISPER_SLOW=1 so the wrapper doesn't come back here.

use std::env;
use std::io::{Read, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{exit, Command};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

const COMMANDS: [&str; 3] = ["toggle", "rewrite", "save"];

/// A connect takes well under a millisecond; one that waits is queued behind a daemon that has
/// stopped accepting, and would otherwise wait for it with no limit.
const CONNECT_WAIT: Duration = Duration::from_secs(1);

/// How long to stay after the daemon has the command. GNOME starts every shortcut in a systemd
/// scope of its own; when the process is gone before systemd has put it there, the empty scope
/// stays until logout (40 of 40 at once, 3 of 40 after 20 ms, none after 50 ms). A held key
/// makes 30 a second, and thousands of them made `systemctl --user daemon-reload` take minutes
/// and the desktop's services stop.
const LINGER: Duration = Duration::from_millis(250);

/// Whether the daemon got the command. false: it couldn't be reached or the command couldn't
/// be sent, so the Python client may safely try again. Once sent, the command is never sent
/// twice (a second toggle would undo the first), even if the reply is slow.
fn send(cmd: &str) -> bool {
    // Empty counts as unset, as in the Python client: "" would make the socket path relative.
    let Some(runtime) = env::var_os("XDG_RUNTIME_DIR").filter(|r| !r.is_empty()) else {
        return false;
    };
    let path = PathBuf::from(runtime).join("tuxwhisper.sock");
    let (tx, rx) = mpsc::channel();
    // Nothing is sent until connect returns, so giving up on it is safe; the thread ends with
    // the process (or its exec of the Python client). A thread that can't start drops tx, and
    // recv_timeout returns at once.
    let _ = thread::Builder::new().spawn(move || tx.send(UnixStream::connect(path)));
    let Ok(Ok(mut sock)) = rx.recv_timeout(CONNECT_WAIT) else {
        return false;
    };
    let wait = Some(Duration::from_secs(5));
    if sock.set_write_timeout(wait).is_err()
        || sock.set_read_timeout(wait).is_err()
        || sock.write_all(cmd.as_bytes()).is_err()
    {
        return false;
    }
    // The command is sent: the daemon acts on it without waiting for the end of the stream.
    let _ = sock.shutdown(Shutdown::Write);
    let _ = sock.read(&mut [0u8; 16]); // the daemon answers by closing the connection
    true
}

fn main() {
    // args_os: an argument that isn't UTF-8 goes to the Python client, rather than panicking.
    let cmd = env::args_os().nth(1);
    let cmd = cmd.as_ref().and_then(|c| c.to_str()).unwrap_or_default();
    if COMMANDS.contains(&cmd) && send(cmd) {
        thread::sleep(LINGER);
        return;
    }
    let Some(python_client) = env::var_os("TUXWHISPER_CMD") else {
        eprintln!("tuxwhisper-key: the daemon isn't reachable and TUXWHISPER_CMD isn't set");
        exit(1);
    };
    let err = Command::new(python_client)
        .args(env::args_os().skip(1))
        .env("TUXWHISPER_SLOW", "1")
        .exec();
    eprintln!("tuxwhisper-key: {err}");
    exit(1);
}
