//! Startup log of the daemon: what it is doing, and why it stopped if it never came up. The
//! daemon runs hidden, so its log is the only place a failed start can be seen.

use std::io::Write as _;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A step running longer than this is reported as still running, so a hang (GPU driver, disk)
/// can be told apart from a start that died.
const STILL_RUNNING_EVERY: Duration = Duration::from_secs(30);

struct Step {
    name: String,
    since: Instant,
}

type Current = Arc<Mutex<Option<Step>>>;

pub struct Startup {
    begun: Instant,
    current: Current,
}

impl Startup {
    /// Logs `details`, and from here on panics and slow steps too.
    pub fn begin(details: &str) -> Self {
        log(&format!("starting ctx {} · {details}", env!("CARGO_PKG_VERSION")));
        let current = Current::default();
        log_panics(current.clone());
        watch(Arc::downgrade(&current));
        Self { begun: Instant::now(), current }
    }

    /// Finishes the previous step and starts the next one.
    pub fn step(&self, name: &str) {
        self.finish_step();
        log(&format!("{name} ..."));
        *lock(&self.current) = Some(Step { name: name.to_owned(), since: Instant::now() });
    }

    pub fn ready(&self, addr: SocketAddr) {
        self.finish_step();
        log(&format!("READY on http://{addr} after {:.1?}", self.begun.elapsed()));
    }

    pub fn failed(&self, error: &anyhow::Error) {
        let step = lock(&self.current).take();
        log(&failure(step.as_ref().map(|s| s.name.as_str()), self.begun.elapsed(), error));
    }

    fn finish_step(&self) {
        let done = lock(&self.current).take();
        if let Some(s) = done {
            log(&format!("{} done in {:.1?}", s.name, s.since.elapsed()));
        }
    }
}

/// Fails at once when the port is taken, instead of after a minute of loading a second model
/// onto the GPU.
pub fn check_port(addr: SocketAddr) -> anyhow::Result<()> {
    std::net::TcpListener::bind(addr)
        .map(drop)
        .map_err(|e| anyhow::anyhow!("cannot listen on {addr}: {e} (is another ctx daemon running?)"))
}

/// Writes one `[daemon]` line with local time and PID. A closed stderr must not stop the daemon.
pub fn log(message: &str) {
    let now = jiff::Zoned::now().strftime("%Y-%m-%d %H:%M:%S%:z").to_string();
    let _ = writeln!(std::io::stderr(), "[daemon] {now} pid {} {message}", std::process::id());
}

fn failure(step: Option<&str>, after: Duration, error: &anyhow::Error) -> String {
    match step {
        Some(step) => format!("FAILED to start at step \"{step}\" after {after:.1?}: {error:#}"),
        None => format!("STOPPED with an error after {after:.1?}: {error:#}"),
    }
}

/// Runs on the panicking thread, so a poisoned lock must not panic again and hide the cause.
fn lock(current: &Mutex<Option<Step>>) -> std::sync::MutexGuard<'_, Option<Step>> {
    current.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn log_panics(current: Current) {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // try_lock: the panicking thread may be the one holding it.
        let step = current.try_lock().ok().and_then(|c| c.as_ref().map(|s| s.name.clone()));
        log(&format!("PANIC (startup step: {}): {info}", step.as_deref().unwrap_or("none, already running")));
        previous(info);
    }));
}

/// The panic hook keeps `current` alive for good, so this thread lives as long as the daemon.
fn watch(current: std::sync::Weak<Mutex<Option<Step>>>) {
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(STILL_RUNNING_EVERY);
            let Some(current) = current.upgrade() else { return };
            let running = lock(&current).as_ref().map(|s| (s.name.clone(), s.since.elapsed()));
            if let Some((name, elapsed)) = running
                && elapsed >= STILL_RUNNING_EVERY
            {
                log(&format!("{name} still running after {elapsed:.0?}"));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failure_names_the_step_and_the_whole_error_chain() {
        let e = anyhow::anyhow!("file not found").context("load tokenizer");
        assert_eq!(
            failure(Some("load model"), Duration::from_secs(2), &e),
            "FAILED to start at step \"load model\" after 2.0s: load tokenizer: file not found"
        );
    }

    #[test]
    fn an_error_after_startup_is_not_called_a_failed_start() {
        let line = failure(None, Duration::from_secs(2), &anyhow::anyhow!("socket closed"));
        assert_eq!(line, "STOPPED with an error after 2.0s: socket closed");
    }

    #[test]
    fn ready_ends_the_current_step() {
        let s = Startup { begun: Instant::now(), current: Current::default() };
        s.step("load model");
        assert_eq!(lock(&s.current).as_ref().unwrap().name, "load model");
        s.ready("127.0.0.1:7997".parse().unwrap());
        assert!(lock(&s.current).is_none());
    }

    #[test]
    fn a_taken_port_is_an_error_and_a_free_one_is_not() {
        let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = taken.local_addr().unwrap();
        assert!(check_port(addr).unwrap_err().to_string().contains("another ctx daemon"));
        drop(taken);
        check_port(addr).unwrap();
    }
}
