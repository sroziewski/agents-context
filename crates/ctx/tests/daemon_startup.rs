//! A daemon that cannot start must say why in its log (stderr), through the real `ctx` binary.
//! Neither case gets as far as the model, so no GPU is needed.

use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Stdio};

fn start(addr: &str, model_dir: &Path, data: &Path) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_ctx"))
        .args(["embed-server", "--provider", "cpu", "--index-every", "0", "--addr", addr, "--model-dir"])
        .arg(model_dir)
        .env("CTX_DATA_DIR", data)
        .env("CTX_QDRANT_URL", "http://127.0.0.1:9")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
}

#[test]
fn a_missing_model_is_logged_with_the_step_and_the_path() {
    let tmp = tempfile::tempdir().unwrap();
    let model = tmp.path().join("no-such-model");
    let (ok, log) = start("127.0.0.1:0", &model, tmp.path());
    assert!(!ok, "{log}");
    assert!(log.contains("starting ctx"), "{log}");
    assert!(log.contains("FAILED to start at step \"load tokenizer\""), "{log}");
    let failed = log.lines().find(|l| l.contains("FAILED")).unwrap();
    assert!(failed.contains("no-such-model"), "{log}");
    assert!(!log.contains("READY"), "{log}");
}

#[test]
fn a_taken_port_is_logged_before_anything_is_loaded() {
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = taken.local_addr().unwrap().to_string();
    let tmp = tempfile::tempdir().unwrap();
    let (ok, log) = start(&addr, &tmp.path().join("no-such-model"), tmp.path());
    assert!(!ok, "{log}");
    assert!(log.contains("FAILED to start at step \"check port\""), "{log}");
    assert!(log.contains(&addr), "{log}");
    assert!(!log.contains("load tokenizer"), "{log}");
}
