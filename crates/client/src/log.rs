//! Console output and the log file (`logs/btcpuzzle.log`).

use crate::ui;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

static FILE_LOCK: Mutex<()> = Mutex::new(());
/// True while an in-place status line is on screen.
static STATUS_SHOWN: AtomicBool = AtomicBool::new(false);

fn timestamp() -> String {
    humantime::format_rfc3339_seconds(std::time::SystemTime::now()).to_string()
}

/// Appends a line to the log file (never fails loudly).
pub fn to_file(msg: &str) {
    let _g = FILE_LOCK.lock();
    let _ = std::fs::create_dir_all("logs");
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("logs/btcpuzzle.log")
    {
        let _ = writeln!(f, "{} {}", timestamp(), msg);
    }
}

/// Clears an in-place status line before printing a normal line.
fn clear_line() {
    if STATUS_SHOWN.swap(false, Ordering::Relaxed) {
        print!("\r{:120}\r", "");
    }
}

fn line(tag: &str, style: &str, msg: &str, to_stderr: bool) {
    clear_line();
    ui::print_line(&format!("{} {msg}", ui::paint(style, tag)), to_stderr);
}

pub fn info(msg: &str) {
    line("[i]", ui::CYAN, msg, false);
    to_file(&format!("INFO {msg}"));
}

pub fn ok(msg: &str) {
    line("[+]", ui::GREEN, msg, false);
    to_file(&format!("OK   {msg}"));
}

pub fn warn(msg: &str) {
    line("[!]", ui::YELLOW, msg, false);
    to_file(&format!("WARN {msg}"));
}

pub fn error(msg: &str) {
    line("[x]", ui::RED, msg, true);
    to_file(&format!("ERR  {msg}"));
}

/// Console only, never the log file (e.g. a plain private key).
pub fn console(msg: &str) {
    line("[i]", ui::CYAN, msg, false);
}

/// Console only, highlighted.
pub fn console_ok(msg: &str) {
    line("[+]", ui::GREEN, &ui::paint(ui::BOLD, msg), false);
}

/// Rewrites the current status line.
pub fn status(msg: &str) {
    print!("\r{msg:<120}");
    let _ = std::io::stdout().flush();
    STATUS_SHOWN.store(true, Ordering::Relaxed);
}

/// Ends the status line so that it stays visible.
pub fn end_status() {
    if STATUS_SHOWN.swap(false, Ordering::Relaxed) {
        println!();
    }
}

/// Hides two characters of a range HEX in untrusted mode (as in v1).
pub fn mask_hex(hex: &str, untrusted: bool) -> String {
    if !untrusted || hex.len() < 2 {
        return hex.to_string();
    }
    let mut c: Vec<char> = hex.chars().collect();
    c[1] = '*';
    let last = c.len() - 1;
    c[last] = '*';
    c.into_iter().collect()
}

pub fn format_speed(keys_per_sec: f64) -> String {
    format_rate(keys_per_sec, "key")
}

/// `1.23 Gkey/s`, `850.00 Mstep/s`, ...
pub fn format_rate(per_sec: f64, unit: &str) -> String {
    for (u, v) in [("G", 1e9), ("M", 1e6), ("K", 1e3)] {
        if per_sec >= v {
            return format!("{:.2} {u}{unit}/s", per_sec / v);
        }
    }
    format!("{per_sec:.0} {unit}/s")
}

/// A large count with a metric prefix: `1.23 T`, `45.60 G`, `999`.
pub fn format_count(n: f64) -> String {
    for (u, v) in [
        ("E", 1e18),
        ("P", 1e15),
        ("T", 1e12),
        ("G", 1e9),
        ("M", 1e6),
        ("K", 1e3),
    ] {
        if n >= v {
            return format!("{:.2} {u}", n / v);
        }
    }
    format!("{n:.0}")
}

pub fn format_duration(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "--:--:--".into();
    }
    let s = secs as u64;
    if s >= 86400 {
        format!(
            "{}d {:02}:{:02}:{:02}",
            s / 86400,
            (s % 86400) / 3600,
            (s % 3600) / 60,
            s % 60
        )
    } else {
        format!("{:02}:{:02}:{:02}", s / 3600, (s % 3600) / 60, s % 60)
    }
}
