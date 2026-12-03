//! English text for operating-system errors.
//!
//! `std::io::Error` prints the operating system's own message. On Windows that
//! message comes in the system language, so a Turkish or German Windows would
//! put Turkish or German text into the client's English output. These helpers
//! build the text from the error kind and code instead.

use std::error::Error;
use std::io;

/// English text for an I/O error, e.g. "connection reset by the remote host (os error 10054)".
pub fn io(e: &io::Error) -> String {
    match e.raw_os_error() {
        Some(code) if cfg!(windows) => format!("{} (os error {code})", os_text(e, code)),
        // Errors made by Rust or a library carry their own (English) message.
        // On Linux the client never calls setlocale, so the C library answers in English.
        _ => e.to_string(),
    }
}

/// `e` and its sources as text, with every operating-system message in English.
pub fn chain(e: &(dyn Error + 'static)) -> String {
    let mut text = e.to_string();
    let mut found = Vec::new();
    collect_io(e, &mut found);
    for io_err in found {
        let local = io_err.to_string();
        let english = io(io_err);
        if local != english {
            text = text.replace(&local, &english);
        }
    }
    text
}

fn collect_io<'a>(e: &'a (dyn Error + 'static), out: &mut Vec<&'a io::Error>) {
    let mut cur = Some(e);
    while let Some(err) = cur {
        if let Some(io_err) = err.downcast_ref::<io::Error>() {
            out.push(io_err);
            // A custom io::Error's source() skips the error it wraps.
            if let Some(inner) = io_err.get_ref() {
                collect_io(inner, out);
            }
        }
        cur = err.source();
    }
}

fn os_text(e: &io::Error, code: i32) -> String {
    let by_code = match code {
        32 => "the file is used by another program",
        33 => "part of the file is locked by another program",
        10050 => "the network is down",
        10053 => "the connection was aborted by this computer",
        10054 => "connection reset by the remote host",
        10060 => "connection timed out",
        10061 => "connection refused",
        11001 => "host name not found",
        11002 => "temporary name resolution failure",
        11004 => "the host name has no address",
        _ => "",
    };
    if !by_code.is_empty() {
        return by_code.to_string();
    }
    match e.kind() {
        io::ErrorKind::NotFound => "file or folder not found".into(),
        io::ErrorKind::PermissionDenied => "access denied".into(),
        io::ErrorKind::StorageFull => "the disk is full".into(),
        kind => kind.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_errors_keep_their_text() {
        let e = io::Error::other("bad thing");
        assert_eq!(io(&e), "bad thing");
    }

    #[cfg(windows)]
    #[test]
    fn os_errors_are_english() {
        let e = io::Error::from_raw_os_error(10054);
        assert_eq!(
            io(&e),
            "connection reset by the remote host (os error 10054)"
        );
        let wrapped = io::Error::other(io::Error::from_raw_os_error(10054));
        assert!(chain(&wrapped).contains("connection reset by the remote host"));
    }
}
