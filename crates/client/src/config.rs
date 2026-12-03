//! Configuration: `pool.conf` (v1-compatible keys), environment variables
//! (Docker, same names as v1) and command-line flags, in that order of
//! precedence (later wins).

use btcpuzzle_core::hash::sha256_hex;
use std::fmt::Write as _;
use std::path::Path;

pub const DEFAULT_API_URL: &str = "https://btcpuzzle.info/api";

/// HTTPS anywhere, plain HTTP only to the local machine (mock/test pools).
pub fn is_safe_api_url(url: &str) -> bool {
    let lower = url.trim().to_ascii_lowercase();
    if lower.starts_with("https://") {
        return true;
    }
    let Some(rest) = lower.strip_prefix("http://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.contains('@') {
        return false;
    }
    let host = if let Some(v6) = authority.strip_prefix('[') {
        v6.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuMode {
    /// Every device is its own worker with its own range (v1 behaviour).
    Separate,
    /// All devices scan one range together.
    Shared,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub user_token: String,
    pub worker_name: String,
    pub target_puzzle: u32,
    /// Derived: true when a public_key is set.
    pub untrusted_computer: bool,
    /// PEM text with real newlines (the file uses `|` or `@` instead).
    pub public_key: String,
    /// Derived: true when telegram_token and telegram_chat_id are set.
    pub telegram_share: bool,
    pub telegram_token: String,
    pub telegram_chat_id: String,
    /// Derived: true when api_share_url is set.
    pub api_share: bool,
    pub api_share_url: String,
    pub custom_range: String,
    pub save_key: bool,
    pub gpu_mode: GpuMode,
    pub devices: String,
    pub backend: String,
    /// 0 = all logical CPUs.
    pub cpu_threads: usize,
    pub api_url: String,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            user_token: String::new(),
            worker_name: String::new(),
            target_puzzle: 71,
            untrusted_computer: false,
            public_key: String::new(),
            telegram_share: false,
            telegram_token: String::new(),
            telegram_chat_id: String::new(),
            api_share: false,
            api_share_url: String::new(),
            custom_range: "none".to_string(),
            save_key: false,
            gpu_mode: GpuMode::Separate,
            devices: "all".to_string(),
            backend: "auto".to_string(),
            cpu_threads: 0,
            api_url: DEFAULT_API_URL.to_string(),
        }
    }
}

fn parse_bool(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes")
}

/// The webhook URL from `api_share_url` / `APISHARE` / `-apishare`. The site's
/// cloud instances (and v1 setups) send `APISHARE=false` when there is no
/// webhook: switch-like values mean "off", not a URL.
pub fn webhook_url(v: &str) -> String {
    let v = v.trim();
    match v.to_ascii_lowercase().as_str() {
        "false" | "true" | "0" | "1" | "no" | "yes" | "off" | "on" | "none" | "null" => {
            String::new()
        }
        _ => v.to_string(),
    }
}

/// A one-line PEM (`|` or `@` for line breaks) back to lines. Quotes around
/// the whole value are dropped: vast.ai templates often carry the PUBKEY
/// value as `"-----BEGIN PUBLIC KEY-----@...@-----END PUBLIC KEY-----"`, with
/// the quotes inside the variable.
fn unflatten_pem(v: &str) -> String {
    let mut s = v.trim();
    for q in ['"', '\''] {
        if s.len() >= 2 && s.starts_with(q) && s.ends_with(q) {
            s = s[1..s.len() - 1].trim();
        }
    }
    s.trim_matches(['"', '\'']).replace(['|', '@'], "\n")
}

/// File in the working directory that keeps a generated worker name.
const WORKER_NAME_FILE: &str = "worker.name";

/// A random worker name ("worker123456", or "cloud123456" with
/// CLOUDSEARCH_MODE=true as in v1), kept in `worker.name` so that it survives
/// restarts: kangaroo checkpoints and journals are stored per worker name, and
/// a Docker container would otherwise get a new name on every start.
fn random_worker_name() -> String {
    if let Ok(s) = std::fs::read_to_string(WORKER_NAME_FILE) {
        let s = s.trim();
        if (1..=16).contains(&s.len()) && s.chars().all(|c| c.is_ascii_alphanumeric()) {
            return s.to_string();
        }
    }
    let cloud = std::env::var("CLOUDSEARCH_MODE").is_ok_and(|v| parse_bool(&v));
    let name = format!(
        "{}{}",
        if cloud { "cloud" } else { "worker" },
        rand::random::<u32>() % 900_000 + 100_000
    );
    let _ = std::fs::write(WORKER_NAME_FILE, format!("{name}\n"));
    name
}

impl Config {
    /// Applies one `key = value` setting. Unknown keys are reported.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let v = value.trim();
        match key.trim() {
            "user_token" => self.user_token = v.to_string(),
            "worker_name" => self.worker_name = v.to_string(),
            "target_puzzle" => {
                self.target_puzzle = v
                    .parse()
                    .map_err(|_| format!("target_puzzle: '{v}' is not a number"))?
            }
            "gpu_index" => {
                self.devices = if v.is_empty() {
                    "all".into()
                } else {
                    v.to_string()
                }
            } // v1 name
            // v1 switches: now implied by the values below, accepted and ignored.
            "untrusted_computer" | "telegram_share" | "api_share" => {}
            "public_key" => self.public_key = unflatten_pem(v),
            "telegram_token" => self.telegram_token = v.to_string(),
            "telegram_chat_id" => self.telegram_chat_id = v.to_string(),
            "api_share_url" => self.api_share_url = webhook_url(v),
            "custom_range" => {
                self.custom_range = if v.is_empty() {
                    "none".into()
                } else {
                    v.to_string()
                }
            }
            "save_key" => self.save_key = parse_bool(v),
            "gpu_mode" => {
                self.gpu_mode = match v.to_ascii_lowercase().as_str() {
                    "separate" | "" => GpuMode::Separate,
                    "shared" => GpuMode::Shared,
                    _ => return Err(format!("gpu_mode: '{v}' must be 'separate' or 'shared'")),
                }
            }
            "devices" => {
                self.devices = if v.is_empty() {
                    "all".into()
                } else {
                    v.to_string()
                }
            }
            "backend" => {
                self.backend = if v.is_empty() {
                    "auto".into()
                } else {
                    v.to_ascii_lowercase()
                }
            }
            "cpu_threads" => {
                self.cpu_threads = if v.is_empty() {
                    0
                } else {
                    v.parse()
                        .map_err(|_| format!("cpu_threads: '{v}' is not a number"))?
                }
            }
            "api_url" => {
                self.api_url = if v.is_empty() {
                    DEFAULT_API_URL.into()
                } else {
                    v.trim_end_matches('/').to_string()
                }
            }
            other => return Err(format!("unknown setting '{other}'")),
        }
        Ok(())
    }

    /// Loads `pool.conf`. Returns `Ok(None)` if the file does not exist.
    pub fn load_file(path: &Path) -> Result<Option<Config>, String> {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(format!(
                    "cannot read {}: {}",
                    path.display(),
                    btcpuzzle_core::errtext::io(&e)
                ))
            }
        };
        let mut cfg = Config::default();
        for (n, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(format!(
                    "{} line {}: expected key=value",
                    path.display(),
                    n + 1
                ));
            };
            let mut v = v.trim();
            if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
                v = &v[1..v.len() - 1];
            }
            cfg.set(k, v)
                .map_err(|e| format!("{} line {}: {e}", path.display(), n + 1))?;
        }
        Ok(Some(cfg))
    }

    /// Environment variables, with the same names as the v1 Docker image.
    /// (CLOUDSEARCH_MODE is read by [`random_worker_name`].)
    pub fn apply_env(&mut self) -> Result<(), String> {
        let get = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
        if let Some(v) = get("PUZZLE") {
            self.set("target_puzzle", &v)?;
        }
        if let Some(v) = get("USERTOKEN") {
            self.user_token = v.trim().to_string();
        }
        if let Some(v) = get("WORKERNAME") {
            self.worker_name = v.trim().to_string();
        }
        if let Some(v) = get("APISHARE") {
            self.api_share_url = webhook_url(&v);
        }
        if let Some(v) = get("PUBKEY") {
            self.public_key = unflatten_pem(&v);
        }
        if let Some(v) = get("TELEGRAM_TOKEN") {
            self.telegram_token = v.trim().to_string();
        }
        if let Some(v) = get("TELEGRAM_CHATID") {
            self.telegram_chat_id = v.trim().to_string();
        }
        if let Some(v) = get("CUSTOM_RANGE") {
            self.custom_range = v.trim().to_string();
        }
        if let Some(v) = get("SAVE_KEY") {
            self.save_key = parse_bool(&v);
        }
        for (env, key) in [
            ("GPU_MODE", "gpu_mode"),
            ("DEVICES", "devices"),
            ("GPU_INDEX", "devices"),
            ("BACKEND", "backend"),
            ("CPU_THREADS", "cpu_threads"),
            ("API_URL", "api_url"),
        ] {
            if let Some(v) = get(env) {
                self.set(key, &v)?;
            }
        }
        Ok(())
    }

    /// Fills derived values and checks the configuration.
    pub fn finalize(&mut self) -> Result<Vec<String>, String> {
        let mut warnings = Vec::new();
        if self.user_token.is_empty() || self.user_token == "YOUR_TOKEN_HERE" {
            return Err(
                "user_token is required. Copy your miner token from your btcpuzzle.info dashboard."
                    .into(),
            );
        }
        if self.user_token.len() != 128 {
            warnings.push(format!(
                "user_token is {} characters long; miner tokens are normally 128.",
                self.user_token.len()
            ));
        }
        // The switches follow from the values: a public key means "untrusted
        // computer", Telegram needs both its values, API share needs its URL.
        self.public_key = self.public_key.trim().to_string();
        self.telegram_token = self.telegram_token.trim().to_string();
        self.telegram_chat_id = self.telegram_chat_id.trim().to_string();
        self.api_share_url = self.api_share_url.trim().to_string();
        self.untrusted_computer = !self.public_key.is_empty();
        match (
            self.telegram_token.is_empty(),
            self.telegram_chat_id.is_empty(),
        ) {
            (false, false) => self.telegram_share = true,
            (true, true) => self.telegram_share = false,
            (false, true) => {
                return Err("telegram_token is set but telegram_chat_id is missing.".into())
            }
            (true, false) => {
                return Err("telegram_chat_id is set but telegram_token is missing.".into())
            }
        }
        if !self.api_share_url.is_empty() {
            let lower = self.api_share_url.to_ascii_lowercase();
            if !lower.starts_with("https://") && !lower.starts_with("http://") {
                return Err(format!(
                    "api_share_url '{}' must start with https:// (or http://).",
                    self.api_share_url
                ));
            }
        }
        self.api_share = !self.api_share_url.is_empty();
        // The miner token travels in every request: plain HTTP only to this machine.
        if !is_safe_api_url(&self.api_url) {
            return Err(format!(
                "api_url '{}' must start with https:// (plain http:// is allowed only for \
                 localhost / 127.0.0.1 test pools).",
                self.api_url
            ));
        }
        if self.save_key && self.public_key.trim().is_empty() {
            return Err(
                "save_key requires a public_key: the key is RSA-encrypted before it is stored."
                    .into(),
            );
        }
        // Worker names: 1-16 letters or digits (API rule).
        let cleaned: String = self
            .worker_name
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect();
        if cleaned != self.worker_name {
            warnings.push(format!(
                "worker_name '{}' changed to '{}' (letters and digits only).",
                self.worker_name, cleaned
            ));
        }
        self.worker_name = cleaned;
        if self.worker_name.is_empty() {
            self.worker_name = random_worker_name();
        }
        if self.worker_name.len() > 16 {
            self.worker_name.truncate(16);
            warnings.push(format!(
                "worker_name shortened to '{}' (16 characters max).",
                self.worker_name
            ));
        }
        Ok(warnings)
    }

    /// v1-compatible SecurityHash header value.
    pub fn security_hash(&self, build_hash: &str) -> String {
        let b = |v: bool| if v { "1" } else { "0" };
        let s = format!(
            "{}{}{}{}{}{}{}{}",
            b(self.untrusted_computer),
            b(self.api_share),
            self.telegram_chat_id,
            self.telegram_token,
            self.user_token,
            self.api_share_url,
            self.target_puzzle,
            build_hash
        );
        sha256_hex(&s)
    }

    /// Writes a commented `pool.conf` (used by the setup wizard).
    pub fn write_file(&self, path: &Path) -> Result<(), String> {
        let mut s = String::new();
        let flat_pem = self.public_key.trim().replace('\n', "|");
        let _ = writeln!(s, "# btcpuzzle.info client configuration");
        let _ = writeln!(
            s,
            "# https://btcpuzzle.info  -  keep this file private: it contains your miner token.\n"
        );
        let _ = writeln!(
            s,
            "# Required: your miner token from the btcpuzzle.info dashboard"
        );
        let _ = writeln!(s, "user_token={}\n", self.user_token);
        let _ = writeln!(s, "# Worker name: 1-16 letters or digits (empty = random)");
        let _ = writeln!(s, "worker_name={}\n", self.worker_name);
        let _ = writeln!(s, "# Puzzle to work on");
        let _ = writeln!(s, "target_puzzle={}\n", self.target_puzzle);
        let _ = writeln!(
            s,
            "# Devices: all, or a list such as 0,2. Backend: auto, cuda, opencl or cpu"
        );
        let _ = writeln!(s, "devices={}", self.devices);
        let _ = writeln!(s, "backend={}", self.backend);
        let _ = writeln!(
            s,
            "# separate = every device scans its own range, shared = all devices scan one range"
        );
        let _ = writeln!(
            s,
            "gpu_mode={}",
            if self.gpu_mode == GpuMode::Shared {
                "shared"
            } else {
                "separate"
            }
        );
        let _ = writeln!(s, "# CPU threads for the CPU backend (0 = all)");
        let _ = writeln!(s, "cpu_threads={}\n", self.cpu_threads);
        let _ = writeln!(
            s,
            "# Untrusted computer: with a public_key, found keys are RSA-encrypted before they\n\
             # leave this computer and the range is partly hidden (empty = off)"
        );
        let _ = writeln!(s, "public_key={flat_pem}\n");
        let _ = writeln!(s, "# Telegram notifications: on when both values are set");
        let _ = writeln!(s, "telegram_token={}", self.telegram_token);
        let _ = writeln!(s, "telegram_chat_id={}\n", self.telegram_chat_id);
        let _ = writeln!(s, "# API share (custom webhook): on when the URL is set");
        let _ = writeln!(s, "api_share_url={}\n", self.api_share_url);
        let _ = writeln!(
            s,
            "# Store the RSA-encrypted key on your btcpuzzle.info account (needs public_key)"
        );
        let _ = writeln!(s, "save_key={}\n", self.save_key);
        let _ = writeln!(s, "# Other settings");
        let _ = writeln!(s, "custom_range={}", self.custom_range);
        write_private(path, &s).map_err(|e| {
            format!(
                "cannot write {}: {}",
                path.display(),
                btcpuzzle_core::errtext::io(&e)
            )
        })
    }
}

/// Writes `pool.conf` readable by the current user only (Unix; on Windows the
/// user profile's ACLs apply).
fn write_private(path: &Path, text: &str) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        f.write_all(text.as_bytes())
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_line_pem_with_quotes_inside_the_value() {
        let want = "-----BEGIN PUBLIC KEY-----\nMIGf\n-----END PUBLIC KEY-----";
        for v in [
            "-----BEGIN PUBLIC KEY-----@MIGf@-----END PUBLIC KEY-----",
            "\"-----BEGIN PUBLIC KEY-----@MIGf@-----END PUBLIC KEY-----\"",
            " '-----BEGIN PUBLIC KEY-----|MIGf|-----END PUBLIC KEY-----' ",
            // Only an opening quote (a value cut short by the template editor).
            "\"-----BEGIN PUBLIC KEY-----@MIGf@-----END PUBLIC KEY-----",
        ] {
            assert_eq!(unflatten_pem(v), want, "{v}");
        }
    }

    #[test]
    fn parses_v1_file() {
        let dir = std::env::temp_dir().join(format!("bpc-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("pool.conf");
        std::fs::write(
            &p,
            "# comment\nuser_token=abc\nworker_name=rig_1\ntarget_puzzle=38\ngpu_index=0\n\
             public_key=\"-----BEGIN PUBLIC KEY-----|AAAA|-----END PUBLIC KEY-----\"\ncustom_range=none\n",
        )
        .unwrap();
        let mut c = Config::load_file(&p).unwrap().unwrap();
        assert_eq!(c.target_puzzle, 38);
        assert!(c.public_key.contains("\nAAAA\n"));
        let warnings = c.finalize().unwrap();
        assert!(c.untrusted_computer);
        assert_eq!(c.worker_name, "rig1");
        assert!(!warnings.is_empty());
        // round trip through the wizard writer
        c.write_file(&p).unwrap();
        let c2 = Config::load_file(&p).unwrap().unwrap();
        assert_eq!(c2.public_key.trim(), c.public_key.trim());
        assert_eq!(c2.worker_name, "rig1");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn switches_follow_the_values() {
        let base = || Config {
            user_token: "t".repeat(128),
            worker_name: "rig1".into(),
            ..Config::default()
        };
        // v1 switches are ignored: the values decide.
        let mut c = base();
        c.set("untrusted_computer", "true").unwrap();
        c.set("telegram_share", "true").unwrap();
        c.set("api_share", "true").unwrap();
        c.finalize().unwrap();
        assert!(!c.untrusted_computer && !c.telegram_share && !c.api_share);

        let mut c = base();
        c.set(
            "public_key",
            "-----BEGIN PUBLIC KEY-----|AA|-----END PUBLIC KEY-----",
        )
        .unwrap();
        c.set("telegram_token", "123:abc").unwrap();
        c.set("telegram_chat_id", "42").unwrap();
        c.set("api_share_url", "https://example.org/hook").unwrap();
        c.finalize().unwrap();
        assert!(c.untrusted_computer && c.telegram_share && c.api_share);

        let mut c = base();
        c.set("telegram_token", "123:abc").unwrap();
        assert!(c.finalize().is_err());

        let mut c = base();
        c.set("api_share_url", "example.org/hook").unwrap();
        assert!(c.finalize().is_err());

        // The site's cloud instances send APISHARE=false when there is no webhook.
        for off in ["false", "FALSE", "true", "0", "none", " null "] {
            let mut c = base();
            c.set("api_share_url", off).unwrap();
            c.finalize().unwrap();
            assert!(!c.api_share, "{off}");
        }

        // The miner token never goes over plain HTTP to another machine.
        for (url, ok) in [
            ("https://pool.example.org/api", true),
            ("http://127.0.0.1:8080/api", true),
            ("http://localhost/api", true),
            ("http://[::1]:9000/api", true),
            ("http://pool.example.org/api", false),
            ("http://localhost.example.org/api", false),
            ("http://127.0.0.1@evil.example/api", false),
            ("ftp://pool.example.org", false),
        ] {
            let mut c = base();
            c.set("api_url", url).unwrap();
            assert_eq!(c.finalize().is_ok(), ok, "{url}");
        }
    }

    #[test]
    fn security_hash_matches_v1_formula() {
        let mut c = Config::default();
        c.user_token = "tok".into();
        c.target_puzzle = 71;
        // sha256("00" + "" + "" + "tok" + "" + "71" + "build")
        assert_eq!(c.security_hash("build"), sha256_hex("00tok71build"));
    }
}
