//! Telegram and API-share (webhook) notifications, compatible with v1.

use crate::api::USER_AGENT;
use crate::config::Config;
use crate::log;
use std::time::Duration;

pub struct Notifier {
    agent: ureq::Agent,
    cfg: Config,
    security_hash: String,
}

impl Notifier {
    pub fn new(cfg: &Config, security_hash: &str) -> Notifier {
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(15))
            .user_agent(USER_AGENT)
            .build();
        Notifier {
            agent,
            cfg: cfg.clone(),
            security_hash: security_hash.to_string(),
        }
    }

    fn short_hash(&self) -> String {
        let h = &self.security_hash;
        if h.len() >= 8 {
            format!("{}...{}", &h[..4], &h[h.len() - 4..])
        } else {
            h.clone()
        }
    }

    fn telegram(&self, text: &str) -> bool {
        if !self.cfg.telegram_share {
            return false;
        }
        let url = format!(
            "https://api.telegram.org/bot{}/sendMessage",
            self.cfg.telegram_token
        );
        let body =
            serde_json::json!({ "chat_id": self.cfg.telegram_chat_id, "text": text }).to_string();
        match self
            .agent
            .post(&url)
            .set("Content-Type", "application/json")
            .send_string(&body)
        {
            Ok(r) => r
                .into_string()
                .map(|b| b.contains("\"ok\":true"))
                .unwrap_or(false),
            Err(e) => {
                log::to_file(&format!(
                    "ERR  telegram: {}",
                    btcpuzzle_core::errtext::chain(&e)
                ));
                false
            }
        }
    }

    /// v1 webhook: empty POST body, data in headers, answer "true" or "1".
    fn api_share(&self, status: &str, data: &[(&str, &str)]) -> bool {
        if !self.cfg.api_share || self.cfg.api_share_url.is_empty() {
            return false;
        }
        let mut req = self
            .agent
            .post(&self.cfg.api_share_url)
            .set("Status", status)
            .set("Targetpuzzle", &self.cfg.target_puzzle.to_string())
            .set("Workername", &self.cfg.worker_name)
            .set("Customrange", &self.cfg.custom_range)
            .set("Securityhash", &self.security_hash);
        for (k, v) in data {
            req = req.set(k, v);
        }
        match req.send_string("") {
            Ok(r) => {
                let b = r
                    .into_string()
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase();
                b == "true" || b == "1"
            }
            Err(e) => {
                log::to_file(&format!(
                    "ERR  api share ({status}): {}",
                    btcpuzzle_core::errtext::chain(&e)
                ));
                false
            }
        }
    }

    pub fn worker_started(&self) {
        let w = &self.cfg.worker_name;
        self.telegram(&format!("{w} started job! ({})", self.short_hash()));
        self.api_share("workerStarted", &[]);
    }

    pub fn worker_stopped(&self) {
        let w = &self.cfg.worker_name;
        self.telegram(&format!("{w} went offline! ({})", self.short_hash()));
        self.api_share("workerExited", &[]);
    }

    pub fn range_scanned(&self, hex: &str) {
        let w = &self.cfg.worker_name;
        self.telegram(&format!(
            "\u{2705} {hex} scanned by {w} ({})",
            self.short_hash()
        ));
        self.api_share("rangeScanned", &[("HEX", hex)]);
    }

    /// Delivers a found target key. Retries every 5 s until every enabled
    /// channel succeeded or `give_up` returns true.
    pub fn target_found(
        &self,
        address: &str,
        key_text: &str,
        encrypted: bool,
        hex: &str,
        give_up: &dyn Fn() -> bool,
    ) {
        let label = if encrypted {
            "Encrypted Private Key"
        } else {
            "Private Key"
        };
        let msg = format!(
            "\u{1F3AF} TARGET KEY FOUND!\n\nPuzzle: {}\nWorker: {}\n\nAddress:\n{address}\n\n{label}:\n{key_text}",
            self.cfg.target_puzzle, self.cfg.worker_name
        );
        let mut tg_done = !self.cfg.telegram_share;
        let mut api_done = !self.cfg.api_share;
        let enc = if encrypted { "true" } else { "false" };
        let mut attempt = 0;
        while !(tg_done && api_done) {
            attempt += 1;
            if !tg_done {
                tg_done = self.telegram(&msg);
                if tg_done {
                    log::ok("Telegram notification sent.");
                }
            }
            if !api_done {
                api_done = self.api_share(
                    "keyFound",
                    &[
                        ("HEX", hex),
                        ("PrivateKey", key_text),
                        ("Address", address),
                        ("Encrypted", enc),
                    ],
                );
                if api_done {
                    log::ok("API share notification sent.");
                }
            }
            if !(tg_done && api_done) {
                if give_up() {
                    log::warn(
                        "Stopping notification retries; the key is saved in the WINNER file.",
                    );
                    return;
                }
                log::warn(&format!(
                    "Notification attempt #{attempt} failed, retrying in 5 seconds..."
                ));
                std::thread::sleep(Duration::from_secs(5));
            }
        }
    }
}
