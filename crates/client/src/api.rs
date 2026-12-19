//! btcpuzzle.info pool API (see https://btcpuzzle.info/api-documentation).
//! Miner endpoints take their data in HTTP headers.

use serde::{Deserialize, Serialize};
use std::time::Duration;

pub const USER_AGENT: &str = concat!("btcpuzzle-client/", env!("CARGO_PKG_VERSION"));

#[derive(Debug)]
pub enum ApiError {
    /// The server answered with a non-success status.
    Status {
        code: u16,
        body: String,
        retry_after: Option<u64>,
    },
    /// Network or TLS problem.
    Transport(String),
    /// The body was not what the documentation describes.
    Parse(String),
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ApiError::Status { code, body, .. } => write!(f, "HTTP {code}: {}", body.trim()),
            ApiError::Transport(e) => write!(f, "network error: {e}"),
            ApiError::Parse(e) => write!(f, "unexpected response: {e}"),
        }
    }
}

impl ApiError {
    /// The `error` code of a `{"error":"..."}` body, if any.
    pub fn error_code(&self) -> Option<String> {
        if let ApiError::Status { body, .. } = self {
            #[derive(Deserialize)]
            struct E {
                error: Option<String>,
            }
            serde_json::from_str::<E>(body).ok().and_then(|e| e.error)
        } else {
            None
        }
    }
}

fn parse_flag_range_response(body: &str) -> Result<bool, ApiError> {
    #[derive(Deserialize)]
    struct FlagResponse {
        #[serde(rename = "isSuccess")]
        is_success: bool,
    }

    serde_json::from_str::<FlagResponse>(body)
        .map(|response| response.is_success)
        .map_err(|e| ApiError::Parse(format!("{e}: {}", body.trim())))
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PuzzleInfo {
    pub code: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub target_wallet_address: String,
    #[serde(default)]
    pub is_test_pool: bool,
    #[serde(default)]
    pub is_completed: bool,
    /// The pool's default puzzle (the one the website points new miners to).
    #[serde(default)]
    pub is_default: bool,
    /// Ranges or jobs are handed out now. Puzzles marked "next" are on the pool
    /// list but not active yet. Missing (older servers): taken as active.
    #[serde(default = "yes")]
    pub is_active: bool,
    #[serde(default)]
    pub reward: f64,
    /// "range" (or missing) / "kangaroo"
    #[serde(default)]
    pub search_mode: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RangeResponse {
    pub hex: String,
    pub puzzle_code: u32,
    pub workload_start: String,
    pub workload_end: String,
    pub target_address: String,
    #[serde(default)]
    pub proof_of_work_addresses: Vec<String>,
}

#[derive(Clone)]
pub struct Api {
    agent: ureq::Agent,
    base: String,
    token: String,
    worker: String,
}

fn read_body(r: ureq::Response) -> Result<String, String> {
    r.into_string().map_err(|e| e.to_string())
}

impl Api {
    pub fn new(base: &str, token: &str, worker: &str) -> Api {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(15))
            .timeout(Duration::from_secs(30))
            .user_agent(USER_AGENT)
            // A followed redirect would carry the UserToken header to another
            // origin (ureq keeps custom headers): never follow one.
            .redirects(0)
            .build();
        Api {
            agent,
            base: base.trim_end_matches('/').to_string(),
            token: token.to_string(),
            worker: worker.to_string(),
        }
    }

    fn send(&self, req: ureq::Request, body: Option<&str>) -> Result<(u16, String), ApiError> {
        let res = match body {
            Some(b) => req.set("Content-Type", "application/json").send_string(b),
            None if req.method() == "GET" => req.call(),
            // PUT/PATCH without a body: the pool's server (IIS) requires a
            // Content-Length and answers 411 otherwise, so send an empty body.
            None => req.send_string(""),
        };
        match res {
            Ok(r) => {
                let code = r.status();
                Ok((code, read_body(r).map_err(ApiError::Transport)?))
            }
            Err(ureq::Error::Status(code, r)) => {
                let retry_after = r.header("Retry-After").and_then(|v| v.trim().parse().ok());
                Err(ApiError::Status {
                    code,
                    body: read_body(r)
                        .unwrap_or_else(|e| format!("[response body read failed: {e}]")),
                    retry_after,
                })
            }
            Err(e) => Err(ApiError::Transport(btcpuzzle_core::errtext::chain(&e))),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
    }

    /// Public puzzle data. `Ok(None)` when the puzzle does not exist (204).
    pub fn puzzle_info(&self, code: u32) -> Result<Option<PuzzleInfo>, ApiError> {
        let (status, body) = self.send(
            self.agent.get(&self.url(&format!("/puzzle/{code}/info"))),
            None,
        )?;
        if status == 204 {
            return Ok(None);
        }
        if body.trim().is_empty() {
            return Err(ApiError::Parse(
                "empty response body for puzzle info".into(),
            ));
        }
        serde_json::from_str(&body)
            .map(Some)
            .map_err(|e| ApiError::Parse(e.to_string()))
    }

    /// Puzzles that can be scanned now.
    pub fn available_puzzles(&self) -> Result<Vec<PuzzleInfo>, ApiError> {
        let (_, body) = self.send(self.agent.get(&self.url("/puzzle/available")), None)?;
        serde_json::from_str(&body).map_err(|e| ApiError::Parse(e.to_string()))
    }

    /// GET /puzzle/{code}/range
    pub fn get_range(
        &self,
        code: u32,
        security_hash: &str,
        custom_range: &str,
        gpu_name: &str,
    ) -> Result<RangeResponse, ApiError> {
        let req = self
            .agent
            .get(&self.url(&format!("/puzzle/{code}/range")))
            .set("UserToken", &self.token)
            .set("WorkerName", &self.worker)
            .set("SecurityHash", security_hash)
            .set("CustomRange", custom_range)
            .set("GPUName", gpu_name);
        let (_, body) = self.send(req, None)?;
        serde_json::from_str(&body).map_err(|e| ApiError::Parse(format!("{e}: {}", body.trim())))
    }

    /// PUT /puzzle/{code}/range: flags a scanned range. Returns `isSuccess`.
    pub fn flag_range(
        &self,
        code: u32,
        hex: &str,
        hashed_proof_key: &str,
        gpu_name: &str,
        gpu_count: u32,
    ) -> Result<bool, ApiError> {
        let req = self
            .agent
            .put(&self.url(&format!("/puzzle/{code}/range")))
            .set("UserToken", &self.token)
            .set("WorkerName", &self.worker)
            .set("HEX", hex)
            .set("HashedProofKey", hashed_proof_key)
            .set("GPUName", gpu_name)
            .set("GPUCount", &gpu_count.to_string());
        match self.send(req, None) {
            Ok((_, body)) => parse_flag_range_response(&body),
            Err(e @ ApiError::Status { code: 400, .. }) => {
                if let ApiError::Status { body, .. } = &e {
                    if matches!(parse_flag_range_response(body), Ok(false)) {
                        return Ok(false);
                    }
                }
                Err(e)
            }
            Err(e) => Err(e),
        }
    }

    /// PATCH /puzzle/{code}/range/ping
    pub fn ping(&self, code: u32, hex: &str) -> Result<(), ApiError> {
        self.ping_with(code, hex, None)
    }

    /// The ping, optionally with the device name, device count and current
    /// speed (keys/s). The pool shows these to the worker's own user only;
    /// older pools ignore the extra headers.
    pub fn ping_with(
        &self,
        code: u32,
        hex: &str,
        live: Option<(&str, usize, f64)>,
    ) -> Result<(), ApiError> {
        let mut req = self
            .agent
            .request("PATCH", &self.url(&format!("/puzzle/{code}/range/ping")))
            .set("Hex", hex)
            .set("UserToken", &self.token)
            .set("WorkerName", &self.worker);
        if let Some((gpu, count, speed)) = live {
            req = req.set("GPUName", gpu).set("GPUCount", &count.to_string());
            if speed.is_finite() && speed > 0.0 {
                req = req.set("Speed", &format!("{speed:.0}"));
            }
        }
        self.send(req, None).map(|_| ())
    }

    /// POST /puzzle/{code}/save-private-key (the key is already RSA-encrypted).
    pub fn save_private_key(&self, code: u32, encrypted_key_b64: &str) -> Result<(), ApiError> {
        let body = serde_json::json!({ "name": self.worker, "encryptedKey": encrypted_key_b64 })
            .to_string();
        let req = self
            .agent
            .post(&self.url(&format!("/puzzle/{code}/save-private-key")))
            .set("UserToken", &self.token)
            .set("Accept", "application/json");
        self.send(req, Some(&body)).map(|_| ())
    }

    // ------------------------------------------------------------ kangaroo

    /// GET /puzzle/{code}/kangaroo/params (public, operator-signed).
    pub fn kangaroo_params(&self, code: u32) -> Result<KangarooParams, ApiError> {
        let (_, body) = self.send(
            self.agent
                .get(&self.url(&format!("/puzzle/{code}/kangaroo/params"))),
            None,
        )?;
        serde_json::from_str(&body).map_err(|e| ApiError::Parse(e.to_string()))
    }

    /// GET /puzzle/{code}/kangaroo/job (new job, or resume `job_id`).
    pub fn kangaroo_job(
        &self,
        code: u32,
        security_hash: &str,
        gpu_name: &str,
        gpu_count: u32,
        kangaroos: u64,
        job_id: Option<&str>,
    ) -> Result<KangarooJob, ApiError> {
        let mut req = self
            .agent
            .get(&self.url(&format!("/puzzle/{code}/kangaroo/job")))
            .set("UserToken", &self.token)
            .set("WorkerName", &self.worker)
            .set("SecurityHash", security_hash)
            .set("GPUName", gpu_name)
            .set("GPUCount", &gpu_count.to_string())
            .set("Kangaroos", &kangaroos.to_string());
        if let Some(id) = job_id {
            req = req.set("JobId", id);
        }
        let (_, body) = self.send(req, None)?;
        serde_json::from_str(&body).map_err(|e| ApiError::Parse(format!("{e}: {}", body.trim())))
    }

    /// POST /puzzle/{code}/kangaroo/dp (also the ping when `dps` is empty).
    pub fn kangaroo_submit(
        &self,
        code: u32,
        job_id: &str,
        batch: &DpBatch,
    ) -> Result<DpResponse, ApiError> {
        let body = serde_json::to_string(batch).map_err(|e| ApiError::Parse(e.to_string()))?;
        let req = self
            .agent
            .post(&self.url(&format!("/puzzle/{code}/kangaroo/dp")))
            .set("UserToken", &self.token)
            .set("WorkerName", &self.worker)
            .set("JobId", job_id);
        let (_, body) = self.send(req, Some(&body))?;
        serde_json::from_str(&body).map_err(|e| ApiError::Parse(format!("{e}: {}", body.trim())))
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KangarooParams {
    pub puzzle_code: u32,
    pub algorithm: String,
    pub epoch: u32,
    pub dp_bits: u32,
    pub audit_bits: u32,
    pub start_bits: u32,
    pub max_distance_bits: u32,
    pub jump_count: usize,
    pub jump_distances: Vec<String>,
    pub max_kangaroos_per_job: u64,
    pub signature: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)] // all documented fields are parsed
pub struct KangarooJob {
    pub job_id: String,
    pub puzzle_code: u32,
    pub epoch: u32,
    pub base_index: u64,
    pub base_point: String,
    pub base_signature: String,
    pub kangaroos: u64,
    #[serde(default = "default_interval")]
    pub submit_interval_seconds: u64,
    #[serde(default = "default_max_batch")]
    pub max_batch: usize,
}

fn default_interval() -> u64 {
    120
}
fn default_max_batch() -> usize {
    2000
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct DpEntry {
    pub k: u64,
    pub x: String,
    pub d: String,
    pub p: String,
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DpBatch {
    pub batch_id: String,
    pub epoch: u32,
    pub steps: String,
    pub dps: Vec<DpEntry>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub replay: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)]
pub struct DpResponse {
    #[serde(default)]
    pub accepted: u64,
    #[serde(default)]
    pub duplicate: u64,
    #[serde(default)]
    pub invalid: u64,
    #[serde(default)]
    pub dead: Vec<u64>,
    #[serde(default = "default_status")]
    pub status: String,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub job_accepted_total: u64,
    #[serde(default)]
    pub replay_since: Option<String>,
}

fn default_status() -> String {
    "continue".into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_range_response_parser_handles_valid_and_invalid_json() {
        assert!(parse_flag_range_response(r#"{"isSuccess":true}"#).unwrap());
        assert!(!parse_flag_range_response(r#"{"isSuccess":false}"#).unwrap());
        assert!(parse_flag_range_response("{}").is_err());
        assert!(parse_flag_range_response(r#"{"isSuccess":"true"}"#).is_err());
        assert!(parse_flag_range_response("not json").is_err());
    }
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// The pool's IIS answers 411 to a PUT/PATCH without Content-Length.
    #[test]
    fn put_and_patch_send_content_length() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for _ in 0..2 {
                let (mut s, _) = listener.accept().unwrap();
                let mut buf = Vec::new();
                let mut chunk = [0u8; 1024];
                while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    let n = s.read(&mut chunk).unwrap();
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                let head = String::from_utf8_lossy(&buf).to_ascii_lowercase();
                seen.push((
                    head.lines().next().unwrap_or("").to_string(),
                    head.contains("content-length: 0"),
                ));
                let body = b"{\"isSuccess\":true}";
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = s.write_all(body);
            }
            seen
        });
        let api = Api::new(&format!("http://127.0.0.1:{port}"), "tok", "w1");
        assert_eq!(api.flag_range(38, "20", "abc", "GPU", 1).unwrap(), true);
        api.ping(38, "20").unwrap();
        let seen = server.join().unwrap();
        assert!(seen[0].0.starts_with("put "), "{seen:?}");
        assert!(seen[1].0.starts_with("patch "), "{seen:?}");
        assert!(
            seen.iter().all(|s| s.1),
            "a request had no Content-Length: {seen:?}"
        );
    }
}
