//! Range mode: get a range, scan it together with the proof addresses,
//! flag it with the proof hash, repeat.

use crate::api::{Api, ApiError, RangeResponse};
use crate::config::Config;
use crate::crypto::Encryptor;
use crate::engine::Searcher;
use crate::log;
use crate::notify::Notifier;
use crate::ui::{Board, Work};
use btcpuzzle_core::address::decode_p2pkh;
use btcpuzzle_core::hash::sha256_hex;
use btcpuzzle_core::scan::{Hit, KeyRange, Targets};
use btcpuzzle_core::secp::mul_g;
use btcpuzzle_core::U256;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PING_INTERVAL: Duration = Duration::from_secs(120);

pub struct Context<'a> {
    /// This worker's configuration (its own worker name).
    pub cfg: &'a Config,
    pub api: &'a Api,
    pub notifier: &'a Notifier,
    pub encryptor: Option<&'a Encryptor>,
    pub searcher: &'a dyn Searcher,
    pub security_hash: &'a str,
    pub stop: &'a AtomicBool,
    pub board: &'a Board,
    pub slot: usize,
    /// Prefix for messages when several workers run ("" when alone).
    pub label: String,
}

impl Context<'_> {
    fn tag(&self, msg: &str) -> String {
        if self.label.is_empty() {
            msg.to_string()
        } else {
            format!("[{}] {msg}", self.label)
        }
    }
    fn info(&self, msg: &str) {
        log::info(&self.tag(msg));
    }
    fn ok(&self, msg: &str) {
        log::ok(&self.tag(msg));
    }
    fn warn(&self, msg: &str) {
        log::warn(&self.tag(msg));
    }
    fn error(&self, msg: &str) {
        log::error(&self.tag(msg));
    }
}

/// A scan range decoded from the API answer.
struct Job {
    resp: RangeResponse,
    range: KeyRange,
    target: [u8; 20],
    proofs: Vec<[u8; 20]>,
    /// Worker name the range was requested with (used for ping and flag).
    worker: String,
    /// Checkpoint file of this range.
    checkpoint: PathBuf,
}

fn decode_job(resp: RangeResponse, worker: &str, puzzle: u32) -> Result<Job, String> {
    // The keys of a range are hex * 16^len(workloadStart) + workloadStart to the
    // same base + workloadEnd (the legacy client's "start:+end"). workloadEnd is a
    // number added to the base, not a suffix: a custom workload is one digit
    // longer than workloadStart (e.g. 0000000000 / 3ffffffffff), and gluing it to
    // the hex made the range about 16 times the size of the whole puzzle.
    let workload_start = U256::from_hex(&resp.workload_start)?;
    let workload_end = U256::from_hex(&resp.workload_end)?;
    let base = U256::from_hex(&format!(
        "{}{}",
        resp.hex,
        "0".repeat(resp.workload_start.len())
    ))?;
    let (start, over_start) = base.add(&workload_start);
    let (end, over_end) = base.add(&workload_end);
    if over_start || over_end {
        return Err(format!("range is outside the key space (hex {})", resp.hex));
    }
    if end < start {
        return Err(format!("range end is below its start (hex {})", resp.hex));
    }
    let count = end
        .sub(&start)
        .to_u128()
        .and_then(|c| c.checked_add(1))
        .ok_or("range is too large")?;
    let target = decode_p2pkh(&resp.target_address)?;
    let proofs = resp
        .proof_of_work_addresses
        .iter()
        .map(|a| decode_p2pkh(a))
        .collect::<Result<Vec<_>, _>>()?;
    let checkpoint = Path::new(CHECKPOINT_DIR).join(format!("{puzzle}-{}.checkpoint", guid()));
    Ok(Job {
        range: KeyRange { start, count },
        target,
        proofs,
        resp,
        worker: worker.to_string(),
        checkpoint,
    })
}

/// A random (version 4) GUID, e.g. `3f2b8c1e-9a4d-4e7b-b1c2-0d5e6f7a8b9c`.
fn guid() -> String {
    let mut b: [u8; 16] = rand::random();
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h = hex::encode(b);
    format!(
        "{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    )
}

/// Sleeps in small steps so that Ctrl+C is noticed quickly.
fn sleep_unless_stopped(stop: &AtomicBool, d: Duration) -> bool {
    let end = Instant::now() + d;
    while Instant::now() < end {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    !stop.load(Ordering::Relaxed)
}

// --------------------------------------------------------------- checkpoint
//
// Progress of the current range is saved after every finished segment (about
// every two minutes), so that a restart, even after a reboot, continues the
// range instead of starting over. A checkpoint belongs to the range, not to a
// worker: any worker of the same puzzle picks up a saved range before it asks
// for a new one, so a changed worker name or device count loses nothing.

const CHECKPOINT_DIR: &str = "ranges";
/// Duration of one scan segment, i.e. the checkpoint interval.
const SEGMENT_SECS: f64 = 120.0;
/// Smallest segment, also the first one while the speed is not known
/// (0.1 s on a fast GPU, a few seconds on a CPU).
const MIN_SEGMENT: u128 = 1 << 28;

/// Checkpoint files taken by a worker of this process.
static CLAIMED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// Where a resumed range continues.
#[derive(Default)]
struct Resume {
    /// Keys below this offset are scanned.
    done: u128,
    /// Proof keys found so far, by address hash.
    proofs: HashMap<[u8; 20], U256>,
    /// The target was found (and handled) before the restart.
    target_found: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CheckpointFile {
    version: u32,
    /// Worker name the range was requested with.
    worker: String,
    range: RangeResponse,
    /// Decimal offset of the first key not scanned yet.
    done: String,
    /// Proof private keys found so far (64-hex).
    proof_keys: Vec<String>,
    target_found: bool,
    /// Unix time of the save.
    saved_at: u64,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Writes the checkpoint atomically (temporary file, flush to disk, rename).
fn save_checkpoint(
    ctx: &Context,
    job: &Job,
    done: u128,
    proofs: &HashMap<[u8; 20], U256>,
    target_found: bool,
) {
    let file = CheckpointFile {
        version: 1,
        worker: job.worker.clone(),
        range: job.resp.clone(),
        done: done.to_string(),
        proof_keys: proofs.values().map(|k| k.to_hex64_upper()).collect(),
        target_found,
        saved_at: now_secs(),
    };
    let tmp = job.checkpoint.with_extension("tmp");
    let res = (|| -> std::io::Result<()> {
        std::fs::create_dir_all(CHECKPOINT_DIR)?;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(serde_json::to_string(&file)?.as_bytes())?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, &job.checkpoint)
    })();
    if let Err(e) = res {
        ctx.warn(&format!(
            "Could not save the range progress: {}",
            btcpuzzle_core::errtext::io(&e)
        ));
    }
}

fn quarantine_checkpoint(path: &Path) -> Result<PathBuf, String> {
    let quarantine = path.with_extension("checkpoint.corrupt");
    if quarantine.exists() {
        return Err("destination already exists".into());
    }
    std::fs::rename(path, &quarantine).map_err(|e| e.to_string())?;
    Ok(quarantine)
}

fn drop_checkpoint(path: &Path) {
    let _ = std::fs::remove_file(path);
    CLAIMED.lock().unwrap().retain(|p| p != path);
}

/// Reads and checks one checkpoint file.
fn load_checkpoint(path: &Path, puzzle: u32) -> Result<(Job, Resume, u64), String> {
    let text = std::fs::read_to_string(path).map_err(|e| btcpuzzle_core::errtext::io(&e))?;
    let file: CheckpointFile =
        serde_json::from_str(&text).map_err(|_| "damaged file".to_string())?;
    if file.version != 1 {
        return Err("unknown version".into());
    }
    let mut job = decode_job(file.range, &file.worker, puzzle)?;
    // Keep using the file it was loaded from (older builds named it differently).
    job.checkpoint = path.to_path_buf();
    let done = match file.done.parse::<u128>() {
        Ok(d) if d <= job.range.count => d,
        _ => return Err("bad offset".into()),
    };
    let mut proofs = HashMap::new();
    for k in &file.proof_keys {
        let key = U256::from_hex(k).ok();
        let h = key.and_then(|k| mul_g(&k)).map(|p| p.hash160_compressed());
        match (key, h) {
            (Some(key), Some(h)) if job.proofs.contains(&h) => {
                proofs.insert(h, key);
            }
            // A proof key in the scanned part that is not right would never be
            // found again: rescan the range from the start instead.
            _ => return Err("a saved proof key does not match".into()),
        }
    }
    let age = now_secs().saturating_sub(file.saved_at);
    Ok((
        job,
        Resume {
            done,
            proofs,
            target_found: file.target_found,
        },
        age,
    ))
}

/// Takes a saved range of this puzzle that no other worker has taken.
fn claim_saved(ctx: &Context) -> Option<(Job, Resume, u64)> {
    let puzzle = ctx.cfg.target_puzzle;
    let prefix = format!("{puzzle}-");
    let mut files: Vec<PathBuf> = std::fs::read_dir(CHECKPOINT_DIR)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|x| x == "checkpoint")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(&prefix))
        })
        .collect();
    files.sort();
    let mut claimed = CLAIMED.lock().unwrap();
    for path in files {
        if claimed.contains(&path) {
            continue;
        }
        match load_checkpoint(&path, puzzle) {
            Ok(found) => {
                claimed.push(path);
                return Some(found);
            }
            Err(why) => {
                ctx.warn(&format!(
                    "The saved range progress {} is unusable ({why}); ignoring it.",
                    path.display()
                ));
                match quarantine_checkpoint(&path) {
                    Ok(saved) => ctx.warn(&format!(
                        "Preserved unusable checkpoint as {}.",
                        saved.display()
                    )),
                    Err(e) => ctx.warn(&format!(
                        "Could not quarantine {}: {e}; original preserved.",
                        path.display()
                    )),
                }
            }
        }
    }
    None
}

/// API client for a job: the range is pinged and flagged with the worker name
/// it was requested with, which may differ after a restart.
fn job_api(ctx: &Context, job: &Job) -> Option<Api> {
    (job.worker != ctx.cfg.worker_name)
        .then(|| Api::new(&ctx.cfg.api_url, &ctx.cfg.user_token, &job.worker))
}

/// A saved range to continue, if there is one.
fn resume_saved(ctx: &Context) -> Result<Option<(Job, Resume)>, String> {
    let Some((job, resume, age)) = claim_saved(ctx) else {
        return Ok(None);
    };
    let shown = log::mask_hex(&job.resp.hex, ctx.cfg.untrusted_computer);
    ctx.board.status(ctx.slot, "checking the saved range");
    // The ping also renews the hold on the range. Its answer does not stop
    // the work: the flag at the end decides whether the pool takes it.
    let own = job_api(ctx, &job);
    if let Err(e) = own
        .as_ref()
        .unwrap_or(ctx.api)
        .ping(job.resp.puzzle_code, &job.resp.hex)
    {
        match e.error_code().as_deref() {
            Some("invalid_user_token") => {
                CLAIMED.lock().unwrap().retain(|p| p != &job.checkpoint);
                return Err(
                    "The pool rejected the miner token (invalid or banned). Check user_token."
                        .into(),
                );
            }
            Some("range_not_found") => ctx.warn(&format!(
                "The pool no longer lists range {shown} as held (saved {} ago); finishing it anyway.",
                log::format_duration(age as f64)
            )),
            _ => ctx.warn(&format!(
                "Could not check the saved range with the pool ({e}); continuing it anyway."
            )),
        }
    }
    ctx.ok(&format!(
        "Continuing range {shown} from {:.2}% (saved {} ago, {}/{} proof keys found{}).",
        resume.done as f64 / job.range.count as f64 * 100.0,
        log::format_duration(age as f64),
        resume.proofs.len(),
        job.proofs.len(),
        if own.is_some() {
            format!(", requested by worker {}", job.worker)
        } else {
            String::new()
        }
    ));
    Ok(Some((job, resume)))
}

/// Gets a range, waiting and retrying on temporary errors.
fn request_range(ctx: &Context) -> Result<Option<Job>, String> {
    loop {
        if ctx.stop.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let res = ctx.api.get_range(
            ctx.cfg.target_puzzle,
            ctx.security_hash,
            &ctx.cfg.custom_range,
            &ctx.searcher.name(),
        );
        let wait = match res {
            Ok(resp) => {
                let job = decode_job(resp, &ctx.cfg.worker_name, ctx.cfg.target_puzzle)?;
                // Its checkpoint must not be picked up by another worker.
                CLAIMED.lock().unwrap().push(job.checkpoint.clone());
                return Ok(Some(job));
            }
            Err(e) => match (e.error_code().as_deref(), &e) {
                (Some("invalid_user_token"), _) => {
                    return Err("The pool rejected the miner token (invalid or banned). Check user_token.".into())
                }
                (Some("invalid_puzzle"), _) => {
                    return Err(format!("Puzzle {} does not exist or is not active.", ctx.cfg.target_puzzle))
                }
                (Some("not_eligable"), _) => {
                    return Err("This puzzle has an entry fee and your account does not meet its conditions yet.".into())
                }
                (Some("too_much_request"), _) => {
                    ctx.warn("The pool says you hold too many unscanned ranges; waiting 60 s.");
                    60
                }
                (Some("reached_of_keyspace"), _) => {
                    ctx.warn("No free range is left (for your custom_range). Waiting 5 minutes.");
                    300
                }
                (_, ApiError::Status { code: 429, retry_after, .. }) => {
                    let s = retry_after.unwrap_or(30).min(300);
                    ctx.warn(&format!("Rate limited by the pool; waiting {s} s."));
                    s
                }
                (_, ApiError::Status { code: 400, body, .. }) if body.contains("errors") => {
                    return Err(format!("The pool refused the request: {}", body.trim()));
                }
                _ => {
                    ctx.warn(&format!("Could not get a range ({e}); retrying in 30 s."));
                    30
                }
            },
        };
        ctx.board
            .status(ctx.slot, format!("waiting {wait} s before asking again"));
        if !sleep_unless_stopped(ctx.stop, Duration::from_secs(wait)) {
            return Ok(None);
        }
        ctx.board.status(ctx.slot, "requesting a range");
    }
}

fn write_file(name: &str, content: &str) {
    if let Err(e) = std::fs::write(name, content) {
        log::error(&format!(
            "Cannot write {name}: {}",
            btcpuzzle_core::errtext::io(&e)
        ));
    }
}

/// Writes a winner file durably without ever replacing an earlier one:
/// `WINNER_<addr8>.txt`, then `WINNER_<addr8>_2.txt`, ... Returns the name used.
fn write_winner_file(addr: &str, content: &str) -> Result<String, String> {
    let stem = format!("WINNER_{}", &addr[..addr.len().min(8)]);
    let mut last_err = String::new();
    for n in 1..=1000u32 {
        let name = if n == 1 {
            format!("{stem}.txt")
        } else {
            format!("{stem}_{n}.txt")
        };
        let res = (|| -> std::io::Result<()> {
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&name)?;
            f.write_all(content.as_bytes())?;
            f.sync_all()
        })();
        match res {
            Ok(()) => return Ok(name),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                last_err = format!("{name}: {}", btcpuzzle_core::errtext::io(&e));
                // A half-written file must not hide the key; try the next name.
                if std::path::Path::new(&name).exists() {
                    continue;
                }
                break;
            }
        }
    }
    Err(last_err)
}

/// The target key was found: save it, notify, optionally store it on the site.
fn handle_target(ctx: &Context, job: &Job, key: &U256) {
    let addr = &job.resp.target_address;
    let key_hex = key.to_hex64_upper();
    // In untrusted-computer mode the key must never leave this machine in plain
    // text. If encryption fails (it was tested at start, so this should not
    // happen), the plain key goes to the local winner file only, nowhere else.
    let mut encryption_failed = false;
    let (key_text, encrypted) = match ctx.encryptor {
        Some(enc) => match enc.encrypt(&key_hex) {
            Ok(c) => (c, true),
            Err(e) => {
                ctx.error(&format!(
                    "{e}; the key is written in plain text to the local winner file only."
                ));
                encryption_failed = true;
                (key_hex.clone(), false)
            }
        },
        None => (key_hex.clone(), false),
    };

    ctx.board.target_found();
    ctx.ok("========================================");
    ctx.ok("TARGET KEY FOUND!");
    ctx.ok(&format!("Address: {addr}"));
    if encrypted {
        ctx.ok(&format!("Encrypted private key: {key_text}"));
    } else if !encryption_failed {
        // Print to the console only: never write a plain key to the log file.
        log::console_ok(&format!("Private key: {key_text}"));
    }
    ctx.ok("========================================");

    let mut content = format!(
        "Puzzle: {}\nTarget address: {addr}\n\n",
        job.resp.puzzle_code
    );
    if encrypted {
        content += &format!(
            "Encrypted private key (RSA-OAEP, base64):\n{key_text}\n\nDecrypt it with your RSA private key.\n"
        );
    } else {
        content += &format!("Private key: {key_text}\n");
    }
    content += "\nIMPORTANT: do NOT spend these coins through the public mempool. A spend reveals the \
                public key, and bots can then solve a puzzle-sized key range in seconds and replace your \
                transaction. Use a direct-to-miner (private) transaction service.\n";
    match write_winner_file(addr, &content) {
        Ok(file) => {
            ctx.ok(&format!("Saved to {file}"));
            log::to_file(&format!(
                "TARGET FOUND address={addr} (key {} in {file})",
                if encrypted { "encrypted" } else { "stored" }
            ));
        }
        Err(e) => {
            ctx.error(&format!(
                "COULD NOT SAVE THE WINNER FILE ({e}). Copy the key from this screen NOW."
            ));
            log::to_file(&format!(
                "TARGET FOUND address={addr} (winner file NOT saved: {e})"
            ));
            if encryption_failed {
                // Last resort: the screen is the only copy left.
                log::console_ok(&format!("Private key: {key_text}"));
            }
        }
    }

    if ctx.cfg.save_key && encrypted {
        // A few attempts: the account copy matters when the local disk is lost.
        for attempt in 1..=5 {
            match ctx.api.save_private_key(job.resp.puzzle_code, &key_text) {
                Ok(()) => {
                    ctx.ok("Encrypted key saved to your btcpuzzle.info account.");
                    break;
                }
                Err(e) => {
                    ctx.error(&format!(
                        "Could not save the key to your account (attempt {attempt}/5): {e}"
                    ));
                    if attempt == 5 || !sleep_unless_stopped(ctx.stop, Duration::from_secs(10)) {
                        break;
                    }
                }
            }
        }
    }
    let (sent_text, label_encrypted) = if encryption_failed {
        (
            "(not sent: encryption failed; see the WINNER file on the worker)".to_string(),
            false,
        )
    } else {
        (key_text.clone(), encrypted)
    };
    ctx.notifier
        .target_found(addr, &sent_text, label_encrypted, &job.resp.hex, &|| {
            ctx.stop.load(Ordering::Relaxed)
        });
}

/// Proof hash: SHA-256 of the six 64-hex upper-case keys, in address order.
pub fn proof_hash(keys: &[U256]) -> String {
    let joined: String = keys.iter().map(|k| k.to_hex64_upper()).collect();
    sha256_hex(&joined)
}

fn spawn_pinger<'s>(
    scope: &'s std::thread::Scope<'s, '_>,
    api: &'s Api,
    code: u32,
    hex: &'s str,
    done: &'s AtomicBool,
    device: (&'s str, usize),
    // Current speed in keys/s, as f64 bits (set by the progress loop).
    speed: &'s AtomicU64,
) {
    scope.spawn(move || loop {
        let deadline = Instant::now() + PING_INTERVAL;
        while Instant::now() < deadline {
            if done.load(Ordering::Relaxed) {
                return;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        // The device and speed go along for the user's own dashboard.
        let keys_per_second = f64::from_bits(speed.load(Ordering::Relaxed));
        if let Err(e) = api.ping_with(code, hex, Some((device.0, device.1, keys_per_second))) {
            log::to_file(&format!("WARN ping failed: {e}"));
        }
    });
}

/// Scans one job. Returns `Ok(false)` if interrupted.
fn scan_job(ctx: &Context, job: &Job, resume: Option<Resume>) -> Result<bool, String> {
    let mut all = vec![job.target];
    all.extend_from_slice(&job.proofs);
    let targets = Targets::new(&all);
    let hits: Mutex<Vec<Hit>> = Mutex::new(Vec::new());
    let scan_done = AtomicBool::new(false);
    let untrusted = ctx.cfg.untrusted_computer;
    let shown_hex = log::mask_hex(&job.resp.hex, untrusted);
    let total = job.range.count as f64;
    let resume = resume.unwrap_or_default();
    let first = resume.done.min(job.range.count);
    let mut found = resume.proofs;
    let mut target_found = resume.target_found;
    let progress = AtomicU64::new(first as u64);
    // Offset below which every key is scanned (whole segments only).
    let committed = Mutex::new(first);
    let mut saved = first;
    let resumed_note = if first > 0 {
        format!(" · resumed at {:.1}%", first as f64 / total * 100.0)
    } else {
        String::new()
    };

    let own_api = job_api(ctx, job);
    let api = own_api.as_ref().unwrap_or(ctx.api);
    let device_name = ctx.searcher.name();
    let device_count = ctx.searcher.device_count() as usize;
    let live_speed = AtomicU64::new(0f64.to_bits());
    let completed = std::thread::scope(|s| {
        spawn_pinger(
            s,
            api,
            job.resp.puzzle_code,
            &job.resp.hex,
            &scan_done,
            (&device_name, device_count),
            &live_speed,
        );
        let scanner = s.spawn(|| {
            // The range is scanned in segments of about SEGMENT_SECS, so that
            // a checkpoint can record what is finished.
            let mut next = first;
            let mut size = MIN_SEGMENT;
            let r = loop {
                if next >= job.range.count {
                    break Ok(true);
                }
                let count = size.min(job.range.count - next);
                let seg = KeyRange {
                    start: job.range.start.add_u128(next).0,
                    count,
                };
                let t = Instant::now();
                match ctx
                    .searcher
                    .scan(&seg, &targets, ctx.stop, &progress, &|h| {
                        hits.lock().unwrap().push(h)
                    }) {
                    Ok(true) => {}
                    other => break other,
                }
                next += count;
                *committed.lock().unwrap() = next;
                let rate = count as f64 / t.elapsed().as_secs_f64().max(1e-3);
                size = ((rate * SEGMENT_SECS) as u128).max(MIN_SEGMENT);
            };
            scan_done.store(true, Ordering::Relaxed);
            r
        });

        let t0 = Instant::now();
        let mut last = (Instant::now(), first as u64);
        let mut speed = 0f64;
        loop {
            let finished = scan_done.load(Ordering::Relaxed);
            // Read the committed offset before the hits: the hits of a
            // finished segment were delivered before it was committed.
            let upto = *committed.lock().unwrap();
            for h in hits.lock().unwrap().drain(..) {
                if h.hash160 == job.target {
                    if !target_found {
                        target_found = true;
                        handle_target(ctx, job, &h.key);
                    }
                } else {
                    found.insert(h.hash160, h.key);
                }
            }
            if upto > saved {
                saved = upto;
                save_checkpoint(ctx, job, upto, &found, target_found);
            }
            let done = progress.load(Ordering::Relaxed);
            let now = Instant::now();
            let dt = now.duration_since(last.0).as_secs_f64();
            if dt >= 1.0 {
                let inst = (done - last.1) as f64 / dt;
                speed = if speed == 0.0 {
                    inst
                } else {
                    speed * 0.7 + inst * 0.3
                };
                live_speed.store(speed.to_bits(), Ordering::Relaxed);
                last = (now, done);
            }
            let proofs_found = job.proofs.iter().filter(|p| found.contains_key(*p)).count();
            let eta = if speed > 0.0 {
                (total - done as f64).max(0.0) / speed
            } else {
                f64::NAN
            };
            ctx.board.work(
                ctx.slot,
                Work {
                    job: shown_hex.clone(),
                    progress: Some((done as f64 / total).min(1.0)),
                    speed,
                    eta: eta.is_finite().then_some(eta),
                    done: done.saturating_sub(first as u64) as f64,
                    elapsed: t0.elapsed().as_secs_f64(),
                    detail: format!(
                        "proofs {proofs_found}/{} · {} keys{resumed_note}",
                        job.proofs.len(),
                        log::format_count(total)
                    ),
                },
            );
            if finished {
                break;
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let complete = scan_done.load(Ordering::Relaxed) && !ctx.stop.load(Ordering::Relaxed);
        ctx.board.finish(
            ctx.slot,
            complete,
            if complete {
                "checking proofs and submitting"
            } else {
                "stopping"
            },
        );
        if complete {
            ctx.info(&format!(
                "Range {shown_hex} scanned in {} ({}).",
                log::format_duration(elapsed),
                log::format_speed((total - first as f64) / elapsed.max(0.001))
            ));
        } else if saved > 0 && saved < job.range.count {
            ctx.info(&format!(
                "Progress saved at {:.1}%: the range continues from there at the next start.",
                saved as f64 / total * 100.0
            ));
        }
        scanner
            .join()
            .unwrap_or_else(|_| Err("the scan thread crashed".into()))
    });

    match completed {
        Ok(true) => {}
        Ok(false) => return Ok(false),
        Err(e) => return Err(format!("Device {} failed: {e}", ctx.searcher.name())),
    }

    let proof_keys: Vec<Option<U256>> = job.proofs.iter().map(|p| found.get(p).copied()).collect();
    if proof_keys.iter().any(|k| k.is_none()) {
        let got = proof_keys.iter().filter(|k| k.is_some()).count();
        let mut report = format!(
            "Range: {}\nTarget: {}\nExpected proof keys: {}\nFound proof keys: {got}\n\nMissing addresses:\n",
            job.resp.hex,
            job.resp.target_address,
            job.proofs.len()
        );
        for (a, k) in job.resp.proof_of_work_addresses.iter().zip(&proof_keys) {
            if k.is_none() {
                report += &format!("{a}\n");
            }
        }
        write_file(&format!("FLAG_INCOMPLETE_{}.txt", job.resp.hex), &report);
        drop_checkpoint(&job.checkpoint);
        return Err(format!(
            "Only {got} of {} proof keys were found in range {shown_hex}. This points to a hardware \
             or software fault; details are in FLAG_INCOMPLETE_{}.txt. Please report it.",
            job.proofs.len(),
            job.resp.hex
        ));
    }

    let keys: Vec<U256> = proof_keys.into_iter().map(|k| k.unwrap()).collect();
    let hash = proof_hash(&keys);
    ctx.ok(&format!("All {} proof keys found.", keys.len()));

    let mut attempt = 0;
    loop {
        attempt += 1;
        match api.flag_range(
            job.resp.puzzle_code,
            &job.resp.hex,
            &hash,
            &ctx.searcher.name(),
            ctx.searcher.device_count(),
        ) {
            Ok(true) => {
                ctx.ok(&format!("Range {shown_hex} flagged as scanned."));
                ctx.notifier.range_scanned(&job.resp.hex);
                drop_checkpoint(&job.checkpoint);
                return Ok(true);
            }
            Ok(false) => {
                ctx.warn(&format!(
                    "The pool refused the proof for range {shown_hex}; moving on."
                ));
                drop_checkpoint(&job.checkpoint);
                return Ok(true);
            }
            Err(e) => {
                if attempt == 1 {
                    write_file(
                        &format!("FLAG_ERROR_{}.txt", job.resp.hex),
                        &format!(
                            "Range: {}\nHashedProofKey: {hash}\nSubmission error: {e}\n",
                            job.resp.hex
                        ),
                    );
                }
                ctx.warn(&format!(
                    "Submitting the range failed ({e}); retrying in 10 s (attempt {attempt})."
                ));
                if !sleep_unless_stopped(ctx.stop, Duration::from_secs(10)) {
                    return Ok(false);
                }
            }
        }
    }
}

pub fn run(ctx: &Context) -> Result<(), String> {
    let mut scanned = 0u64;
    while !ctx.stop.load(Ordering::Relaxed) {
        let (job, from) = match resume_saved(ctx)? {
            Some((job, r)) => (job, Some(r)),
            None => {
                ctx.board.status(ctx.slot, "requesting a range");
                let Some(job) = request_range(ctx)? else {
                    break;
                };
                (job, None)
            }
        };
        if job.resp.puzzle_code != ctx.cfg.target_puzzle {
            ctx.warn(&format!(
                "Puzzle {} is completed; the pool assigned puzzle {} instead.",
                ctx.cfg.target_puzzle, job.resp.puzzle_code
            ));
        }
        ctx.board
            .set_target(job.resp.puzzle_code, &job.resp.target_address);
        let shown = log::mask_hex(&job.resp.hex, ctx.cfg.untrusted_computer);
        ctx.info(&format!(
            "Range {shown}: {} keys, target {}, {} proof addresses.",
            job.range.count,
            job.resp.target_address,
            job.proofs.len()
        ));
        if !ctx.cfg.untrusted_computer {
            ctx.info(&format!(
                "Keyspace {} .. {}",
                job.range.start.to_hex_trimmed(),
                job.range
                    .start
                    .add_u128(job.range.count - 1)
                    .0
                    .to_hex_trimmed()
            ));
        }
        if !scan_job(ctx, &job, from)? {
            break;
        }
        scanned += 1;
        log::to_file(&format!(
            "INFO {}",
            ctx.tag(&format!("Ranges scanned in this session: {scanned}"))
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cost of scanning in segments on the first GPU:
    /// `cargo test --release segment_overhead -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn segment_overhead() {
        let list = crate::devices::list("auto");
        let dev = crate::devices::open(list.iter().find(|d| !d.integrated()).unwrap()).unwrap();
        let fake = Targets::new(&[[7u8; 20]]);
        let stop = AtomicBool::new(false);
        let start = U256::from_hex("5a3f0c9d1e00000000").unwrap();
        let run = |count: u128, parts: u128| {
            let p = AtomicU64::new(0);
            let t = Instant::now();
            for i in 0..parts {
                let r = KeyRange {
                    start: start.add_u128(i * count).0,
                    count,
                };
                dev.scan(&r, &fake, &stop, &p, &|_| {}).unwrap();
            }
            t.elapsed().as_secs_f64()
        };
        run(1 << 32, 1); // warm-up
        let whole = run(1 << 36, 1);
        let split = run(1 << 32, 16);
        let per_call = (split - whole) / 15.0;
        println!(
            "one scan {whole:.2} s, 16 segments {split:.2} s: {:.3} s per segment, {:.2}% at 60 s segments",
            per_call,
            per_call / 60.0 * 100.0
        );
    }

    #[test]
    fn decodes_documented_example() {
        let resp = RangeResponse {
            hex: "3AB8443".into(),
            puzzle_code: 71,
            workload_start: "00000000000".into(),
            workload_end: "fffffffffff".into(),
            target_address: "1MVDYgVaSN6iKKEsbzRUAYFrYJadLYZvvZ".into(),
            proof_of_work_addresses: vec!["1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH".into()],
        };
        let job = decode_job(resp, "w", 71).unwrap();
        assert_eq!(
            job.range.start,
            U256::from_hex("3AB844300000000000").unwrap()
        );
        assert_eq!(job.range.count, 1u128 << 44);
    }

    #[test]
    fn rejects_oversized_workload_before_building_base() {
        let resp = RangeResponse {
            hex: "3AB8443".into(),
            puzzle_code: 71,
            workload_start: "0".repeat(65),
            workload_end: "1".into(),
            target_address: "1MVDYgVaSN6iKKEsbzRUAYFrYJadLYZvvZ".into(),
            proof_of_work_addresses: vec![],
        };
        assert!(decode_job(resp, "w", 71).is_err());
    }

    #[test]
    fn a_custom_workload_is_added_to_the_range_not_appended() {
        // The example of the pool's API documentation: workloadEnd is one digit
        // longer than workloadStart (puzzle 71 with ranges of 2^42 keys).
        let resp = RangeResponse {
            hex: "3AB8443".into(),
            puzzle_code: 71,
            workload_start: "0000000000".into(),
            workload_end: "3ffffffffff".into(),
            target_address: "1MVDYgVaSN6iKKEsbzRUAYFrYJadLYZvvZ".into(),
            proof_of_work_addresses: vec!["1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH".into()],
        };
        let job = decode_job(resp, "w", 71).unwrap();
        assert_eq!(
            job.range.start,
            U256::from_hex("3AB84430000000000").unwrap()
        );
        assert_eq!(job.range.count, 1u128 << 42);

        // Ranges of 2^45 keys on 11 workload digits (35,184,372,088,832 keys).
        let resp = RangeResponse {
            hex: "5A1B2C3".into(),
            puzzle_code: 71,
            workload_start: "00000000000".into(),
            workload_end: "1fffffffffff".into(),
            target_address: "1MVDYgVaSN6iKKEsbzRUAYFrYJadLYZvvZ".into(),
            proof_of_work_addresses: vec![],
        };
        let job = decode_job(resp, "w", 71).unwrap();
        assert_eq!(
            job.range.start,
            U256::from_hex("5A1B2C300000000000").unwrap()
        );
        assert_eq!(job.range.count, 35_184_372_088_832);
    }

    #[test]
    fn live_puzzle_71_ranges_tile_the_puzzle() {
        // Puzzle 71 as the pool serves it (2026-12-04): pool hex 4000000..7ffffff,
        // workload 00000000000 / 1fffffffffff, rangesPerKey 2, so the pool hands out
        // every other hex and each range covers two of them (2^45 keys).
        let job = |hex: &str| {
            decode_job(
                RangeResponse {
                    hex: hex.into(),
                    puzzle_code: 71,
                    workload_start: "00000000000".into(),
                    workload_end: "1fffffffffff".into(),
                    target_address: "1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU".into(),
                    proof_of_work_addresses: vec![],
                },
                "w",
                71,
            )
            .unwrap()
        };
        let last_key = |j: &Job| j.range.start.add_u128(j.range.count - 1).0;

        // The first range starts at the puzzle's first key, the last one ends at its last key.
        let first = job("4000000");
        assert_eq!(
            first.range.start,
            U256::from_hex("400000000000000000").unwrap()
        );
        assert_eq!(first.range.count, 35_184_372_088_832);
        let last = job("7FFFFFE");
        assert_eq!(
            last_key(&last),
            U256::from_hex("7fffffffffffffffff").unwrap()
        );

        // Neighbouring ranges meet exactly: no gap, no overlap.
        for hex in ["4000000", "5A1B2C2", "7FFFFFC"] {
            let a = job(hex);
            let next = format!("{:X}", u64::from_str_radix(hex, 16).unwrap() + 2);
            let b = job(&next);
            assert_eq!(last_key(&a).add_u128(1).0, b.range.start, "{hex} -> {next}");
        }
    }

    #[test]
    fn quarantine_preserves_checkpoint_contents() {
        let dir = std::env::temp_dir().join(format!("btcpuzzle-quarantine-{}", guid()));
        std::fs::create_dir_all(&dir).unwrap();
        let original = dir.join("71-test.checkpoint");
        std::fs::write(&original, "damaged checkpoint data").unwrap();

        let saved = quarantine_checkpoint(&original).unwrap();

        assert!(!original.exists());
        assert_eq!(
            std::fs::read_to_string(&saved).unwrap(),
            "damaged checkpoint data"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn quarantine_does_not_replace_existing_destination() {
        let dir = std::env::temp_dir().join(format!("btcpuzzle-quarantine-{}", guid()));
        std::fs::create_dir_all(&dir).unwrap();
        let original = dir.join("71-test.checkpoint");
        let destination = dir.join("71-test.checkpoint.corrupt");
        std::fs::write(&original, "original data").unwrap();
        std::fs::write(&destination, "existing data").unwrap();

        assert!(quarantine_checkpoint(&original).is_err());
        assert_eq!(std::fs::read_to_string(&original).unwrap(), "original data");
        assert_eq!(
            std::fs::read_to_string(&destination).unwrap(),
            "existing data"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn winner_file_is_never_replaced() {
        let addr = format!("1T{}", &guid()[..6]);
        let a = write_winner_file(&addr, "first").unwrap();
        let b = write_winner_file(&addr, "second").unwrap();
        assert_ne!(a, b);
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "first");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "second");
        let _ = std::fs::remove_file(a);
        let _ = std::fs::remove_file(b);
    }

    #[test]
    fn guid_format() {
        let g = guid();
        let parts: Vec<&str> = g.split('-').collect();
        assert_eq!(
            parts.iter().map(|p| p.len()).collect::<Vec<_>>(),
            [8, 4, 4, 4, 12]
        );
        assert!(parts[2].starts_with('4'));
        assert_ne!(g, guid());
    }

    #[test]
    fn proof_hash_format() {
        // Upper-case 64-hex keys, concatenated, SHA-256 lower-case hex.
        let k = [U256::from_hex("3AB8443AB91BBAFE8").unwrap()];
        assert_eq!(
            proof_hash(&k),
            sha256_hex("000000000000000000000000000000000000000000000003AB8443AB91BBAFE8")
        );
    }
}
