//! Kangaroo mode (algorithm tw-v3, docs/kangaroo-tw-v3.md; the server API is
//! the pool's kangaroo API, see crates/client/src/api.rs).
//!
//! The client walks kangaroos from a blinded, operator-signed base point; it
//! never knows the base's family and cannot learn the key. Distances are
//! signed (the negation map can walk a kangaroo below its start). Every DP is checked on the
//! CPU (point and audit) before it is sent. Progress is saved in a checkpoint
//! every few minutes, and every accepted DP is kept in a journal for 30 days.

use crate::api::{Api, ApiError, DpBatch, DpEntry, DpResponse, KangarooJob};
use crate::config::Config;
use crate::kangaroo_engine::{Event, KDevice, KangarooEngine};
use crate::log;
use crate::ui::{Board, Work};
use btcpuzzle_core::kangaroo::{parse_point, JumpTable, Params};
use btcpuzzle_core::kangaroo_v3::{
    base_message, params_message, verify_audit, verify_dp, FoundDp, Kangaroo, SDist, ALGORITHM,
};
use btcpuzzle_core::secp::Affine;
use btcpuzzle_core::sig;
use btcpuzzle_core::U256;
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The btcpuzzle.info operator's Ed25519 public key (hex, `operator.pub`).
const OFFICIAL_OPERATOR_KEY: &str = include_str!("../operator.pub");

/// The operator key built into this client: `operator.pub`, unless
/// BTCPUZZLE_OPERATOR_KEY is set at compile time (tests against a mock pool).
const OPERATOR_KEY: &str = match option_env!("BTCPUZZLE_OPERATOR_KEY") {
    Some(k) if !k.is_empty() => k,
    _ => OFFICIAL_OPERATOR_KEY,
};
const CHECKPOINT_EVERY: Duration = Duration::from_secs(300);
const ROUND: Duration = Duration::from_secs(2);
const JOURNAL_DAYS: u64 = 30;

pub fn operator_key() -> Result<[u8; 32], String> {
    let v = hex::decode(OPERATOR_KEY.trim()).map_err(|_| "the built-in operator key is not hex")?;
    v.try_into()
        .map_err(|_| "the built-in operator key must be 32 bytes".to_string())
}

/// Fingerprint of the built-in operator key, shown at start-up.
pub fn operator_fingerprint() -> Option<String> {
    operator_key().ok().map(|k| sig::fingerprint(&k))
}

pub struct Context<'a> {
    pub cfg: &'a Config,
    pub api: &'a Api,
    pub security_hash: &'a str,
    pub stop: &'a AtomicBool,
    pub board: &'a Board,
    pub slot: usize,
    /// CPU threads for the self-check of DPs.
    pub threads: usize,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn random_below_bits(bits: u32) -> U256 {
    loop {
        let mut b = [0u8; 32];
        rand::Rng::fill(&mut rand::thread_rng(), &mut b[..]);
        let mut v = U256::from_be_bytes(&b);
        for i in 0..4 {
            let lo = 64 * i as u32;
            if bits <= lo {
                v.0[i] = 0;
            } else if bits < lo + 64 {
                v.0[i] &= (1u64 << (bits - lo)) - 1;
            }
        }
        if !v.is_zero() {
            return v;
        }
    }
}

fn fresh_kangaroo(base: &Affine, start_bits: u32) -> Kangaroo {
    loop {
        if let Some(k) = Kangaroo::start(base, &random_below_bits(start_bits)) {
            return k;
        }
    }
}

/// A kangaroo from a checkpoint: the point and its sign follow from the distance.
fn restore(base: &Affine, d: &SDist, a: &SDist) -> Option<Kangaroo> {
    Kangaroo::restore(base, d, a)
}

/// Downloads the parameters and checks the operator signature.
fn load_params(ctx: &Context, key: &[u8; 32]) -> Result<(Params, JumpTable), String> {
    let p = ctx
        .api
        .kangaroo_params(ctx.cfg.target_puzzle)
        .map_err(|e| format!("kangaroo parameters: {e}"))?;
    if p.algorithm != ALGORITHM {
        return Err(format!(
            "The pool uses kangaroo algorithm '{}', which this client does not know. Please update the client.",
            p.algorithm
        ));
    }
    let jumps = p
        .jump_distances
        .iter()
        .map(|j| U256::from_hex(j))
        .collect::<Result<Vec<_>, _>>()?;
    if jumps.len() != p.jump_count {
        return Err("jumpCount does not match the jump list".into());
    }
    let params = Params {
        puzzle: p.puzzle_code,
        epoch: p.epoch,
        dp_bits: p.dp_bits,
        audit_bits: p.audit_bits,
        start_bits: p.start_bits,
        max_distance_bits: p.max_distance_bits,
        max_kangaroos_per_job: p.max_kangaroos_per_job,
        jumps,
    };
    if params.puzzle != ctx.cfg.target_puzzle {
        return Err("the parameters are for another puzzle".into());
    }
    if !sig::verify(key, &params_message(&params), &p.signature) {
        return Err("The kangaroo parameters are NOT signed by the pool operator. Refusing to work on them.".into());
    }
    btcpuzzle_core::kangaroo_v3::validate(&params)?;
    let table = JumpTable::new(&params.jumps)?;
    Ok((params, table))
}

// ------------------------------------------------------------- checkpoint

struct Checkpoint {
    job_id: String,
    epoch: u32,
    base_index: u64,
    base_point: String,
    /// (distance, last audit distance) of every kangaroo.
    kangaroos: Vec<(SDist, SDist)>,
}

/// Version 3: signed distances (a v2 checkpoint is not read; the job starts fresh).
const MAGIC: &[u8] = b"BPKC3\n";
/// Bytes per signed distance: a sign byte and 32 bytes of magnitude.
const SD_BYTES: usize = 33;

fn put_sd(out: &mut Vec<u8>, v: &SDist) {
    out.push(u8::from(v.neg));
    out.extend_from_slice(&v.mag.to_be_bytes());
}

fn get_sd(b: &[u8]) -> Option<SDist> {
    let neg = match b[0] {
        0 => false,
        1 => true,
        _ => return None,
    };
    let mag = U256::from_be_bytes(b[1..SD_BYTES].try_into().ok()?);
    if neg && mag.is_zero() {
        return None;
    }
    Some(SDist { neg, mag })
}

fn data_dir() -> PathBuf {
    PathBuf::from("kangaroo")
}

fn checkpoint_path(cfg: &Config) -> PathBuf {
    data_dir().join(format!(
        "{}-{}.checkpoint",
        cfg.target_puzzle, cfg.worker_name
    ))
}

fn journal_path(cfg: &Config) -> PathBuf {
    data_dir().join(format!("{}-{}.journal", cfg.target_puzzle, cfg.worker_name))
}

fn pending_path(cfg: &Config) -> PathBuf {
    data_dir().join(format!("{}-{}.pending", cfg.target_puzzle, cfg.worker_name))
}

/// DPs found but not yet accepted by the pool when the client stopped.
fn save_pending(path: &Path, job_id: &str, dps: &[DpEntry]) {
    if dps.is_empty() {
        let _ = std::fs::remove_file(path);
        return;
    }
    let _ = std::fs::create_dir_all(data_dir());
    let json = serde_json::json!({ "jobId": job_id, "dps": dps });
    // Atomic: a crash while writing must not destroy the previous copy.
    let tmp = path.with_extension("pending.tmp");
    let res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(json.to_string().as_bytes())?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    })();
    if let Err(e) = res {
        log::warn(&format!(
            "Could not save {} unsent DPs: {}",
            dps.len(),
            btcpuzzle_core::errtext::io(&e)
        ));
    }
}

/// Reads the DPs left from the last run of this job. The file stays on disk
/// until the pool has accepted them (see `run_job`), so a second interruption
/// cannot lose them.
fn take_pending(path: &Path, job_id: &str) -> Vec<DpEntry> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        let _ = std::fs::remove_file(path);
        return Vec::new();
    };
    if v["jobId"].as_str() != Some(job_id) {
        // Left by another job, which no longer exists.
        let _ = std::fs::remove_file(path);
        return Vec::new();
    }
    v["dps"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|e| {
                    Some(DpEntry {
                        k: e["k"].as_u64()?,
                        x: e["x"].as_str()?.to_string(),
                        d: e["d"].as_str()?.to_string(),
                        p: e["p"].as_str()?.to_string(),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

fn encode_checkpoint(c: &Checkpoint) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let header = serde_json::json!({
        "jobId": c.job_id, "epoch": c.epoch, "baseIndex": c.base_index, "basePoint": c.base_point
    });
    out.extend_from_slice(header.to_string().as_bytes());
    out.push(b'\n');
    out.extend_from_slice(&(c.kangaroos.len() as u64).to_le_bytes());
    for (d, a) in &c.kangaroos {
        put_sd(&mut out, d);
        put_sd(&mut out, a);
    }
    let sum = Sha256::digest(&out);
    out.extend_from_slice(&sum);
    out
}

fn decode_checkpoint(b: &[u8]) -> Option<Checkpoint> {
    if b.len() < MAGIC.len() + 32 || !b.starts_with(MAGIC) {
        return None;
    }
    let (body, sum) = b.split_at(b.len() - 32);
    if Sha256::digest(body)[..] != *sum {
        return None;
    }
    let rest = &body[MAGIC.len()..];
    let nl = rest.iter().position(|&c| c == b'\n')?;
    let header: serde_json::Value = serde_json::from_slice(&rest[..nl]).ok()?;
    let mut p = &rest[nl + 1..];
    let n = u64::from_le_bytes(p.get(..8)?.try_into().ok()?) as usize;
    p = &p[8..];
    if p.len() != n * 2 * SD_BYTES {
        return None;
    }
    let kangaroos = p
        .chunks(2 * SD_BYTES)
        .map(|c| Some((get_sd(&c[..SD_BYTES])?, get_sd(&c[SD_BYTES..])?)))
        .collect::<Option<Vec<_>>>()?;
    Some(Checkpoint {
        job_id: header["jobId"].as_str()?.to_string(),
        epoch: header["epoch"].as_u64()? as u32,
        base_index: header["baseIndex"].as_u64()?,
        base_point: header["basePoint"].as_str()?.to_string(),
        kangaroos,
    })
}

/// Atomic save: write a temporary file, flush it to disk, keep the previous
/// generation, then rename.
fn save_checkpoint(path: &Path, c: &Checkpoint) -> Result<(), String> {
    std::fs::create_dir_all(data_dir()).map_err(|e| btcpuzzle_core::errtext::io(&e))?;
    let tmp = path.with_extension("tmp");
    let prev = path.with_extension("prev");
    {
        let mut f = std::fs::File::create(&tmp).map_err(|e| btcpuzzle_core::errtext::io(&e))?;
        f.write_all(&encode_checkpoint(c))
            .map_err(|e| btcpuzzle_core::errtext::io(&e))?;
        f.sync_all().map_err(|e| btcpuzzle_core::errtext::io(&e))?;
    }
    if path.exists() {
        let _ = std::fs::rename(path, &prev);
    }
    std::fs::rename(&tmp, path).map_err(|e| btcpuzzle_core::errtext::io(&e))
}

/// The newest valid checkpoint (the previous generation if the newest is damaged).
fn load_checkpoint(path: &Path) -> Option<Checkpoint> {
    for p in [path.to_path_buf(), path.with_extension("prev")] {
        if let Ok(b) = std::fs::read(&p) {
            if let Some(c) = decode_checkpoint(&b) {
                return Some(c);
            }
            log::warn(&format!(
                "Checkpoint {} is damaged; trying the previous one.",
                p.display()
            ));
        }
    }
    None
}

fn drop_checkpoint(path: &Path) {
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(path.with_extension("prev"));
}

// ---------------------------------------------------------------- journal

fn journal_append(path: &Path, job_id: &str, entries: &[DpEntry]) {
    let _ = std::fs::create_dir_all(data_dir());
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let t = now_secs();
        for e in entries {
            let line = serde_json::json!({ "t": t, "job": job_id, "k": e.k, "x": e.x, "d": e.d, "p": e.p });
            let _ = writeln!(f, "{line}");
        }
        let _ = f.sync_data();
    }
}

/// Removes journal lines older than JOURNAL_DAYS.
fn journal_prune(path: &Path) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    let cutoff = now_secs().saturating_sub(JOURNAL_DAYS * 86400);
    let kept: Vec<&str> = text
        .lines()
        .filter(|l| {
            serde_json::from_str::<serde_json::Value>(l)
                .ok()
                .and_then(|v| v["t"].as_u64())
                .unwrap_or(0)
                >= cutoff
        })
        .collect();
    if kept.len() != text.lines().count() {
        let _ = std::fs::write(path, kept.join("\n") + "\n");
    }
}

/// Journal entries of `job_id` recorded at or after `since` (unix seconds).
fn journal_since(path: &Path, job_id: &str, since: u64) -> Vec<DpEntry> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["job"].as_str() == Some(job_id) && v["t"].as_u64().unwrap_or(0) >= since)
        .filter_map(|v| {
            Some(DpEntry {
                k: v["k"].as_u64()?,
                x: v["x"].as_str()?.to_string(),
                d: v["d"].as_str()?.to_string(),
                p: v["p"].as_str()?.to_string(),
            })
        })
        .collect()
}

// --------------------------------------------------------------- the job

enum Outcome {
    /// Ctrl+C.
    Stopped,
    /// Re-read the parameters and start a new job.
    EpochChanged,
    /// The server ended the job (message shown); do not continue.
    Finished(String),
}

fn entry(dp: &FoundDp) -> DpEntry {
    DpEntry {
        k: dp.k as u64,
        x: hex::encode(dp.x.to_be_bytes()),
        d: dp.d.to_hex(),
        p: dp.p.to_hex(),
    }
}

fn batch_id() -> String {
    let mut b = [0u8; 16];
    rand::Rng::fill(&mut rand::thread_rng(), &mut b[..]);
    hex::encode(b)
}

fn describe(e: &ApiError, what: &str) -> String {
    match e.error_code().as_deref() {
        Some("invalid_user_token") => {
            "The pool rejected the miner token (invalid or banned).".into()
        }
        Some("invalid_puzzle") => "This kangaroo puzzle is not active (or was solved).".into(),
        Some("not_eligable") => {
            "This puzzle has an entry fee and your account does not meet its conditions yet.".into()
        }
        Some("too_much_request") => "Too many open kangaroo jobs on this account.".into(),
        _ => format!("Could not get {what}: {e}"),
    }
}

/// Starts or resumes a job and returns it with its kangaroos.
fn open_job(
    ctx: &Context,
    dev: &mut KDevice,
    key: &[u8; 32],
    params: &Params,
) -> Result<(KangarooJob, Affine, Vec<Kangaroo>), String> {
    let ck_path = checkpoint_path(ctx.cfg);
    let mut ck = load_checkpoint(&ck_path).filter(|c| c.epoch == params.epoch);
    let capacity = dev.capacity()? as u64;
    let job = loop {
        let resume = ck.as_ref().map(|c| c.job_id.as_str());
        // A resumed job asks for its saved herd, so that no saved kangaroo is
        // dropped when the device's layout changed (e.g. after an update).
        let wanted = ck
            .as_ref()
            .map_or(capacity, |c| c.kangaroos.len() as u64)
            .min(params.max_kangaroos_per_job)
            .max(1);
        match ctx.api.kangaroo_job(
            ctx.cfg.target_puzzle,
            ctx.security_hash,
            &dev.name(),
            1,
            wanted,
            resume,
        ) {
            Ok(j) => break j,
            Err(e) if e.error_code().as_deref() == Some("job_not_resumable") && ck.is_some() => {
                log::warn("The saved job cannot be resumed; starting a new one.");
                drop_checkpoint(&ck_path);
                ck = None;
            }
            Err(e) => return Err(describe(&e, "a kangaroo job")),
        }
    };
    let msg = base_message(params.puzzle, params.epoch, job.base_index, &job.base_point);
    if !sig::verify(key, &msg, &job.base_signature) {
        return Err(
            "The job's base point is NOT signed by the pool operator. Refusing to work on it."
                .into(),
        );
    }
    if job.epoch != params.epoch {
        return Err("the job belongs to another epoch".into());
    }
    let base = parse_point(&job.base_point)?;
    let granted = job.kangaroos.min(params.max_kangaroos_per_job) as usize;
    let n = dev.usable(granted)?;
    if n == 0 {
        return Err(format!(
            "The pool granted {granted} kangaroos, too few for {}.",
            dev.name()
        ));
    }

    let restored = ck.filter(|c| c.job_id == job.job_id && c.base_point == job.base_point);
    let fresh = |_| fresh_kangaroo(&base, params.start_bits);
    let herd: Vec<Kangaroo> = match restored {
        Some(c) => {
            log::info(&format!(
                "Resuming job {} with {} saved kangaroos.",
                job.job_id,
                c.kangaroos.len()
            ));
            let mut v: Vec<Option<Kangaroo>> = vec![None; n];
            // Recompute the positions on all cores (one scalar multiplication each).
            let per = n.div_ceil(ctx.threads.max(1)).max(1);
            std::thread::scope(|s| {
                for (ci, part) in v.chunks_mut(per).enumerate() {
                    let (c, base) = (&c, &base);
                    s.spawn(move || {
                        for (j, slot) in part.iter_mut().enumerate() {
                            let i = ci * per + j;
                            *slot = c.kangaroos.get(i).and_then(|(d, a)| restore(base, d, a));
                        }
                    });
                }
            });
            v.into_iter()
                .enumerate()
                .map(|(i, k)| k.unwrap_or_else(|| fresh(i)))
                .collect()
        }
        // A new herd: one scalar multiplication per kangaroo, on all cores (on
        // one core a 5.4 M herd took about four minutes before the GPU started).
        None => {
            let all: Vec<usize> = (0..n).collect();
            crate::kangaroo_engine::reseed_many(&all, ctx.threads, || {
                fresh_kangaroo(&base, params.start_bits)
            })
            .into_iter()
            .map(|(_, k)| k)
            .collect()
        }
    };
    Ok((job, base, herd))
}

/// Checks DPs on all CPU cores; returns (good, bad kangaroo indices).
fn self_check(
    dps: Vec<FoundDp>,
    base: &Affine,
    params: &Params,
    table: &JumpTable,
    threads: usize,
) -> (Vec<FoundDp>, Vec<usize>) {
    if dps.is_empty() {
        return (dps, Vec::new());
    }
    let audit_cap = 1u64 << (params.audit_bits + 8).min(40);
    let per = dps.len().div_ceil(threads.max(1)).max(1);
    let good: Mutex<Vec<FoundDp>> = Mutex::new(Vec::new());
    let bad: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for part in dps.chunks(per) {
            let (good, bad) = (&good, &bad);
            s.spawn(move || {
                for f in part {
                    // A DP that fails here would fail on the server too (flaky
                    // hardware): never send it.
                    if verify_dp(base, &f.d, &f.x, params)
                        && verify_audit(base, &f.p, &f.d, &f.x, params, table, audit_cap)
                    {
                        good.lock().unwrap().push(f.clone());
                    } else {
                        bad.lock().unwrap().push(f.k);
                    }
                }
            });
        }
    });
    (good.into_inner().unwrap(), bad.into_inner().unwrap())
}

#[allow(clippy::too_many_arguments)]
fn run_job(
    ctx: &Context,
    params: &Params,
    table: &JumpTable,
    job: &KangarooJob,
    base: &Affine,
    engine: &mut dyn KangarooEngine,
) -> Result<Outcome, String> {
    let n = engine.len();
    let ck_path = checkpoint_path(ctx.cfg);
    let journal = journal_path(ctx.cfg);
    let interval = Duration::from_secs(job.submit_interval_seconds.clamp(10, 1800));

    let pending = pending_path(ctx.cfg);
    // DPs left over from the last run of this job are sent first.
    let mut queue: Vec<DpEntry> = take_pending(&pending, &job.job_id);
    // Restored DPs not yet accepted: the pending file is rewritten as they are.
    let mut restored: Vec<DpEntry> = queue.clone();
    if !queue.is_empty() {
        log::info(&format!(
            "{} DPs saved at the last stop will be sent now.",
            queue.len()
        ));
    }
    // After resuming from a checkpoint the walk repeats a few minutes of work
    // and meets DPs that the pool already has: skip those (no credit is lost,
    // and the pool would otherwise report the kangaroos as dead).
    let mut already_sent: std::collections::HashSet<String> =
        journal_since(&journal, &job.job_id, 0)
            .into_iter()
            .map(|e| e.x)
            .collect();
    let mut replay: Vec<DpEntry> = Vec::new();
    let mut in_flight: Option<DpBatch> = None;
    let mut submitting: Option<std::sync::mpsc::Receiver<Result<DpResponse, ApiError>>> = None;
    let (mut steps_total, mut steps_reported) = (0u64, 0u64);
    let (mut sent, mut accepted_total, mut bad_total) = (0u64, 0u64, 0u64);
    let mut last_submit = Instant::now() - interval; // ping at once
    let mut last_ck = Instant::now();
    let t0 = Instant::now();
    let mut speed = 0f64;

    let snapshot = |engine: &mut dyn KangarooEngine| -> Result<Checkpoint, String> {
        Ok(Checkpoint {
            job_id: job.job_id.clone(),
            epoch: params.epoch,
            base_index: job.base_index,
            base_point: job.base_point.clone(),
            kangaroos: engine.snapshot()?,
        })
    };
    let save = |engine: &mut dyn KangarooEngine| match snapshot(engine)
        .and_then(|c| save_checkpoint(&ck_path, &c))
    {
        Ok(()) => true,
        Err(e) => {
            log::warn(&format!("Could not save the checkpoint: {e}"));
            false
        }
    };

    log::info(&format!(
        "Kangaroo job {} on {}: {n} kangaroos, DP {} bits, submitting every {} s.",
        job.job_id,
        engine.name(),
        params.dp_bits,
        interval.as_secs()
    ));

    loop {
        if ctx.stop.load(Ordering::Relaxed) {
            // Docker and most process managers allow about 10 s after SIGTERM:
            // checkpoint first, then the DPs, each step bounded in time.
            save(engine);
            if let Some(rx) = submitting.take() {
                if let Ok(Ok(_)) = rx.recv_timeout(Duration::from_secs(3)) {
                    if let Some(b) = in_flight.take() {
                        if !b.replay {
                            journal_append(&journal, &job.job_id, &b.dps);
                        }
                    }
                }
                // Otherwise the batch is kept below; if the pool did get it, the
                // re-send counts as duplicates.
            }
            let mut rest: Vec<DpEntry> = in_flight.take().map(|b| b.dps).unwrap_or_default();
            rest.append(&mut queue);
            // On disk before the last submission, in case it is cut short.
            save_pending(&pending, &job.job_id, &rest);
            if !rest.is_empty() {
                let batch = DpBatch {
                    batch_id: batch_id(),
                    epoch: params.epoch,
                    steps: (steps_total - steps_reported).to_string(),
                    dps: rest.iter().take(job.max_batch).cloned().collect(),
                    replay: false,
                };
                let (tx, rx) = std::sync::mpsc::channel();
                let (api, puzzle, job_id) = (ctx.api.clone(), params.puzzle, job.job_id.clone());
                let b = batch.clone();
                std::thread::spawn(move || {
                    let _ = tx.send(api.kangaroo_submit(puzzle, &job_id, &b).is_ok());
                });
                if let Ok(true) = rx.recv_timeout(Duration::from_secs(3)) {
                    journal_append(&journal, &job.job_id, &batch.dps);
                    rest.drain(..batch.dps.len());
                    save_pending(&pending, &job.job_id, &rest);
                }
            }
            if !rest.is_empty() {
                log::info(&format!(
                    "{} DPs not sent yet: saved, they are sent at the next start.",
                    rest.len()
                ));
            }
            return Ok(Outcome::Stopped);
        }
        let r0 = Instant::now();
        let (events, steps) = engine.run(ROUND, ctx.stop)?;
        let inst = steps as f64 / r0.elapsed().as_secs_f64().max(1e-3);
        speed = if speed == 0.0 {
            inst
        } else {
            speed * 0.7 + inst * 0.3
        };
        steps_total += steps;

        let mut dps = Vec::new();
        let mut reseed = Vec::new();
        for ev in events {
            match ev {
                Event::Dp(f) => dps.push(f),
                Event::Exhausted(k) => reseed.push(k),
            }
        }
        let (good, bad) = self_check(dps, base, params, table, ctx.threads);
        if !bad.is_empty() {
            bad_total += bad.len() as u64;
            log::warn(&format!(
                "{} DPs failed the self-check and were dropped ({} so far). Your hardware may be unstable (overclock, heat).",
                bad.len(),
                bad_total
            ));
        }
        reseed.extend(bad);
        let fresh = crate::kangaroo_engine::reseed_many(&reseed, ctx.threads, || {
            fresh_kangaroo(base, params.start_bits)
        });
        engine.set_many(&fresh)?;
        for e in good.iter().map(entry) {
            if !already_sent.remove(&e.x) {
                queue.push(e);
            }
        }

        // Submit (this is also the ping), on a background thread so that the
        // walk goes on and a stop is never held up by a slow request.
        let mut result = None;
        if let Some(rx) = &submitting {
            match rx.try_recv() {
                Ok(r) => result = Some(r),
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    result = Some(Err(ApiError::Transport("submission thread ended".into())))
                }
            }
        }
        if let Some(res) = result {
            submitting = None;
            let batch = in_flight.as_ref().unwrap();
            match res {
                Ok(resp) => {
                    if !batch.replay {
                        journal_append(&journal, &job.job_id, &batch.dps);
                        if !restored.is_empty() {
                            let before = restored.len();
                            restored.retain(|r| !batch.dps.iter().any(|d| d.x == r.x));
                            if restored.len() != before {
                                save_pending(&pending, &job.job_id, &restored);
                            }
                        }
                    }
                    sent += batch.dps.len() as u64;
                    accepted_total = resp.job_accepted_total.max(accepted_total);
                    in_flight = None;
                    let dead: Vec<usize> = resp.dead.iter().map(|&k| k as usize).collect();
                    let fresh = crate::kangaroo_engine::reseed_many(&dead, ctx.threads, || {
                        fresh_kangaroo(base, params.start_bits)
                    });
                    engine.set_many(&fresh)?;
                    if let Some(out) = handle_response(ctx, &resp, &journal, job, &mut replay) {
                        if matches!(out, Outcome::Stopped) {
                            save(engine);
                        } else {
                            drop_checkpoint(&ck_path);
                        }
                        return Ok(out);
                    }
                }
                Err(e) => {
                    match e.error_code().as_deref() {
                        Some("invalid_user_token") => {
                            save(engine);
                            return Err(describe(&e, "the submission"));
                        }
                        Some("job_not_found") => {
                            // The pool no longer knows this job: start a new one.
                            log::warn(
                                "The pool does not know this job any more; starting a new job.",
                            );
                            drop_checkpoint(&ck_path);
                            return Ok(Outcome::EpochChanged);
                        }
                        _ => {}
                    }
                    log::warn(&format!(
                        "Submitting {} DPs failed ({e}); the same batch is retried at the next interval.",
                        batch.dps.len()
                    ));
                }
            }
        }
        if submitting.is_none()
            && (last_submit.elapsed() >= interval || queue.len() >= job.max_batch)
        {
            if in_flight.is_none() {
                let (is_replay, src) = if !replay.is_empty() {
                    (true, &mut replay)
                } else {
                    (false, &mut queue)
                };
                let take = src.len().min(job.max_batch);
                in_flight = Some(DpBatch {
                    batch_id: batch_id(),
                    epoch: params.epoch,
                    steps: (steps_total - steps_reported).to_string(),
                    dps: src.drain(..take).collect(),
                    replay: is_replay,
                });
                steps_reported = steps_total;
            }
            last_submit = Instant::now();
            let (tx, rx) = std::sync::mpsc::channel();
            let (api, puzzle, job_id) = (ctx.api.clone(), params.puzzle, job.job_id.clone());
            let batch = in_flight.as_ref().unwrap().clone();
            std::thread::spawn(move || {
                let _ = tx.send(api.kangaroo_submit(puzzle, &job_id, &batch));
            });
            submitting = Some(rx);
        }

        if last_ck.elapsed() >= CHECKPOINT_EVERY && save(engine) {
            last_ck = Instant::now();
        }

        ctx.board.work(
            ctx.slot,
            Work {
                job: job.job_id[..job.job_id.len().min(8)].to_string(),
                progress: None,
                speed,
                eta: None,
                done: steps_total as f64,
                elapsed: t0.elapsed().as_secs_f64(),
                detail: format!(
                    "DPs sent {sent} · accepted {accepted_total} · queued {}",
                    queue.len()
                ),
            },
        );
    }
}

/// Applies the status part of a server answer. Returns an outcome when the job must end.
fn handle_response(
    ctx: &Context,
    resp: &DpResponse,
    journal: &Path,
    job: &KangarooJob,
    replay: &mut Vec<DpEntry>,
) -> Option<Outcome> {
    if resp.invalid > 0 {
        log::warn(&format!(
            "The pool rejected {} DPs as invalid.",
            resp.invalid
        ));
    }
    if let Some(since) = &resp.replay_since {
        if let Ok(t) = humantime::parse_rfc3339(since) {
            let secs = t
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let entries = journal_since(journal, &job.job_id, secs);
            log::info(&format!(
                "The pool asked to re-send DPs since {since}: {} found in the journal.",
                entries.len()
            ));
            replay.extend(entries);
        }
    }
    let msg = resp.message.clone().unwrap_or_default();
    match resp.status.as_str() {
        "continue" => None,
        "epoch_changed" => {
            log::info("The pool started a new epoch; reloading the parameters.");
            Some(Outcome::EpochChanged)
        }
        "solved" => Some(Outcome::Finished(format!(
            "Puzzle {} was solved by the pool. {msg}",
            ctx.cfg.target_puzzle
        ))),
        "stop" => Some(Outcome::Finished(format!(
            "The pool stopped this job: {msg}"
        ))),
        other => {
            log::warn(&format!(
                "Unknown status '{other}' from the pool; continuing."
            ));
            None
        }
    }
}

pub fn run(ctx: &Context, dev: &mut KDevice) -> Result<(), String> {
    let key = operator_key()?;
    log::info(&format!(
        "Kangaroo mode on {}. Btcpuzzle.info key fingerprint: {} (compare it with the one published on btcpuzzle.info).",
        dev.name(),
        sig::fingerprint(&key)
    ));
    log::info(
        "Kangaroo puzzles are a shared pool: 5% operator fee, 5% for the two finders, 90% split by work. \
         The pool computes the key; it never reaches this computer.",
    );
    journal_prune(&journal_path(ctx.cfg));
    while !ctx.stop.load(Ordering::Relaxed) {
        ctx.board.status(ctx.slot, "loading the pool parameters");
        let (params, table) = load_params(ctx, &key)?;
        ctx.board.status(ctx.slot, "opening a job");
        let (job, base, herd) = open_job(ctx, dev, &key, &params)?;
        ctx.board.status(ctx.slot, "preparing the kangaroos");
        let mut engine = dev.engine(herd, &params, &table)?;
        let outcome = run_job(ctx, &params, &table, &job, &base, engine.as_mut());
        ctx.board.finish(ctx.slot, outcome.is_ok(), "stopped");
        match outcome? {
            Outcome::Stopped => break,
            Outcome::EpochChanged => continue,
            Outcome::Finished(msg) => {
                log::info(&msg);
                break;
            }
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_operator_key_is_valid() {
        let v = hex::decode(OFFICIAL_OPERATOR_KEY.trim()).unwrap();
        assert_eq!(v.len(), 32);
    }

    #[test]
    fn checkpoint_roundtrip_and_damage() {
        let c = Checkpoint {
            job_id: "job1".into(),
            epoch: 3,
            base_index: 42,
            base_point: "02ab".into(),
            kangaroos: vec![
                (
                    SDist::positive(U256::from_u128(5)),
                    SDist {
                        neg: true,
                        mag: U256::from_u128(2),
                    },
                ),
                (
                    SDist {
                        neg: true,
                        mag: U256::from_u128(9),
                    },
                    SDist::ZERO,
                ),
            ],
        };
        let b = encode_checkpoint(&c);
        let d = decode_checkpoint(&b).unwrap();
        assert_eq!(d.job_id, "job1");
        assert_eq!(d.epoch, 3);
        assert_eq!(d.kangaroos, c.kangaroos);
        let mut broken = b.clone();
        let mid = broken.len() / 2;
        broken[mid] ^= 1;
        assert!(decode_checkpoint(&broken).is_none());
    }
}
