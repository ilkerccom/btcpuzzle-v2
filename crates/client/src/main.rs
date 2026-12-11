//! btcpuzzle.info pool client v2.

mod api;
mod config;
mod crypto;
mod cuda;
mod devices;
mod engine;
mod gpu;
mod kangaroo_engine;
mod kangaroo_mode;
#[allow(dead_code)]
mod kangaroo_test;
mod log;
mod notify;
mod opencl;
mod range_mode;
mod ui;
mod wizard;

use btcpuzzle_core::address::encode_p2pkh;
use btcpuzzle_core::scan::{KeyRange, Targets};
use btcpuzzle_core::secp::mul_g;
use btcpuzzle_core::U256;
use clap::{Args, Parser, Subcommand};
use config::{Config, GpuMode};
use engine::{CpuSearcher, MultiSearcher, Searcher};
use std::collections::HashMap;
use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Set by official release builds; empty for self-built binaries.
const BUILD_HASH: &str = match option_env!("BTCPUZZLE_BUILD_HASH") {
    Some(h) => h,
    None => "",
};

#[derive(Parser)]
#[command(
    name = "btcpuzzle",
    version,
    about = "Official pool client for btcpuzzle.info"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    opts: RunOpts,
}

#[derive(Args, Clone)]
struct RunOpts {
    /// Configuration file
    #[arg(long, default_value = "pool.conf", global = true)]
    config: PathBuf,
    /// Puzzle number (overrides target_puzzle)
    #[arg(long)]
    puzzle: Option<u32>,
    /// Miner token (overrides user_token)
    #[arg(long)]
    token: Option<String>,
    /// Worker name (overrides worker_name)
    #[arg(long)]
    worker: Option<String>,
    /// CPU threads for the CPU backend (0 = all)
    #[arg(long, global = true)]
    threads: Option<usize>,
    /// Backend: auto, opencl, cuda or cpu
    #[arg(long, global = true)]
    backend: Option<String>,
    /// Devices to use: all, or numbers from `btcpuzzle devices` (e.g. 1 or 0,2)
    #[arg(long, alias = "gpu-index", global = true)]
    devices: Option<String>,
    /// separate: every device scans its own range; shared: all devices scan one range
    #[arg(long, global = true)]
    gpu_mode: Option<String>,
    /// Limit the ranges you get, e.g. 2D or 3400000:38FFFFF
    #[arg(long)]
    custom_range: Option<String>,
    /// API base URL
    #[arg(long)]
    api_url: Option<String>,
    /// Plain output: no live panel, no colors (also BTCPUZZLE_PLAIN=1)
    #[arg(
        long,
        env = "BTCPUZZLE_PLAIN",
        global = true,
        value_parser = clap::builder::FalseyValueParser::new()
    )]
    plain: bool,
    // Targets of the v1 command-line flags (see `translate_v1_args`).
    #[arg(long, hide = true)]
    api_share_url: Option<String>,
    #[arg(long, hide = true)]
    telegram_token: Option<String>,
    #[arg(long, hide = true)]
    telegram_chat_id: Option<String>,
    #[arg(long, hide = true)]
    public_key: Option<String>,
    #[arg(long, hide = true)]
    save_key: Option<String>,
}

/// Rewrites the v1 client's single-dash flags (`-puzzle 71 -token T -worker W
/// -gpuId 0 -pubkey ... -apishare URL -telegramtoken T -telegramchatid C
/// -customrange R -savekey true -gpu -l -g N`) into v2 flags, so old scripts,
/// templates and the v1 `btcpuzzle.sh` keep working.
fn translate_v1_args(args: Vec<std::ffi::OsString>) -> Vec<std::ffi::OsString> {
    let mut out = Vec::with_capacity(args.len());
    let mut it = args.into_iter();
    if let Some(prog) = it.next() {
        out.push(prog);
    }
    while let Some(a) = it.next() {
        let mapped = match a.to_str() {
            Some("-puzzle") => Some("--puzzle"),
            Some("-token") => Some("--token"),
            Some("-worker") => Some("--worker"),
            Some("-gpuId") => Some("--devices"),
            Some("-customrange") => Some("--custom-range"),
            Some("-apishare") => Some("--api-share-url"),
            Some("-telegramtoken") => Some("--telegram-token"),
            Some("-telegramchatid") => Some("--telegram-chat-id"),
            Some("-pubkey") => Some("--public-key"),
            Some("-savekey") => Some("--save-key"),
            // v1: "-gpu" switched GPU mode on (v2 picks devices itself),
            // "-g" set the grid size (v2 sizes its own launches).
            Some("-gpu") => continue,
            Some("-g") => {
                it.next();
                continue;
            }
            Some("-l") => {
                out.push("devices".into());
                continue;
            }
            _ => None,
        };
        match mapped {
            Some(flag) => {
                out.push(flag.into());
                // Values may start with '-' (e.g. a PEM): pass them as `--flag=value`.
                if let Some(v) = it.next() {
                    let last = out.pop().unwrap();
                    let mut joined = last;
                    joined.push("=");
                    joined.push(v);
                    out.push(joined);
                }
            }
            None => out.push(a),
        }
    }
    out
}

#[derive(Subcommand)]
enum Command {
    /// Work on the pool (the default)
    Run,
    /// List the devices this client can use
    Devices,
    /// Measure the search speed of every selected device
    Benchmark {
        /// Duration per device in seconds
        #[arg(long, default_value_t = 15)]
        seconds: u64,
        /// Measure kangaroo steps instead of range keys
        #[arg(long)]
        kangaroo: bool,
        /// Number of addresses searched at once (target + proof addresses)
        #[arg(long, default_value_t = 7)]
        targets: usize,
    },
    /// Check that every selected device finds known keys
    Selftest {
        /// Size of the test range as a power of two
        #[arg(long, default_value_t = 28)]
        bits: u32,
    },
}

fn banner() {
    println!(
        "btcpuzzle.info client v{}  (https://btcpuzzle.info)",
        env!("CARGO_PKG_VERSION")
    );
    if BUILD_HASH.is_empty() {
        println!("Unofficial build (no build hash).");
    }
    if let Some(fp) = kangaroo_mode::operator_fingerprint() {
        println!("Btcpuzzle.info key fingerprint: {fp}");
    }
    println!();
}

fn load_config(opts: &RunOpts) -> Result<Config, String> {
    let mut cfg = match Config::load_file(&opts.config)? {
        Some(c) => c,
        None => {
            let token_given = opts.token.is_some()
                || std::env::var("USERTOKEN")
                    .map(|v| !v.is_empty())
                    .unwrap_or(false);
            if token_given {
                Config::default()
            } else if std::io::stdin().is_terminal() {
                wizard::run(&opts.config)?
            } else {
                return Err(format!(
                    "{} not found. Create it, or pass the token with --token or the USERTOKEN environment variable.",
                    opts.config.display()
                ));
            }
        }
    };
    cfg.apply_env()?;
    apply_opts(&mut cfg, opts)?;
    for w in cfg.finalize()? {
        log::warn(&w);
    }
    Ok(cfg)
}

fn apply_opts(cfg: &mut Config, opts: &RunOpts) -> Result<(), String> {
    if let Some(v) = opts.puzzle {
        cfg.target_puzzle = v;
    }
    if let Some(v) = &opts.token {
        cfg.user_token = v.clone();
    }
    if let Some(v) = &opts.worker {
        cfg.worker_name = v.clone();
    }
    if let Some(v) = opts.threads {
        cfg.cpu_threads = v;
    }
    if let Some(v) = &opts.custom_range {
        cfg.custom_range = v.clone();
    }
    for (key, val) in [
        ("backend", &opts.backend),
        ("devices", &opts.devices),
        ("gpu_mode", &opts.gpu_mode),
        ("api_url", &opts.api_url),
        ("api_share_url", &opts.api_share_url),
        ("telegram_token", &opts.telegram_token),
        ("telegram_chat_id", &opts.telegram_chat_id),
        ("public_key", &opts.public_key),
        ("save_key", &opts.save_key),
    ] {
        if let Some(v) = val {
            cfg.set(key, v)?;
        }
    }
    Ok(())
}

/// Parses `devices` ("all" or "0,2") into indexes; `None` means all.
fn parse_devices(spec: &str) -> Result<Option<Vec<usize>>, String> {
    let s = spec.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("all") {
        return Ok(None);
    }
    let mut v = s
        .split(',')
        .map(|p| {
            p.trim()
                .parse::<usize>()
                .map_err(|_| format!("devices: '{p}' is not a device number"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    v.dedup();
    Ok(Some(v))
}

/// A selected device with its short label (`g0`, `g1`, ... or `cpu`).
struct Selected {
    label: String,
    searcher: Box<dyn Searcher>,
}

/// Opens the devices chosen by `backend` and `devices`.
fn select_devices(
    backend: &str,
    devices: &str,
    cpu_threads: usize,
) -> Result<Vec<Selected>, String> {
    let wanted = parse_devices(devices)?;
    if backend == "cpu" {
        return Ok(vec![Selected {
            label: "cpu".into(),
            searcher: Box::new(CpuSearcher::new(cpu_threads)),
        }]);
    }
    if !matches!(backend, "auto" | "cuda" | "opencl") {
        return Err(format!(
            "Unknown backend '{backend}' (use auto, cuda, opencl or cpu)."
        ));
    }
    let list = devices::list(backend);
    if list.is_empty() {
        return match backend {
            "auto" => {
                log::info("No GPU found; using the CPU.");
                Ok(vec![Selected {
                    label: "cpu".into(),
                    searcher: Box::new(CpuSearcher::new(cpu_threads)),
                }])
            }
            "cuda" if !cuda::built_in() => {
                Err("This build has no CUDA backend; use auto or opencl.".into())
            }
            "cuda" => Err("No CUDA GPU found. Is the NVIDIA driver installed?".into()),
            _ => Err("No OpenCL GPU found. Install the GPU driver, or use backend=cpu.".into()),
        };
    }
    let chosen: Vec<&devices::Entry> = match &wanted {
        // "all": every dedicated GPU; integrated ones only if there is nothing else.
        None => {
            let discrete: Vec<_> = list.iter().filter(|d| !d.integrated()).collect();
            if discrete.is_empty() {
                list.iter().collect()
            } else {
                discrete
            }
        }
        Some(ix) => ix
            .iter()
            .map(|i| {
                list.get(*i)
                    .ok_or_else(|| format!("There is no device {i}; see `btcpuzzle devices`."))
            })
            .collect::<Result<_, _>>()?,
    };
    let mut out = Vec::new();
    for d in chosen {
        match devices::open(d) {
            Ok(s) => out.push(Selected {
                label: format!("g{}", d.index),
                searcher: s,
            }),
            Err(e) => log::error(&format!(
                "Device {} ({}) cannot be used: {e}",
                d.index,
                d.name()
            )),
        }
    }
    if out.is_empty() {
        return Err("None of the selected GPUs could be initialised.".into());
    }
    Ok(out)
}

fn selected_from_opts(opts: &RunOpts) -> Result<Vec<Selected>, String> {
    select_devices(
        opts.backend.as_deref().unwrap_or("auto"),
        opts.devices.as_deref().unwrap_or("all"),
        opts.threads.unwrap_or(0),
    )
}

/// `base` + `suffix`, shortened to the 16-character worker-name limit.
fn worker_name(base: &str, suffix: &str) -> String {
    let keep = 16usize.saturating_sub(suffix.len());
    format!("{}{suffix}", &base[..base.len().min(keep)])
}

/// One pool worker: a searcher with its own name.
struct Worker {
    label: String,
    cfg: Config,
    searcher: Box<dyn Searcher>,
}

fn run(opts: &RunOpts) -> Result<(), String> {
    let cfg = load_config(opts)?;
    let security_hash = cfg.security_hash(BUILD_HASH);

    let probe = api::Api::new(&cfg.api_url, &cfg.user_token, &cfg.worker_name);
    // The puzzle's mode decides the whole run, so a network hiccup here must
    // not silently pick range mode for a kangaroo puzzle: retry first.
    let mut kangaroo = false;
    let mut info: Option<api::PuzzleInfo> = None;
    let mut attempt = 0;
    loop {
        attempt += 1;
        match probe.puzzle_info(cfg.target_puzzle) {
            Ok(Some(p)) => {
                kangaroo = p.search_mode.as_deref() == Some("kangaroo");
                log::info(&format!(
                    "Puzzle: {} (target {})",
                    p.name, p.target_wallet_address
                ));
                info = Some(p);
            }
            Ok(None) => log::warn(&format!(
                "Puzzle {} is unknown to the pool.",
                cfg.target_puzzle
            )),
            Err(e) if attempt < 4 => {
                log::warn(&format!(
                    "Could not read the puzzle information ({e}); retrying in 10 s."
                ));
                std::thread::sleep(Duration::from_secs(10));
                continue;
            }
            Err(e) => log::warn(&format!(
                "Could not read the puzzle information ({e}); assuming range mode."
            )),
        }
        break;
    }
    if kangaroo {
        return run_kangaroo(&cfg, &security_hash, info.as_ref());
    }
    let encryptor = if cfg.public_key.trim().is_empty() {
        None
    } else {
        let enc = crypto::Encryptor::from_pem(&cfg.public_key)?;
        enc.encrypt("btcpuzzle.info encryption test")?;
        log::ok("RSA public key loaded: found keys will be encrypted (untrusted computer mode).");
        for w in enc.weaknesses(&cfg.public_key) {
            log::warn(&format!("WEAK RSA KEY: {w}"));
        }
        Some(enc)
    };
    if cfg.telegram_share {
        log::ok("Telegram notifications enabled.");
    }
    if cfg.api_share {
        log::ok(&format!("API share enabled: {}", cfg.api_share_url));
    }

    // Devices -> workers.
    let selected = select_devices(&cfg.backend, &cfg.devices, cfg.cpu_threads)?;
    let mut workers: Vec<Worker> = Vec::new();
    let single_label = selected
        .first()
        .map(|s| s.label.clone())
        .unwrap_or_default();
    if selected.len() == 1 {
        let s = selected.into_iter().next().unwrap();
        workers.push(Worker {
            label: String::new(),
            cfg: cfg.clone(),
            searcher: s.searcher,
        });
    } else if cfg.gpu_mode == GpuMode::Shared {
        let labels: Vec<String> = selected.iter().map(|s| s.label.clone()).collect();
        log::info(&format!(
            "gpu_mode=shared: devices {} scan one range together.",
            labels.join(", ")
        ));
        let multi = MultiSearcher::new(selected.into_iter().map(|s| s.searcher).collect());
        workers.push(Worker {
            label: String::new(),
            cfg: cfg.clone(),
            searcher: Box::new(multi),
        });
    } else {
        log::info(&format!(
            "gpu_mode=separate: {} devices, each with its own range.",
            selected.len()
        ));
        for s in selected {
            let mut wcfg = cfg.clone();
            wcfg.worker_name = worker_name(&cfg.worker_name, &s.label);
            workers.push(Worker {
                label: s.label,
                cfg: wcfg,
                searcher: s.searcher,
            });
        }
    }
    // Panel labels: the device label, or "all" for a shared group.
    let labels: Vec<String> = workers
        .iter()
        .map(|w| {
            if !w.label.is_empty() {
                w.label.clone()
            } else if w.searcher.device_count() > 1 {
                "all".into()
            } else {
                single_label.clone()
            }
        })
        .collect();
    for w in &workers {
        log::info(&format!(
            "Worker {}: {}",
            w.cfg.worker_name,
            w.searcher.name()
        ));
    }

    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = stop.clone();
        ctrlc::set_handler(move || {
            if stop.swap(true, Ordering::SeqCst) {
                std::process::exit(130);
            }
            log::info("Stopping... (press Ctrl+C again to quit immediately)");
        })
        .map_err(|e| {
            format!(
                "cannot install the Ctrl+C handler: {}",
                btcpuzzle_core::errtext::chain(&e)
            )
        })?;
    }
    stop_after_env(&stop);

    let board = new_board(
        &cfg,
        info.as_ref(),
        false,
        workers
            .iter()
            .zip(&labels)
            .map(|(w, l)| (l.clone(), w.searcher.name()))
            .collect(),
    );
    let all_done = AtomicBool::new(false);
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        s.spawn(|| board.run(&all_done));
        let handles: Vec<_> = workers
            .iter()
            .enumerate()
            .map(|(slot, w)| {
                let (board, stop, errors, encryptor, security_hash) =
                    (&board, &stop, &errors, &encryptor, &security_hash);
                s.spawn(move || {
                    let api = api::Api::new(&w.cfg.api_url, &w.cfg.user_token, &w.cfg.worker_name);
                    let notifier = notify::Notifier::new(&w.cfg, security_hash);
                    notifier.worker_started();
                    let ctx = range_mode::Context {
                        cfg: &w.cfg,
                        api: &api,
                        notifier: &notifier,
                        encryptor: encryptor.as_ref(),
                        searcher: w.searcher.as_ref(),
                        security_hash,
                        stop,
                        board,
                        slot,
                        label: w.label.clone(),
                    };
                    if let Err(e) = range_mode::run(&ctx) {
                        let msg = if w.label.is_empty() {
                            e
                        } else {
                            format!("[{}] {e}", w.label)
                        };
                        log::error(&msg);
                        errors.lock().unwrap().push(msg);
                    }
                    notifier.worker_stopped();
                })
            })
            .collect();
        for h in handles {
            let _ = h.join();
        }
        all_done.store(true, Ordering::Relaxed);
    });
    log::info("Client stopped.");

    let errors = errors.into_inner().unwrap();
    if !errors.is_empty() && errors.len() == workers.len() && !stop.load(Ordering::Relaxed) {
        // Every worker already printed its error.
        return Err(String::new());
    }
    Ok(())
}

/// Devices for kangaroo work, with their labels (same selection rules as range mode).
fn select_kdevices(
    backend: &str,
    devices_spec: &str,
    threads: usize,
) -> Result<Vec<(String, kangaroo_engine::KDevice)>, String> {
    use kangaroo_engine::KDevice;
    let cpu = || KDevice::Cpu {
        name: format!("CPU {}", engine::cpu_model()),
        threads,
    };
    if backend == "cpu" {
        return Ok(vec![("cpu".into(), cpu())]);
    }
    let list = devices::list(backend);
    let chosen: Vec<devices::Entry> = match parse_devices(devices_spec)? {
        None => {
            let discrete: Vec<_> = list.iter().filter(|d| !d.integrated()).cloned().collect();
            if discrete.is_empty() {
                list.clone()
            } else {
                discrete
            }
        }
        Some(ix) => ix
            .iter()
            .map(|i| {
                list.get(*i)
                    .cloned()
                    .ok_or_else(|| format!("There is no device {i}; see `btcpuzzle devices`."))
            })
            .collect::<Result<_, _>>()?,
    };
    let mut out: Vec<(String, KDevice)> = chosen
        .into_iter()
        .map(|e| {
            (
                format!("g{}", e.index),
                KDevice::Gpu {
                    entry: e,
                    ops: None,
                },
            )
        })
        .collect();
    if out.is_empty() {
        if backend != "auto" {
            return Err("No GPU found for this backend.".into());
        }
        log::info("No GPU found; using the CPU.");
        out.push(("cpu".into(), cpu()));
    }
    Ok(out)
}

fn threads_of(opts: &RunOpts) -> usize {
    match opts.threads.unwrap_or(0) {
        0 => std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        n => n,
    }
}
/// Kangaroo puzzles (searchMode = "kangaroo"). Every selected device is its
/// own worker with its own job (kangaroo jobs are per device by design).
fn run_kangaroo(
    cfg: &Config,
    security_hash: &str,
    info: Option<&api::PuzzleInfo>,
) -> Result<(), String> {
    let threads = if cfg.cpu_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        cfg.cpu_threads
    };
    let kdevs = select_kdevices(&cfg.backend, &cfg.devices, threads)?;

    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = stop.clone();
        ctrlc::set_handler(move || {
            if stop.swap(true, Ordering::SeqCst) {
                std::process::exit(130);
            }
            log::info("Saving progress and stopping... (press Ctrl+C again to quit immediately)");
        })
        .map_err(|e| {
            format!(
                "cannot install the Ctrl+C handler: {}",
                btcpuzzle_core::errtext::chain(&e)
            )
        })?;
    }
    stop_after_env(&stop);

    let single = kdevs.len() == 1;
    let board = new_board(
        cfg,
        info,
        true,
        kdevs.iter().map(|(l, d)| (l.clone(), d.name())).collect(),
    );
    let done = AtomicBool::new(false);
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        s.spawn(|| board.run(&done));
        let handles: Vec<_> = kdevs
            .into_iter()
            .enumerate()
            .map(|(slot, (label, mut dev))| {
                let (board, stop, errors) = (&board, &stop, &errors);
                let mut wcfg = cfg.clone();
                if !single {
                    wcfg.worker_name = worker_name(&cfg.worker_name, &label);
                }
                s.spawn(move || {
                    let api = api::Api::new(&wcfg.api_url, &wcfg.user_token, &wcfg.worker_name);
                    let notifier = notify::Notifier::new(&wcfg, security_hash);
                    notifier.worker_started();
                    let ctx = kangaroo_mode::Context {
                        cfg: &wcfg,
                        api: &api,
                        security_hash,
                        stop,
                        board,
                        slot,
                        threads,
                    };
                    if let Err(e) = kangaroo_mode::run(&ctx, &mut dev) {
                        let msg = if single { e } else { format!("[{label}] {e}") };
                        log::error(&msg);
                        errors.lock().unwrap().push(msg);
                    }
                    notifier.worker_stopped();
                })
            })
            .collect();
        for h in handles {
            let _ = h.join();
        }
        done.store(true, Ordering::Relaxed);
    });
    log::info("Client stopped.");
    let errors = errors.into_inner().unwrap();
    if !errors.is_empty() && !stop.load(Ordering::Relaxed) {
        return Err(String::new());
    }
    Ok(())
}
fn new_board(
    cfg: &Config,
    info: Option<&api::PuzzleInfo>,
    kangaroo: bool,
    devices: Vec<(String, String)>,
) -> ui::Board {
    let note = match info {
        Some(p) if p.reward > 0.0 => format!("reward {} BTC", p.reward),
        _ => String::new(),
    };
    let target = info
        .map(|p| p.target_wallet_address.clone())
        .unwrap_or_default();
    ui::Board::new(
        cfg.target_puzzle,
        note,
        target,
        &cfg.worker_name,
        kangaroo,
        devices,
    )
}

/// Testing aid: BTCPUZZLE_STOP_AFTER=<seconds> acts like Ctrl+C after that time.
fn stop_after_env(stop: &Arc<AtomicBool>) {
    if let Some(secs) = std::env::var("BTCPUZZLE_STOP_AFTER")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
    {
        let stop = stop.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(secs));
            log::info("BTCPUZZLE_STOP_AFTER reached: stopping as if Ctrl+C was pressed.");
            stop.store(true, Ordering::SeqCst);
        });
    }
}
fn devices(opts: &RunOpts) {
    let cpu = CpuSearcher::new(opts.threads.unwrap_or(0));
    println!("CPU backend:");
    println!("  {} ({} threads)", engine::cpu_model(), cpu.threads());
    let backend = opts.backend.as_deref().unwrap_or("auto");
    let backend = if backend == "cpu" { "auto" } else { backend };
    println!("\nGPUs (backend={backend}; use the number with devices= in pool.conf, or --devices / --gpu-index):");
    let list = devices::list(backend);
    if list.is_empty() {
        println!("  none found (is the GPU driver installed?)");
    }
    for d in &list {
        println!(
            "  {}  {:<28} {:<7} {}{}",
            d.index,
            d.name(),
            d.backend(),
            d.describe(),
            if d.integrated() {
                "  [integrated: used only when chosen by number or when it is the only GPU]"
            } else {
                ""
            }
        );
    }
    // macOS has no CUDA (and no NVIDIA drivers): nothing to explain there.
    if !cuda::built_in() && !cfg!(target_os = "macos") {
        println!("\nThis build has no CUDA backend; NVIDIA cards run through OpenCL.");
    }
}

fn bench_one(s: &dyn Searcher, label: &str, seconds: u64, ntargets: usize) -> f64 {
    // A random place inside the puzzle 71 range, with impossible targets.
    let start = U256::from_hex("5a3f0c9d1e00000000").unwrap();
    let range = KeyRange {
        start,
        count: u64::MAX as u128,
    };
    // Random hashes that will never match, like target + proof addresses.
    let fake: Vec<[u8; 20]> = (0..ntargets.max(1))
        .map(|i| {
            let mut h = [0u8; 20];
            h[0] = i as u8;
            h[1..9].copy_from_slice(&rand::random::<u64>().to_le_bytes());
            h
        })
        .collect();
    let targets = Targets::new(&fake);
    let stop = AtomicBool::new(false);
    let progress = AtomicU64::new(0);
    let t0 = Instant::now();
    std::thread::scope(|sc| {
        sc.spawn(|| s.scan(&range, &targets, &stop, &progress, &|_| {}));
        while t0.elapsed() < Duration::from_secs(seconds) {
            std::thread::sleep(Duration::from_millis(500));
            let sp = progress.load(Ordering::Relaxed) as f64 / t0.elapsed().as_secs_f64();
            log::status(&format!(
                "  {label:<5} {}  {}",
                s.name(),
                log::format_speed(sp)
            ));
        }
        stop.store(true, Ordering::Relaxed);
    });
    let sp = progress.load(Ordering::Relaxed) as f64 / t0.elapsed().as_secs_f64();
    log::status(&format!(
        "  {label:<5} {}  {}",
        s.name(),
        log::format_speed(sp)
    ));
    log::end_status();
    sp
}

fn benchmark(opts: &RunOpts, seconds: u64, ntargets: usize) -> Result<(), String> {
    let selected = selected_from_opts(opts)?;
    println!("Benchmark, {seconds} s per device:");
    let mut total = 0.0;
    for s in &selected {
        total += bench_one(s.searcher.as_ref(), &s.label, seconds, ntargets);
    }
    if selected.len() > 1 {
        println!("  Sum of devices: {}", log::format_speed(total));
        let multi = MultiSearcher::new(selected.into_iter().map(|s| s.searcher).collect());
        bench_one(&multi, "all", seconds, ntargets);
        println!("  (the 'all' line is gpu_mode=shared: every device on one range)");
    }
    Ok(())
}

/// Simulates a pool range around the known key of puzzle 38, with six proof
/// keys, and checks that every key is found and the proof hash is right.
fn selftest_one(s: &dyn Searcher, label: &str, bits: u32) -> bool {
    println!("Self-test {label} on {}", s.name());
    let count: u128 = 1 << bits;
    // A range of 2^bits keys that contains the puzzle 38 key 22382facd0.
    let puzzle_key = U256::from_hex("22382facd0").unwrap();
    let start = puzzle_key.sub(&U256::from_u128(rand::random::<u64>() as u128 % count));
    let mut keys = vec![puzzle_key];
    // first and last key of the range (edge cases), then random ones
    keys.push(start);
    keys.push(start.add_u128(count - 1).0);
    for _ in 0..4 {
        let off = rand::random::<u64>() as u128 % count;
        keys.push(start.add_u128(off).0);
    }
    let hashes: Vec<[u8; 20]> = keys
        .iter()
        .map(|k| mul_g(k).unwrap().hash160_compressed())
        .collect();
    if encode_p2pkh(&hashes[0]) != "1HBtApAFA9B2YZw3G2YKSMCtb3dVnjuNe2" {
        println!("  FAIL puzzle 38 address mismatch: the math is broken on this machine");
        return false;
    }
    let found: Mutex<HashMap<[u8; 20], U256>> = Mutex::new(HashMap::new());
    let stop = AtomicBool::new(false);
    let progress = AtomicU64::new(0);
    let t0 = Instant::now();
    let range = KeyRange { start, count };
    let res = s.scan(&range, &Targets::new(&hashes), &stop, &progress, &|h| {
        found.lock().unwrap().insert(h.hash160, h.key);
    });
    let secs = t0.elapsed().as_secs_f64();
    if let Err(e) = &res {
        println!("  FAIL device error: {e}");
        return false;
    }
    let found = found.into_inner().unwrap();
    let mut ok = res == Ok(true) && progress.load(Ordering::Relaxed) as u128 >= count;
    for (k, h) in keys.iter().zip(&hashes) {
        let good = found.get(h) == Some(k);
        ok &= good;
        println!(
            "  {} {}  {}",
            if good { "OK  " } else { "FAIL" },
            k.to_hex64_upper(),
            encode_p2pkh(h)
        );
    }
    // Odd-sized range: the last key must be found, the key just after it must not.
    let odd = count - 777;
    let last_in = start.add_u128(odd - 1).0;
    let first_out = start.add_u128(odd).0;
    let edge_hashes: Vec<[u8; 20]> = [last_in, first_out]
        .iter()
        .map(|k| mul_g(k).unwrap().hash160_compressed())
        .collect();
    let edge_hits: Mutex<Vec<U256>> = Mutex::new(Vec::new());
    let p2 = AtomicU64::new(0);
    let r2 = s.scan(
        &KeyRange { start, count: odd },
        &Targets::new(&edge_hashes),
        &stop,
        &p2,
        &|h| edge_hits.lock().unwrap().push(h.key),
    );
    let edge_ok = r2 == Ok(true) && *edge_hits.lock().unwrap() == vec![last_in];
    println!(
        "  {} range end handling (odd size {odd})",
        if edge_ok { "OK  " } else { "FAIL" }
    );
    ok &= edge_ok;

    println!("  proof hash {}", range_mode::proof_hash(&keys[1..]));
    println!(
        "  {} keys in {:.1} s ({})",
        count,
        secs,
        log::format_speed(count as f64 / secs)
    );
    println!(
        "  {}",
        if ok {
            "passed"
        } else {
            "FAILED: do not use this device for the pool"
        }
    );
    ok
}

fn selftest(opts: &RunOpts, bits: u32) -> Result<(), String> {
    let bits = bits.clamp(16, 36);
    let selected = selected_from_opts(opts)?;
    let mut all_ok = true;
    for s in &selected {
        all_ok &= selftest_one(s.searcher.as_ref(), &s.label, bits);
    }
    if selected.len() > 1 {
        let multi = MultiSearcher::new(selected.into_iter().map(|s| s.searcher).collect());
        all_ok &= selftest_one(&multi, "shared", bits.max(32));
    }
    let kdevs = select_kdevices(
        opts.backend.as_deref().unwrap_or("auto"),
        opts.devices.as_deref().unwrap_or("all"),
        threads_of(opts),
    )?;
    for (label, mut d) in kdevs {
        all_ok &= kangaroo_test::selftest(&label, &mut d);
    }
    if all_ok {
        println!("Self-test passed.");
        Ok(())
    } else {
        Err("Self-test FAILED.".into())
    }
}

fn main() {
    let cli = Cli::parse_from(translate_v1_args(std::env::args_os().collect()));
    ui::init(cli.opts.plain);
    banner();
    let res = match cli.command.unwrap_or(Command::Run) {
        Command::Run => run(&cli.opts),
        Command::Devices => {
            devices(&cli.opts);
            Ok(())
        }
        Command::Benchmark {
            seconds,
            kangaroo: false,
            targets,
        } => benchmark(&cli.opts, seconds, targets),
        Command::Benchmark {
            seconds,
            kangaroo: true,
            ..
        } => {
            println!("Kangaroo benchmark, {seconds} s per device:");
            let devs = select_kdevices(
                cli.opts.backend.as_deref().unwrap_or("auto"),
                cli.opts.devices.as_deref().unwrap_or("all"),
                threads_of(&cli.opts),
            );
            devs.and_then(|devs| {
                for (label, mut d) in devs {
                    kangaroo_test::bench(&label, &mut d, seconds)?;
                }
                Ok(())
            })
        }
        Command::Selftest { bits } => selftest(&cli.opts, bits),
    };
    if let Err(e) = res {
        if !e.is_empty() {
            log::error(&e);
        }
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_names() {
        assert_eq!(worker_name("rig1", "g0"), "rig1g0");
        assert_eq!(worker_name("abcdefghijklmnop", "g12"), "abcdefghijklmg12");
        assert_eq!(worker_name("abcdefghijklmnop", "g12").len(), 16);
    }

    #[test]
    fn device_lists() {
        assert_eq!(parse_devices("all").unwrap(), None);
        assert_eq!(parse_devices("1").unwrap(), Some(vec![1]));
        assert_eq!(parse_devices(" 0, 2 ").unwrap(), Some(vec![0, 2]));
        assert!(parse_devices("x").is_err());
    }

    /// The exact command line the v1 `btcpuzzle.sh` built, plus the documented one.
    #[test]
    fn v1_command_line_still_works() {
        let pem = "-----BEGIN PUBLIC KEY-----|MIGf|-----END PUBLIC KEY-----";
        let argv: Vec<std::ffi::OsString> = [
            "btcpuzzle",
            "-gpu",
            "-gpuId",
            "1",
            "-puzzle",
            "71",
            "-token",
            "T",
            "-apishare",
            "false",
            "-pubkey",
            pem,
            "-telegramtoken",
            "1:a",
            "-telegramchatid",
            "-42",
            "-customrange",
            "2D",
            "-savekey",
            "true",
            "-g",
            "128",
            "-worker",
            "cloud123456_1",
        ]
        .iter()
        .map(Into::into)
        .collect();
        let cli = Cli::try_parse_from(translate_v1_args(argv)).unwrap();
        let o = cli.opts;
        assert_eq!(o.puzzle, Some(71));
        assert_eq!(o.token.as_deref(), Some("T"));
        assert_eq!(o.worker.as_deref(), Some("cloud123456_1"));
        assert_eq!(o.devices.as_deref(), Some("1"));
        assert_eq!(o.custom_range.as_deref(), Some("2D"));
        assert_eq!(o.public_key.as_deref(), Some(pem));
        assert_eq!(o.telegram_chat_id.as_deref(), Some("-42"));
        assert_eq!(o.save_key.as_deref(), Some("true"));

        let mut cfg = Config::default();
        apply_opts(&mut cfg, &o).unwrap();
        assert!(
            cfg.api_share_url.is_empty(),
            "-apishare false means no webhook"
        );
        assert!(cfg
            .public_key
            .starts_with("-----BEGIN PUBLIC KEY-----\nMIGf"));

        // `-l` listed the devices.
        let cli = Cli::try_parse_from(translate_v1_args(vec!["b".into(), "-l".into()])).unwrap();
        assert!(matches!(cli.command, Some(Command::Devices)));
        // v2 flags are untouched.
        let cli = Cli::try_parse_from(translate_v1_args(
            ["b", "--puzzle", "38", "--devices", "0"]
                .iter()
                .map(Into::into)
                .collect(),
        ))
        .unwrap();
        assert_eq!(cli.opts.puzzle, Some(38));
        assert!(!cli.opts.plain);
        let cli = Cli::try_parse_from(["b", "--plain"]).unwrap();
        assert!(cli.opts.plain);
    }
}
