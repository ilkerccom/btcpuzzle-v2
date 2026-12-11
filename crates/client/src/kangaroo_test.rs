//! Kangaroo self-test and benchmark for every device.
//!
//! The self-test runs the device's kangaroo engine and re-checks every DP on
//! the CPU: the point (B + d*G has that x) and the audit (re-walking the
//! pool walk from the previous audit point lands exactly on the DP). The
//! audit replays the GPU's own steps, so any error in the kernel's walk,
//! distances or DP logic shows up. It also checks that kangaroos reaching the
//! distance limit are reported, and that re-seeded kangaroos keep working.
//! On a GPU it also walks the same herd on the GPU and with the CPU reference
//! (`walk` in kangaroo_v3.rs) and requires the same states, DPs and re-seeds
//! bit for bit.

use crate::kangaroo_engine::{CpuEngine, Event, KDevice};
use btcpuzzle_core::kangaroo::{JumpTable, Params};
use btcpuzzle_core::kangaroo_v3::{verify_audit, verify_dp, Kangaroo};
use btcpuzzle_core::secp::{mul_g, Affine};
use btcpuzzle_core::U256;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Jump distances below 2^33 from SHA-256, like a real table. (A structured
/// table such as an arithmetic sequence is full of short cycles.)
fn test_jumps(count: usize) -> Vec<U256> {
    use sha2::{Digest, Sha256};
    (0..count)
        .map(|i| {
            let h: [u8; 32] = Sha256::digest(format!("btcpuzzle-kangaroo-test-jumps|{i}")).into();
            let v = u64::from_le_bytes(h[..8].try_into().unwrap()) & ((1u64 << 33) - 1);
            U256::from_u128(v as u128 + 1)
        })
        .collect()
}

/// Self-test parameters: 256 jumps, small DP and audit spacings so that many DPs are checked in a few seconds.
fn test_params(max_distance_bits: u32) -> Params {
    test_params_m(max_distance_bits, 256)
}

fn test_params_m(max_distance_bits: u32, jump_count: usize) -> Params {
    let jumps = test_jumps(jump_count);
    Params {
        puzzle: 0,
        epoch: 0,
        dp_bits: 10,
        audit_bits: 6,
        start_bits: 44,
        max_distance_bits,
        max_kangaroos_per_job: 1 << 24,
        jumps,
    }
}

fn fresh(base: &Affine, bits: u32) -> Kangaroo {
    fresh_at(base, 0, bits)
}

/// A kangaroo at distance `offset` + a random value below 2^bits.
fn fresh_at(base: &Affine, offset: u128, bits: u32) -> Kangaroo {
    loop {
        let r = (rand::random::<u64>() & ((1u64 << bits) - 1)).max(1) as u128;
        if let Some(k) = Kangaroo::start(base, &U256::from_u128(offset + r)) {
            return k;
        }
    }
}

pub fn selftest(label: &str, dev: &mut KDevice) -> bool {
    println!("Kangaroo self-test {label} on {}", dev.name());
    let mut ok = true;
    if matches!(dev, KDevice::Gpu { .. }) {
        // GPU = CPU, bit for bit. 256 jumps with starts near 0 (the sign of d
        // changes often: borrows through the upper distance words), 32 jumps
        // (many look-aheads, cycles and checkpoints), and starts just below
        // 2^64 with the limit at 2^65 (carries into the upper words).
        ok &= same_as_cpu(dev, "256 jumps, d near 0", test_params_m(45, 256), 0, 20);
        ok &= same_as_cpu(dev, "32 jumps, cycles", test_params_m(45, 32), 0, 40);
        ok &= same_as_cpu(
            dev,
            "256 jumps, carries",
            test_params_m(65, 256),
            u64::MAX as u128 - (1u128 << 42),
            40,
        );
        // More jumps than the CUDA kernel keeps in shared memory (SJT_MAX).
        ok &= same_as_cpu(dev, "1024 jumps", test_params_m(45, 1024), 0, 40);
    }
    // DPs and the distance limit. Case 1: limit 2^45. Case 2: start just below
    // 2^64, limit 2^65: reached only through a carry into the upper words.
    let a = selftest_case(dev, test_params(45), 0);
    let b = selftest_case(dev, test_params(65), u64::MAX as u128 - (1u128 << 42));
    let c = solve_case(dev);
    let ok = ok && a && b && c;
    println!(
        "  {}",
        if ok {
            "passed"
        } else {
            "FAILED: do not use this device for kangaroo work"
        }
    );
    ok
}

fn selftest_case(dev: &mut KDevice, params: Params, offset: u128) -> bool {
    let table = JumpTable::new(&params.jumps).unwrap();
    let base = mul_g(&U256::from_hex("1d3c5b7a9f0e2c4b6a8d").unwrap()).unwrap();
    let n = match dev.usable(8192) {
        Ok(n) if n > 0 => n,
        Ok(_) => {
            println!("  FAIL the device cannot run 8192 kangaroos");
            return false;
        }
        Err(e) => {
            println!("  FAIL {e}");
            return false;
        }
    };
    let start_bits = if offset == 0 { params.start_bits } else { 40 };
    let herd: Vec<Kangaroo> = (0..n)
        .map(|_| fresh_at(&base, offset, start_bits))
        .collect();
    let mut engine = match dev.engine(herd, &params, &table) {
        Ok(e) => e,
        Err(e) => {
            println!("  FAIL {e}");
            return false;
        }
    };
    let stop = AtomicBool::new(false);
    let (mut dps, mut bad, mut exhausted, mut steps) = (0u64, 0u64, 0u64, 0u64);
    let t0 = Instant::now();
    // At least 4 s, longer (up to 30 s) until a kangaroo reaches the limit:
    // slower GPUs (e.g. Apple M2) need more time for the steps that takes.
    while t0.elapsed() < Duration::from_secs(4)
        || (exhausted == 0 && t0.elapsed() < Duration::from_secs(30))
    {
        let (events, s) = match engine.run(Duration::from_millis(500), &stop) {
            Ok(r) => r,
            Err(e) => {
                println!("  FAIL {e}");
                return false;
            }
        };
        steps += s;
        for ev in events {
            match ev {
                Event::Dp(f) => {
                    dps += 1;
                    let ok = verify_dp(&base, &f.d, &f.x, &params)
                        && verify_audit(&base, &f.p, &f.d, &f.x, &params, &table, 1 << 14);
                    if !ok {
                        bad += 1;
                    }
                }
                Event::Exhausted(k) => {
                    exhausted += 1;
                    if engine.set(k, &fresh_at(&base, offset, start_bits)).is_err() {
                        bad += 1;
                    }
                }
            }
        }
    }
    let ok = dps > 100 && bad == 0 && exhausted > 0;
    println!(
        "  {} {dps} DPs checked (point + audit), {bad} wrong, {exhausted} kangaroos re-seeded at the distance limit",
        if bad == 0 && dps > 100 { "OK  " } else { "FAIL" }
    );
    if exhausted == 0 {
        println!("  FAIL no kangaroo reached the distance limit");
    }
    println!(
        "  {n} kangaroos, {} steps, distance limit 2^{}",
        steps, params.max_distance_bits
    );
    ok
}

/// `v mod N` for a signed `v`.
fn scalar_i(v: i128) -> U256 {
    let m = U256::from_u128(v.unsigned_abs());
    if v < 0 {
        btcpuzzle_core::secp::N.sub(&m)
    } else {
        m
    }
}

/// Interval bits, herd size and DP bits of the solve test: (GPU, CPU). The
/// CPU case is smaller so that slow CPUs finish in seconds as well.
const SOLVE_GPU: (u32, usize, u32) = (56, 1 << 16, 12);
const SOLVE_CPU: (u32, usize, u32) = (48, 1 << 13, 10);
/// The log of a solve-test kangaroo's base is `COEF·kw + OFF` (tame 0, wild+
/// 1, wild− −1), the walk adds d.
const SOLVE_COEF: [i128; 3] = [0, 1, -1];

/// End to end: finds a known key with the device's walk, as the pool does.
/// The key k lies in [W, 2W); with c = 3W/2 the walks look for kw = k − c.
/// Tame kangaroos start at s·G, wild ones at ±kw·G + s·G (the walk never sees
/// kw). Two DPs with the same x from different families give kw, which is
/// accepted only if (c + kw)·G is the public key.
fn solve_case(dev: &mut KDevice) -> bool {
    use std::collections::HashMap;
    let (mut bits, mut herd, dp_bits) = if matches!(dev, KDevice::Gpu { .. }) {
        SOLVE_GPU
    } else {
        SOLVE_CPU
    };
    // BTCPUZZLE_KANG_SOLVE=bits,kangaroos: a larger test, e.g. 70,1048576
    // (bits 20 to 100).
    if let Some((b, h)) = std::env::var("BTCPUZZLE_KANG_SOLVE")
        .ok()
        .and_then(|v| {
            v.split_once(',')
                .map(|(b, h)| (b.parse().ok(), h.parse().ok()))
        })
        .and_then(|(b, h)| Some((b?, h?)))
    {
        bits = u32::clamp(b, 20, 100);
        herd = h;
    }
    let w: i128 = 1 << bits;
    let key = w + (rand::random::<u128>() as i128 & (w - 1));
    let c = w + w / 2;
    let kw = key - c;
    let target = mul_g(&U256::from_u128(key as u128)).unwrap();
    let n = match dev.usable(herd) {
        Ok(n) if n > 0 => n,
        Ok(_) => {
            println!("  FAIL the device cannot run the solve test");
            return false;
        }
        Err(e) => {
            println!("  FAIL {e}");
            return false;
        }
    };
    // Jumps uniform in [1, 2·mean], mean = n·√W/4 (as in kangaroo_v3_sim).
    let mean = ((n as u128) << (bits / 2 - 2)).min(1 << 120);
    let mut params = test_params(bits + 4);
    params.dp_bits = dp_bits;
    params.jumps = (0..256)
        .map(|_| U256::from_u128(rand::random::<u128>() % (2 * mean) + 1))
        .collect();
    let table = JumpTable::new(&params.jumps).unwrap();
    // Family and start offset of kangaroo i: tames spread over W, wilds over W/4.
    let fam = |i: usize| (i % 3) as u8;
    let draw = |f: u8| -> (i128, Kangaroo) {
        let half = if f == 0 { w / 2 } else { w / 8 };
        loop {
            let s = (rand::random::<u128>() as i128 & (2 * half - 1)) - half;
            let log = SOLVE_COEF[f as usize] * kw + s - 1;
            if let Some(b) = mul_g(&scalar_i(log)) {
                if let Some(k) = Kangaroo::start(&b, &U256::from_u128(1)) {
                    return (s - 1, k);
                }
            }
        }
    };
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
    let per = n.div_ceil(threads);
    let started: Vec<(i128, Kangaroo)> = std::thread::scope(|sc| {
        let parts: Vec<_> = (0..n)
            .step_by(per)
            .map(|lo| {
                sc.spawn(move || {
                    (lo..(lo + per).min(n))
                        .map(|i| draw(fam(i)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        parts.into_iter().flat_map(|p| p.join().unwrap()).collect()
    });
    let mut off: Vec<i128> = started.iter().map(|s| s.0).collect();
    let herd: Vec<Kangaroo> = started.into_iter().map(|s| s.1).collect();
    let mut engine = match dev.engine(herd, &params, &table) {
        Ok(e) => e,
        Err(e) => {
            println!("  FAIL {e}");
            return false;
        }
    };
    let stop = AtomicBool::new(false);
    // x of each DP -> (family, log offset = OFF + d).
    let mut seen: HashMap<[u64; 4], (u8, i128)> = HashMap::new();
    let (mut steps, mut dps, mut wrong) = (0u64, 0u64, 0u64);
    let mut found = None;
    let t0 = Instant::now();
    while found.is_none() && t0.elapsed() < Duration::from_secs(120) {
        let (events, s) = match engine.run(Duration::from_millis(500), &stop) {
            Ok(r) => r,
            Err(e) => {
                println!("  FAIL {e}");
                return false;
            }
        };
        steps += s;
        for ev in events {
            match ev {
                Event::Dp(f) => {
                    dps += 1;
                    let d = f.d.mag.to_u128().unwrap() as i128;
                    let a = (fam(f.k), off[f.k] + if f.d.neg { -d } else { d });
                    if let Some(&b) = seen.get(&f.x.0) {
                        // Same x: log_a = σ·log_b, so (COEF_a − σ·COEF_b)·kw = σ·L_b − L_a
                        // for σ = 1 or −1. The known kw only checks that one σ fits;
                        // the key comes from the DPs alone.
                        let mut fits = false;
                        for sigma in [1i128, -1] {
                            let coef = SOLVE_COEF[a.0 as usize] - sigma * SOLVE_COEF[b.0 as usize];
                            let rhs = sigma * b.1 - a.1;
                            fits |= coef * kw == rhs;
                            if coef == 0 || rhs % coef != 0 {
                                continue;
                            }
                            let k = c + rhs / coef;
                            if k > 0 && mul_g(&U256::from_u128(k as u128)) == Some(target) {
                                found = Some(k);
                            }
                        }
                        if !fits {
                            wrong += 1;
                        }
                    } else {
                        seen.insert(f.x.0, a);
                    }
                }
                Event::Exhausted(k) => {
                    let (s, kg) = draw(fam(k));
                    off[k] = s;
                    if engine.set(k, &kg).is_err() {
                        println!("  FAIL re-seed");
                        return false;
                    }
                }
            }
        }
    }
    let ratio = steps as f64 / (w as f64).sqrt();
    match found {
        Some(k) if k == key => {
            println!(
                "  OK   key found: 2^{bits} interval, {n} kangaroos, {steps} steps ({ratio:.1}·√W), {dps} DPs"
            );
            if wrong > 0 {
                println!("  FAIL {wrong} DP pairs with the same x do not fit the key");
            }
            wrong == 0
        }
        _ => {
            println!(
                "  FAIL key not found: 2^{bits} interval, {n} kangaroos, {steps} steps ({ratio:.1}·√W), {dps} DPs, {wrong} inconsistent DP pairs"
            );
            false
        }
    }
}

/// One event as comparable text.
fn event_key(e: &Event) -> String {
    match e {
        Event::Dp(f) => format!(
            "dp {} {} {} {}",
            f.k,
            U256(f.x.0).to_hex_trimmed(),
            f.d.to_hex(),
            f.p.to_hex()
        ),
        Event::Exhausted(k) => format!("reseed {k}"),
    }
}

/// Walks one herd on the device and on the CPU reference, exactly the same
/// number of steps, and compares every event and every kangaroo's state.
fn same_as_cpu(
    dev: &mut KDevice,
    label: &str,
    params: Params,
    offset: u128,
    start_bits: u32,
) -> bool {
    let fail = |e: String| {
        println!("  FAIL GPU = CPU ({label}): {e}");
        false
    };
    let table = match JumpTable::new(&params.jumps) {
        Ok(t) => t,
        Err(e) => return fail(e),
    };
    let base = mul_g(&U256::from_hex("1d3c5b7a9f0e2c4b6a8d").unwrap()).unwrap();
    let n = match dev.usable(8192) {
        Ok(n) if n > 0 => n,
        Ok(_) => return fail("the device cannot run 8192 kangaroos".into()),
        Err(e) => return fail(e),
    };
    let herd: Vec<Kangaroo> = (0..n)
        .map(|_| fresh_at(&base, offset, start_bits))
        .collect();
    let mut cpu = match CpuEngine::new("cpu".into(), 1, herd.clone(), &params) {
        Ok(e) => e,
        Err(e) => return fail(e),
    };
    let mut gpu = match dev.engine(herd, &params, &table) {
        Ok(e) => e,
        Err(e) => return fail(e),
    };
    use crate::kangaroo_engine::KangarooEngine;
    let (mut dps, mut reseeds, rounds, steps) = (0usize, 0usize, 4, 500u32);
    for round in 0..rounds {
        let (a, b) = match (cpu.run_steps(steps), gpu.run_steps(steps)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return fail(e),
        };
        let mut ka: Vec<String> = a.iter().map(event_key).collect();
        let mut kb: Vec<String> = b.iter().map(event_key).collect();
        ka.sort();
        kb.sort();
        if ka != kb {
            let first = ka
                .iter()
                .zip(&kb)
                .find(|(x, y)| x != y)
                .map(|(x, y)| format!("CPU {x} / GPU {y}"))
                .unwrap_or_else(|| format!("{} CPU events, {} GPU events", ka.len(), kb.len()));
            return fail(format!("round {round}: events differ: {first}"));
        }
        dps += a.iter().filter(|e| matches!(e, Event::Dp(_))).count();
        reseeds += a
            .iter()
            .filter(|e| matches!(e, Event::Exhausted(_)))
            .count();
        let (sa, sb) = match (cpu.snapshot(), gpu.snapshot()) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return fail(e),
        };
        if let Some(k) = (0..n).find(|&k| sa[k] != sb[k]) {
            return fail(format!(
                "round {round}: kangaroo {k}: CPU d {} p {}, GPU d {} p {}",
                sa[k].0.to_hex(),
                sa[k].1.to_hex(),
                sb[k].0.to_hex(),
                sb[k].1.to_hex()
            ));
        }
    }
    println!(
        "  OK   GPU = CPU ({label}): {n} kangaroos x {} steps, {dps} DPs and {reseeds} re-seeds identical",
        rounds * steps as usize
    );
    true
}

/// Steps per second with the device's full kangaroo capacity.
pub fn bench(label: &str, dev: &mut KDevice, seconds: u64) -> Result<f64, String> {
    // Pool-like parameters: 512 jumps, DP spacing 2^20, audit spacing 2^16.
    let mut params = test_params(200);
    params.jumps = test_jumps(512);
    params.dp_bits = 20;
    params.audit_bits = 16;
    btcpuzzle_core::kangaroo_v3::validate(&params)?;
    let table = JumpTable::new(&params.jumps)?;
    let base = mul_g(&U256::from_hex("1d3c5b7a9f0e2c4b6a8d").unwrap()).unwrap();
    let cap = dev.capacity()?;
    let n = dev.usable(cap)?;
    print!("  {label:<5} {}: preparing {n} kangaroos...", dev.name());
    use std::io::Write;
    std::io::stdout().flush().ok();
    // Start points: one scalar multiplication each, on all cores.
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4);
    let per = n.div_ceil(threads).max(1);
    let mut herd: Vec<Kangaroo> = Vec::with_capacity(n);
    std::thread::scope(|s| {
        let parts: Vec<_> = (0..threads)
            .map(|t| {
                let base = &base;
                s.spawn(move || {
                    (t * per..((t + 1) * per).min(n))
                        .map(|_| fresh(base, 44))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for p in parts {
            herd.extend(p.join().unwrap());
        }
    });
    let mut engine = dev.engine(herd, &params, &table)?;
    let stop = AtomicBool::new(false);
    engine.run(Duration::from_secs(1), &stop)?; // warm-up
    let t0 = Instant::now();
    let mut steps = 0u64;
    while t0.elapsed() < Duration::from_secs(seconds) {
        let (events, s) = engine.run(Duration::from_secs(1), &stop)?;
        steps += s;
        // Kangaroos caught in a cycle are re-seeded, as in pool work.
        let dead: Vec<usize> = events
            .iter()
            .filter_map(|ev| match ev {
                Event::Exhausted(k) => Some(*k),
                _ => None,
            })
            .collect();
        let again = crate::kangaroo_engine::reseed_many(&dead, threads, || fresh(&base, 44));
        engine.set_many(&again)?;
    }
    let sp = steps as f64 / t0.elapsed().as_secs_f64();
    println!(
        "\r  {label:<5} {}: {} kangaroos, {}",
        dev.name(),
        n,
        crate::log::format_speed(sp).replace("key/s", "step/s")
    );
    Ok(sp)
}
