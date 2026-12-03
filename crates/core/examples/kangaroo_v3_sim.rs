//! Phase 1 of docs/kangaroo-tw-v3.md: measures K of the `tw-v3` walk on known-key
//! toy puzzles with the pool model (blinded families, many kangaroos, DPs,
//! collision candidates across walks, offline-style solving). `classic` runs the
//! `tw-v2`-like tame/wild walk without the negation map, as a reference (K ≈ 2).
//!
//! cargo run --release -p btcpuzzle-core --example kangaroo_v3_sim -- bits=40 runs=400 kangaroos=1024
//!
//! Options (key=value): bits, runs, kangaroos, jumps, mean (jump mean as a factor
//! of kangaroos·√W/4), q (target DPs per kangaroo), mix (tame,wild+,wild− weights),
//! tspread / wspread (start spread of tame / wild offsets as a fraction of W),
//! classic=1, seed, threads.

use btcpuzzle_core::field::{batch_invert, Fe};
use btcpuzzle_core::kangaroo::{has_leading_zero_bits, JumpTable};
use btcpuzzle_core::kangaroo_v3::{canon, jump_index, step, undoes};
use btcpuzzle_core::secp::{mul_g, Affine, N};
use btcpuzzle_core::U256;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Debug)]
struct Cfg {
    bits: u32,
    runs: usize,
    kangaroos: usize,
    jumps: usize,
    mean: f64,
    q: f64,
    mix: [f64; 3],
    tspread: f64,
    wspread: f64,
    classic: bool,
    /// Pool jobs: 0 = every kangaroo has its own base (phase 1 model); n = the
    /// kangaroos are split into n jobs, each with one base (family and offset),
    /// and start at that base plus a random d below sspread·W.
    jobs: usize,
    sspread: f64,
    seed: u64,
    threads: usize,
}

impl Cfg {
    fn parse() -> Cfg {
        let mut c = Cfg {
            bits: 40,
            runs: 200,
            kangaroos: 1024,
            jumps: 512,
            mean: 1.0,
            q: 8.0,
            mix: [1.0, 1.0, 1.0],
            tspread: 1.0,
            wspread: 0.25,
            classic: false,
            jobs: 0,
            sspread: 0.0,
            seed: 1,
            threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4),
        };
        for a in std::env::args().skip(1) {
            let (k, v) = a.split_once('=').expect("options are key=value");
            match k {
                "bits" => c.bits = v.parse().unwrap(),
                "runs" => c.runs = v.parse().unwrap(),
                "kangaroos" => c.kangaroos = v.parse().unwrap(),
                "jumps" => c.jumps = v.parse().unwrap(),
                "mean" => c.mean = v.parse().unwrap(),
                "q" => c.q = v.parse().unwrap(),
                "mix" => {
                    let p: Vec<f64> = v.split(',').map(|x| x.parse().unwrap()).collect();
                    c.mix = [p[0], p[1], p[2]];
                }
                "tspread" => c.tspread = v.parse().unwrap(),
                "wspread" => c.wspread = v.parse().unwrap(),
                "classic" => c.classic = v == "1",
                "jobs" => c.jobs = v.parse().unwrap(),
                "sspread" => c.sspread = v.parse().unwrap(),
                "seed" => c.seed = v.parse().unwrap(),
                "threads" => c.threads = v.parse().unwrap(),
                _ => panic!("unknown option {k}"),
            }
        }
        if c.classic {
            c.mix = [1.0, 1.0, 0.0];
        }
        c
    }
}

/// v mod n for a signed integer.
fn scalar(v: i128) -> U256 {
    if v >= 0 {
        U256::from_u128(v as u128)
    } else {
        N.sub(&U256::from_u128(v.unsigned_abs()))
    }
}

#[derive(Default, Clone, Copy)]
struct RunResult {
    steps: u64,
    solved: bool,
    wrong: u32,
    merges: u32,
    loop_reseeds: u32,
    lookaheads: u64,
    dps: u64,
}

/// Coefficient of k_w in a family's base log: tame 0, wild+ 1, wild− −1.
const COEF: [i128; 3] = [0, 1, -1];

struct Herd {
    p: Vec<Affine>,
    e: Vec<i8>,
    d: Vec<i128>,
    s: Vec<i128>,
    fam: Vec<u8>,
    walk: Vec<u32>,
    quiet: Vec<u64>,
    /// Distance at the last audit point (i128::MIN: none yet).
    last: Vec<i128>,
    /// Brent anchor at a cycle checkpoint (i128::MIN: none) and checkpoints passed.
    anchor: Vec<i128>,
    checks: Vec<u32>,
}

#[allow(clippy::too_many_arguments)]
fn seed_kangaroo(
    h: &mut Herd,
    i: usize,
    rng: &mut StdRng,
    cfg: &Cfg,
    w: i128,
    kw: i128,
    next_walk: &mut u32,
    jobs: &[(u8, i128)],
) {
    if !jobs.is_empty() {
        // Pool model: kangaroo i belongs to job i·jobs/n; a re-seed stays in its job.
        let j = i * jobs.len() / h.p.len();
        let (fam, js) = jobs[j];
        let span = ((w as f64) * cfg.sspread).max(1.0) as i128;
        let s = js + rng.gen_range(0..span);
        place(h, i, cfg, kw, fam, s, j as u32);
        return;
    }
    let (fam, s) = draw_base(rng, cfg, w);
    place(h, i, cfg, kw, fam, s, *next_walk);
    *next_walk += 1;
}

/// A family from the mix and an offset from its spread.
fn draw_base(rng: &mut StdRng, cfg: &Cfg, w: i128) -> (u8, i128) {
    let total: f64 = cfg.mix.iter().sum();
    let mut r = rng.gen::<f64>() * total;
    let mut fam = 0u8;
    for (f, wgt) in cfg.mix.iter().enumerate() {
        if r < *wgt {
            fam = f as u8;
            break;
        }
        r -= wgt;
    }
    let spread = if fam == 0 { cfg.tspread } else { cfg.wspread };
    let half = ((w as f64) * spread / 2.0).max(1.0) as i128;
    (fam, rng.gen_range(-half..half))
}

fn place(h: &mut Herd, i: usize, cfg: &Cfg, kw: i128, fam: u8, s: i128, walk: u32) {
    let log = COEF[fam as usize] * kw + s;
    let b = mul_g(&scalar(log)).expect("non-zero base");
    let (p, flip) = if cfg.classic { (b, false) } else { canon(&b) };
    h.p[i] = p;
    h.e[i] = if flip { -1 } else { 1 };
    h.d[i] = 0;
    h.s[i] = s;
    h.fam[i] = fam;
    h.walk[i] = walk;
    h.quiet[i] = 0;
    h.last[i] = i128::MIN;
    h.anchor[i] = i128::MIN;
    h.checks[i] = 0;
}

/// The candidate keys of a pair (two DPs with the same x), like the operator
/// derives them from the families and offsets only: one per sign that leaves
/// k_w in the equation and gives a key in range. The operator keeps the one
/// with k·G == Q; the simulator compares with the known k_w.
fn candidates(a: (u8, i128, i128), b: (u8, i128, i128), w: i128) -> Vec<i128> {
    let mut out = Vec::new();
    for sigma in [1i128, -1] {
        let coef = COEF[a.0 as usize] - sigma * COEF[b.0 as usize];
        if coef == 0 {
            continue;
        }
        let rhs = sigma * (b.1 + b.2) - (a.1 + a.2);
        if rhs % coef != 0 {
            continue;
        }
        let kw = rhs / coef;
        if kw >= -w / 2 && kw < w / 2 {
            out.push(kw);
        }
    }
    out
}

fn run(cfg: &Cfg, run_seed: u64) -> RunResult {
    let mut rng = StdRng::seed_from_u64(run_seed);
    let w: i128 = 1i128 << cfg.bits;
    let a: i128 = w; // puzzle-like interval [2^R, 2^(R+1))
    let k: i128 = a + rng.gen_range(0..w);
    let c = a + w / 2;
    let kw = k - c;
    let n = cfg.kangaroos;
    let sqrt_w = (w as f64).sqrt();

    // Jump table: uniform in [1, 2·mean], mean = factor · kangaroos · √W / 4.
    let mean = (cfg.mean * n as f64 * sqrt_w / 4.0).max(1.0);
    let jumps: Vec<U256> = (0..cfg.jumps)
        .map(|_| U256::from_u128(rng.gen_range(1..=(2.0 * mean) as u128)))
        .collect();
    let jd: Vec<i128> = jumps.iter().map(|j| j.to_u128().unwrap() as i128).collect();
    let table = JumpTable::new(&jumps).unwrap();
    let m = cfg.jumps;

    // DP density: about q DPs per kangaroo over the expected work (K guess 1.5).
    let per_kangaroo = 1.5 * sqrt_w / n as f64;
    let dp_bits = (per_kangaroo / cfg.q).log2().floor().max(0.0) as u32;
    let audit_bits = dp_bits.saturating_sub(3);
    // Cycle checkpoints, as the client: kangaroo_v3::checkpoint_bits.
    let check_bits = btcpuzzle_core::kangaroo_v3::checkpoint_bits(m);
    let quiet_limit: u64 = 16u64 << check_bits;

    let mut h = Herd {
        p: vec![
            Affine {
                x: Fe::ZERO,
                y: Fe::ZERO
            };
            n
        ],
        e: vec![1; n],
        d: vec![0; n],
        s: vec![0; n],
        fam: vec![0; n],
        walk: vec![0; n],
        quiet: vec![0; n],
        last: vec![i128::MIN; n],
        anchor: vec![i128::MIN; n],
        checks: vec![0; n],
    };
    let mut next_walk = 0u32;
    let jobs: Vec<(u8, i128)> = (0..cfg.jobs).map(|_| draw_base(&mut rng, cfg, w)).collect();
    for i in 0..n {
        seed_kangaroo(&mut h, i, &mut rng, cfg, w, kw, &mut next_walk, &jobs);
    }

    let mut seen: HashMap<[u64; 4], (u32, u8, i128, i128)> = HashMap::new();
    let mut out = RunResult::default();
    let cap = (40.0 * sqrt_w) as u64 + 1_000_000;
    let mut dx = vec![Fe::ZERO; n];
    let mut tmp = vec![Fe::ZERO; n];
    let mut reseed: Vec<usize> = Vec::new();

    while out.steps < cap {
        for i in 0..n {
            let j = jump_index(&h.p[i].x, m);
            dx[i] = table.pts[j].x.sub(&h.p[i].x);
            if dx[i].is_zero() {
                dx[i] = Fe::ONE;
                reseed.push(i);
            }
        }
        batch_invert(&mut dx, &mut tmp);
        for i in 0..n {
            if reseed.contains(&i) {
                continue;
            }
            let p = h.p[i];
            let j = jump_index(&p.x, m);
            let q = &table.pts[j];
            let lam = q.y.sub(&p.y).mul(&dx[i]);
            let x3 = lam.sqr().sub(&p.x).sub(&q.x);
            let y3 = lam.mul(&p.x.sub(&x3)).sub(&p.y);
            let t = Affine { x: x3, y: y3 };
            let (point, jump, flip, adds) = if cfg.classic {
                (t, j, false, 1)
            } else if undoes(&t, j, m) {
                out.lookaheads += 1;
                match step(&p, &table) {
                    Some(s) => (s.point, s.jump, s.flip, s.adds),
                    None => {
                        reseed.push(i);
                        continue;
                    }
                }
            } else {
                let (cp, f) = canon(&t);
                (cp, j, f, 1)
            };
            out.steps += adds as u64;
            h.d[i] += h.e[i] as i128 * jd[jump];
            if flip {
                h.e[i] = -h.e[i];
            }
            h.p[i] = point;
            h.quiet[i] += adds as u64;
            if has_leading_zero_bits(&point.x, check_bits) {
                if h.d[i] == h.anchor[i] {
                    // Back on its anchor checkpoint: a cycle.
                    out.loop_reseeds += 1;
                    reseed.push(i);
                    continue;
                }
                h.checks[i] += 1;
                if h.checks[i].is_power_of_two() {
                    h.anchor[i] = h.d[i];
                }
                h.quiet[i] = 0;
            }
            if has_leading_zero_bits(&point.x, audit_bits) {
                if h.d[i] == h.last[i] {
                    // Back on its last audit point: a cycle the anchor has not caught yet.
                    out.loop_reseeds += 1;
                    reseed.push(i);
                    continue;
                }
                h.last[i] = h.d[i];
            }
            if has_leading_zero_bits(&point.x, dp_bits) {
                out.dps += 1;
                let me = (h.walk[i], h.fam[i], h.s[i], h.d[i]);
                match seen.get(&point.x.0) {
                    Some(other) if other.0 != me.0 => {
                        let cands = candidates((me.1, me.2, me.3), (other.1, other.2, other.3), w);
                        if let Some(&x) = cands.iter().find(|&&x| x == kw) {
                            // Final check as the operator does: k·G == Q.
                            assert_eq!(mul_g(&scalar(c + x)), mul_g(&scalar(k)));
                            out.solved = true;
                            return out;
                        }
                        if (me.1 == 0) != (other.1 == 0) {
                            // A tame/wild pair always solves (either sign keeps k_w); anything
                            // else is a bug. A wild+/wild− pair meeting with the opposite sign
                            // cancels k_w and is a legitimate merge.
                            out.wrong += 1;
                        }
                        // Same-family merge: the pool tells the client this kangaroo is dead.
                        out.merges += 1;
                        reseed.push(i);
                    }
                    Some(_) if !jobs.is_empty() => {
                        // Two kangaroos of one job merged: the pool reports it dead.
                        out.merges += 1;
                        reseed.push(i);
                    }
                    Some(_) => {}
                    None => {
                        seen.insert(point.x.0, me);
                    }
                }
            }
            if h.quiet[i] > quiet_limit {
                out.loop_reseeds += 1;
                reseed.push(i);
            }
        }
        for i in reseed.drain(..) {
            seed_kangaroo(&mut h, i, &mut rng, cfg, w, kw, &mut next_walk, &jobs);
        }
    }
    out
}

fn main() {
    let cfg = Cfg::parse();
    let t0 = Instant::now();
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::with_capacity(cfg.runs));
    std::thread::scope(|scope| {
        for _ in 0..cfg.threads {
            scope.spawn(|| loop {
                let r = next.fetch_add(1, Ordering::Relaxed);
                if r >= cfg.runs {
                    break;
                }
                let res = run(
                    &cfg,
                    cfg.seed.wrapping_mul(1_000_003).wrapping_add(r as u64),
                );
                results.lock().unwrap().push(res);
            });
        }
    });
    let res = results.into_inner().unwrap();
    let sqrt_w = ((1u128 << cfg.bits) as f64).sqrt();
    let mut ks: Vec<f64> = res
        .iter()
        .filter(|r| r.solved)
        .map(|r| r.steps as f64 / sqrt_w)
        .collect();
    ks.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let solved = ks.len();
    let mean = ks.iter().sum::<f64>() / solved.max(1) as f64;
    let var = ks.iter().map(|k| (k - mean).powi(2)).sum::<f64>() / (solved.max(2) - 1) as f64;
    let sd = var.sqrt();
    let ci = 1.96 * sd / (solved.max(1) as f64).sqrt();
    let median = if solved > 0 { ks[solved / 2] } else { f64::NAN };
    let sum = |f: fn(&RunResult) -> u64| res.iter().map(f).sum::<u64>() as f64 / res.len() as f64;
    println!(
        "{} bits={} kangaroos={} jumps={} mean={} q={} mix={:?} tspread={} wspread={} jobs={} sspread={}",
        if cfg.classic { "classic" } else { "tw-v3" },
        cfg.bits,
        cfg.kangaroos,
        cfg.jumps,
        cfg.mean,
        cfg.q,
        cfg.mix,
        cfg.tspread,
        cfg.wspread,
        cfg.jobs,
        cfg.sspread
    );
    println!(
        "  solved {solved}/{}  K mean {mean:.3} ± {ci:.3} (95%)  median {median:.3}  sd {sd:.3}  wrong {}  merges/run {:.1}  loop-reseeds/run {:.2}  look-aheads/step {:.5}  DPs/run {:.0}  [{:.0} s]",
        res.len(),
        res.iter().map(|r| r.wrong).sum::<u32>(),
        sum(|r| r.merges as u64),
        sum(|r| r.loop_reseeds as u64),
        res.iter().map(|r| r.lookaheads).sum::<u64>() as f64 / res.iter().map(|r| r.steps).sum::<u64>().max(1) as f64,
        sum(|r| r.dps),
        t0.elapsed().as_secs_f64()
    );
}
