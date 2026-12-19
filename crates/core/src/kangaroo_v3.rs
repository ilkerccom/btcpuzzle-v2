//! Kangaroo `tw-v3`: the negation-map walk (design: docs/kangaroo-tw-v3.md).
//!
//! A kangaroo sits on the canonical point of its class `{B + d·G, −(B + d·G)}`
//! (the one with even y) and keeps the sign `e` with `P = e·(B + d·G)`. One step
//! is a pure function of the class: jump index from `x(P)`, add the jump, take
//! the canonical point again. When the result would step straight back (a
//! fruitless 2-cycle), the next jump of the table is used instead
//! ("look-ahead"), so the step needs no history: merged kangaroos stay merged
//! and any segment can be re-walked from its start alone (the server audit).
//!
//! Distances are signed: `d' = d + e·J[i]`, and `e` flips with the canonical
//! choice. Callers keep `d` in whatever signed form suits them; this module only
//! says which jump was taken and whether the sign flipped.

use crate::field::{batch_invert, Fe};
use crate::kangaroo::{bit_len, has_leading_zero_bits, JumpTable, Params};
use crate::secp::{add, mul_g, Affine, N};
use crate::u256::U256;

pub const ALGORITHM: &str = "tw-v3";

/// A kangaroo with no cycle checkpoint for this many checkpoint spacings is
/// re-seeded: it is caught in a cycle without a checkpoint. Client side only.
pub const QUIET_CHECKPOINT_SPACINGS: u64 = 16;

// ---------------------------------------------------------------- signed distance

/// A signed distance, sign and magnitude (never `n − v` for a negative value).
/// Written as trimmed hex with a leading `-` when negative (`"-2b9e4c"`, `"0"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SDist {
    pub neg: bool,
    pub mag: U256,
}

impl SDist {
    pub const ZERO: SDist = SDist {
        neg: false,
        mag: U256::ZERO,
    };

    pub fn positive(mag: U256) -> SDist {
        SDist { neg: false, mag }
    }

    pub fn is_zero(&self) -> bool {
        self.mag.is_zero()
    }

    pub fn parse(s: &str) -> Result<SDist, String> {
        let s = s.trim();
        let (neg, digits) = match s.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, s),
        };
        if digits.is_empty() || digits.len() > 64 || !digits.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(format!("invalid signed distance '{s}'"));
        }
        let mag = U256::from_hex(digits)?;
        if neg && mag.is_zero() {
            return Err("negative zero distance".into());
        }
        Ok(SDist { neg, mag })
    }

    pub fn to_hex(&self) -> String {
        if self.mag.is_zero() {
            "0".into()
        } else if self.neg {
            format!("-{}", self.mag.to_hex_trimmed())
        } else {
            self.mag.to_hex_trimmed()
        }
    }

    /// `self + sign·j` for a jump distance `j` and a sign of ±1.
    pub fn add_signed(&self, negative_jump: bool, j: &U256) -> SDist {
        if self.neg == negative_jump {
            // Same sign: magnitudes add (distances stay far below 2^256).
            SDist {
                neg: self.neg,
                mag: self.mag.add(j).0,
            }
        } else if self.mag >= *j {
            let mag = self.mag.sub(j);
            SDist {
                neg: self.neg && !mag.is_zero(),
                mag,
            }
        } else {
            SDist {
                neg: negative_jump,
                mag: j.sub(&self.mag),
            }
        }
    }

    /// The scalar `d mod n`.
    pub fn scalar(&self) -> U256 {
        if self.neg {
            N.sub(&self.mag)
        } else {
            self.mag
        }
    }
}

/// `B + d·G` for a signed `d` (None for d = 0 or at infinity).
pub fn point_at(base: &Affine, d: &SDist) -> Option<Affine> {
    if d.is_zero() || d.mag >= N {
        return None;
    }
    add(base, &mul_g(&d.scalar())?)
}

// ---------------------------------------------------------------- parameters

/// Bits of a cycle checkpoint for a table of `jump_count` jumps:
/// `2·log2(jump_count) − 10`, at least 1. Client side only (not signed, not
/// checked by the server): a point whose x has these top bits zero.
///
/// A kangaroo is caught in a cycle of 4 or more steps about `0.18 / m²` times
/// per step (measured with the simulator, m = 256 to 2048). A cycle with a
/// checkpoint is seen when the kangaroo comes back to its anchor (see [`walk`]);
/// one without is seen by the quiet rule after `16·2^bits` steps, so about
/// `2.9·2^bits / m²` of the work is lost: under 0.3% with these bits (m = 512:
/// 8 bits; m = 1024: 10 bits). The checkpoints are separate from the audit
/// points on purpose: the audit needs a large `auditBits` (about 16 in
/// production), because faking an audit by walking backwards succeeds more
/// often the smaller it is.
pub fn checkpoint_bits(jump_count: usize) -> u32 {
    (2 * jump_count.max(2).ilog2()).saturating_sub(10).max(1)
}

/// The parameter checks of `tw-v3` (the structure is the one of `tw-v2`).
pub fn validate(p: &Params) -> Result<(), String> {
    p.validate()
}

// ---------------------------------------------------------------- signed messages

/// The exact UTF-8 text the operator signs for the parameters of a `tw-v3` epoch.
/// Same fields as v2 under a new domain and algorithm id; the walk rules
/// (canonical point, look-ahead, quiet re-seed) come with the algorithm id.
pub fn params_message(p: &Params) -> String {
    let jumps: Vec<String> = p.jumps.iter().map(|j| j.to_hex_trimmed()).collect();
    format!(
        "btcpuzzle-kangaroo-params-v3|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        p.puzzle,
        p.epoch,
        ALGORITHM,
        p.dp_bits,
        p.audit_bits,
        p.start_bits,
        p.max_distance_bits,
        p.jumps.len(),
        p.max_kangaroos_per_job,
        jumps.join(",")
    )
}

/// The exact UTF-8 text the operator signs for one `tw-v3` base: no family.
pub fn base_message(puzzle: u32, epoch: u32, index: u64, base_compressed_hex: &str) -> String {
    format!(
        "btcpuzzle-kangaroo-base-v3|{puzzle}|{epoch}|{index}|{}",
        base_compressed_hex.to_ascii_lowercase()
    )
}

// ---------------------------------------------------------------- public checks

fn verifier_table_is_valid(params: &Params, table: &JumpTable) -> bool {
    if params.validate().is_err()
        || table.dist != params.jumps
        || table.dist.len() != table.pts.len()
        || table.dist.is_empty()
        || !table.dist.len().is_power_of_two()
    {
        return false;
    }
    match JumpTable::new(&params.jumps) {
        Ok(expected) => expected.pts == table.pts,
        Err(_) => false,
    }
}

/// The server's DP check: `x(B + d·G) == x`, distinguished, `|d|` in bounds.
/// A point and its negative have the same x, so no sign is needed.
pub fn verify_dp(base: &Affine, d: &SDist, x: &Fe, params: &Params) -> bool {
    if params.validate().is_err() || d.is_zero() || bit_len(&d.mag) > params.max_distance_bits {
        return false;
    }
    match point_at(base, d) {
        Some(p) => p.x == *x && has_leading_zero_bits(&p.x, params.dp_bits),
        None => false,
    }
}

/// The server's audit: from the audit point at distance `p`, the walk's first
/// audit point must be exactly the DP `(x, d)`. The step is history-free, so the
/// re-walk needs nothing but `p`. `max_steps` bounds the work.
pub fn verify_audit(
    base: &Affine,
    p: &SDist,
    d: &SDist,
    x: &Fe,
    params: &Params,
    table: &JumpTable,
    max_steps: u64,
) -> bool {
    if !verifier_table_is_valid(params, table)
        || p.is_zero()
        || d.is_zero()
        || bit_len(&p.mag) > params.max_distance_bits
        || bit_len(&d.mag) > params.max_distance_bits
        || p == d
    {
        return false;
    }
    let Some(start) = point_at(base, p) else {
        return false;
    };
    if !has_leading_zero_bits(&start.x, params.audit_bits) {
        return false;
    }
    let (mut pt, flip) = canon(&start);
    let mut neg_e = flip;
    let mut dist = *p;
    for _ in 0..max_steps {
        let Some(s) = step(&pt, table) else {
            return false;
        };
        dist = dist.add_signed(neg_e, &table.dist[s.jump]);
        if s.flip {
            neg_e = !neg_e;
        }
        pt = s.point;
        if has_leading_zero_bits(&pt.x, params.audit_bits) {
            return pt.x == *x && dist == *d;
        }
    }
    false
}

// ---------------------------------------------------------------- CPU walk

/// One kangaroo of a CPU herd: `pos = e·(B + dist·G)`, canonical.
#[derive(Clone, Copy, Debug)]
pub struct Kangaroo {
    pub pos: Affine,
    /// `e = −1`.
    pub neg_e: bool,
    pub dist: SDist,
    /// Distance of the last audit point passed (zero = none since the start).
    pub last_audit: SDist,
    /// Steps since the last cycle checkpoint (for the quiet re-seed rule).
    pub quiet: u64,
    /// Distance at the anchor checkpoint (zero = none yet): checkpoints 1, 2,
    /// 4, 8, … since the start become the anchor (Brent), so a cycle through any
    /// number of checkpoints brings the kangaroo back onto its anchor.
    pub anchor: SDist,
    /// Checkpoints passed since the start.
    pub checks: u32,
    /// Look-ahead additions already made for the step in progress (0 = none).
    /// [`walk`] spends one iteration per point addition: a look-ahead step
    /// stays in progress (point and distance unchanged) until an addition
    /// that does not lead back succeeds. The GPU kernel schedules it the same
    /// way, so both give identical states after the same number of iterations.
    pub ahead: u32,
}

impl Kangaroo {
    /// A kangaroo at distance `d` (positive, non-zero) from base `b`.
    pub fn start(base: &Affine, d: &U256) -> Option<Kangaroo> {
        let dist = SDist::positive(*d);
        let (pos, flip) = canon(&point_at(base, &dist)?);
        Some(Kangaroo {
            pos,
            neg_e: flip,
            dist,
            last_audit: SDist::ZERO,
            quiet: 0,
            anchor: SDist::ZERO,
            checks: 0,
            ahead: 0,
        })
    }

    /// A kangaroo restored from a checkpoint file: `pos = canon(B + d·G)`, the
    /// cycle state starts over.
    pub fn restore(base: &Affine, d: &SDist, last_audit: &SDist) -> Option<Kangaroo> {
        let (pos, flip) = canon(&point_at(base, d)?);
        Some(Kangaroo {
            pos,
            neg_e: flip,
            dist: *d,
            last_audit: *last_audit,
            quiet: 0,
            anchor: SDist::ZERO,
            checks: 0,
            ahead: 0,
        })
    }
}

/// A distinguished point ready to submit: kangaroo index, x, d and p.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoundDp {
    pub k: usize,
    pub x: Fe,
    pub d: SDist,
    pub p: SDist,
}

/// Advances every kangaroo by `steps` iterations of one point addition each
/// (one batched inversion per iteration), pushes the DPs met to `found` and
/// returns the number of additions.
/// A step needs one addition, a look-ahead step one more per jump tried
/// ([`Kangaroo::ahead`]); the points visited are exactly those of [`step`]. A
/// kangaroo is reported once in `exhausted` and frozen until the caller
/// re-seeds it when it leaves the distance bound, hits an exceptional point,
/// or is caught in a cycle: back on its anchor checkpoint or on its last audit
/// point with the same distance, or no checkpoint for
/// [`QUIET_CHECKPOINT_SPACINGS`] spacings ([`checkpoint_bits`]).
#[allow(clippy::too_many_arguments)]
pub fn walk(
    herd: &mut [Kangaroo],
    first_index: usize,
    table: &JumpTable,
    params: &Params,
    steps: u32,
    found: &mut Vec<FoundDp>,
    exhausted: &mut Vec<usize>,
    frozen: &mut Vec<bool>,
    scratch: &mut (Vec<Fe>, Vec<Fe>),
) -> u64 {
    let n = herd.len();
    let m = table.pts.len();
    scratch.0.resize(n, Fe::ZERO);
    scratch.1.resize(n, Fe::ZERO);
    frozen.resize(n, false);
    let check_bits = checkpoint_bits(m);
    let quiet_limit = QUIET_CHECKPOINT_SPACINGS << check_bits;
    let mut adds = 0u64;
    let retire = |i: usize, frozen: &mut Vec<bool>, exhausted: &mut Vec<usize>| {
        if !frozen[i] {
            frozen[i] = true;
            exhausted.push(first_index + i);
        }
    };
    // The jump the next addition of kangaroo `k` uses.
    let next_jump = |k: &Kangaroo| (jump_index(&k.pos.x, m) + k.ahead as usize) & (m - 1);
    for _ in 0..steps {
        for (i, k) in herd.iter().enumerate() {
            scratch.0[i] = if frozen[i] {
                Fe::ONE
            } else {
                table.pts[next_jump(k)].x.sub(&k.pos.x)
            };
            if scratch.0[i].is_zero() {
                scratch.0[i] = Fe::ONE;
            }
        }
        batch_invert(&mut scratch.0[..n], &mut scratch.1[..n]);
        for i in 0..n {
            if frozen[i] {
                continue;
            }
            let k = &mut herd[i];
            let j = next_jump(k);
            let q = &table.pts[j];
            if q.x == k.pos.x {
                // ±J exactly: astronomically unlikely; retire the kangaroo.
                retire(i, frozen, exhausted);
                continue;
            }
            adds += 1;
            let lam = q.y.sub(&k.pos.y).mul(&scratch.0[i]);
            let x3 = lam.sqr().sub(&k.pos.x).sub(&q.x);
            let y3 = lam.mul(&k.pos.x.sub(&x3)).sub(&k.pos.y);
            let t = Affine { x: x3, y: y3 };
            if undoes(&t, j, m) {
                // Look-ahead: the next iteration tries the next jump.
                k.ahead += 1;
                if k.ahead as usize >= m {
                    retire(i, frozen, exhausted);
                }
                continue;
            }
            let (point, flip) = canon(&t);
            let step_adds = k.ahead as u64 + 1;
            k.ahead = 0;
            k.dist = k.dist.add_signed(k.neg_e, &table.dist[j]);
            if flip {
                k.neg_e = !k.neg_e;
            }
            k.pos = point;
            k.quiet += step_adds;
            if has_leading_zero_bits(&k.pos.x, check_bits) {
                if k.checks > 0 && k.dist == k.anchor {
                    // Back on its anchor at the same distance: the same point,
                    // so the walk repeats from here. A cycle; nothing to report.
                    retire(i, frozen, exhausted);
                    continue;
                }
                k.checks = k.checks.saturating_add(1);
                if k.checks.is_power_of_two() {
                    k.anchor = k.dist;
                }
                k.quiet = 0;
            }
            if has_leading_zero_bits(&k.pos.x, params.audit_bits) {
                if k.dist == k.last_audit {
                    // Back on its last audit point (a cycle the anchor has not
                    // caught yet): the DP would have p == d, which the audit
                    // refuses. Nothing to report.
                    retire(i, frozen, exhausted);
                    continue;
                }
                if has_leading_zero_bits(&k.pos.x, params.dp_bits) && !k.last_audit.is_zero() {
                    found.push(FoundDp {
                        k: first_index + i,
                        x: k.pos.x,
                        d: k.dist,
                        p: k.last_audit,
                    });
                }
                k.last_audit = k.dist;
            }
            if bit_len(&k.dist.mag) >= params.max_distance_bits || k.quiet > quiet_limit {
                retire(i, frozen, exhausted);
            }
        }
    }
    adds
}

/// The canonical point of the class of `p` (even y) and whether it is `−p`.
#[inline(always)]
pub fn canon(p: &Affine) -> (Affine, bool) {
    if p.y.is_odd() {
        (p.neg(), true)
    } else {
        (*p, false)
    }
}

/// Jump index of a point. It depends on `x` only, so on the class only.
#[inline(always)]
pub fn jump_index(x: &Fe, jump_count: usize) -> usize {
    (x.0[0] as usize) & (jump_count - 1)
}

/// True when `t` (the sum `p + J[i]`) would lead straight back to `p`'s class:
/// its canonical point is `−t` and that point would use the same jump `i`.
#[inline(always)]
pub fn undoes(t: &Affine, i: usize, jump_count: usize) -> bool {
    t.y.is_odd() && jump_index(&t.x, jump_count) == i
}

/// One step of the walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    /// The new canonical point.
    pub point: Affine,
    /// The jump taken (its distance is added with the old sign).
    pub jump: usize,
    /// The sign flips (`e' = −e`).
    pub flip: bool,
    /// Point additions spent (1, or more after look-ahead).
    pub adds: u32,
}

/// The step from the canonical point `p` (reference implementation: one
/// inversion per addition). `None` only if an addition hits infinity, which
/// for a puzzle-size walk does not happen.
pub fn step(p: &Affine, table: &JumpTable) -> Option<Step> {
    let m = table.pts.len();
    let first = jump_index(&p.x, m);
    for k in 0..m {
        let i = (first + k) & (m - 1);
        let t = add(p, &table.pts[i])?;
        let adds = k as u32 + 1;
        if !undoes(&t, i, m) {
            let (point, flip) = canon(&t);
            return Some(Step {
                point,
                jump: i,
                flip,
                adds,
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secp::{mul_g, N};
    use crate::U256;

    /// Signed scalar helper: v mod n for a small signed integer.
    fn scalar(v: i128) -> U256 {
        if v >= 0 {
            U256::from_u128(v as u128)
        } else {
            N.sub(&U256::from_u128(v.unsigned_abs()))
        }
    }

    fn table(m: usize, seed: u64) -> JumpTable {
        // Deterministic small jumps (xorshift), so 2-cycles are frequent enough to test.
        let mut s = seed;
        let jumps: Vec<U256> = (0..m)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                U256::from_u128((s % 5000 + 1) as u128)
            })
            .collect();
        JumpTable::new(&jumps).unwrap()
    }

    /// The invariant P = e·(B + d·G) holds step after step, and every point is canonical.
    #[test]
    fn signed_distance_invariant() {
        let t = table(8, 99);
        let base_log: i128 = 123_456_789;
        let b = mul_g(&scalar(base_log)).unwrap();
        let (mut p, flip) = canon(&b);
        let mut e: i128 = if flip { -1 } else { 1 };
        let mut d: i128 = 0;
        let mut lookaheads = 0;
        for _ in 0..3000 {
            let s = step(&p, &t).unwrap();
            if s.adds > 1 {
                lookaheads += 1;
            }
            let j = t.dist[s.jump].to_u128().unwrap() as i128;
            d += e * j;
            if s.flip {
                e = -e;
            }
            p = s.point;
            assert!(!p.y.is_odd());
            assert_eq!(p, mul_g(&scalar(e * (base_log + d))).unwrap());
        }
        // With 8 jumps the look-ahead fires on about 1/16 of the steps.
        assert!(lookaheads > 50, "look-ahead fired {lookaheads} times");
    }

    /// No fruitless 2-cycle: a step never returns to the class it came from.
    #[test]
    fn no_two_cycles() {
        let t = table(4, 7);
        let mut p = canon(&mul_g(&scalar(987_654_321)).unwrap()).0;
        for _ in 0..5000 {
            let a = step(&p, &t).unwrap();
            let b = step(&a.point, &t).unwrap();
            assert_ne!(b.point, p);
            p = a.point;
        }
    }

    #[test]
    fn signed_distance_text_and_arithmetic() {
        let five = SDist::parse("5").unwrap();
        let minus = SDist::parse("-a").unwrap();
        assert_eq!(minus.to_hex(), "-a");
        assert_eq!(SDist::ZERO.to_hex(), "0");
        assert!(SDist::parse("-0").is_err());
        assert!(SDist::parse("xyz").is_err());
        // 5 − 10 = −5; −5 + 10 = 5; −10 − 10 = −20; 5 − 5 = 0 (not negative)
        let a = five.add_signed(true, &U256::from_u128(10));
        assert_eq!(a.to_hex(), "-5");
        assert_eq!(a.add_signed(false, &U256::from_u128(10)).to_hex(), "5");
        assert_eq!(minus.add_signed(true, &U256::from_u128(10)).to_hex(), "-14");
        assert_eq!(five.add_signed(true, &U256::from_u128(5)), SDist::ZERO);
        assert_eq!(a.scalar(), N.sub(&U256::from_u128(5)));
    }

    fn toy_params(m: usize) -> (Params, JumpTable) {
        let t = table(m, 11);
        let p = Params {
            puzzle: 40,
            epoch: 1,
            dp_bits: 7,
            audit_bits: 4,
            start_bits: 20,
            max_distance_bits: 60,
            max_kangaroos_per_job: 64,
            jumps: t.dist.clone(),
        };
        (p, t)
    }

    #[test]
    fn verifiers_reject_invalid_inputs() {
        let (params, t) = toy_params(32);
        let base = mul_g(&U256::from_u128(12345)).unwrap();
        let zero = SDist::ZERO;
        let p = SDist::positive(U256::from_u128(123));
        let d = SDist::positive(U256::from_u128(456));

        assert!(!verify_dp(&base, &zero, &base.x, &params));

        let mut bad_params = params.clone();
        bad_params.dp_bits = 0;
        assert!(!verify_dp(&base, &d, &base.x, &bad_params));
        assert!(!verify_audit(&base, &p, &d, &base.x, &bad_params, &t, 100));

        assert!(!verify_audit(&base, &zero, &d, &base.x, &params, &t, 100));
        assert!(!verify_audit(&base, &p, &zero, &base.x, &params, &t, 100));
        assert!(!verify_audit(&base, &p, &d, &base.x, &params, &t, 0));

        let mut tampered_table = JumpTable {
            dist: t.dist.clone(),
            pts: t.pts.clone(),
        };
        tampered_table.dist[0] = tampered_table.dist[0].add(&U256::ONE).0;
        assert!(!verify_audit(
            &base,
            &p,
            &d,
            &base.x,
            &params,
            &tampered_table,
            100
        ));

        let mut malformed_table = table(32, 11);
        malformed_table.pts.pop();
        assert!(!verify_audit(
            &base,
            &p,
            &d,
            &base.x,
            &params,
            &malformed_table,
            100
        ));
    }

    /// DPs found by the batched walk pass the server's DP check and audit, and
    /// tampering with x, d or p fails them.
    #[test]
    fn walk_dps_pass_server_checks() {
        let (params, t) = toy_params(32);
        let base = mul_g(&U256::from_u128(0x00ab_cdef_1234)).unwrap();
        let mut herd: Vec<Kangaroo> = (1..=16u128)
            .map(|i| Kangaroo::start(&base, &U256::from_u128(i * 7919)).unwrap())
            .collect();
        let (mut found, mut ex, mut frozen, mut scratch) =
            (vec![], vec![], vec![], (vec![], vec![]));
        walk(
            &mut herd,
            0,
            &t,
            &params,
            6000,
            &mut found,
            &mut ex,
            &mut frozen,
            &mut scratch,
        );
        assert!(found.len() > 20, "only {} DPs", found.len());
        assert!(found.iter().any(|f| f.d.neg), "no negative distance seen");
        for f in &found {
            assert!(verify_dp(&base, &f.d, &f.x, &params));
            assert!(verify_audit(&base, &f.p, &f.d, &f.x, &params, &t, 1 << 20));
            let other = f.d.add_signed(false, &U256::ONE);
            assert!(!verify_dp(&base, &other, &f.x, &params));
            assert!(!verify_audit(
                &base,
                &f.p,
                &other,
                &f.x,
                &params,
                &t,
                1 << 20
            ));
            assert!(!verify_audit(&base, &f.d, &f.d, &f.x, &params, &t, 1 << 20));
        }
    }

    /// The batched walk takes exactly the steps of the reference [`step`].
    #[test]
    fn batched_walk_matches_reference_step() {
        let (params, t) = toy_params(8);
        let base = mul_g(&U256::from_u128(424_242)).unwrap();
        let start = Kangaroo::start(&base, &U256::from_u128(99)).unwrap();
        let mut herd = vec![start];
        let (mut found, mut ex, mut frozen, mut scratch) =
            (vec![], vec![], vec![], (vec![], vec![]));
        let mut p = start.pos;
        let mut neg_e = start.neg_e;
        let mut d = start.dist;
        let (mut retired, mut on_audit, mut lookaheads) = (0u128, 0, 0);
        for _ in 0..2000 {
            let s = step(&p, &t).unwrap();
            // One iteration per addition: a look-ahead step takes s.adds
            // iterations, and the kangaroo stays put until the last one.
            for a in 0..s.adds {
                walk(
                    &mut herd,
                    0,
                    &t,
                    &params,
                    1,
                    &mut found,
                    &mut ex,
                    &mut frozen,
                    &mut scratch,
                );
                if a + 1 < s.adds {
                    assert_eq!(herd[0].pos, p);
                    assert_eq!(herd[0].ahead, a + 1);
                }
            }
            assert_eq!(herd[0].ahead, 0);
            if s.adds > 1 {
                lookaheads += 1;
            }
            d = d.add_signed(neg_e, &t.dist[s.jump]);
            if s.flip {
                neg_e = !neg_e;
            }
            p = s.point;
            assert_eq!(herd[0].pos, p);
            assert_eq!(herd[0].dist, d);
            assert_eq!(herd[0].neg_e, neg_e);
            // The invariant against an independent scalar multiplication.
            let expect = point_at(&base, &d).unwrap();
            assert_eq!(p, if neg_e { expect.neg() } else { expect });
            if !ex.is_empty() {
                // Retired: with this tiny table only by a cycle: back on the
                // anchor checkpoint or the last audit point at the same
                // distance, or no checkpoint for too long.
                let bits = checkpoint_bits(t.pts.len());
                if has_leading_zero_bits(&p.x, bits) && herd[0].anchor == d {
                    on_audit += 1;
                } else if has_leading_zero_bits(&p.x, params.audit_bits) {
                    assert_eq!(herd[0].last_audit, d);
                    on_audit += 1;
                } else {
                    assert!(herd[0].quiet > QUIET_CHECKPOINT_SPACINGS << bits);
                }
                retired += 1;
                let fresh = Kangaroo::start(&base, &U256::from_u128(99 + retired)).unwrap();
                (herd[0], p, neg_e, d) = (fresh, fresh.pos, fresh.neg_e, fresh.dist);
                ex.clear();
                frozen.clear();
            }
        }
        println!(
            "retired {retired}, of which {on_audit} on an audit point; {lookaheads} look-aheads"
        );
        assert!(
            on_audit > 0,
            "the toy table should produce cycles through audit points"
        );
        assert!(lookaheads > 0, "the toy table should need look-aheads");
    }

    /// Test vectors for other implementations (the server's C# checks):
    /// `cargo test -p btcpuzzle-core write_v3_vectors -- --ignored` writes
    /// docs/kangaroo_v3_vectors.json. Every `dps` entry must pass the DP check
    /// and the audit in every implementation; every `bad` entry must fail.
    #[test]
    #[ignore]
    fn write_v3_vectors() {
        let (params, t) = toy_params(32);
        let base = mul_g(&U256::from_u128(0x1234_5678_9abc_def1)).unwrap();
        let mut herd: Vec<Kangaroo> = (1..=16u128)
            .map(|i| Kangaroo::start(&base, &U256::from_u128(i * 10)).unwrap())
            .collect();
        let (mut found, mut ex, mut frozen, mut scratch) =
            (vec![], vec![], vec![], (vec![], vec![]));
        walk(
            &mut herd,
            0,
            &t,
            &params,
            6000,
            &mut found,
            &mut ex,
            &mut frozen,
            &mut scratch,
        );
        let hx = |x: &Fe| hex::encode(x.to_be_bytes());
        let picked: Vec<&FoundDp> = {
            // Keep a few of each sign so both paths are covered.
            let neg = found.iter().filter(|f| f.d.neg).take(6);
            let pos = found.iter().filter(|f| !f.d.neg).take(6);
            neg.chain(pos).collect()
        };
        assert!(picked.iter().any(|f| f.d.neg) && picked.iter().any(|f| !f.d.neg));
        let entry = |x: String, d: String, p: String, why: Option<&str>| match why {
            Some(w) => format!("{{\"x\":\"{x}\",\"d\":\"{d}\",\"p\":\"{p}\",\"why\":\"{w}\"}}"),
            None => format!("{{\"x\":\"{x}\",\"d\":\"{d}\",\"p\":\"{p}\"}}"),
        };
        let good: Vec<String> = picked
            .iter()
            .map(|f| entry(hx(&f.x), f.d.to_hex(), f.p.to_hex(), None))
            .collect();
        let f = picked[0];
        // Merged kangaroos report the same DP, so take a DP with another x.
        let g = *picked.iter().find(|g| g.x != f.x).unwrap();
        let bad = [
            entry(
                hx(&f.x),
                f.d.add_signed(false, &U256::ONE).to_hex(),
                f.p.to_hex(),
                Some("d off by one"),
            ),
            entry(
                hx(&f.x),
                SDist {
                    neg: !f.d.neg,
                    mag: f.d.mag,
                }
                .to_hex(),
                f.p.to_hex(),
                Some("d with the wrong sign"),
            ),
            entry(
                hx(&g.x),
                f.d.to_hex(),
                f.p.to_hex(),
                Some("x of another DP"),
            ),
            entry(hx(&f.x), f.d.to_hex(), f.d.to_hex(), Some("p equals d")),
        ];
        let base_hex = hex::encode(base.to_compressed());
        let jumps: Vec<String> = params
            .jumps
            .iter()
            .map(|j| format!("\"{}\"", j.to_hex_trimmed()))
            .collect();
        let json = format!(
            "{{\n  \"algorithm\": \"{ALGORITHM}\",\n  \"source\": \"crates/core/src/kangaroo_v3.rs tests::write_v3_vectors\",\n  \"params\": {{ \"puzzle\": {}, \"epoch\": {}, \"dpBits\": {}, \"auditBits\": {}, \"startBits\": {}, \"maxDistanceBits\": {}, \"maxKangaroosPerJob\": {}, \"jumps\": [{}] }},\n  \"paramsMessage\": \"{}\",\n  \"base\": \"{base_hex}\",\n  \"baseIndex\": 7,\n  \"baseMessage\": \"{}\",\n  \"dps\": [\n    {}\n  ],\n  \"bad\": [\n    {}\n  ]\n}}\n",
            params.puzzle,
            params.epoch,
            params.dp_bits,
            params.audit_bits,
            params.start_bits,
            params.max_distance_bits,
            params.max_kangaroos_per_job,
            jumps.join(","),
            params_message(&params),
            base_message(params.puzzle, params.epoch, 7, &base_hex),
            good.join(",\n    "),
            bad.join(",\n    ")
        );
        // Every bad entry really fails, so the file cannot drift into nonsense.
        for (x, d, p) in [
            (f.x, f.d.add_signed(false, &U256::ONE), f.p),
            (
                f.x,
                SDist {
                    neg: !f.d.neg,
                    mag: f.d.mag,
                },
                f.p,
            ),
            (g.x, f.d, f.p),
            (f.x, f.d, f.d),
        ] {
            assert!(
                !(verify_dp(&base, &d, &x, &params)
                    && verify_audit(&base, &p, &d, &x, &params, &t, 1 << 20))
            );
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/kangaroo_v3_vectors.json");
        std::fs::write(&path, json).unwrap();
    }

    /// Merged kangaroos stay merged: the step depends on the class only.
    #[test]
    fn class_function() {
        let t = table(16, 3);
        let q = mul_g(&scalar(55_555)).unwrap();
        let a = step(&canon(&q).0, &t).unwrap();
        let b = step(&canon(&q.neg()).0, &t).unwrap();
        assert_eq!(a.point, b.point);
    }
}
