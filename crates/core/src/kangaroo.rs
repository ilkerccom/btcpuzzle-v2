//! Shared kangaroo types: the operator-signed parameters, the jump table and
//! point parsing. The walk, the checks and the signed messages of the pool
//! algorithm `tw-v3` are in [`crate::kangaroo_v3`] (`tw-v2` was removed before
//! any release; it is in git history).

use crate::field::Fe;
use crate::secp::{mul_g, Affine};
use crate::u256::U256;

/// Public, operator-signed parameters of one puzzle epoch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Params {
    pub puzzle: u32,
    pub epoch: u32,
    pub dp_bits: u32,
    pub audit_bits: u32,
    pub start_bits: u32,
    pub max_distance_bits: u32,
    pub max_kangaroos_per_job: u64,
    pub jumps: Vec<U256>,
}

impl Params {
    /// Structural checks a client applies before trusting the parameters.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.jumps.len();
        if !(32..=1024).contains(&n) || !n.is_power_of_two() {
            return Err(format!(
                "jumpCount {n} must be a power of two from 32 to 1024"
            ));
        }
        if !(1..=64).contains(&self.dp_bits)
            || self.audit_bits == 0
            || self.audit_bits >= self.dp_bits
        {
            return Err("invalid dpBits / auditBits".into());
        }
        if self.max_distance_bits == 0
            || self.max_distance_bits > 250
            || self.start_bits >= self.max_distance_bits
        {
            return Err("invalid distance bounds".into());
        }
        if self.jumps.iter().any(|j| j.is_zero()) {
            return Err("a jump distance is zero".into());
        }
        Ok(())
    }
}

/// Top `bits` bits of x are zero (bits <= 64).
#[inline(always)]
pub fn has_leading_zero_bits(x: &Fe, bits: u32) -> bool {
    bits == 0 || (x.0[3] >> (64 - bits)) == 0
}

/// Jump distances and their points.
pub struct JumpTable {
    pub dist: Vec<U256>,
    pub pts: Vec<Affine>,
}

impl JumpTable {
    pub fn new(jumps: &[U256]) -> Result<JumpTable, String> {
        let pts = jumps
            .iter()
            .map(|j| mul_g(j).ok_or_else(|| "invalid jump distance".to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(JumpTable {
            dist: jumps.to_vec(),
            pts,
        })
    }
}

/// Parses a 33-byte compressed point given in hex.
pub fn parse_point(hex_str: &str) -> Result<Affine, String> {
    let b = hex::decode(hex_str.trim()).map_err(|_| "invalid point hex".to_string())?;
    if b.len() != 33 || (b[0] != 2 && b[0] != 3) {
        return Err("a compressed point has 33 bytes and starts with 02 or 03".into());
    }
    let x = Fe::from_be_bytes(b[1..].try_into().unwrap()).ok_or("x is not a field element")?;
    // y^2 = x^3 + 7; p = 3 mod 4, so y = rhs^((p+1)/4)
    let rhs = x.sqr().mul(&x).add(&Fe([7, 0, 0, 0]));
    let mut y = sqrt_candidate(&rhs);
    if y.sqr() != rhs {
        return Err("not a point on secp256k1".into());
    }
    if y.is_odd() != (b[0] == 3) {
        y = y.neg();
    }
    Ok(Affine { x, y })
}

fn sqrt_candidate(a: &Fe) -> Fe {
    // (p + 1) / 4 = 0x3fffffffffffffffffffffffffffffffffffffffffffffffffffffffbfffff0c
    let e: [u64; 4] = [
        0xFFFF_FFFF_BFFF_FF0C,
        u64::MAX,
        u64::MAX,
        0x3FFF_FFFF_FFFF_FFFF,
    ];
    let mut r = Fe::ONE;
    for i in (0..4).rev() {
        for bit in (0..64).rev() {
            r = r.sqr();
            if (e[i] >> bit) & 1 == 1 {
                r = r.mul(a);
            }
        }
    }
    r
}

pub fn bit_len(v: &U256) -> u32 {
    for i in (0..4).rev() {
        if v.0[i] != 0 {
            return 64 * i as u32 + (64 - v.0[i].leading_zeros());
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_points() {
        let g = mul_g(&U256::ONE).unwrap();
        let enc = hex::encode(g.to_compressed());
        assert_eq!(parse_point(&enc).unwrap(), g);
        let ng = g.neg();
        assert_eq!(parse_point(&hex::encode(ng.to_compressed())).unwrap(), ng);
        assert!(
            parse_point("02ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")
                .is_err()
        );
    }
}
