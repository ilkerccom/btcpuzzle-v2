//! Minimal unsigned 256-bit integer for private keys and range bounds.

use std::cmp::Ordering;
use std::fmt;

/// Little-endian 64-bit limbs.
#[derive(Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct U256(pub [u64; 4]);

impl U256 {
    pub const ZERO: U256 = U256([0, 0, 0, 0]);
    pub const ONE: U256 = U256([1, 0, 0, 0]);

    pub fn from_u128(v: u128) -> U256 {
        U256([v as u64, (v >> 64) as u64, 0, 0])
    }

    /// Parses up to 64 hex digits (an optional `0x` prefix is allowed).
    pub fn from_hex(s: &str) -> Result<U256, String> {
        let s = s.trim();
        let s = s
            .strip_prefix("0x")
            .or_else(|| s.strip_prefix("0X"))
            .unwrap_or(s);
        if s.is_empty() || s.len() > 64 {
            return Err(format!("invalid hex number: '{s}'"));
        }
        let mut limbs = [0u64; 4];
        for (i, c) in s.bytes().rev().enumerate() {
            let d = (c as char)
                .to_digit(16)
                .ok_or_else(|| format!("invalid hex number: '{s}'"))? as u64;
            limbs[i / 16] |= d << ((i % 16) * 4);
        }
        Ok(U256(limbs))
    }

    pub fn from_be_bytes(b: &[u8; 32]) -> U256 {
        let mut l = [0u64; 4];
        for (i, limb) in l.iter_mut().enumerate() {
            let off = 32 - 8 * (i + 1);
            *limb = u64::from_be_bytes(b[off..off + 8].try_into().unwrap());
        }
        U256(l)
    }

    pub fn to_be_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for i in 0..4 {
            let off = 32 - 8 * (i + 1);
            out[off..off + 8].copy_from_slice(&self.0[i].to_be_bytes());
        }
        out
    }

    /// 64 upper-case hex digits, zero-padded (the pool's private key format).
    pub fn to_hex64_upper(&self) -> String {
        hex::encode_upper(self.to_be_bytes())
    }

    /// Lower-case hex without leading zeros ("0" for zero).
    pub fn to_hex_trimmed(&self) -> String {
        let h = hex::encode(self.to_be_bytes());
        let t = h.trim_start_matches('0');
        if t.is_empty() {
            "0".to_string()
        } else {
            t.to_string()
        }
    }

    pub fn is_zero(&self) -> bool {
        self.0 == [0, 0, 0, 0]
    }

    /// Returns (self + v, overflowed).
    pub fn add_u128(&self, v: u128) -> (U256, bool) {
        self.add(&U256::from_u128(v))
    }

    pub fn add(&self, o: &U256) -> (U256, bool) {
        let mut r = [0u64; 4];
        let mut carry = 0u128;
        for i in 0..4 {
            let s = self.0[i] as u128 + o.0[i] as u128 + carry;
            r[i] = s as u64;
            carry = s >> 64;
        }
        (U256(r), carry != 0)
    }

    /// self - o; the caller guarantees self >= o.
    pub fn sub(&self, o: &U256) -> U256 {
        let mut r = [0u64; 4];
        let mut borrow = false;
        for i in 0..4 {
            let (v1, b1) = self.0[i].overflowing_sub(o.0[i]);
            let (v2, b2) = v1.overflowing_sub(borrow as u64);
            r[i] = v2;
            borrow = b1 || b2;
        }
        U256(r)
    }

    pub fn to_u128(&self) -> Option<u128> {
        if self.0[2] != 0 || self.0[3] != 0 {
            None
        } else {
            Some(self.0[0] as u128 | (self.0[1] as u128) << 64)
        }
    }
}

impl Ord for U256 {
    fn cmp(&self, o: &Self) -> Ordering {
        for i in (0..4).rev() {
            match self.0[i].cmp(&o.0[i]) {
                Ordering::Equal => continue,
                x => return x,
            }
        }
        Ordering::Equal
    }
}

impl PartialOrd for U256 {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl fmt::Debug for U256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{}", self.to_hex_trimmed())
    }
}

impl fmt::Display for U256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_hex_trimmed())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_roundtrip() {
        let v = U256::from_hex("3AB8443fffffffffff").unwrap();
        assert_eq!(v.to_hex_trimmed(), "3ab8443fffffffffff");
        assert_eq!(
            v.to_hex64_upper(),
            "00000000000000000000000000000000000000000000003AB8443FFFFFFFFFFF"
        );
        assert!(U256::from_hex("xyz").is_err());
        assert!(U256::from_hex(&"f".repeat(65)).is_err());
    }

    #[test]
    fn arithmetic() {
        let a = U256::from_hex("ffffffffffffffff").unwrap();
        let (b, o) = a.add_u128(1);
        assert!(!o);
        assert_eq!(b.to_hex_trimmed(), "10000000000000000");
        assert_eq!(b.sub(&a), U256::ONE);
        assert!(b > a);
        assert_eq!(b.to_u128(), Some(1u128 << 64));
    }
}
