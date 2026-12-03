//! Arithmetic in the secp256k1 base field, modulo p = 2^256 - 2^32 - 977.
//!
//! Values are always kept fully reduced (< p) in four little-endian 64-bit
//! limbs. This is the reference the GPU kernels are tested against, so it is
//! written plainly rather than cleverly.

/// The field prime p, little-endian limbs.
pub const P: [u64; 4] = [
    0xFFFF_FFFE_FFFF_FC2F,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
];

/// 2^256 mod p.
const C: u64 = 0x1_0000_03D1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub struct Fe(pub [u64; 4]);

#[inline(always)]
fn ge_p(a: &[u64; 4]) -> bool {
    a[3] == u64::MAX && a[2] == u64::MAX && a[1] == u64::MAX && a[0] >= P[0]
}

/// a + C mod 2^256 (used both to subtract p and to fold a 2^256 carry).
#[inline(always)]
fn add_c(a: &[u64; 4]) -> [u64; 4] {
    let mut r = *a;
    let (v, mut carry) = r[0].overflowing_add(C);
    r[0] = v;
    let mut i = 1;
    while carry && i < 4 {
        let (v, c) = r[i].overflowing_add(1);
        r[i] = v;
        carry = c;
        i += 1;
    }
    r
}

impl Fe {
    pub const ZERO: Fe = Fe([0, 0, 0, 0]);
    pub const ONE: Fe = Fe([1, 0, 0, 0]);

    /// Parses a big-endian 32-byte value; `None` if it is not below p.
    pub fn from_be_bytes(b: &[u8; 32]) -> Option<Fe> {
        let mut l = [0u64; 4];
        for (i, limb) in l.iter_mut().enumerate() {
            let off = 32 - 8 * (i + 1);
            *limb = u64::from_be_bytes(b[off..off + 8].try_into().unwrap());
        }
        if ge_p(&l) {
            None
        } else {
            Some(Fe(l))
        }
    }

    pub fn to_be_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for i in 0..4 {
            let off = 32 - 8 * (i + 1);
            out[off..off + 8].copy_from_slice(&self.0[i].to_be_bytes());
        }
        out
    }

    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        self.0 == [0, 0, 0, 0]
    }

    #[inline(always)]
    pub fn is_odd(&self) -> bool {
        self.0[0] & 1 == 1
    }

    #[inline(always)]
    pub fn add(&self, o: &Fe) -> Fe {
        let mut r = [0u64; 4];
        let mut carry = 0u128;
        for i in 0..4 {
            let s = self.0[i] as u128 + o.0[i] as u128 + carry;
            r[i] = s as u64;
            carry = s >> 64;
        }
        if carry != 0 {
            r = add_c(&r);
        }
        if ge_p(&r) {
            r = add_c(&r);
        }
        Fe(r)
    }

    #[inline(always)]
    pub fn sub(&self, o: &Fe) -> Fe {
        let mut r = [0u64; 4];
        let mut borrow = false;
        for i in 0..4 {
            let (v1, b1) = self.0[i].overflowing_sub(o.0[i]);
            let (v2, b2) = v1.overflowing_sub(borrow as u64);
            r[i] = v2;
            borrow = b1 || b2;
        }
        if borrow {
            // r = a - b + 2^256; we want a - b + p = r - C (never borrows).
            let (v, mut b) = r[0].overflowing_sub(C);
            r[0] = v;
            let mut i = 1;
            while b && i < 4 {
                let (v, bb) = r[i].overflowing_sub(1);
                r[i] = v;
                b = bb;
                i += 1;
            }
        }
        Fe(r)
    }

    #[inline(always)]
    pub fn neg(&self) -> Fe {
        Fe::ZERO.sub(self)
    }

    #[inline(always)]
    pub fn mul(&self, o: &Fe) -> Fe {
        let a = &self.0;
        let b = &o.0;
        let mut t = [0u64; 8];
        for i in 0..4 {
            let mut carry = 0u128;
            for j in 0..4 {
                let v = t[i + j] as u128 + a[i] as u128 * b[j] as u128 + carry;
                t[i + j] = v as u64;
                carry = v >> 64;
            }
            t[i + 4] = carry as u64;
        }
        reduce(&t)
    }

    #[inline(always)]
    pub fn sqr(&self) -> Fe {
        self.mul(self)
    }

    /// Multiplicative inverse (Fermat: a^(p-2)). The inverse of zero is zero.
    pub fn inv(&self) -> Fe {
        let e = [P[0] - 2, P[1], P[2], P[3]];
        let mut r = Fe::ONE;
        for i in (0..4).rev() {
            for bit in (0..64).rev() {
                r = r.sqr();
                if (e[i] >> bit) & 1 == 1 {
                    r = r.mul(self);
                }
            }
        }
        r
    }
}

/// Reduces a 512-bit product modulo p using 2^256 = C (mod p).
#[inline(always)]
fn reduce(t: &[u64; 8]) -> Fe {
    let mut r = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let v = t[i] as u128 + t[i + 4] as u128 * C as u128 + carry;
        r[i] = v as u64;
        carry = v >> 64;
    }
    // carry < 2^34: fold it once more.
    let mut c2 = carry * C as u128;
    for limb in r.iter_mut() {
        let v = *limb as u128 + c2;
        *limb = v as u64;
        c2 = v >> 64;
    }
    if c2 != 0 {
        r = add_c(&r);
    }
    if ge_p(&r) {
        r = add_c(&r);
    }
    Fe(r)
}

/// Replaces every element with its inverse using one field inversion
/// (Montgomery's trick). `scratch` must be at least as long as `xs`.
/// No element may be zero.
pub fn batch_invert(xs: &mut [Fe], scratch: &mut [Fe]) {
    let n = xs.len();
    if n == 0 {
        return;
    }
    let mut acc = Fe::ONE;
    for i in 0..n {
        scratch[i] = acc;
        acc = acc.mul(&xs[i]);
    }
    let mut inv = acc.inv();
    for i in (0..n).rev() {
        let xi = xs[i];
        xs[i] = inv.mul(&scratch[i]);
        inv = inv.mul(&xi);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn rand_fe(rng: &mut impl Rng) -> Fe {
        loop {
            let mut b = [0u8; 32];
            rng.fill(&mut b);
            if let Some(f) = Fe::from_be_bytes(&b) {
                return f;
            }
        }
    }

    /// Algebraic identities on random values plus the edge values.
    /// (Agreement with k256 is checked through point arithmetic in secp.rs.)
    #[test]
    fn identities() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let pm1 = Fe([P[0] - 1, P[1], P[2], P[3]]);
        for _ in 0..2000 {
            let a = rand_fe(&mut rng);
            let b = rand_fe(&mut rng);
            let c = rand_fe(&mut rng);
            assert_eq!(a.add(&b).sub(&b), a);
            assert_eq!(a.sub(&b).add(&b), a);
            assert_eq!(a.mul(&b), b.mul(&a));
            assert_eq!(a.mul(&b.add(&c)), a.mul(&b).add(&a.mul(&c)));
            assert_eq!(a.mul(&b).mul(&c), a.mul(&b.mul(&c)));
            if !a.is_zero() {
                assert_eq!(a.mul(&a.inv()), Fe::ONE);
            }
            assert_eq!(a.add(&a.neg()), Fe::ZERO);
        }
        assert_eq!(pm1.add(&Fe::ONE), Fe::ZERO);
        assert_eq!(Fe::ZERO.sub(&Fe::ONE), pm1);
        assert_eq!(pm1.mul(&pm1), Fe::ONE); // (-1)^2
    }

    #[test]
    fn batch_inversion() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(2);
        let mut xs: Vec<Fe> = (0..257).map(|_| rand_fe(&mut rng)).collect();
        let orig = xs.clone();
        let mut scratch = vec![Fe::ZERO; xs.len()];
        batch_invert(&mut xs, &mut scratch);
        for (a, ai) in orig.iter().zip(xs.iter()) {
            assert_eq!(a.mul(ai), Fe::ONE);
        }
    }
}
