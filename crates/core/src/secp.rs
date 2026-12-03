//! secp256k1 points in affine form on top of [`Fe`].
//!
//! Scalar multiplication (used once per chunk) is delegated to the audited
//! `k256` crate. The hot loop, consecutive point additions, uses our own
//! field code, which is what the GPU kernels mirror.

use crate::field::Fe;
use crate::hash::hash160;
use crate::u256::U256;
use k256::elliptic_curve::sec1::ToEncodedPoint;
use k256::elliptic_curve::PrimeField;
use k256::{ProjectivePoint, Scalar};

/// Group order n.
pub const N: U256 = U256([
    0xBFD2_5E8C_D036_4141,
    0xBAAE_DCE6_AF48_A03B,
    0xFFFF_FFFF_FFFF_FFFE,
    0xFFFF_FFFF_FFFF_FFFF,
]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affine {
    pub x: Fe,
    pub y: Fe,
}

impl Affine {
    /// 33-byte compressed SEC1 encoding.
    pub fn to_compressed(&self) -> [u8; 33] {
        let mut out = [0u8; 33];
        out[0] = if self.y.is_odd() { 0x03 } else { 0x02 };
        out[1..].copy_from_slice(&self.x.to_be_bytes());
        out
    }

    pub fn hash160_compressed(&self) -> [u8; 20] {
        hash160(&self.to_compressed())
    }

    pub fn neg(&self) -> Affine {
        Affine {
            x: self.x,
            y: self.y.neg(),
        }
    }
}

/// k·G for 1 <= k < n. Returns `None` for 0 or k >= n.
pub fn mul_g(k: &U256) -> Option<Affine> {
    if k.is_zero() || *k >= N {
        return None;
    }
    let s = Option::<Scalar>::from(Scalar::from_repr(k.to_be_bytes().into()))?;
    let p = (ProjectivePoint::GENERATOR * s).to_affine();
    let ep = p.to_encoded_point(false);
    let x = Fe::from_be_bytes(ep.x()?[..].try_into().ok()?)?;
    let y = Fe::from_be_bytes(ep.y()?[..].try_into().ok()?)?;
    Some(Affine { x, y })
}

/// Generic affine addition (slow; tests and edge cases only).
/// Returns `None` for the point at infinity.
pub fn add(a: &Affine, b: &Affine) -> Option<Affine> {
    let lambda = if a.x == b.x {
        if a.y != b.y || a.y.is_zero() {
            return None;
        }
        // Doubling: 3x^2 / 2y
        let three_x2 = a.x.sqr().mul(&Fe([3, 0, 0, 0]));
        three_x2.mul(&a.y.add(&a.y).inv())
    } else {
        b.y.sub(&a.y).mul(&b.x.sub(&a.x).inv())
    };
    let x3 = lambda.sqr().sub(&a.x).sub(&b.x);
    let y3 = lambda.mul(&a.x.sub(&x3)).sub(&a.y);
    Some(Affine { x: x3, y: y3 })
}

/// Precomputed affine multiples i·G for i = 1..=len.
pub struct GTable {
    pub pts: Vec<Affine>,
}

impl GTable {
    pub fn new(len: usize) -> GTable {
        let g = mul_g(&U256::ONE).unwrap();
        let mut pts = Vec::with_capacity(len);
        pts.push(g);
        let mut acc = g;
        for _ in 1..len {
            acc = add(&acc, &g).expect("i*G is never infinity for small i");
            pts.push(acc);
        }
        GTable { pts }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_points() {
        // 1*G compressed
        let g = mul_g(&U256::ONE).unwrap();
        assert_eq!(
            hex::encode(g.to_compressed()),
            "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"
        );
        // n-1 = -G
        let nm1 = N.sub(&U256::ONE);
        assert_eq!(mul_g(&nm1).unwrap(), g.neg());
        assert!(mul_g(&N).is_none());
        assert!(mul_g(&U256::ZERO).is_none());
    }

    #[test]
    fn table_matches_scalar_mult() {
        let t = GTable::new(64);
        for (i, p) in t.pts.iter().enumerate() {
            assert_eq!(*p, mul_g(&U256::from_u128(i as u128 + 1)).unwrap());
        }
    }

    #[test]
    fn addition_matches_scalar_mult() {
        let a = U256::from_hex("22382facd0").unwrap();
        let b = U256::from_hex("b862a62e5f0c").unwrap();
        let (ab, _) = a.add(&b);
        let pa = mul_g(&a).unwrap();
        let pb = mul_g(&b).unwrap();
        assert_eq!(add(&pa, &pb).unwrap(), mul_g(&ab).unwrap());
        assert_eq!(add(&pa, &pa).unwrap(), mul_g(&a.add(&a).0).unwrap());
        assert!(add(&pa, &pa.neg()).is_none());
    }
}
