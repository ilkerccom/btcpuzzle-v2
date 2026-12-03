//! Operator signatures (Ed25519) and the operator fingerprint.
//!
//! The operator signs kangaroo parameters and job bases offline; clients
//! accept only what verifies against the operator key built into them.

use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use sha2::{Digest, Sha256};

/// Short, human-comparable fingerprint of an operator public key:
/// first 10 bytes of SHA-256(key), upper-case hex in groups of four.
pub fn fingerprint(public_key: &[u8; 32]) -> String {
    let h = Sha256::digest(public_key);
    let hex = hex::encode_upper(&h[..10]);
    hex.as_bytes()
        .chunks(4)
        .map(|c| std::str::from_utf8(c).unwrap())
        .collect::<Vec<_>>()
        .join("-")
}

/// Verifies a hex Ed25519 signature of `message` by `public_key`.
pub fn verify(public_key: &[u8; 32], message: &str, signature_hex: &str) -> bool {
    let Ok(key) = VerifyingKey::from_bytes(public_key) else {
        return false;
    };
    let Ok(raw) = hex::decode(signature_hex.trim()) else {
        return false;
    };
    let Ok(bytes) = <[u8; 64]>::try_from(raw.as_slice()) else {
        return false;
    };
    key.verify(message.as_bytes(), &Signature::from_bytes(&bytes))
        .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::{Signer, SigningKey};

    #[test]
    fn sign_verify_and_fingerprint() {
        let sk = SigningKey::from_bytes(&[7u8; 32]);
        let pk = sk.verifying_key().to_bytes();
        let sig = hex::encode(sk.sign(b"hello").to_bytes());
        assert!(verify(&pk, "hello", &sig));
        assert!(!verify(&pk, "hellp", &sig));
        let fp = fingerprint(&pk);
        assert_eq!(fp.len(), 24);
        assert_eq!(fp.matches('-').count(), 4);
    }
}
