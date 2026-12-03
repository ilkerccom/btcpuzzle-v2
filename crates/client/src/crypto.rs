//! RSA encryption of found keys ("untrusted computer" mode).
//!
//! Compatible with v1: RSA-OAEP with SHA-1, output in standard base64, so
//! keys encrypted by either client decrypt the same way.

use base64::Engine;
use rsa::pkcs1::DecodeRsaPublicKey;
use rsa::pkcs8::DecodePublicKey;
use rsa::traits::PublicKeyParts;
use rsa::{Oaep, RsaPublicKey};

/// Smallest accepted modulus. A found puzzle key is worth a lot and may stay
/// encrypted for years; 1024-bit RSA (the v1 README example) is too weak.
pub const MIN_RSA_BITS: usize = 2048;

/// The 1024-bit example key from the v1 README: its private half is public.
const V1_EXAMPLE_MODULUS_PREFIX: &str =
    "MIGfMA0GCSqGSIb3DQEBAQUAA4GNADCBiQKBgQCZkY6nLcQf2OUGKk2qZO34dWhh";

pub struct Encryptor {
    key: RsaPublicKey,
}

impl Encryptor {
    /// Accepts "BEGIN PUBLIC KEY" (SPKI) and "BEGIN RSA PUBLIC KEY" (PKCS#1).
    pub fn from_pem(pem: &str) -> Result<Encryptor, String> {
        let pem = pem.trim();
        let key = RsaPublicKey::from_public_key_pem(pem)
            .or_else(|_| RsaPublicKey::from_pkcs1_pem(pem))
            .map_err(|e| format!("invalid RSA public key: {e}"))?;
        Ok(Encryptor { key })
    }

    /// Problems with the key that do not stop the client. Old templates and
    /// the v1 site's instructions use 1024-bit keys, so they keep working.
    pub fn weaknesses(&self, pem: &str) -> Vec<String> {
        let mut out = Vec::new();
        if pem.contains(V1_EXAMPLE_MODULUS_PREFIX) {
            out.push(
                "public_key is the example key from the v1 README, whose PRIVATE key is published: \
                 anyone can decrypt a key found with it. Create your own key pair."
                    .into(),
            );
        }
        let bits = self.key.n().bits();
        if bits < MIN_RSA_BITS {
            out.push(format!(
                "the RSA public key has only {bits} bits. Use at least {MIN_RSA_BITS} (4096 \
                 recommended) for new setups: openssl genrsa -out private.pem 4096"
            ));
        }
        out
    }

    pub fn encrypt(&self, text: &str) -> Result<String, String> {
        let mut rng = rand::thread_rng();
        let enc = self
            .key
            .encrypt(&mut rng, Oaep::new::<sha1::Sha1>(), text.as_bytes())
            .map_err(|e| format!("RSA encryption failed: {e}"))?;
        Ok(base64::engine::general_purpose::STANDARD.encode(enc))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The example key from the v1 README.
    const PUB: &str = "-----BEGIN PUBLIC KEY-----
MIGfMA0GCSqGSIb3DQEBAQUAA4GNADCBiQKBgQCZkY6nLcQf2OUGKk2qZO34dWhh
chPCe4htDumUDLo3+ZceZPBrFyKBeL7kuv+tp+sh5x78AhLuLGZjBdoV0Rzospqr
DXadt62qyNJpa7+ajtE0HRJmepis7QAurX5HcP4zszkzq2Y0u219whtwm/WDdE3p
5fuwuNwz8WkcQlXs9wIDAQAB
-----END PUBLIC KEY-----";

    const PRIV: &str = "-----BEGIN PRIVATE KEY-----
MIICdgIBADANBgkqhkiG9w0BAQEFAASCAmAwggJcAgEAAoGBAJmRjqctxB/Y5QYq
Tapk7fh1aGFyE8J7iG0O6ZQMujf5lx5k8GsXIoF4vuS6/62n6yHnHvwCEu4sZmMF
2hXRHOiymqsNdp23rarI0mlrv5qO0TQdEmZ6mKztAC6tfkdw/jOzOTOrZjS7bX3C
G3Cb9YN0Tenl+7C43DPxaRxCVez3AgMBAAECgYEAhEL01c945uTq+1Bb67FZs2+L
IsIZeprieOsrCTOc/rCcErVkyxb1xQS1hFH5+xpwTJa9/NXcb/0VgZt8pOWhOv1X
JKdQi960afjsOulHEw4fKktvbnTcJDpnKiSwG5vtKxH8f17hm3zgwLVZQggiFiGC
LQWiygl9s7wJh/sTQ0ECQQDvbff/ARMdrjuRor5qogzxi8fKqLRw1h3GTI6+0bAQ
huI7jMphcrHH5uD7Soyi7kVextH9CynIbZMuZ05CWCLpAkEApDJeado7hka6m22f
jMyDDONYpPNY8Sp9MoPIOeFUEf+7RlRc1AZLt1R6rbLeV6yF2u2VYUaFZVbt21kD
Objk3wJAQBN7Eii0d/YABSq7sQfrVN1mu6rIl4YF8+LbNOAjMVkXxH4aT1gFkg0M
2tOJrbT8pa+p1QGezf/dKscE36Z8uQJAAh34I6tBqziMPWbLcNhONENWKEJO+kUO
+jDCyyRBnj3K31xFGiK+pS18q3Kr9TtvOmRn0apEHAtj47khFoRwxwJAIpeEHGzS
dh1lMhUv4VPXlf2/TORZYpDpPEDJ6oN0O3d5jqsCBxBoXS/qkcGL+ExsBihdUoju
DGZ9adIJB8aINg==
-----END PRIVATE KEY-----";

    #[test]
    fn warns_about_the_published_v1_example_key() {
        // Still accepted: old templates must keep starting.
        let e = Encryptor::from_pem(PUB).unwrap();
        let w = e.weaknesses(PUB);
        assert!(w.iter().any(|m| m.contains("example key")), "{w:?}");
    }

    #[test]
    fn warns_about_short_keys_and_accepts_long_ones() {
        use rsa::pkcs8::EncodePublicKey;
        let pem = |bits| {
            rsa::RsaPrivateKey::new(&mut rand::thread_rng(), bits)
                .unwrap()
                .to_public_key()
                .to_public_key_pem(rsa::pkcs8::LineEnding::LF)
                .unwrap()
        };
        let short = pem(1024);
        let w = Encryptor::from_pem(&short).unwrap().weaknesses(&short);
        assert!(w.iter().any(|m| m.contains("1024 bits")), "{w:?}");
        let long = pem(2048);
        assert!(Encryptor::from_pem(&long)
            .unwrap()
            .weaknesses(&long)
            .is_empty());
    }

    /// v1 format compatibility: what v1 encrypted, the same key decrypts.
    #[test]
    fn encrypt_then_decrypt() {
        use rsa::pkcs8::DecodePrivateKey;
        let e = Encryptor::from_pem(PUB).unwrap();
        let ct = e
            .encrypt("00000000000000000000000000000000000000000000000000000022382FACD0")
            .unwrap();
        let raw = base64::engine::general_purpose::STANDARD
            .decode(ct)
            .unwrap();
        let sk = rsa::RsaPrivateKey::from_pkcs8_pem(PRIV).unwrap();
        let pt = sk.decrypt(Oaep::new::<sha1::Sha1>(), &raw).unwrap();
        assert_eq!(
            String::from_utf8(pt).unwrap(),
            "00000000000000000000000000000000000000000000000000000022382FACD0"
        );
    }
}
