//! Legacy P2PKH addresses (the format of every puzzle and proof address).

/// Decodes a mainnet P2PKH address (`1...`) into its 20-byte hash160.
pub fn decode_p2pkh(addr: &str) -> Result<[u8; 20], String> {
    let raw = bs58::decode(addr.trim())
        .with_check(Some(0x00))
        .into_vec()
        .map_err(|e| format!("invalid address '{addr}': {e}"))?;
    // With a version check, bs58 keeps the version byte in the output.
    let payload = match raw.len() {
        21 => &raw[1..],
        20 => &raw[..],
        _ => return Err(format!("invalid address '{addr}': unexpected length")),
    };
    Ok(payload.try_into().unwrap())
}

/// Encodes a hash160 as a mainnet P2PKH address.
pub fn encode_p2pkh(h160: &[u8; 20]) -> String {
    let mut v = Vec::with_capacity(21);
    v.push(0x00);
    v.extend_from_slice(h160);
    bs58::encode(v).with_check().into_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        // Compressed address of private key 1.
        let a = "1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH";
        let h = decode_p2pkh(a).unwrap();
        assert_eq!(hex::encode(h), "751e76e8199196d454941c45d1b3a323f1433bd6");
        assert_eq!(encode_p2pkh(&h), a);
        assert!(decode_p2pkh("1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMX").is_err());
    }
}
