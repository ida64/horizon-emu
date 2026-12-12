//! RSA-OAEP with SHA-256 and MGF1-SHA-256 (RFC 8017, section 7.1) over
//! 2048-bit keys, with the label given by its hash: both random value
//! exchanges of the game card link carry their values this way, and the
//! label hash is one of the secrets the two sides share
//! ([`super::session::LinkKeys::rsa_oaep_label_hash`]).

use rsa::BigUint;
use sha2::{Digest, Sha256};

pub const SIZE: usize = 0x100;
const HASH: usize = 32;

/// Encrypts `message` to the key `modulus` (big-endian) and `exponent`
/// with `seed` as the OAEP seed. `None` if the message is too long or not
/// below the modulus once encoded.
pub fn encrypt(
    modulus: &[u8; SIZE],
    exponent: &BigUint,
    label_hash: &[u8; HASH],
    message: &[u8],
    seed: &[u8; HASH],
) -> Option<[u8; SIZE]> {
    if message.len() > SIZE - 2 * HASH - 2 {
        return None;
    }
    let mut db = vec![0; SIZE - HASH - 1];
    db[..HASH].copy_from_slice(label_hash);
    let one = db.len() - message.len() - 1;
    db[one] = 1;
    db[one + 1..].copy_from_slice(message);
    mask(&mut db, seed);
    let mut masked_seed = *seed;
    mask(&mut masked_seed, &db);
    let mut encoded = [0; SIZE];
    encoded[1..=HASH].copy_from_slice(&masked_seed);
    encoded[HASH + 1..].copy_from_slice(&db);
    power(&encoded, exponent, modulus)
}

/// Decrypts `ciphertext` with the private exponent `exponent` of the key
/// `modulus`. `None` if it does not decode under `label_hash`.
pub fn decrypt(
    modulus: &[u8; SIZE],
    exponent: &BigUint,
    label_hash: &[u8; HASH],
    ciphertext: &[u8; SIZE],
) -> Option<Vec<u8>> {
    let encoded = power(ciphertext, exponent, modulus)?;
    let (masked_seed, db) = encoded[1..].split_at(HASH);
    let mut seed: [u8; HASH] = masked_seed.try_into().expect("a hash");
    mask(&mut seed, db);
    let mut db = db.to_vec();
    mask(&mut db, &seed);
    if encoded[0] != 0 || db[..HASH] != label_hash[..] {
        return None;
    }
    let rest = &db[HASH..];
    let one = rest.iter().position(|&byte| byte != 0)?;
    (rest[one] == 1).then(|| rest[one + 1..].to_vec())
}

/// `base ^ exponent mod modulus`, big-endian at the modulus's size; `None`
/// if `base` is not below the modulus.
pub fn power(base: &[u8; SIZE], exponent: &BigUint, modulus: &[u8; SIZE]) -> Option<[u8; SIZE]> {
    let modulus = BigUint::from_bytes_be(modulus);
    let base = BigUint::from_bytes_be(base);
    if base >= modulus {
        return None;
    }
    let bytes = base.modpow(exponent, &modulus).to_bytes_be();
    let mut out = [0; SIZE];
    out[SIZE - bytes.len()..].copy_from_slice(&bytes);
    Some(out)
}

/// XORs MGF1-SHA-256 of `seed` into `data`.
fn mask(data: &mut [u8], seed: &[u8]) {
    for (counter, chunk) in data.chunks_mut(HASH).enumerate() {
        let block = Sha256::new()
            .chain_update(seed)
            .chain_update((counter as u32).to_be_bytes())
            .finalize();
        for (byte, mask) in chunk.iter_mut().zip(block) {
            *byte ^= mask;
        }
    }
}
