//! The console's game card identity: the RSA key pair with which it talks
//! to the game card controller chip, and its certificate.
//!
//! # What the firmware reads
//!
//! `settings` serves both through `set:cal`: command 18 the key (the
//! extended game card key at `0x3C20`, [`super::EXTENDED_GAME_CARD_KEY`],
//! or the old one at `0x2320` when its CRC fails), command 19 the
//! certificate (`0x400` bytes at `0x2440`, hashed). FS takes them when its
//! game card library starts (`FUN_00186070`):
//!
//! - the key data's last four bytes are its generation; FS has `spl`
//!   derive an access key from the kek source at FS data `0x1fd4d8`, the
//!   generation, and option `0x40` (sealed for importing the Lotus key; or
//!   `0x41`, device-unique, from generation 1 on), then has the monitor
//!   import the key, the data before the generation, with the key source of
//!   a retail console (FS data `0x1fd4f8`; `FUN_001ca830`,
//!   `DecryptAndStoreGcKey`). The monitor keeps the private exponent and
//!   decrypts the chip's random value with it later (`DecryptGcMessage`);
//! - the certificate goes to the chip as it is (`SendSocCertificate`), its
//!   modulus at `0x130` (Atmosphère's `Ca10Certificate` layout), and FS
//!   keeps that modulus for the decryption (`FUN_001911f0`).
//!
//! # What the virtual console has
//!
//! A console's game card identity comes from Nintendo's factory; the chip
//! of a real console would not accept another. This one is MADE UP, a
//! CHOICE so that FS has a key pair for the link with the emulator's chip
//! ([`crate::soc::gamecard`], which does not check the certificate's
//! signature): an RSA-2048 key with exponent 65537 generated from a seed
//! that is a function of the device ID, wrapped in key generation 0 (the
//! format of the monitor's non-device-unique kek), and an unsigned
//! certificate carrying its modulus and exponent.

use rand_chacha::{ChaCha20Rng, rand_core::SeedableRng};
use rsa::{BigUint, RsaPrivateKey};
use sha2::{Digest, Sha256};

use super::super::NandError;
use crate::{
    der::{modulus_2048, private_exponent_2048},
    keys::{Key, KeySet},
    secmon::crypto::{self, CryptoError, SEAL_IMPORT_LOTUS_KEY},
};

/// Bytes of the key data: the wrapped private exponent, then the key
/// generation.
pub const KEY_SIZE: usize = WRAPPED_SIZE + 4;
const WRAPPED_SIZE: usize = MODULUS_SIZE + crypto::DEVICE_UNIQUE_DATA_OVERHEAD;
const MODULUS_SIZE: usize = 0x100;
pub const CERTIFICATE_SIZE: usize = 0x400;
/// Where the certificate has its modulus and exponent.
const CERTIFICATE_MODULUS: usize = 0x130;
const CERTIFICATE_EXPONENT: usize = 0x230;

const KEY_GENERATION: u32 = 0;
const PUBLIC_EXPONENT: u32 = 65537;
const SEED_LABEL: &[u8] = b"horizon-emu stand-in game card identity\0";

pub struct GameCardIdentity {
    key: RsaPrivateKey,
    seed: [u8; 32],
}

impl GameCardIdentity {
    /// The identity of the console `device_id` names; the same every time.
    pub fn generate(device_id: u64) -> Self {
        let seed: [u8; 32] = Sha256::new()
            .chain_update(SEED_LABEL)
            .chain_update(device_id.to_be_bytes())
            .finalize()
            .into();
        let key = RsaPrivateKey::new_with_exp(
            &mut ChaCha20Rng::from_seed(seed),
            MODULUS_SIZE * 8,
            &BigUint::from(PUBLIC_EXPONENT),
        )
        .expect("a 2048-bit key can be generated");
        Self { key, seed }
    }

    pub fn key(&self) -> &RsaPrivateKey {
        &self.key
    }

    /// The certificate of command 19: no signature, the modulus at 0x130
    /// and the public exponent, big-endian, at 0x230.
    pub fn certificate(&self) -> [u8; CERTIFICATE_SIZE] {
        let mut certificate = [0; CERTIFICATE_SIZE];
        certificate[CERTIFICATE_MODULUS..][..MODULUS_SIZE]
            .copy_from_slice(&modulus_2048(&self.key));
        certificate[CERTIFICATE_EXPONENT..][..3].copy_from_slice(&[1, 0, 1]);
        certificate
    }

    /// The key data of command 18 for the console `device_id` names, with
    /// `keys` its key set: the private exponent wrapped as the monitor
    /// unwraps it for FS, then the key generation.
    pub fn wrapped_key(&self, keys: &KeySet, device_id: u64) -> Result<[u8; KEY_SIZE], NandError> {
        let iv: Key = Sha256::new()
            .chain_update(self.seed)
            .chain_update(b"iv")
            .finalize()[..16]
            .try_into()
            .expect("16 bytes");
        let wrapped = crypto::seal_device_unique_data(
            &wrapping_key(keys)?,
            &iv,
            &private_exponent_2048(&self.key),
            device_id,
        );
        let mut data = [0; KEY_SIZE];
        data[..WRAPPED_SIZE].copy_from_slice(&wrapped);
        data[WRAPPED_SIZE..].copy_from_slice(&KEY_GENERATION.to_le_bytes());
        Ok(data)
    }
}

/// What the monitor opens the key data with for FS on the console `keys`
/// describes.
fn wrapping_key(keys: &KeySet) -> Result<Key, NandError> {
    let game_card = keys.game_card();
    let kek_source = game_card
        .rsa_kekek_source
        .as_ref()
        .ok_or(NandError::GameCardKey(
            "gc_rsa_kekek_source is not in the key file",
        ))?;
    let key_source = game_card
        .rsa_kek_source
        .as_ref()
        .ok_or(NandError::GameCardKey(
            "gc_rsa_kek_source is not in the key file",
        ))?;
    crypto::device_unique_data_key(
        keys,
        kek_source,
        key_source,
        KEY_GENERATION.into(),
        crypto::kek_option(SEAL_IMPORT_LOTUS_KEY),
    )
    .map_err(|error| match error {
        CryptoError::Unimplemented(what) => NandError::GameCardKey(what),
        CryptoError::InvalidArgument => unreachable!("the option is a valid one"),
    })
}

#[cfg(test)]
mod tests {
    use rsa::traits::PrivateKeyParts;

    use super::*;
    use crate::secmon::crypto::Crypto;

    const DEVICE_ID: u64 = 0x0012_3456_789A_BCDE;

    fn keys() -> KeySet {
        let text = super::super::ssl::tests::key_file()
            + "gc_rsa_kekek_source = 00112233445566778899aabbccddeeff\n\
               gc_rsa_kek_source = ffeeddccbbaa99887766554433221100\n";
        KeySet::parse(&text).unwrap()
    }

    #[test]
    fn the_monitor_imports_the_key_for_fs_and_it_matches_the_certificate() {
        let keys = keys();
        let identity = GameCardIdentity::generate(DEVICE_ID);
        let data = identity.wrapped_key(&keys, DEVICE_ID).unwrap();
        assert_eq!(data[WRAPPED_SIZE..], KEY_GENERATION.to_le_bytes());

        let mut crypto = Crypto::new(keys.clone(), [0x5A; 16]);
        let access_key = crypto
            .generate_aes_kek(keys.game_card().rsa_kekek_source.as_ref().unwrap(), 0, 0x40)
            .unwrap();
        let mut wrapped = data[..WRAPPED_SIZE].to_vec();
        crypto
            .decrypt_device_unique_data(
                0,
                &access_key,
                keys.game_card().rsa_kek_source.as_ref().unwrap(),
                &mut wrapped,
                DEVICE_ID,
            )
            .unwrap_err();
        // Mode 1 is the Lotus key's; mode 0 refuses an access key sealed for
        // it, as on hardware.
        crypto
            .decrypt_device_unique_data(
                1,
                &access_key,
                keys.game_card().rsa_kek_source.as_ref().unwrap(),
                &mut data[..WRAPPED_SIZE].to_vec(),
                DEVICE_ID,
            )
            .unwrap();

        let certificate = identity.certificate();
        let modulus = BigUint::from_bytes_be(&certificate[0x130..0x230]);
        assert_eq!(&modulus, rsa::traits::PublicKeyParts::n(identity.key()));
        let message = BigUint::from(0x1234_5678u32);
        let signed = message.modpow(identity.key().d(), &modulus);
        assert_eq!(
            signed.modpow(&BigUint::from(PUBLIC_EXPONENT), &modulus),
            message
        );
    }

    #[test]
    fn wrapping_names_the_missing_source() {
        let keys = KeySet::parse(&super::super::ssl::tests::key_file()).unwrap();
        assert!(matches!(
            GameCardIdentity::generate(DEVICE_ID).wrapped_key(&keys, DEVICE_ID),
            Err(NandError::GameCardKey(what)) if what.starts_with("gc_rsa_kekek_source")
        ));
    }
}
