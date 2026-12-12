//! A research trust chain for the game card path: keys made from a seed
//! (the key file's `gamecard_research_seed`) that stand in for Nintendo's,
//! so that a game card image signed with them, read through a controller
//! chip that holds them, mounts on the virtual console.
//!
//! Nintendo's chain has three roots, which FS keeps in its image and checks
//! against:
//!
//! - the CA of the controller chip's certificate ("LOTUS_CA1"), which FS
//!   checks the certificate the chip serves against (`ReceiveCertificate`,
//!   FS `FUN_00191da0`), before it encrypts its random value to the key in
//!   it;
//! - the CA of a card's certificate (`xci_cert_pubk`), and
//! - the CA of card headers (`xci_header_pubk`).
//!
//! The private keys of all three, and the chip's own private key, exist
//! only at Nintendo and in each chip. This chain has its own: three CAs, a
//! chip key with a certificate from the first, all RSA-2048 with exponent
//! 65537, each generated from the seed and what it is for. With the
//! machine's `--gamecard-research` the emulator puts their moduli in place
//! of Nintendo's in FS, in guest memory ([`crate::machine`]), and the chip
//! holds the chain's key and certificate; `sign-gamecard` signs an image's
//! header and makes its certificate with the chain's CAs.
//!
//! Nothing of this is Nintendo's or passes a check of Nintendo's: a real
//! console rejects all of it.

use std::{
    fs::{File, OpenOptions},
    io,
    os::unix::fs::FileExt,
    path::Path,
    sync::{Arc, LazyLock, Mutex},
};

use rand_chacha::{ChaCha20Rng, rand_core::SeedableRng};
use rsa::{BigUint, RsaPrivateKey, traits::PublicKeyParts};
use sha2::{Digest, Sha256};

use crate::der::{
    COMMON_NAME, COUNTRY, ORGANIZATION, ORGANIZATIONAL_UNIT, SHA256_WITH_RSA, algorithm, element,
    integer, modulus_2048, name, rsa_public_key_info, sequence, sign_sha256, signed_certificate,
};

const PUBLIC_EXPONENT: u32 = 65537;
/// What each key's seed is derived from besides the chain's seed.
const LABEL: &[u8] = b"horizon-emu game card research chain\0";
const ORGANIZATION_NAME: &str = "horizon-emu";
const UNIT: &str = "game card research";
/// CHOICE: valid from the console's release to the end of the last year a
/// `UTCTime` can name, both `UTCTime` as in Nintendo's.
const NOT_BEFORE: &str = "170303000000Z";
const NOT_AFTER: &str = "491231235959Z";

pub struct ResearchChain {
    seed: [u8; 32],
    /// Stands in for "LOTUS_CA1".
    pub lotus_ca: RsaPrivateKey,
    /// The chip's key, and its certificate from [`Self::lotus_ca`].
    pub chip: RsaPrivateKey,
    pub chip_certificate: Vec<u8>,
    /// Stands in for the CA of card certificates.
    pub card_ca: RsaPrivateKey,
    /// Stands in for the CA of card headers.
    pub header_ca: RsaPrivateKey,
}

impl ResearchChain {
    /// The chain `seed` makes; the same every time. Generating four keys
    /// takes a while: chains are kept once made.
    pub fn derive(seed: &[u8; 32]) -> Arc<Self> {
        static MADE: LazyLock<Mutex<Vec<([u8; 32], Arc<ResearchChain>)>>> =
            LazyLock::new(Default::default);
        let mut made = MADE.lock().unwrap();
        if let Some((_, chain)) = made.iter().find(|(made, _)| made == seed) {
            return Arc::clone(chain);
        }
        let key = |purpose: &[u8]| generate(seed, purpose);
        let lotus_ca = key(b"lotus ca");
        let chip = key(b"lotus chip");
        let chip_certificate = chip_certificate(&chip, &lotus_ca, seed);
        let chain = Arc::new(Self {
            seed: *seed,
            lotus_ca,
            chip,
            chip_certificate,
            card_ca: key(b"card ca"),
            header_ca: key(b"header ca"),
        });
        made.push((*seed, Arc::clone(&chain)));
        chain
    }

    /// Signs a card header in place: `page` is page 0 of a card image, the
    /// signature over the header after it, RSASSA-PKCS1-v1_5 with SHA-256
    /// (what FS checks, Atmosphère's `GcCrypto::VerifyCardHeader`).
    pub fn sign_header(&self, page: &mut [u8; 0x200]) {
        let signature = sign_sha256(&self.header_ca, &page[0x100..]);
        page[..0x100].copy_from_slice(&signature);
    }

    /// A card certificate (`T1CardCertificate`: signature, then the magic
    /// `CERT`, a version, the KEK index, flags, the card's device ID, an IV
    /// and a key, then reserved bytes and 0x200 bytes of padding), signed
    /// over its body by the chain's card CA.
    pub fn card_certificate(&self, kek_index: u8, device_id: &[u8; 16]) -> [u8; 0x400] {
        let mut certificate = [0; 0x400];
        let body = &mut certificate[0x100..0x200];
        body[..4].copy_from_slice(b"CERT");
        body[8] = kek_index;
        body[0x10..0x20].copy_from_slice(device_id);
        let signature = sign_sha256(&self.card_ca, &certificate[0x100..0x200]);
        certificate[..0x100].copy_from_slice(&signature);
        certificate
    }

    /// The moduli that take the place of Nintendo's: chip CA, card CA,
    /// header CA.
    pub fn moduli(&self) -> [[u8; 0x100]; 3] {
        [
            modulus_2048(&self.lotus_ca),
            modulus_2048(&self.card_ca),
            modulus_2048(&self.header_ca),
        ]
    }

    /// Writes `target`, a copy of the card image `source` made to mount
    /// through the research chain (what `sign-gamecard` does):
    ///
    /// - with a key area before the ROM ([`super::card`]), added if the
    ///   image has none, its initial data kept, or made if there was none:
    ///   the header's package ID, then 0x2C bytes that follow from the seed
    ///   and the package ID, then zeros (only its hash and the zeros after
    ///   its first 0x3C bytes are checked);
    /// - the header's `initial_data_hash` that of the initial data;
    /// - a card certificate from the chain's card CA, of the header's KEK
    ///   index, in the certificate page;
    /// - the header signed by the chain's header CA.
    ///
    /// Nothing else changes.
    pub fn sign_image(&self, source: &Path, target: &Path) -> io::Result<Signed> {
        let seed = &self.seed;
        const KEY_AREA: u64 = 0x1000;
        let input = File::open(source)?;
        let mut magic = [0; 4];
        let had_key_area = if input.read_exact_at(&mut magic, 0x100).is_ok() && &magic == b"HEAD" {
            false
        } else if input.read_exact_at(&mut magic, KEY_AREA + 0x100).is_ok() && &magic == b"HEAD" {
            true
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a game card image: no card header (HEAD) at 0x100 or, after a key area, \
                 0x1100",
            ));
        };
        let output = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(target)?;
        // The ROM after a key area, by the 1 MiB.
        let rom = if had_key_area { KEY_AREA } else { 0 };
        let length = input.metadata()?.len() - rom;
        let mut buffer = vec![0; 1 << 20];
        let mut done = 0;
        while done < length {
            let piece = &mut buffer[..(length - done).min(1 << 20) as usize];
            input.read_exact_at(piece, rom + done)?;
            output.write_all_at(piece, KEY_AREA + done)?;
            done += piece.len() as u64;
        }

        let mut page = [0; 0x200];
        output.read_exact_at(&mut page, KEY_AREA)?;
        let package_id: [u8; 8] = page[0x110..0x118].try_into().expect("8 bytes");
        let mut initial_data = [0; 0x200];
        let had_initial_data = had_key_area && {
            input.read_exact_at(&mut initial_data, 0)?;
            initial_data.iter().any(|&byte| byte != 0)
        };
        if !had_initial_data {
            initial_data = [0; 0x200];
            initial_data[..8].copy_from_slice(&package_id);
            let filler = Sha256::new()
                .chain_update(LABEL)
                .chain_update(b"initial data")
                .chain_update(seed)
                .chain_update(package_id)
                .finalize();
            initial_data[0x10..0x30].copy_from_slice(&filler);
            initial_data[0x30..0x3C].copy_from_slice(&filler[..0xC]);
        }
        output.write_all_at(&initial_data, 0)?;
        page[0x160..0x180].copy_from_slice(&Sha256::digest(initial_data));
        self.sign_header(&mut page);
        output.write_all_at(&page, KEY_AREA)?;

        let device_id: [u8; 16] = Sha256::new()
            .chain_update(LABEL)
            .chain_update(b"card device id")
            .chain_update(seed)
            .chain_update(package_id)
            .finalize()[..16]
            .try_into()
            .expect("16 bytes");
        let certificate = self.card_certificate(page[0x10C] & 0xF, &device_id);
        output.write_all_at(&certificate[..0x200], KEY_AREA + 0x7000)?;
        Ok(Signed {
            had_key_area,
            had_initial_data,
            package_id,
        })
    }
}

/// What [`ResearchChain::sign_image`] found and did.
pub struct Signed {
    pub had_key_area: bool,
    pub had_initial_data: bool,
    pub package_id: [u8; 8],
}

fn generate(seed: &[u8; 32], purpose: &[u8]) -> RsaPrivateKey {
    let seed: [u8; 32] = Sha256::new()
        .chain_update(LABEL)
        .chain_update(purpose)
        .chain_update(seed)
        .finalize()
        .into();
    RsaPrivateKey::new_with_exp(
        &mut ChaCha20Rng::from_seed(seed),
        2048,
        &BigUint::from(PUBLIC_EXPONENT),
    )
    .expect("a 2048-bit key can be generated")
}

/// The chip's certificate: an X.509 v3 certificate of `chip`'s key, issued
/// by `ca`, of the shape of Nintendo's chip certificate. FS does not parse
/// it as DER but walks its elements in order and takes them by position
/// (`FUN_00192cc0`: the signed part is element 1, the serial number element
/// 4, at most 16 bytes, the modulus element 0x33, the exponent 0x34, the
/// signature 0x38), so the certificate has Nintendo's: names of four
/// attributes each (country, organization, unit, common name), no
/// extensions.
fn chip_certificate(chip: &RsaPrivateKey, ca: &RsaPrivateKey, seed: &[u8; 32]) -> Vec<u8> {
    let mut serial: [u8; 16] = Sha256::new()
        .chain_update(LABEL)
        .chain_update(b"serial")
        .chain_update(seed)
        .finalize()[..16]
        .try_into()
        .expect("16 bytes");
    // Positive, and all sixteen bytes significant.
    serial[0] = serial[0] & 0x7F | 0x40;
    let name_of = |common_name| {
        name(&[
            (COUNTRY, "ZZ"),
            (ORGANIZATION, ORGANIZATION_NAME),
            (ORGANIZATIONAL_UNIT, UNIT),
            (COMMON_NAME, common_name),
        ])
    };
    let tbs = sequence(&[
        element(0xA0, &integer(&[2])),
        integer(&serial),
        algorithm(SHA256_WITH_RSA),
        name_of("research LOTUS CA"),
        sequence(&[
            element(0x17, NOT_BEFORE.as_bytes()),
            element(0x17, NOT_AFTER.as_bytes()),
        ]),
        name_of("LOTUS3"),
        rsa_public_key_info(chip.n(), chip.e()),
    ]);
    signed_certificate(tbs, ca)
}

#[cfg(test)]
mod tests {
    use rsa::RsaPublicKey;

    use super::*;
    use crate::der::sha256_pkcs1v15;

    fn chain() -> Arc<ResearchChain> {
        ResearchChain::derive(&[7; 32])
    }

    #[test]
    fn a_seed_makes_the_same_chain_and_another_seed_another() {
        assert_eq!(chain().moduli(), ResearchChain::derive(&[7; 32]).moduli());
        let other = ResearchChain::derive(&[8; 32]);
        for (mine, theirs) in chain().moduli().iter().zip(other.moduli()) {
            assert_ne!(mine, &theirs);
        }
    }

    /// The elements of `certificate` in the order FS walks them
    /// (`FUN_00192cc0`): into every constructed element, and into a BIT
    /// STRING that holds one; `(tag, content)` each.
    fn walk(certificate: &[u8]) -> Vec<(u8, &[u8])> {
        let mut found = Vec::new();
        let mut at = certificate;
        while let Some((tag, _, content, _)) = crate::der::read(at) {
            found.push((tag, content));
            let header = at.len()
                - crate::der::read(at).unwrap().2.len()
                - crate::der::read(at).unwrap().3.len();
            at = if tag & 0x20 != 0 {
                &at[header..]
            } else if tag == 3 && content.get(1) == Some(&0x30) {
                &at[header + 1..]
            } else {
                &at[header + content.len()..]
            };
        }
        found
    }

    #[test]
    fn fs_finds_the_chip_key_where_it_looks_for_it() {
        let chain = chain();
        let elements = walk(&chain.chip_certificate);
        assert_eq!(elements[4].0, 2);
        assert!(elements[4].1.len() <= 17);
        let modulus = elements[0x33].1;
        assert_eq!(modulus.len(), 0x101);
        assert_eq!(modulus[1..], modulus_2048(&chain.chip));
        assert_eq!(elements[0x34].1, [1, 0, 1]);
        assert_eq!(elements[0x38].0, 3);
        assert_eq!(elements.len(), 0x39);
    }

    #[test]
    fn signatures_verify_with_the_moduli_that_replace_nintendos() {
        let chain = chain();
        let [lotus_ca, card_ca, header_ca] = chain.moduli();
        let public = |modulus: &[u8; 0x100]| {
            RsaPublicKey::new(
                BigUint::from_bytes_be(modulus),
                BigUint::from(PUBLIC_EXPONENT),
            )
            .unwrap()
        };

        let mut page = [0x5A; 0x200];
        chain.sign_header(&mut page);
        public(&header_ca)
            .verify(
                sha256_pkcs1v15(),
                &Sha256::digest(&page[0x100..]),
                &page[..0x100],
            )
            .unwrap();

        let certificate = chain.card_certificate(1, &[3; 16]);
        assert_eq!(&certificate[0x100..0x104], b"CERT");
        assert_eq!(certificate[0x108], 1);
        public(&card_ca)
            .verify(
                sha256_pkcs1v15(),
                &Sha256::digest(&certificate[0x100..0x200]),
                &certificate[..0x100],
            )
            .unwrap();

        // The chip certificate: issued by the chip CA, for the chip's key.
        let (_, _, content, _) = crate::der::read(&chain.chip_certificate).unwrap();
        let (_, tbs, _, rest) = crate::der::read(content).unwrap();
        let (_, _, _, rest) = crate::der::read(rest).unwrap();
        let (_, _, signature, _) = crate::der::read(rest).unwrap();
        public(&lotus_ca)
            .verify(sha256_pkcs1v15(), &Sha256::digest(tbs), &signature[1..])
            .unwrap();
        let info = crate::der::subject_public_key_info(&chain.chip_certificate).unwrap();
        assert_eq!(info, rsa_public_key_info(chain.chip.n(), chain.chip.e()));
    }
}
