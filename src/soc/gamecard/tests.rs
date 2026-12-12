//! The controller chip driven as FS drives it: a host that follows FS's
//! side of the link (operation headers, frame encryption, the counters and
//! MACs, as the module documentation describes them from FS's text) runs
//! the start-up, the secure mode and a card's activation against it.

use std::{path::PathBuf, sync::LazyLock};

use rsa::{BigUint, traits::PrivateKeyParts, traits::PublicKeyParts};
use sha2::{Digest, Sha256};

use super::{
    session::{self, LinkKeys},
    *,
};
use crate::{
    der::{modulus_2048, sha256_pkcs1v15},
    nand::{calibration::GameCardIdentity, crypto::hmac_sha256},
};

const SEED: [u8; 32] = [7; 32];
const HEADER_KEY: Key = [0x4B; 16];
const IV: Key = [0x21; 16];

fn link_keys() -> LinkKeys {
    LinkKeys {
        hmac_key_for_cv: [0x11; 32],
        hmac_key_for_key_and_iv: [0x22; 32],
        cv_constant_value: [0x33; 16],
        rsa_oaep_label_hash: [0x44; 32],
    }
}

/// The console's game card key; generating one takes a while.
static SOC: LazyLock<GameCardIdentity> = LazyLock::new(|| GameCardIdentity::generate(1));

/// The CardInfo of the test card, in the clear.
fn card_info() -> [u8; 0x70] {
    let mut info = [0; 0x70];
    info[8..12].copy_from_slice(&0x00A1_0011u32.to_le_bytes());
    info[0x30..0x38].copy_from_slice(&0x0100_0000_0000_0816u64.to_le_bytes());
    info
}

/// A ROM of 16 pages: page 0 the header (CardInfo encrypted under
/// [`HEADER_KEY`]), every other page full of its number; then signed with
/// the research chain into a card image with a key area.
fn card_image() -> PathBuf {
    let mut rom = vec![0; 16 * PAGE];
    for (page, bytes) in rom.chunks_mut(PAGE).enumerate() {
        bytes.fill(page as u8);
    }
    let header = &mut rom[0x100..0x200];
    header.fill(0);
    header[..4].copy_from_slice(b"HEAD");
    header[0x0D] = 0xFA;
    header[0x10..0x18].copy_from_slice(&0x0123_4567_89AB_CDEFu64.to_le_bytes());
    header[0x20..0x30].copy_from_slice(&IV);
    header[0x80..0x84].copy_from_slice(&1u32.to_le_bytes());
    let mut info = card_info();
    let mut iv = IV;
    iv.reverse();
    session::cbc_encrypt(&HEADER_KEY, &iv, &mut info);
    header[0x90..].copy_from_slice(&info);
    let dir = std::env::temp_dir();
    let source = dir.join(format!("horizon-emu-gamecard-{}.xci", std::process::id()));
    let signed = dir.join(format!(
        "horizon-emu-gamecard-{}-signed.xci",
        std::process::id()
    ));
    std::fs::write(&source, rom).unwrap();
    research::ResearchChain::derive(&SEED)
        .sign_image(&source, &signed)
        .unwrap();
    std::fs::remove_file(source).unwrap();
    signed
}

/// FS's side of the link.
struct Host {
    chip: Controller,
    keys: LinkKeys,
    key: Key,
    iv: Key,
    counter: u128,
    mac_counter: Key,
    reply_counter: Key,
    /// Session keys exist, and secure mode.
    keyed: bool,
    secure: bool,
}

fn add_one_le(counter: &mut Key) {
    *counter = u128::from_le_bytes(*counter).wrapping_add(1).to_le_bytes();
}

impl Host {
    fn new(card: Option<Card>) -> Self {
        let identity = Identity {
            link: link_keys(),
            certificate: research::ResearchChain::derive(&SEED)
                .chip_certificate
                .clone(),
            modulus: modulus_2048(&research::ResearchChain::derive(&SEED).chip),
            private_exponent: research::ResearchChain::derive(&SEED).chip.d().clone(),
            header_key: HEADER_KEY,
        };
        let mut chip = Controller::new(Arc::new(identity), card, 9, Arc::default());
        chip.power(false);
        chip.power(true);
        Self {
            chip,
            keys: link_keys(),
            key: [0; 16],
            iv: [0; 16],
            counter: 0,
            mac_counter: [0; 16],
            reply_counter: [0; 16],
            keyed: false,
            secure: false,
        }
    }

    fn status(&mut self) -> u32 {
        let Some(Response::Short(status)) = self.chip.command(13, 0) else {
            panic!("no status");
        };
        status
    }

    fn ctr(&mut self, data: &mut [u8]) {
        use aes::cipher::{BlockEncrypt, KeyInit};
        let cipher = aes::Aes128::new(&self.key.into());
        for block in data.chunks_mut(16) {
            let mut stream = self.counter.to_be_bytes().into();
            cipher.encrypt_block(&mut stream);
            for (byte, key) in block.iter_mut().zip(stream) {
                *byte ^= key;
            }
            self.counter += 1;
        }
    }

    /// One operation: `header` (its first 0x20 bytes), then `out` sent as
    /// a frame of whole pages, or `back` bytes read back; `Err` with the
    /// status if the chip reports an error.
    fn operation(
        &mut self,
        header: [u8; 0x20],
        out: Option<&[u8]>,
        back: usize,
    ) -> Result<Vec<u8>, u32> {
        let mut block = [0; 0x40];
        block[..0x20].copy_from_slice(&header);
        if self.secure {
            let mac = session::header_mac(&self.keys, &header, &self.mac_counter);
            add_one_le(&mut self.mac_counter);
            block[0x20..].copy_from_slice(&mac);
            self.ctr(&mut block);
        }
        self.chip.command(60, 0).unwrap();
        self.chip.receive_block(&block).unwrap();
        let mut result = Vec::new();
        // A data phase the chip does not take part in times out on the
        // controller, as the operation's failure does.
        let mut moved = true;
        if let Some(payload) = out {
            // FS `FUN_0018e820`: the aligned head from the IV, the rest of
            // the frame (the tail padded with 0xFF) from the IV again.
            let length = payload.len();
            let mut frame = vec![0xFF; length.next_multiple_of(PAGE)];
            frame[..length].copy_from_slice(payload);
            if self.secure {
                self.ctr(&mut frame);
            } else if self.keyed {
                let head = length & !15;
                let (first, second) = frame.split_at_mut(head);
                session::cbc_encrypt(&self.key, &self.iv, first);
                session::cbc_encrypt(&self.key, &self.iv, second);
            }
            self.chip.command(25, 0).unwrap();
            for page in frame.chunks(PAGE) {
                moved &= self.chip.receive_block(page).is_ok();
            }
            self.chip.command(12, 0);
        } else if back > 0 {
            let mut frame = vec![0; back.next_multiple_of(PAGE)];
            self.chip.command(18, 0).unwrap();
            for page in frame.chunks_mut(PAGE) {
                moved &= self.chip.send_block(page).is_ok();
            }
            self.chip.command(12, 0);
            // FS `FUN_0018d970`: the aligned head from the IV, then the
            // partial last block on its own from the IV.
            if self.secure {
                self.ctr(&mut frame);
            } else if self.keyed {
                let head = back & !15;
                let tail = &mut frame[head..];
                session::cbc_decrypt(&self.key, &self.iv, tail);
                session::cbc_decrypt(&self.key, &self.iv, &mut frame[..head]);
            }
            result = frame[..back].to_vec();
        }
        let Some(Response::Short(status)) = self.chip.command(61, 0) else {
            panic!("no finish");
        };
        if status & status::ERROR != 0 || !moved {
            return Err(status);
        }
        Ok(result)
    }

    fn op(code: u8) -> [u8; 0x20] {
        let mut header = [0; 0x20];
        header[0] = code;
        header
    }

    /// FS's start-up (`FUN_0018b500`) up to secure mode and the first
    /// secure-mode exchange; returns the host's random value of it.
    fn start_up(&mut self) {
        assert_eq!(self.status() >> 2 & 3, 1, "the chip reports itself up");
        self.operation(Self::op(1), Some(&[0x5A; 0x7800]), 0)
            .unwrap();
        let certificate = self.operation(Self::op(2), None, 0x400).unwrap();
        let chip_key = crate::der::subject_public_key_info(&certificate)
            .and_then(|info| {
                use rsa::pkcs8::DecodePublicKey;
                rsa::RsaPublicKey::from_public_key_der(info).ok()
            })
            .expect("the chip serves its certificate");
        let soc = SOC.certificate();
        self.operation(Self::op(3), Some(&soc), 0).unwrap();
        let encrypted: [u8; 0x100] = self
            .operation(Self::op(4), None, 0x100)
            .unwrap()
            .try_into()
            .unwrap();
        let soc_key = SOC.key();
        let asic: [u8; 32] = oaep::decrypt(
            &modulus_2048(soc_key),
            soc_key.d(),
            &self.keys.rsa_oaep_label_hash,
            &encrypted,
        )
        .expect("the chip's random value opens with the console's key")
        .try_into()
        .unwrap();
        let host = [0x5C; 32];
        let to_chip = oaep::encrypt(
            &modulus_2048(&chip_key),
            chip_key.e(),
            &self.keys.rsa_oaep_label_hash,
            &host,
            &[0x6D; 32],
        )
        .unwrap();
        self.operation(Self::op(5), Some(&to_chip), 0).unwrap();
        self.establish(&asic, &host);
        self.keyed = true;

        let challenge = self.operation(Self::op(6), None, 32).unwrap();
        self.operation(Self::op(7), Some(&Sha256::digest(&challenge)), 0)
            .unwrap();
        let mine = [0x7E; 32];
        self.operation(Self::op(8), Some(&mine), 0).unwrap();
        let answer = self.operation(Self::op(9), None, 32).unwrap();
        assert_eq!(answer, Sha256::digest(mine)[..]);

        self.operation(Self::op(0xA), None, 0).unwrap();
        self.secure = true;
        let mut exchange = Self::op(0x12);
        exchange[1..].fill(0x3D);
        assert_eq!(self.operation(exchange, None, 32).unwrap().len(), 32);
    }

    fn establish(&mut self, asic: &[u8; 32], host: &[u8; 32]) {
        let message = [&asic[..], &host[..]].concat();
        let mac = hmac_sha256(&self.keys.hmac_key_for_key_and_iv, &message);
        self.key.copy_from_slice(&mac[..16]);
        self.iv.copy_from_slice(&mac[16..]);
        self.counter = u128::from_be_bytes(self.iv);
        let cv = Sha256::digest(&message);
        self.mac_counter.copy_from_slice(&cv[..16]);
        self.reply_counter.copy_from_slice(&cv[..16]);
    }

    /// FS's check of a reply's MAC (`FUN_001924a0`).
    fn reply_mac_holds(&mut self, data: &[u8], mac: &[u8]) -> bool {
        let mut message = Sha256::digest(data).to_vec();
        message.extend_from_slice(&self.reply_counter);
        add_one_le(&mut self.reply_counter);
        for (constant, mask) in self.keys.cv_constant_value.iter().zip(REPLY_SALT_MASK) {
            message.push(constant ^ mask);
        }
        hmac_sha256(&self.keys.hmac_key_for_cv, &message)[..] == *mac
    }

    /// `SendCardCommand` for one page or one word.
    fn card_command(&mut self, kind: u8, code: u8, page: u32, back: usize) -> Result<Vec<u8>, u32> {
        let mut header = Self::op(0x10);
        header[1] = kind;
        header[8] = code;
        header[9..13].copy_from_slice(&page.to_be_bytes());
        header[15] = 1;
        self.operation(header, None, back)
    }
}

#[test]
fn the_chip_completes_fss_start_up_and_brings_a_card_up() {
    let path = card_image();
    let card = Card::open(&path).unwrap();
    let mut host = Host::new(Some(card));
    host.start_up();

    host.operation(Host::op(0x11), None, 0).unwrap();
    let id1 = host.card_command(1, 0x56, 0, 4).unwrap();
    assert_eq!(id1, [0xC2, 0xFA, 0, 1]);
    let page = host.card_command(3, 0x5B, 3, PAGE).unwrap();
    assert_eq!(page, [3; PAGE]);
    let page0 = host.card_command(3, 0x5B, 0, PAGE).unwrap();

    // The header the chip reports: CardInfo in the clear, the rest as on
    // page 0, a MAC FS accepts.
    let reported = host.operation(Host::op(0xE), None, PAGE).unwrap();
    assert!(host.reply_mac_holds(&reported[..0x1E0], &reported[0x1E0..]));
    assert_eq!(reported[4..8], id1[..]);
    assert_eq!(reported[8..0x98], page0[0x100..0x190]);
    assert_eq!(reported[0x98..0x108], card_info());

    // The key area: its MAC, the initial data the header's hash names, a
    // certificate of the header's KEK index from the research card CA.
    let area = host.operation(Host::op(0xF), None, 0x800).unwrap();
    assert!(host.reply_mac_holds(&area[0x200..], &area[0x1E0..0x200]));
    assert_eq!(area[8..12], id1[..]);
    assert_eq!(Sha256::digest(&area[0x600..])[..], page0[0x160..0x180]);
    assert!(area[0x63C..].iter().all(|&byte| byte == 0));
    let certificate = &area[0x200..0x600];
    assert_eq!(&certificate[0x100..0x104], b"CERT");
    assert_eq!(certificate[0x108], page0[0x10C] & 0xF);
    let [_, card_ca, header_ca] = research::ResearchChain::derive(&SEED).moduli();
    let public = |modulus: &[u8; 0x100]| {
        rsa::RsaPublicKey::new(BigUint::from_bytes_be(modulus), BigUint::from(65537u32)).unwrap()
    };
    public(&card_ca)
        .verify(
            sha256_pkcs1v15(),
            &Sha256::digest(&certificate[0x100..0x200]),
            &certificate[..0x100],
        )
        .unwrap();
    public(&header_ca)
        .verify(
            sha256_pkcs1v15(),
            &Sha256::digest(&page0[0x100..]),
            &page0[..0x100],
        )
        .unwrap();

    // In secure mode the card answers its secure commands.
    let page = host.card_command(3, 0x21, 5, PAGE).unwrap();
    assert_eq!(page, [5; PAGE]);
    assert!(host.card_command(3, 0x5B, 5, PAGE).is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_key_update_derives_the_session_from_the_secure_exchange() {
    let mut host = Host::new(None);
    host.start_up();
    // What FS keeps of the exchange (`FUN_00191cc0`): the chip's value, and
    // SHA-256 of the first host value and the 31 bytes it sent.
    let mut exchange = Host::op(0x12);
    exchange[1..].fill(0x4E);
    let asic: [u8; 32] = host
        .operation(exchange, None, 32)
        .unwrap()
        .try_into()
        .unwrap();
    let first = Sha256::new()
        .chain_update([0x5C; 32])
        .chain_update([0x3D; 31])
        .finalize();
    let chain: [u8; 32] = Sha256::new()
        .chain_update(first)
        .chain_update([0x4E; 31])
        .finalize()
        .into();
    assert_eq!(host.chip.command(63, 0).map(|_| ()), Some(()));
    host.establish(&asic, &chain);
    // The chip takes headers under the new keys.
    host.operation(Host::op(0x13), None, PAGE).unwrap();
}

#[test]
fn a_header_with_a_wrong_mac_fails_and_the_card_slot_can_be_empty() {
    let mut host = Host::new(None);
    host.start_up();
    host.mac_counter = [0xAA; 16];
    assert!(host.operation(Host::op(0x13), None, PAGE).is_err());
    let mut host = Host::new(None);
    host.start_up();
    assert!(host.operation(Host::op(0x11), None, 0).is_err());
}
