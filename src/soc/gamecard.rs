//! The game card slot: its controller chip on SDMMC2 (the "Lotus" ASIC,
//! Lotus3 in the certificate it serves) and the card in it.
//!
//! The filesystem process (FS) never talks to a card. It talks to the chip
//! with three vendor commands on the port (the GcAsic device of
//! Atmosphère's sdmmc library): `CMD60` writes a 0x40-byte operation, a
//! multiple-block read or write (`CMD18`/`CMD25`, ended by an automatic
//! `CMD12`) moves the operation's frame, and `CMD61` finishes it, its R1
//! status saying how it went; `CMD63` has the chip update its keys. The
//! chip runs the card itself. FS's side was read from its text (addresses
//! `FUN_...` are of the FS of the firmware this was written against, whose
//! package1 is of 2026-09-30); the session crypto is in [`session`].
//!
//! # Start-up
//!
//! FS holds the chip in reset (GPIO BB3, [`RESET`]), releases it, tunes the
//! port (`CMD21`) and polls `SEND_STATUS` until bits 3:2 of the status read
//! 1 (`FUN_0018b750`; 2 or 3 is an error, 0 still starting, for at most a
//! second). Then (`FUN_0018b500`):
//!
//! 1. `SendFirmware` (1): 0x7800 bytes of firmware for the chip. CHOICE:
//!    the chip takes it as it is; what the firmware does is this model.
//! 2. `ReceiveCertificate` (2): the chip's X.509 certificate, which FS
//!    checks against the chip CA and takes the chip's public key from;
//!    `SendSocCertificate` (3): the console's game card certificate, whose
//!    modulus is at 0x130 (the console's game card key, from its
//!    calibration data). CHOICE: the chip does not check its signature.
//! 3. `ReceiveRandomValue` (4): the chip's random value, RSA-OAEP to the
//!    console's key; `SendRandomValue` (5): the console's, RSA-OAEP to the
//!    chip's. Both derive the session from the two ([`session`]).
//! 4. The challenges, frames now encrypted: `ReceiveDeviceChallenge` (6)
//!    gives FS 32 random bytes and `RespondDeviceChallenge` (7) takes their
//!    SHA-256; `SendHostChallenge` (8) takes 32 bytes and
//!    `ReceiveChallengeResponse` (9) answers their SHA-256, which FS
//!    compares (`FUN_0018bb90`).
//! 5. `ChangeModeToSecure` (0xA), after which headers carry a MAC and
//!    everything is counter mode; `ExchangeRandomValuesInSecureMode` (0x12):
//!    31 bytes of the host's in the header, 32 of the chip's back. A later
//!    key update (`CMD63`) derives the session again from those 32 bytes
//!    and a chain of the host's values (`FUN_00191cc0`, `FUN_00191d50`).
//!
//! Without a chip identity (the chip's private key: the key file's or the
//! research chain's), the model is not fitted: the port stays empty, as
//! before it existed, and FS retries the start-up every two seconds.
//!
//! # The card
//!
//! With a card in the slot ([`card`]), the detect switch (GPIO S3,
//! [`CARD_DETECT`]) reads low. FS has the chip power the card's bus
//! (`EnableCardBus`, 0x11), reads its identification words and its header
//! page (`SendCardCommand`, 0x10), has the chip report the header
//! (`GetCardHeader`, 0xE: the header with its encrypted part decrypted,
//! after the first identification word, and a MAC), compares the two,
//! switches the card to secure mode (`ChangeGcModeToSecure`, 0xF: the
//! card's key area, with a MAC) and reads its pages.
//!
//! The MACs of those two replies are `HMAC-SHA256(hmac_key_for_cv,
//! SHA-256(data) || reply_counter || salt)`, the reply counter starting at
//! the session's CV and going up by one per reply, the salt the CV constant
//! XOR [`REPLY_SALT_MASK`] (`FUN_001924a0`, `FUN_00190ea0`).
//!
//! # Not modeled
//!
//! Writable (development) cards and the debug mode (0xD), the chip's own
//! checks of its firmware and of the console's certificate, timing: the
//! chip and the card answer at once. An operation the model does not know
//! fails with an error status and leaves a note.

pub mod card;
pub mod oaep;
pub mod research;
pub mod session;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use rsa::BigUint;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use self::{
    card::{Card, Mode as CardMode, PAGE, Request},
    session::{LinkKeys, Mode, Session},
};
use super::{
    Notes,
    sdmmc::{BlockError, Card as SdmmcCard, Response},
};
use crate::{
    keys::{GameCardKeys, Key},
    nand::crypto::hmac_sha256,
    snapshot::{SnapshotError, decode, encode},
};

/// GPIO S3: the slot's card detect switch, low with a card in.
pub const CARD_DETECT: (usize, u8) = (18, 3);
/// GPIO BB3: the chip's reset, low holds it in reset (Atmosphère's
/// `DeviceCode_GameCardReset`, initially low).
pub const RESET: (usize, u8) = (27, 3);

/// XORed into the CV constant to give the salt of reply MACs (FS
/// `FUN_00190ea0`).
pub const REPLY_SALT_MASK: Key = [
    0x38, 0xBA, 0x52, 0x99, 0xB1, 0xA1, 0xDC, 0x3C, 0x2F, 0x8C, 0x23, 0x65, 0x48, 0x9C, 0x32, 0x14,
];

const OPERATION_SIZE: usize = 0x40;
const RANDOM: usize = 32;
/// Firmware FS sends the chip.
const FIRMWARE_SIZE: usize = 0x7800;
const CERTIFICATE_BLOCK: usize = 0x400;
/// Words of the chip's register file (`ReadRegister` answers them all).
const REGISTERS: usize = 12;
/// What they hold after reset (as cardloader's model of the chip has them:
/// the 25 MHz card clock in register 1, Atmosphère's
/// `AccessControl1ClockRate_25MHz`).
const RESET_REGISTERS: [u32; REGISTERS] = [0, 0x00A1_0011, 0x1388, 0, 0, 0, 0, 0, 0, 0, 0xF, 0];
/// The public exponent of the console's game card key.
const SOC_EXPONENT: u32 = 65537;

/// R1 status bits.
mod status {
    pub const READY_FOR_DATA: u32 = 1 << 8;
    /// Current state `tran`.
    pub const TRANSFER: u32 = 4 << 9;
    /// Bits 3:2: the chip's own state, 1 once it is up (FS `FUN_0018b750`).
    pub const CHIP_READY: u32 = 1 << 2;
    /// A general error: the operation failed.
    pub const ERROR: u32 = 1 << 19;
}

/// What the chip has built in: the link secrets, its key pair and
/// certificate, and the card header key.
pub struct Identity {
    pub link: LinkKeys,
    pub certificate: Vec<u8>,
    pub modulus: [u8; 0x100],
    pub private_exponent: BigUint,
    pub header_key: Key,
}

impl Identity {
    /// The chip a key set describes: its own key and certificate, or, with
    /// `research`, the research chain's (`gamecard_research_seed`). `Err`
    /// names what is missing; `Ok(None)` when no chip key is given at all.
    pub fn from_keys(keys: &GameCardKeys, research: bool) -> Result<Option<Self>, String> {
        let (certificate, modulus, private_exponent) = if research {
            let seed = keys
                .research_seed
                .ok_or("--gamecard-research needs gamecard_research_seed in the key file")?;
            let chain = research::ResearchChain::derive(&seed);
            use rsa::traits::PrivateKeyParts;
            (
                chain.chip_certificate.clone(),
                crate::der::modulus_2048(&chain.chip),
                chain.chip.d().clone(),
            )
        } else {
            let (Some(certificate), Some(exponent)) =
                (&keys.lotus_certificate, &keys.lotus_private_exponent)
            else {
                return Ok(None);
            };
            let info = crate::der::subject_public_key_info(certificate)
                .ok_or("lotus_asic_certificate is not a DER X.509 certificate")?;
            use rsa::{pkcs8::DecodePublicKey, traits::PublicKeyParts};
            let public = rsa::RsaPublicKey::from_public_key_der(info)
                .map_err(|_| "lotus_asic_certificate does not hold an RSA key")?;
            let modulus = crate::der::unsigned(public.n())
                .ok_or("lotus_asic_certificate's key is not RSA-2048")?;
            (
                certificate.clone(),
                modulus,
                BigUint::from_bytes_be(exponent),
            )
        };
        let missing = |name: &str| format!("the game card controller needs {name} in the key file");
        Ok(Some(Self {
            link: LinkKeys {
                hmac_key_for_cv: keys
                    .hmac_key_for_cv
                    .ok_or_else(|| missing("gc_hmac_key_for_cv"))?,
                hmac_key_for_key_and_iv: keys
                    .hmac_key_for_key_and_iv
                    .ok_or_else(|| missing("gc_hmac_key_for_key_and_iv"))?,
                cv_constant_value: keys
                    .cv_constant_value
                    .ok_or_else(|| missing("gc_cv_constant_value"))?,
                rsa_oaep_label_hash: keys
                    .rsa_oaep_label_hash
                    .ok_or_else(|| missing("gc_rsa_oaep_label_hash"))?,
            },
            certificate,
            modulus,
            private_exponent,
            header_key: keys.header_key.ok_or_else(|| missing("xci_header_key"))?,
        }))
    }
}

/// What is in the slot's place on the board: the chip, and the card if one
/// is in.
pub struct Slot {
    pub identity: Arc<Identity>,
    pub card: Option<Card>,
}

/// The data phase of the operation in progress.
#[derive(Clone, Serialize, Deserialize)]
enum Phase {
    /// Nothing moves.
    None,
    /// The chip sends `frame`, `length` bytes of it payload; `sent` bytes
    /// have gone. Sealed when the first block goes.
    ToHost {
        frame: Vec<u8>,
        length: usize,
        sent: usize,
        sealed: bool,
    },
    /// The chip takes up to `capacity` bytes, `length` of them payload.
    FromHost {
        frame: Vec<u8>,
        length: usize,
        capacity: usize,
    },
}

/// Everything that decides what the chip answers next.
#[derive(Clone, Serialize, Deserialize)]
struct State {
    in_reset: bool,
    tuning: bool,
    /// Waiting for the 0x40-byte block of a `CMD60`.
    awaiting_operation: bool,
    /// The operation's header, decrypted.
    operation: Option<Vec<u8>>,
    phase: Phase,
    /// What the next status reports.
    errors: u32,
    session: Session,
    soc_modulus: Option<Vec<u8>>,
    asic_random: Option<[u8; RANDOM]>,
    device_challenge: Option<[u8; RANDOM]>,
    host_challenge: Option<[u8; RANDOM]>,
    /// The chip's value of the last secure-mode exchange, and the chain of
    /// the host's values: what a key update derives from.
    secure_random: Option<[u8; RANDOM]>,
    host_chain: Option<[u8; RANDOM]>,
    registers: [u32; REGISTERS],
    card_bus: bool,
    card_mode: CardMode,
    /// Random values drawn so far.
    drawn: u64,
}

impl State {
    fn reset() -> Self {
        Self {
            in_reset: false,
            tuning: false,
            awaiting_operation: false,
            operation: None,
            phase: Phase::None,
            errors: 0,
            session: Session::new(),
            soc_modulus: None,
            asic_random: None,
            device_challenge: None,
            host_challenge: None,
            secure_random: None,
            host_chain: None,
            registers: RESET_REGISTERS,
            card_bus: false,
            card_mode: CardMode::Normal,
            drawn: 0,
        }
    }
}

pub struct Controller {
    identity: Arc<Identity>,
    card: Option<Card>,
    notes: Arc<Notes>,
    /// Where the chip's random values come from: the machine's seed.
    seed: u64,
    state: State,
}

impl Controller {
    pub fn new(identity: Arc<Identity>, card: Option<Card>, seed: u64, notes: Arc<Notes>) -> Self {
        Self {
            identity,
            card,
            notes,
            seed,
            state: State::reset(),
        }
    }

    fn status(&mut self) -> u32 {
        status::TRANSFER
            | status::READY_FOR_DATA
            | status::CHIP_READY
            | std::mem::take(&mut self.state.errors)
    }

    fn r1(&mut self) -> Option<Response> {
        Some(Response::Short(self.status()))
    }

    /// A random value; random as far as the guest can tell, the same in
    /// every run with the same seed.
    fn random(&mut self) -> [u8; RANDOM] {
        self.state.drawn += 1;
        Sha256::new()
            .chain_update(b"horizon-emu game card controller\0")
            .chain_update(self.seed.to_be_bytes())
            .chain_update(self.state.drawn.to_be_bytes())
            .finalize()
            .into()
    }

    fn fail(&mut self, why: String) {
        self.state.errors |= status::ERROR;
        self.notes.add(format!("game card controller: {why}"));
    }

    /// A frame for the host of `length` payload bytes, padded to pages.
    fn send(&mut self, payload: &[u8], length: usize) {
        let mut frame = payload.to_vec();
        frame.resize(payload.len().next_multiple_of(PAGE).max(PAGE), 0);
        self.state.phase = Phase::ToHost {
            frame,
            length,
            sent: 0,
            sealed: false,
        };
    }

    fn receive(&mut self, length: usize) {
        self.state.phase = Phase::FromHost {
            frame: Vec::new(),
            length,
            capacity: length.next_multiple_of(PAGE),
        };
    }

    /// The operation header just came in: decrypt it, and set up its data.
    fn begin(&mut self, mut header: [u8; OPERATION_SIZE]) {
        self.state.phase = Phase::None;
        if self
            .state
            .session
            .open_header(&self.identity.link, &mut header)
            .is_none()
        {
            self.state.operation = None;
            return self.fail(format!("operation {:#x}: its MAC is wrong", header[0]));
        }
        self.state.operation = Some(header.to_vec());
        let code = header[0];
        match code {
            0x01 => self.receive(FIRMWARE_SIZE),
            0x02 => {
                let mut block = self.identity.certificate.clone();
                block.resize(CERTIFICATE_BLOCK, 0);
                self.send(&block, CERTIFICATE_BLOCK);
            }
            0x03 => self.receive(CERTIFICATE_BLOCK),
            0x04 => self.receive_random_value(),
            0x05 => self.receive(oaep::SIZE),
            0x06 => {
                let challenge = self.random();
                self.state.device_challenge = Some(challenge);
                self.send(&challenge, RANDOM);
            }
            0x07 | 0x08 => self.receive(RANDOM),
            0x09 => match self.state.host_challenge {
                Some(challenge) => self.send(&Sha256::digest(challenge), RANDOM),
                None => self.fail("ReceiveChallengeResponse before a host challenge".into()),
            },
            0x0A => {}
            0x0B => self.receive(4),
            0x0C => {
                let words: Vec<u8> = self
                    .state
                    .registers
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .collect();
                self.send(&words, words.len());
            }
            0x0E => self.get_card_header(),
            0x0F => self.change_card_to_secure(),
            0x10 => self.card_command(&header),
            0x11 => self.enable_card_bus(),
            0x12 => self.exchange_in_secure_mode(&header),
            0x13 => self.send(&[0; PAGE], PAGE),
            0x14 => self.challenge_card_existence(),
            _ => self.fail(format!("operation {code:#x} is not modeled")),
        }
    }

    fn receive_random_value(&mut self) {
        let Some(modulus) = self.state.soc_modulus.clone() else {
            return self.fail("ReceiveRandomValue before the console's certificate".into());
        };
        let random = self.random();
        let seed = self.random();
        let modulus: [u8; oaep::SIZE] = modulus.try_into().expect("a 2048-bit modulus");
        match oaep::encrypt(
            &modulus,
            &BigUint::from(SOC_EXPONENT),
            &self.identity.link.rsa_oaep_label_hash,
            &random,
            &seed,
        ) {
            Some(encrypted) => {
                self.state.asic_random = Some(random);
                self.send(&encrypted, oaep::SIZE);
            }
            None => self.fail("the console's modulus takes no random value".into()),
        }
    }

    /// Whether a card is in the slot and its bus on; fails the operation
    /// otherwise.
    fn card_on(&mut self) -> bool {
        if self.card.is_none() {
            self.fail("no card in the slot".into());
            return false;
        }
        if !self.state.card_bus {
            self.fail("the card's bus is off".into());
            return false;
        }
        true
    }

    fn enable_card_bus(&mut self) {
        if self.card.is_none() {
            return self.fail("EnableCardBus with no card in the slot".into());
        }
        self.state.card_bus = true;
        self.state.card_mode = CardMode::Normal;
    }

    /// MAC of a reply: see the module documentation.
    fn reply_mac(&mut self, data: &[u8]) -> [u8; 32] {
        let counter = self.state.session.next_reply_counter();
        let link = &self.identity.link;
        let mut message = Vec::with_capacity(0x40);
        message.extend_from_slice(&Sha256::digest(data));
        message.extend_from_slice(&counter);
        for (constant, mask) in link.cv_constant_value.iter().zip(REPLY_SALT_MASK) {
            message.push(constant ^ mask);
        }
        hmac_sha256(&link.hmac_key_for_cv, &message)
    }

    /// `GetCardHeader`: a word FS keeps (zero here, CHOICE), the first
    /// identification word, the header with its last 0x70 bytes decrypted
    /// (Atmosphère's `GcCrypto::DecryptCardHeader`: AES-128-CBC, IV the
    /// header's IV field reversed), and at 0x1E0 the MAC of all before.
    fn get_card_header(&mut self) {
        if !self.card_on() {
            return;
        }
        let card = self.card.as_ref().expect("checked");
        let mut frame = [0; PAGE];
        frame[4..8].copy_from_slice(&card.id1());
        let header = &mut frame[8..0x108];
        header.copy_from_slice(card.header());
        let mut iv: Key = header[0x20..0x30].try_into().expect("16 bytes");
        iv.reverse();
        session::cbc_decrypt(&self.identity.header_key, &iv, &mut header[0x90..]);
        let mac = self.reply_mac(&frame[..0x1E0]);
        frame[0x1E0..].copy_from_slice(&mac);
        self.send(&frame, PAGE);
    }

    /// `ChangeGcModeToSecure`: the card's key area, as FS reads it
    /// (`FUN_00189af0`): a security level of 1, the identification words
    /// at 8 and 0xC, the card certificate at 0x200, the initial data at
    /// 0x600, and at 0x1E0 the MAC of the 0x600 bytes from 0x200.
    fn change_card_to_secure(&mut self) {
        if !self.card_on() {
            return;
        }
        let card = self.card.as_ref().expect("checked");
        let mut area = vec![0; 0x800];
        area[0..4].copy_from_slice(&1u32.to_le_bytes());
        area[8..12].copy_from_slice(&card.id1());
        area[12..16].copy_from_slice(&card.id2());
        area[0x200..0x600].copy_from_slice(card.certificate());
        area[0x600..].copy_from_slice(card.initial_data());
        let mac = self.reply_mac(&area[0x200..]);
        area[0x1E0..0x200].copy_from_slice(&mac);
        self.state.card_mode = CardMode::Secure;
        self.send(&area, area.len());
    }

    /// `SendCardCommand`: byte 1 is what comes back (1 a word, 3 pages, 0
    /// nothing), byte 2 the direction (1 to the card), byte 8 the card's
    /// command, bytes 9 to 12 the first page and 13 to 15 the count, both
    /// big-endian (FS `FUN_0018ed10`, `FUN_0018ed90`, `FUN_0018eee0`).
    fn card_command(&mut self, header: &[u8; OPERATION_SIZE]) {
        let mode = self.state.card_mode;
        if !self.card_on() {
            return;
        }
        let card = self.card.as_ref().expect("checked");
        let code = header[8];
        let first = u32::from_be_bytes(header[9..13].try_into().unwrap());
        let count = u32::from_be_bytes([0, header[13], header[14], header[15]]);
        if header[2] != 0 {
            return self.fail(format!("card command {code:#x} writes; the card is a ROM"));
        }
        let outcome = match card.command(mode, code, first, count) {
            Some(Request::Id(word)) => Ok(Some((word.to_vec(), 4))),
            Some(Request::Read { first, count }) => {
                let mut pages = vec![0; count as usize * PAGE];
                match card.read_pages(first, &mut pages) {
                    Ok(true) => {
                        let length = pages.len();
                        Ok(Some((pages, length)))
                    }
                    Ok(false) => Err(format!(
                        "pages {first:#x} + {count:#x} are beyond the card's end"
                    )),
                    Err(error) => Err(format!(
                        "cannot read the card image {}: {error}",
                        card.path()
                    )),
                }
            }
            Some(Request::None) => Ok(None),
            None => Err(format!(
                "card command {code:#x} in {mode:?} mode is not modeled"
            )),
        };
        match outcome {
            Ok(Some((data, length))) => self.send(&data, length),
            Ok(None) => {}
            Err(why) => self.fail(why),
        }
    }

    fn exchange_in_secure_mode(&mut self, header: &[u8; OPERATION_SIZE]) {
        let Some(chain) = self
            .state
            .host_chain
            .or(self.state.session.host_random().copied())
        else {
            return self.fail("a secure exchange before the session".into());
        };
        self.state.host_chain = Some(
            Sha256::new()
                .chain_update(chain)
                .chain_update(&header[1..0x20])
                .finalize()
                .into(),
        );
        let random = self.random();
        self.state.secure_random = Some(random);
        self.send(&random, RANDOM);
    }

    /// `ChallengeCardExistence`: CHOICE: answers the card certificate's
    /// device ID and zeros; what a card computes is not known here.
    fn challenge_card_existence(&mut self) {
        if !self.card_on() {
            return;
        }
        let card = self.card.as_ref().expect("checked");
        let mut answer = [0; 0x58];
        answer[..0x10].copy_from_slice(&card.certificate()[0x110..0x120]);
        self.send(&answer, answer.len());
    }

    /// `CMD61`: the operation is over; what came from the host takes effect.
    fn finish(&mut self) {
        let Some(header) = self.state.operation.take() else {
            return;
        };
        let code = header[0];
        let Phase::FromHost {
            mut frame, length, ..
        } = std::mem::replace(&mut self.state.phase, Phase::None)
        else {
            match code {
                0x0A => self.state.session.mode = Mode::Secure,
                // The session's frames were sealed under the keys of before.
                _ => {}
            }
            return;
        };
        if frame.len() < length {
            return self.fail(format!(
                "operation {code:#x}: {:#x} bytes came of {length:#x}",
                frame.len()
            ));
        }
        self.state.session.open_frame(&mut frame, length);
        let data = &frame[..length];
        match code {
            0x01 => {}
            0x03 => self.state.soc_modulus = Some(data[0x130..0x230].to_vec()),
            0x05 => self.receive_host_random(data.try_into().expect("an RSA block")),
            0x07 => {
                let expected = self.state.device_challenge.map(Sha256::digest);
                if expected.is_none_or(|expected| expected[..] != *data) {
                    self.fail("RespondDeviceChallenge: not the hash of the challenge".into());
                }
            }
            0x08 => self.state.host_challenge = Some(data.try_into().expect("32 bytes")),
            0x0B => {
                let register = u32::from_le_bytes(header[4..8].try_into().unwrap()) / 4;
                let value = u32::from_le_bytes(data.try_into().expect("4 bytes"));
                match self.state.registers.get_mut(register as usize) {
                    Some(word) => *word = value,
                    None => self.fail(format!("WriteRegister to register {register}")),
                }
            }
            _ => {}
        }
    }

    fn receive_host_random(&mut self, encrypted: &[u8; oaep::SIZE]) {
        let identity = &self.identity;
        let host = oaep::decrypt(
            &identity.modulus,
            &identity.private_exponent,
            &identity.link.rsa_oaep_label_hash,
            encrypted,
        );
        let (Some(host), Some(asic)) = (host, self.state.asic_random) else {
            return self.fail("SendRandomValue: the value does not decrypt".into());
        };
        let Ok(host) = <[u8; RANDOM]>::try_from(host) else {
            return self.fail("SendRandomValue: not a 32-byte value".into());
        };
        self.state
            .session
            .establish(&self.identity.link, &asic, &host);
    }

    /// `CMD63`: a key update, from the last secure-mode exchange.
    fn update_key(&mut self) {
        let (Some(asic), Some(host)) = (self.state.secure_random, self.state.host_chain) else {
            return self.fail("UpdateKey before a secure-mode exchange".into());
        };
        self.state
            .session
            .establish(&self.identity.link, &asic, &host);
    }
}

impl SdmmcCard for Controller {
    fn command(&mut self, index: u8, _argument: u32) -> Option<Response> {
        if self.state.in_reset {
            return None;
        }
        match index {
            // SEND_TUNING_BLOCK (HS200).
            21 => {
                self.state.tuning = true;
                self.r1()
            }
            13 | 12 => self.r1(),
            60 => {
                self.state.awaiting_operation = true;
                self.r1()
            }
            18 | 25 => self.r1(),
            61 => {
                self.finish();
                self.r1()
            }
            63 => {
                self.update_key();
                self.r1()
            }
            // Sleep: nothing to keep.
            62 => self.r1(),
            _ => {
                self.notes
                    .add(format!("game card controller ignored command {index}"));
                None
            }
        }
    }

    fn send_block(&mut self, block: &mut [u8]) -> Result<(), BlockError> {
        let Phase::ToHost {
            frame,
            length,
            sent,
            sealed,
        } = &mut self.state.phase
        else {
            return Err(BlockError::Timeout);
        };
        if !*sealed {
            self.state.session.seal_frame(frame, *length);
            *sealed = true;
        }
        let Some(piece) = frame.get(*sent..*sent + block.len()) else {
            return Err(BlockError::Timeout);
        };
        block.copy_from_slice(piece);
        *sent += block.len();
        Ok(())
    }

    fn receive_block(&mut self, block: &[u8]) -> Result<(), BlockError> {
        if std::mem::take(&mut self.state.awaiting_operation) {
            let header: [u8; OPERATION_SIZE] = block.try_into().map_err(|_| BlockError::Timeout)?;
            self.begin(header);
            return Ok(());
        }
        let Phase::FromHost {
            frame, capacity, ..
        } = &mut self.state.phase
        else {
            return Err(BlockError::Timeout);
        };
        if frame.len() + block.len() > *capacity {
            return Err(BlockError::Timeout);
        }
        frame.extend_from_slice(block);
        Ok(())
    }

    fn take_tuning_block(&mut self) -> bool {
        std::mem::take(&mut self.state.tuning)
    }

    /// The reset line: low for a millisecond holds the chip in reset, and
    /// it loses everything; high releases it ([`RESET`], through the
    /// controller's supply hold-up).
    fn power(&mut self, on: bool) {
        if !on {
            let drawn = self.state.drawn;
            self.state = State::reset();
            self.state.drawn = drawn;
        }
        self.state.in_reset = !on;
    }

    fn save(&self) -> Result<Vec<u8>, SnapshotError> {
        encode(&self.state)
    }

    fn restore(&mut self, state: &[u8]) -> Result<(), SnapshotError> {
        self.state = decode("game card controller", state)?;
        Ok(())
    }
}
