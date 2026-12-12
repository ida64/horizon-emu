//! The encrypted link between the filesystem process and the game card
//! controller, from the chip's side.
//!
//! The filesystem process (FS) keeps the session in one object
//! (`FUN_00191a70`; FS text addresses below are of the FS of the firmware
//! this was read from, whose KIP is the one of the 2026-09-30 package1);
//! the chip has to hold the same keys and counters, because every frame
//! either side sends is only readable with them.
//!
//! # Keys
//!
//! After the two random values are exchanged ([`Session::establish`]):
//!
//! - key and IV: `HMAC-SHA256(hmac_key_for_key_and_iv, asic_random ||
//!   host_random)`, the first 16 bytes the AES-128 key, the next 16 the IV
//!   (`FUN_00190aa0`, called by `FUN_00192120`);
//! - the counter value (CV): the first 16 bytes of `SHA-256(asic_random ||
//!   host_random)` (`FUN_00191ba0`), the start of both MAC counters.
//!
//! # Frames
//!
//! Before the session nothing is encrypted. Once it exists and until
//! `ChangeModeToSecure`, a frame is AES-128-CBC under the key, but every
//! call FS makes starts again from the IV: the 16-byte aligned head of the
//! payload is one chain, and the rest of the frame (the payload's partial
//! last block, padded with `0xFF` on the way out, and whatever follows)
//! is another (`FUN_0018e820` out, `FUN_0018d970` in). Operation headers
//! go in the clear.
//!
//! In secure mode, everything is AES-128-CTR under the key with one
//! counter, big-endian, that starts at the IV and moves by one per block
//! either side processes: the 0x40-byte header of every operation, then
//! its whole frame (`FUN_001927e0`; a split call continues the stream).
//! Each header also carries a MAC in its upper half, `HMAC-SHA256(
//! hmac_key_for_cv, header[..0x20] || mac_counter || cv_constant_value)`,
//! the MAC counter going up by one per header (`FUN_001922d0`).

use aes::{
    Aes128,
    cipher::{BlockDecrypt, BlockEncrypt, KeyInit},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{keys::Key, nand::crypto::hmac_sha256};

/// The secrets the chip shares with FS's game card library: FS keeps them
/// encrypted in its image and has `spl` unwrap them at start-up
/// (`FUN_00190170`); the chip has them built in.
#[derive(Clone)]
pub struct LinkKeys {
    pub hmac_key_for_cv: [u8; 32],
    pub hmac_key_for_key_and_iv: [u8; 32],
    pub cv_constant_value: Key,
    /// Hash of the RSA-OAEP label of both random value exchanges.
    pub rsa_oaep_label_hash: [u8; 32],
}

/// How the link stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    /// No session yet.
    Plain,
    /// Session keys exist; frames are CBC, headers in the clear.
    Cbc,
    /// After `ChangeModeToSecure`.
    Secure,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Session {
    pub mode: Mode,
    key: Key,
    iv: Key,
    /// The counter of the CTR stream: the next block's counter value,
    /// big-endian.
    counter: u128,
    /// What the next header's MAC is computed with, as it goes into the
    /// MAC. FS keeps it in a counter object that counts its two words as
    /// little-endian (`FUN_0018b310` with the object's byte order flag
    /// clear), unlike the CTR stream's.
    mac_counter: Key,
    /// What the next authenticated reply is computed with, counted the
    /// same way.
    reply_counter: Key,
    /// The host's random value of the first exchange, which a key update
    /// derives from again (`FUN_00191d50`).
    host_random: Option<[u8; 32]>,
}

impl Session {
    pub fn new() -> Self {
        Self {
            mode: Mode::Plain,
            key: [0; 16],
            iv: [0; 16],
            counter: 0,
            mac_counter: [0; 16],
            reply_counter: [0; 16],
            host_random: None,
        }
    }

    /// Derives the session from both random values (`FUN_00192120`). The
    /// first exchange's host value is kept for later key updates.
    pub fn establish(&mut self, keys: &LinkKeys, asic_random: &[u8; 32], host_random: &[u8; 32]) {
        self.host_random.get_or_insert(*host_random);
        let mut message = [0; 64];
        message[..32].copy_from_slice(asic_random);
        message[32..].copy_from_slice(host_random);
        let mac = hmac_sha256(&keys.hmac_key_for_key_and_iv, &message);
        self.key.copy_from_slice(&mac[..16]);
        self.iv.copy_from_slice(&mac[16..]);
        self.counter = u128::from_be_bytes(self.iv);
        let cv: [u8; 32] = Sha256::digest(message).into();
        let cv: Key = cv[..16].try_into().expect("16 bytes");
        self.mac_counter = cv;
        self.reply_counter = cv;
        if self.mode == Mode::Plain {
            self.mode = Mode::Cbc;
        }
    }

    /// The first exchange's host random value.
    pub fn host_random(&self) -> Option<&[u8; 32]> {
        self.host_random.as_ref()
    }

    /// Opens an operation header as it came over the link: in secure mode
    /// it is decrypted and its MAC checked. `None` if the MAC is wrong.
    pub fn open_header(&mut self, keys: &LinkKeys, header: &mut [u8; 0x40]) -> Option<()> {
        if self.mode != Mode::Secure {
            return Some(());
        }
        self.ctr(header);
        let expected = header_mac(keys, header[..0x20].try_into().unwrap(), &self.mac_counter);
        increment(&mut self.mac_counter);
        (header[0x20..] == expected).then_some(())
    }

    /// Decrypts a frame from the host in place, `length` being how many of
    /// its bytes are payload.
    pub fn open_frame(&mut self, frame: &mut [u8], length: usize) {
        match self.mode {
            Mode::Plain => {}
            Mode::Secure => self.ctr(frame),
            Mode::Cbc => {
                let head = (length & !15).min(frame.len());
                let (first, second) = frame.split_at_mut(head);
                cbc_decrypt(&self.key, &self.iv, first);
                cbc_decrypt(&self.key, &self.iv, second);
            }
        }
    }

    /// Encrypts a frame for the host in place, `length` being how many of
    /// its bytes the host asks for.
    pub fn seal_frame(&mut self, frame: &mut [u8], length: usize) {
        match self.mode {
            Mode::Plain => {}
            Mode::Secure => self.ctr(frame),
            Mode::Cbc => {
                let head = (length & !15).min(frame.len());
                let (first, second) = frame.split_at_mut(head);
                cbc_encrypt(&self.key, &self.iv, first);
                cbc_encrypt(&self.key, &self.iv, second);
            }
        }
    }

    /// Takes the next reply counter value, for a MAC over a reply.
    pub fn next_reply_counter(&mut self) -> Key {
        let value = self.reply_counter;
        increment(&mut self.reply_counter);
        value
    }

    /// Runs `data` through the CTR stream, whole blocks.
    fn ctr(&mut self, data: &mut [u8]) {
        let cipher = Aes128::new(&self.key.into());
        for block in data.chunks_mut(16) {
            let mut stream = self.counter.to_be_bytes().into();
            cipher.encrypt_block(&mut stream);
            for (byte, key) in block.iter_mut().zip(stream) {
                *byte ^= key;
            }
            self.counter = self.counter.wrapping_add(1);
        }
    }
}

/// MAC of an operation header in secure mode (`FUN_001922d0`).
pub fn header_mac(keys: &LinkKeys, header: &[u8; 0x20], counter: &Key) -> [u8; 32] {
    let mut message = Vec::with_capacity(0x40);
    message.extend_from_slice(header);
    message.extend_from_slice(counter);
    message.extend_from_slice(&keys.cv_constant_value);
    hmac_sha256(&keys.hmac_key_for_cv, &message)
}

/// Adds one to a MAC counter, its bytes a little-endian number.
fn increment(counter: &mut Key) {
    *counter = u128::from_le_bytes(*counter).wrapping_add(1).to_le_bytes();
}

/// AES-128-CBC over whole blocks; a partial last block is left as it is.
pub fn cbc_encrypt(key: &Key, iv: &Key, data: &mut [u8]) {
    let cipher = Aes128::new(key.into());
    let mut chain = *iv;
    for block in data.chunks_exact_mut(16) {
        for (byte, previous) in block.iter_mut().zip(chain) {
            *byte ^= previous;
        }
        cipher.encrypt_block(block.into());
        chain.copy_from_slice(block);
    }
}

pub fn cbc_decrypt(key: &Key, iv: &Key, data: &mut [u8]) {
    let cipher = Aes128::new(key.into());
    let mut chain = *iv;
    for block in data.chunks_exact_mut(16) {
        let ciphertext: Key = (&*block).try_into().expect("a block");
        cipher.decrypt_block(block.into());
        for (byte, previous) in block.iter_mut().zip(chain) {
            *byte ^= previous;
        }
        chain = ciphertext;
    }
}
