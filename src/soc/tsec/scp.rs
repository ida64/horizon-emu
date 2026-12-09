//! The TSEC's secure co-processor (SCP): the crypto unit the Falcon drives
//! with `cxset` and the `f5 3c` commands, and the hidden secure boot ROM
//! that authenticates code before it runs in Heavy Secure mode.
//!
//! Sources: Switchbrew "TSEC" (the SCP's operations, "Secure BootROM",
//! "Secrets"), vbe0201's "How Not to Provide Secure Access to a Secret"
//! (2020, the boot ROM's MAC), envytools' opcode table (`falcon.c`,
//! `tabcocmd`) for the encodings. Every operation below that the 23.5.0
//! firmware of package1 uses was checked offline against that firmware:
//! its three HS signatures verify, Keygen and SecureBoot decrypt to code
//! whose signatures verify, and SecureBoot's derivations give the
//! published `tsec_root_key_02`, `package1_key_08` and
//! `package1_mac_key_08` (`.scratch/tsec-phase0/crypto.md` of the research
//! notes). What is not used there is refused.
//!
//! # Registers and commands
//!
//! Eight 128-bit registers `$c0`..`$c7`, bytes in memory order. A command
//! is `f5 3c b2 b3`: the operation is `b3 & 0xFC`, the destination
//! register `b2 & 7`, the source register `b2 >> 4 & 7`, an immediate
//! `(b3 & 3) << 4 | b2 >> 4`. `E(k, x)`/`D(k, x)` are AES-128 on one
//! block.
//!
//! | op | name | effect |
//! |---|---|---|
//! | `84` | `cmov d, s` | `d = s` |
//! | `88` | `cxsin d` | `d` = the next 16 bytes of the input stream |
//! | `8c` | `cxsout s` | `s` appended to the output stream |
//! | `90` | `crnd d` | 16 random bytes |
//! | `94` | `cs0begin n` | the next `n` commands are recorded as the stream script, not run |
//! | `98` | `cs0exec n` | the script runs `n` times, as the input stream supplies data |
//! | `a8` | `cchmod d, n` | register access control: stored, not enforced |
//! | `ac` | `cxor d, s` | `d ^= s` |
//! | `b4` | `cand d, s` | `d &= s` |
//! | `bc` | `cgfmul d, s` | `d` = `s` doubled in GF(2^128) (the AES-CMAC subkey step) |
//! | `c0` | `csecret d, n` | `d` = hardware secret `n` |
//! | `c4` | `ckeyreg d` | `d` is the key of `cenc`/`cdec` from now on |
//! | `c8` | `ckexp d, s` | `d` = the last round key of the AES-128 schedule of `s` |
//! | `d0` | `cenc d, s` | `d = E(key, s)` |
//! | `d4` | `cdec d, s` | `d = D(k, s)` where `key` is the last round key of `k` (what `ckexp` gives) |
//! | `dc` | `csigenc d, s` | `d = E(s, signature)`, the signature of the code running in HS mode |
//! | `e0` | `csigclr` | forgets that signature |
//!
//! `cxset n` redirects the next `n & 0x1F` transfers the processor starts
//! (`xdld`, `xdst` and the waits each count one; `0x1F` until the next
//! `cxset`) to the unit: bit 5 to the streams, otherwise to a register,
//! whose number is in bits 18:16 of the transfer's local operand. Bit 7
//! (code memory instead of data memory) is refused; bit 6, which the
//! firmware sets on the transfer that drains the output stream before
//! storing it externally, changes nothing here \[assumption\].
//!
//! # Secrets
//!
//! `csecret n` reads the key set's `tsec_secret_NN`. Secret `0x3F` is the
//! KFUSE private key, console-unique and in no key set; it is a token
//! here, whose only modelled use is the one Keygen makes of it:
//! `csigenc` with it as key on Keygen's signature. Keygen's output, the
//! console's `tsec_key`, is `E(c2, E(secret 0x3F, signature))` with
//! `c2 = E(E(secret 0, "HOVI_EKS_01"), signature)`; the key set gives
//! `tsec_key` and secret 0, so the token's `csigenc` answers
//! `D(c2, tsec_key)`, and Keygen's code then produces `tsec_key` itself.
//! That is the one value here taken from the key set rather than
//! computed: any other use of the token is refused.
//!
//! # The hidden boot ROM
//!
//! [`Scp::authenticate`]: entering a secret page runs it over the region
//! `$cauth` names (start page in bits 7:0, page count in bits 31:24): a
//! Davies-Meyer MAC over each page's 16 blocks and a 17th block holding
//! the page's virtual address (`H ^= E(block, H)`), then
//! `E(E(secret 1, $c7), H)` must equal `$c6`. On success the signature
//! becomes the current one, `$cauth` bit 18 (authenticated) and bit 19
//! (exceptions suppressed) are set, and with `$cauth` bit 17 every block
//! of the region is replaced by `D(secret 6, block)` (AES-ECB): the MAC
//! is over the ciphertext \[inference: the order, verified by its result
//! only\].

use std::collections::BTreeMap;

use aes::{
    Aes128,
    cipher::{BlockDecrypt, BlockEncrypt, KeyInit},
};
use serde::{Deserialize, Serialize};

use crate::keys::{Key, KeySet};

const BLOCK: usize = 16;
const REGISTERS: usize = 8;
/// `cxset`'s count for "until the next `cxset`".
const OVERRIDE_UNLIMITED: u8 = 0x1F;
const OVERRIDE_STREAM: u8 = 1 << 5;
const OVERRIDE_IMEM: u8 = 1 << 7;
/// The KFUSE private key's secret number.
const SECRET_KFUSE: u8 = 0x3F;
/// Keygen's seed for the key it derives with the KFUSE key (key version 1).
const EKS_SEED: &[u8; 16] = b"HOVI_EKS_01\0\0\0\0\0";
/// The secrets the boot ROM uses: the MAC's and the region decryption's.
const SECRET_SIGNATURE: u8 = 0x01;
const SECRET_DECRYPT: u8 = 0x06;
/// `$cauth` bits: decrypt the region, authenticated, exceptions suppressed.
pub const CAUTH_DECRYPT: u32 = 1 << 17;
const CAUTH_AUTHENTICATED: u32 = 1 << 18;
const CAUTH_NO_EXCEPTIONS: u32 = 1 << 19;

/// The key set's values the unit's secrets stand for.
#[derive(Clone, Default)]
pub struct Secrets {
    secrets: BTreeMap<u8, Key>,
    tsec_key: Option<Key>,
}

impl Secrets {
    pub fn from_key_set(keys: &KeySet) -> Self {
        Self {
            secrets: (0..SECRET_KFUSE)
                .filter_map(|index| Some((index, *keys.tsec_secret(index)?)))
                .collect(),
            tsec_key: keys.tsec_key().copied(),
        }
    }

    fn secret(&self, index: u8) -> Result<Key, String> {
        self.secrets
            .get(&index)
            .copied()
            .ok_or_else(|| format!("the key set lacks tsec_secret_{index:02x}"))
    }

    /// What `csigenc` with the KFUSE key gives on `signature`; see the
    /// module.
    fn kfuse_signature(&self, signature: &Key) -> Result<Key, String> {
        let tsec_key = self
            .tsec_key
            .ok_or("the KFUSE private key stands for tsec_key, which the key set lacks")?;
        let c2 = encrypt(&encrypt(&self.secret(0)?, EKS_SEED), signature);
        Ok(decrypt(&c2, &tsec_key))
    }
}

/// Key values stay out of logs.
impl std::fmt::Debug for Secrets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Secrets")
            .field("tsec_secrets", &self.secrets.keys())
            .field("tsec_key", &self.tsec_key.is_some())
            .finish()
    }
}

/// Where a redirected transfer goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Redirect {
    /// To or from register `$cN`.
    Register(usize),
    /// Into the input stream or out of the output stream.
    Stream,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Scp {
    registers: [Key; REGISTERS],
    /// Registers holding the KFUSE key token, a bit each.
    tokens: u8,
    key: usize,
    /// The signature of the HS code, for `csigenc`.
    signature: Option<Key>,
    /// Access control bits of `cchmod`, kept as written.
    acl: [u8; REGISTERS],
    cauth: u32,
    /// The last `cxset` and how many transfers it still redirects.
    redirect: u8,
    redirects_left: u8,
    /// The stream script (raw operand bytes) and how many commands are
    /// still to be recorded into it.
    script: Vec<(u8, u8)>,
    recording: u8,
    /// Script runs asked for and not yet done for lack of input.
    pending: u32,
    input: Vec<u8>,
    output: Vec<u8>,
    rng: u64,
}

impl Scp {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: seed ^ 0x5EC0_5EC0_5EC0_5EC0,
            ..Self::default()
        }
    }

    pub fn cauth(&self) -> u32 {
        self.cauth
    }

    pub fn set_cauth(&mut self, value: u32) {
        self.cauth = value;
    }

    /// `cxset`.
    pub fn set_redirect(&mut self, value: u8) -> Result<(), String> {
        if value & OVERRIDE_IMEM != 0 && value & OVERRIDE_UNLIMITED != 0 {
            return Err(format!(
                "cxset {value:#x}: transfers to and from code memory are not modelled"
            ));
        }
        self.redirect = value;
        self.redirects_left = value & OVERRIDE_UNLIMITED;
        Ok(())
    }

    /// Whether the transfer or wait being started goes to the unit, and
    /// where; it counts against the last `cxset`. `local` is the transfer's
    /// local operand.
    pub fn redirect(&mut self, local: u32) -> Option<Redirect> {
        if self.redirects_left == 0 {
            return None;
        }
        if self.redirects_left != OVERRIDE_UNLIMITED {
            self.redirects_left -= 1;
        }
        Some(if self.redirect & OVERRIDE_STREAM != 0 {
            Redirect::Stream
        } else {
            Redirect::Register((local >> 16 & 7) as usize)
        })
    }

    pub fn register(&self, index: usize) -> Result<Key, String> {
        if self.tokens & 1 << index != 0 {
            return Err(format!(
                "$c{index} holds the KFUSE private key, whose value is not known"
            ));
        }
        Ok(self.registers[index])
    }

    pub fn set_register(&mut self, index: usize, value: Key) {
        self.registers[index] = value;
        self.tokens &= !(1 << index);
    }

    /// Data a transfer puts into the input stream; the script runs it was
    /// asked for run as far as it suffices.
    pub fn feed(&mut self, data: &[u8], secrets: &Secrets) -> Result<(), String> {
        self.input.extend_from_slice(data);
        self.run_pending(secrets)
    }

    /// `len` bytes a transfer takes out of the output stream.
    pub fn drain(&mut self, len: usize) -> Result<Vec<u8>, String> {
        if self.output.len() < len {
            return Err(format!(
                "a transfer takes {len:#x} bytes out of the output stream, which holds {:#x}",
                self.output.len()
            ));
        }
        Ok(self.output.drain(..len).collect())
    }

    /// A command, `f5 3c b2 b3`.
    pub fn command(&mut self, b2: u8, b3: u8, secrets: &Secrets) -> Result<(), String> {
        let op = b3 & 0xFC;
        if self.recording > 0 && !matches!(op, 0x94 | 0x98) {
            self.script.push((b2, b3));
            self.recording -= 1;
            return Ok(());
        }
        match op {
            0x94 => {
                self.script.clear();
                self.recording = immediate(b2, b3);
                self.pending = 0;
                Ok(())
            }
            0x98 => {
                if self.recording > 0 {
                    return Err("cs0exec while the script is still being recorded".into());
                }
                self.pending += u32::from(immediate(b2, b3));
                self.run_pending(secrets)
            }
            _ => self.execute(b2, b3, secrets),
        }
    }

    /// Runs the script as often as asked and as the input allows.
    fn run_pending(&mut self, secrets: &Secrets) -> Result<(), String> {
        let reads = self
            .script
            .iter()
            .filter(|&&(_, b3)| b3 & 0xFC == 0x88)
            .count();
        while self.pending > 0 && self.input.len() >= reads * BLOCK {
            for (b2, b3) in self.script.clone() {
                self.execute(b2, b3, secrets)?;
            }
            self.pending -= 1;
        }
        Ok(())
    }

    fn execute(&mut self, b2: u8, b3: u8, secrets: &Secrets) -> Result<(), String> {
        let (d, s) = (usize::from(b2 & 7), usize::from(b2 >> 4 & 7));
        let op = b3 & 0xFC;
        let value = match op {
            0x84 => {
                // A move keeps the token: nothing reads it out that way.
                self.registers[d] = self.registers[s];
                self.tokens = self.tokens & !(1 << d) | (self.tokens >> s & 1) << d;
                return Ok(());
            }
            0x88 => {
                if self.input.len() < BLOCK {
                    return Err("cxsin with the input stream empty".into());
                }
                self.input
                    .drain(..BLOCK)
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap()
            }
            0x8C => {
                let value = self.register(d)?;
                self.output.extend_from_slice(&value);
                return Ok(());
            }
            0x90 => {
                let mut value = [0; BLOCK];
                for chunk in value.chunks_mut(8) {
                    chunk.copy_from_slice(&self.next_random().to_le_bytes());
                }
                value
            }
            0xA8 => {
                self.acl[d] = immediate(b2, b3);
                return Ok(());
            }
            0xAC => xor(&self.register(d)?, &self.register(s)?),
            0xB4 => {
                let (a, b) = (self.register(d)?, self.register(s)?);
                std::array::from_fn(|i| a[i] & b[i])
            }
            0xBC => double(&self.register(s)?),
            0xC0 => {
                let index = immediate(b2, b3);
                if index == SECRET_KFUSE {
                    self.registers[d] = [0; BLOCK];
                    self.tokens |= 1 << d;
                    return Ok(());
                }
                secrets.secret(index)?
            }
            0xC4 => {
                self.key = d;
                return Ok(());
            }
            0xC8 => last_round_key(&self.register(s)?),
            0xD0 => encrypt(&self.register(self.key)?, &self.register(s)?),
            0xD4 => decrypt_with_last_round_key(&self.register(self.key)?, &self.register(s)?),
            0xDC => {
                let signature = self
                    .signature
                    .ok_or("csigenc with no signature: no code runs authenticated")?;
                if self.tokens & 1 << s != 0 {
                    secrets.kfuse_signature(&signature)?
                } else {
                    encrypt(&self.register(s)?, &signature)
                }
            }
            0xE0 => {
                self.signature = None;
                return Ok(());
            }
            _ => {
                return Err(format!(
                    "crypto command {b2:#04x} {b3:#04x} (operation {op:#04x}) is not modelled"
                ));
            }
        };
        self.set_register(d, value);
        Ok(())
    }

    fn next_random(&mut self) -> u64 {
        // SplitMix64: the machine's seed decides every random number.
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// The hidden boot ROM's check of the region `$cauth` names, entered
    /// at virtual page `page`; see the module. `pages` holds the region's
    /// pages in order, `None` for one that is not a secret page, mutable
    /// for the decryption. `Ok` once the region may run in HS mode.
    pub fn authenticate(
        &mut self,
        page: u32,
        pages: &mut [Option<&mut [u8]>],
        secrets: &Secrets,
    ) -> Result<(), String> {
        let (start, count) = (self.cauth & 0xFF, self.cauth >> 24);
        if !(start..start + count).contains(&page) {
            return Err(format!(
                "secret page {page:#x} entered outside the region $cauth {:#x} names",
                self.cauth
            ));
        }
        let mut hash = [0u8; BLOCK];
        for (virt, bytes) in (start..).zip(pages.iter()) {
            let bytes = bytes.as_deref().ok_or_else(|| {
                format!("the authenticated region's page {virt:#x} is not a secret page")
            })?;
            let mut tag = [0u8; BLOCK];
            tag[..4].copy_from_slice(&(virt << 8).to_le_bytes());
            for block in bytes.as_chunks::<BLOCK>().0.iter().chain([&tag]) {
                hash = xor(&hash, &encrypt(block, &hash));
            }
        }
        let signature = encrypt(
            &encrypt(&secrets.secret(SECRET_SIGNATURE)?, &self.register(7)?),
            &hash,
        );
        if signature != self.register(6)? {
            return Err(format!(
                "the boot ROM's authentication of pages {start:#x}..{:#x} fails: the \
                 code is not what its signature in $c6 signs",
                start + count
            ));
        }
        if self.cauth & CAUTH_DECRYPT != 0 {
            let key = secrets.secret(SECRET_DECRYPT)?;
            let cipher = Aes128::new(&key.into());
            for bytes in pages.iter_mut().flatten() {
                for block in bytes.as_chunks_mut::<BLOCK>().0 {
                    cipher.decrypt_block(block.into());
                }
            }
        }
        self.signature = Some(signature);
        self.cauth |= CAUTH_AUTHENTICATED | CAUTH_NO_EXCEPTIONS;
        Ok(())
    }
}

fn immediate(b2: u8, b3: u8) -> u8 {
    (b3 & 3) << 4 | b2 >> 4
}

fn xor(a: &Key, b: &Key) -> Key {
    std::array::from_fn(|i| a[i] ^ b[i])
}

pub fn encrypt(key: &Key, block: &Key) -> Key {
    let mut out = *block;
    Aes128::new(key.into()).encrypt_block((&mut out).into());
    out
}

pub fn decrypt(key: &Key, block: &Key) -> Key {
    let mut out = *block;
    Aes128::new(key.into()).decrypt_block((&mut out).into());
    out
}

/// Doubling in GF(2^128), byte 0 most significant (AES-CMAC's subkeys).
fn double(value: &Key) -> Key {
    let mut out = [0; BLOCK];
    for i in 0..BLOCK {
        out[i] = value[i] << 1 | value.get(i + 1).map_or(0, |next| next >> 7);
    }
    if value[0] & 0x80 != 0 {
        out[BLOCK - 1] ^= 0x87;
    }
    out
}

/// The AES S-box.
fn sbox(byte: u8) -> u8 {
    static TABLE: std::sync::LazyLock<[u8; 256]> = std::sync::LazyLock::new(|| {
        let multiply = |mut a: u8, mut b: u8| {
            let mut product = 0;
            while b != 0 {
                if b & 1 != 0 {
                    product ^= a;
                }
                a = a << 1 ^ if a & 0x80 != 0 { 0x1B } else { 0 };
                b >>= 1;
            }
            product
        };
        std::array::from_fn(|x| {
            let x = x as u8;
            let inverse = if x == 0 {
                0
            } else {
                (1..=255u8).find(|&y| multiply(x, y) == 1).unwrap()
            };
            inverse
                ^ inverse.rotate_left(1)
                ^ inverse.rotate_left(2)
                ^ inverse.rotate_left(3)
                ^ inverse.rotate_left(4)
                ^ 0x63
        })
    });
    TABLE[usize::from(byte)]
}

/// The key schedule's word function of round `round` (1..=10).
fn schedule_core(word: [u8; 4], round: usize) -> [u8; 4] {
    const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36];
    let mut out = [sbox(word[1]), sbox(word[2]), sbox(word[3]), sbox(word[0])];
    out[0] ^= RCON[round - 1];
    out
}

fn words(key: &Key) -> [[u8; 4]; 4] {
    std::array::from_fn(|i| key[4 * i..4 * i + 4].try_into().unwrap())
}

fn key_of(words: &[[u8; 4]]) -> Key {
    std::array::from_fn(|i| words[i / 4][i % 4])
}

/// The tenth (last) round key of the AES-128 schedule of `key`.
fn last_round_key(key: &Key) -> Key {
    let mut w = words(key);
    for round in 1..=10 {
        let core = schedule_core(w[3], round);
        let mut next = [[0; 4]; 4];
        for i in 0..4 {
            let previous = if i == 0 { core } else { next[i - 1] };
            next[i] = std::array::from_fn(|b| w[i][b] ^ previous[b]);
        }
        w = next;
    }
    key_of(&w)
}

/// The cipher key whose schedule ends in `last`: the schedule run back.
fn first_round_key(last: &Key) -> Key {
    let mut w = words(last);
    for round in (1..=10).rev() {
        let mut previous = [[0; 4]; 4];
        for i in (1..4).rev() {
            previous[i] = std::array::from_fn(|b| w[i][b] ^ w[i - 1][b]);
        }
        let core = schedule_core(previous[3], round);
        previous[0] = std::array::from_fn(|b| w[0][b] ^ core[b]);
        w = previous;
    }
    key_of(&w)
}

fn decrypt_with_last_round_key(last: &Key, block: &Key) -> Key {
    decrypt(&first_round_key(last), block)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FIPS-197 appendix A.1's key and its last round key; C.1's block.
    const KEY: Key = [
        0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f,
        0x3c,
    ];
    const LAST: Key = [
        0xd0, 0x14, 0xf9, 0xa8, 0xc9, 0xee, 0x25, 0x89, 0xe1, 0x3f, 0x0c, 0xc8, 0xb6, 0x63, 0x0c,
        0xa6,
    ];

    #[test]
    fn the_key_schedule_runs_both_ways() {
        assert_eq!(last_round_key(&KEY), LAST);
        assert_eq!(first_round_key(&LAST), KEY);
        let block = *b"sixteen byte msg";
        assert_eq!(
            decrypt_with_last_round_key(&LAST, &encrypt(&KEY, &block)),
            block
        );
    }

    #[test]
    fn doubling_gives_the_cmac_subkeys() {
        // RFC 4493 2.4: L = E(K, 0), K1 = dbl(L), K2 = dbl(K1).
        let l = encrypt(&KEY, &[0; 16]);
        let k1 = double(&l);
        let k2 = double(&k1);
        let hex = |key: &Key| key.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(&k1), "fbeed618357133667c85e08f7236a8de");
        assert_eq!(hex(&k2), "f7ddac306ae266ccf90bc11ee46d513b");
    }

    /// A CBC-decrypt script as KeygenLdr records it: the runs wait for
    /// their input, the output comes out in order.
    #[test]
    fn the_stream_script_runs_as_its_input_arrives() {
        let secrets = Secrets::default();
        let mut scp = Scp::new(1);
        scp.set_register(4, last_round_key(&KEY));
        scp.command(0x04, 0xC4, &secrets).unwrap(); // ckeyreg $c4
        scp.command(0x55, 0xAC, &secrets).unwrap(); // cxor $c5 $c5 (IV 0)
        scp.command(0x50, 0x94, &secrets).unwrap(); // cs0begin 5
        for (b2, b3) in [
            (0x03, 0x88),
            (0x32, 0xD4),
            (0x25, 0xAC),
            (0x05, 0x8C),
            (0x35, 0x84),
        ] {
            scp.command(b2, b3, &secrets).unwrap();
        }
        scp.command(0x20, 0x98, &secrets).unwrap(); // cs0exec 2
        let plain = *b"0123456789abcdefFEDCBA9876543210";
        let c0 = encrypt(&KEY, &plain[..16].try_into().unwrap());
        let c1 = encrypt(&KEY, &xor(&plain[16..].try_into().unwrap(), &c0));
        assert!(scp.drain(16).is_err(), "nothing runs before input");
        scp.feed(&c0, &secrets).unwrap();
        scp.feed(&c1, &secrets).unwrap();
        assert_eq!(scp.drain(32).unwrap(), plain);
    }

    #[test]
    fn transfers_count_against_cxset() {
        let mut scp = Scp::new(0);
        scp.set_redirect(0x02).unwrap();
        assert_eq!(scp.redirect(0x6_0000), Some(Redirect::Register(6)));
        assert_eq!(scp.redirect(0), Some(Redirect::Register(0)));
        assert_eq!(scp.redirect(0), None);
        scp.set_redirect(0x3F).unwrap();
        for _ in 0..40 {
            assert_eq!(scp.redirect(0), Some(Redirect::Stream));
        }
        scp.set_redirect(0).unwrap();
        assert_eq!(scp.redirect(0), None);
    }
}
