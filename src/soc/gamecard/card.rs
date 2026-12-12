//! The card in the slot, as the controller chip reaches it: its ROM pages,
//! its identification words, and the key area the chip hands over when the
//! card goes into secure mode.
//!
//! # The image
//!
//! A dump of the card's ROM, page 0 first (an XCI file: the header's
//! signature, then the header whose magic `HEAD` is at 0x100), optionally
//! after a 0x1000-byte key area (the layout of dumpers that keep it: the
//! card's initial data at its start). The card's certificate is page 0x38
//! of the ROM (image offset 0x7000), which some dumpers blank.
//!
//! What FS checks of the card, and so what a dump has to have kept for the
//! card to mount (FS `FUN_00189090`, `FUN_00189af0`):
//!
//! - the header's RSA signature (page 0), and that the header the chip
//!   reports (`GetCardHeader`) is the same once FS encrypts its last 0x70
//!   bytes again;
//! - the initial data: its SHA-256 is the header's `initial_data_hash`, and
//!   everything after its first 0x3C bytes is zero;
//! - the certificate's RSA signature, and that its KEK index is the
//!   header's;
//! - that the identification words in the key area are those the card
//!   answers.

use std::{fs::File, io, os::unix::fs::FileExt, path::Path};

use serde::{Deserialize, Serialize};

pub const PAGE: usize = 0x200;
/// Where the header's magic is in a ROM image.
const MAGIC_OFFSET: u64 = 0x100;
const MAGIC: &[u8; 4] = b"HEAD";
/// A key area before the ROM, as dumpers keep it.
const KEY_AREA: u64 = 0x1000;
/// The certificate page of the ROM.
const CERTIFICATE_OFFSET: u64 = 0x7000;
/// The card certificate's size in the key area (`T1CardCertificate`:
/// signature, body, then 0x200 bytes of padding).
pub const CERTIFICATE_SIZE: usize = 0x400;

/// Card commands by the mode the card is in; see [`Card::command`].
mod command {
    pub const ID1: [u8; 3] = [0x56, 0x67, 0x10];
    pub const ID2: [u8; 3] = [0x28, 0xC4, 0x11];
    pub const ID3: [u8; 3] = [0xA5, 0x30, 0x12];
    /// Page reads, normal mode and secure mode.
    pub const READ_NORMAL: u8 = 0x5B;
    pub const READ_SECURE: u8 = 0x21;
    /// Secure mode, no data (FS `FUN_0018dd40`, in its recovery path).
    pub const REFRESH: u8 = 0x39;
}

/// The card's mode, as the chip has switched it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    Normal,
    Secure,
    Debug,
}

impl Mode {
    fn index(self) -> usize {
        match self {
            Mode::Normal => 0,
            Mode::Secure => 1,
            Mode::Debug => 2,
        }
    }
}

/// What a card command asks for.
pub enum Request {
    /// One identification word.
    Id([u8; 4]),
    /// Pages from `first`.
    Read { first: u32, count: u32 },
    /// Nothing comes back.
    None,
}

pub struct Card {
    image: File,
    path: String,
    /// Where page 0 is in the image.
    base: u64,
    /// Pages of the ROM.
    pages: u64,
    header: [u8; PAGE],
    initial_data: [u8; PAGE],
    certificate: [u8; CERTIFICATE_SIZE],
}

#[derive(Debug)]
pub enum CardError {
    Io(io::Error),
    /// No card header where a ROM image or one after a key area has it.
    NotAnImage,
}

impl std::fmt::Display for CardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::NotAnImage => write!(
                f,
                "not a game card image: no card header (HEAD) at 0x100 or, after a key area, 0x1100"
            ),
        }
    }
}

impl Card {
    pub fn open(path: &Path) -> Result<Self, CardError> {
        let image = File::open(path).map_err(CardError::Io)?;
        let size = image.metadata().map_err(CardError::Io)?.len();
        let has_magic = |at: u64| {
            let mut magic = [0; 4];
            image.read_exact_at(&mut magic, at).is_ok() && &magic == MAGIC
        };
        let base = if has_magic(MAGIC_OFFSET) {
            0
        } else if has_magic(KEY_AREA + MAGIC_OFFSET) {
            KEY_AREA
        } else {
            return Err(CardError::NotAnImage);
        };
        let mut card = Self {
            image,
            path: path.display().to_string(),
            base,
            pages: (size - base) / PAGE as u64,
            header: [0; PAGE],
            initial_data: [0; PAGE],
            certificate: [0; CERTIFICATE_SIZE],
        };
        card.image
            .read_exact_at(&mut card.header, base)
            .map_err(CardError::Io)?;
        if base == KEY_AREA {
            card.image
                .read_exact_at(&mut card.initial_data, 0)
                .map_err(CardError::Io)?;
        }
        // A dump too short to hold it has no certificate.
        let _ = card
            .image
            .read_exact_at(&mut card.certificate[..PAGE], base + CERTIFICATE_OFFSET);
        Ok(card)
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    /// Page 0: the header's signature, then the header.
    pub fn header_page(&self) -> &[u8; PAGE] {
        &self.header
    }

    /// The card header (without its signature).
    pub fn header(&self) -> &[u8] {
        &self.header[0x100..]
    }

    pub fn initial_data(&self) -> &[u8; PAGE] {
        &self.initial_data
    }

    pub fn certificate(&self) -> &[u8; CERTIFICATE_SIZE] {
        &self.certificate
    }

    /// The first identification word: maker (Macronix, the maker code
    /// Atmosphère's `MakerCodeForCardId1_MegaChips` gives), the capacity
    /// code of the header, and memory type 1 (a fast type 1 ROM, CHOICE:
    /// nothing in a dump says which).
    pub fn id1(&self) -> [u8; 4] {
        [0xC2, self.header()[0x0D], 0, 0x01]
    }

    /// The second: security number 0 and card type 0, a ROM card.
    pub fn id2(&self) -> [u8; 4] {
        [0; 4]
    }

    /// The third, reserved.
    pub fn id3(&self) -> [u8; 4] {
        [0; 4]
    }

    /// What card command `code` asks of a card in `mode`, the count and
    /// page fields of the operation given. `None` if the card does not
    /// know it in that mode.
    pub fn command(&self, mode: Mode, code: u8, first: u32, count: u32) -> Option<Request> {
        let index = mode.index();
        Some(if code == command::ID1[index] {
            Request::Id(self.id1())
        } else if code == command::ID2[index] {
            Request::Id(self.id2())
        } else if code == command::ID3[index] {
            Request::Id(self.id3())
        } else if (mode == Mode::Normal && code == command::READ_NORMAL)
            || (mode == Mode::Secure && code == command::READ_SECURE)
        {
            Request::Read { first, count }
        } else if mode == Mode::Secure && code == command::REFRESH {
            Request::None
        } else {
            return None;
        })
    }

    /// Pages `first` on into `buffer`, whole pages. `Ok(false)` if they
    /// run past the ROM's end.
    pub fn read_pages(&self, first: u32, buffer: &mut [u8]) -> io::Result<bool> {
        let count = (buffer.len() / PAGE) as u64;
        if u64::from(first) + count > self.pages {
            return Ok(false);
        }
        self.image
            .read_exact_at(buffer, self.base + u64::from(first) * PAGE as u64)?;
        Ok(true)
    }
}
