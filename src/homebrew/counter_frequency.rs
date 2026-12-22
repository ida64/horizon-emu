//! The counter frequency homebrew sees: an NRO changed so that its reads of
//! `CNTFRQ_EL0` give the console's 19.2 MHz.
//!
//! The guest's counter runs at the console's rate, but its `CNTFRQ_EL0` is
//! the host's and can be neither set nor trapped ([`crate::timer`]). libnx's
//! `armGetSystemTickFreq` is a bare `MRS Xt, CNTFRQ_EL0`, and SDL's clock on
//! the console is counter ticks divided by it, so at the host's 24 MHz every
//! SDL timer runs at 0.8 of its speed. [`patch_nro`] replaces each such
//! instruction of the text segment by one that gives the same register the
//! console's value and changes nothing else:
//!
//! * `LDR Wt, constant`, which clears the register's upper half, where a
//!   constant is within the 1 MiB the instruction reaches;
//! * else `B veneer`, which reaches 128 MiB. The veneer is that `LDR` and a
//!   `B` to the instruction after the one replaced; each has its own, since
//!   a call would overwrite the link register.
//!
//! # Room
//!
//! The constant and the veneers have to lie in memory mapped executable and
//! used by nothing. hbloader (`loadNro`) maps the NRO as the file has it,
//! the header included, makes the text segment executable and enters it at
//! its first byte. Two places in there are free:
//!
//! * the last 0x20 bytes of the header, padding to hbloader, libnx
//!   (`nro.h`) and elf2nro. In Nintendo's own NROs they are the places of
//!   the DSO handle and the dynamic symbol tables (switchbrew "NRO0"), so
//!   they count as padding only if all of them are zero;
//! * the zeros at the end of the segment, with which elf2nro fills its last
//!   page. The file does not say where the program ends and the fill
//!   begins: the room starts at the next multiple of 16 after the last byte
//!   that is not zero, which leaves a literal with zeros in its upper bytes
//!   whole, and is used from its end. [assumption] Zeros that end the
//!   program itself, 16 bytes of them or more, would be taken for fill, but
//!   are written to only where they reach into the bytes used, the last
//!   ones of its last page.
//!
//! The size of the file and the other segments stay as they are. Nothing
//! checks the contents: hbloader looks at the magic and the segments'
//! bounds, and the build ID is a name, not a hash.

use std::ops::Range;

use super::program::u32_at;
use crate::timer::COUNTER_HZ;

/// `MRS X0, CNTFRQ_EL0`; the register is in the low five bits.
const MRS_CNTFRQ_EL0: u32 = 0xD53B_E000;
const REGISTER: u32 = 0x1F;
/// The register number that is XZR in an `MRS`.
const XZR: u32 = 31;

/// `NroStart` and `NroHeader`; the code follows.
const HEADER_SIZE: usize = 0x80;
const HEADER_PADDING: Range<usize> = 0x60..HEADER_SIZE;

/// The reads of `CNTFRQ_EL0` [`patch_nro`] found in a program.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Reads {
    /// Now give the console's frequency.
    pub patched: usize,
    /// Give the host's as before, for want of room.
    pub left: usize,
}

/// Makes the reads of `CNTFRQ_EL0` in the text segment of `nro` give
/// [`COUNTER_HZ`]: see the module documentation. A file hbloader would not
/// run is left as it is.
pub fn patch_nro(nro: &mut [u8]) -> Reads {
    let mut reads = Reads::default();
    let Some(text) = text_segment(nro) else {
        return reads;
    };
    let sites: Vec<(usize, u32)> = (HEADER_SIZE..text.len())
        .step_by(4)
        .filter_map(|at| Some((at, u32_at(text, at)?)))
        .filter(|(_, word)| word & !REGISTER == MRS_CNTFRQ_EL0)
        .map(|(at, word)| (at, word & REGISTER))
        // A read into XZR has no effect, whatever the value.
        .filter(|&(_, register)| register != XZR)
        .collect();
    if sites.is_empty() {
        return reads;
    }
    let mut rooms: Vec<Room> = [HEADER_PADDING, final_zeros(text)]
        .into_iter()
        .filter_map(|range| Room::new(text, range))
        .collect();
    for (site, register) in sites {
        let patched = rooms
            .iter()
            .any(|room| room.load_at(text, site, register).is_some())
            || rooms
                .iter_mut()
                .any(|room| room.veneer_for(text, site, register).is_some());
        if patched {
            reads.patched += 1;
        } else {
            reads.left += 1;
        }
    }
    reads
}

/// The text segment of `nro`, if it is an NRO that can run: hbloader enters
/// it at its first byte, so the text starts there and offsets into it are
/// offsets into the file.
fn text_segment(nro: &mut [u8]) -> Option<&mut [u8]> {
    if nro.get(0x10..0x14)? != b"NRO0" || u32_at(nro, 0x20)? != 0 {
        return None;
    }
    let size = u32_at(nro, 0x24)? as usize;
    nro.get_mut(..size)
}

/// The fill at the end of `text`, in whole words.
fn final_zeros(text: &[u8]) -> Range<usize> {
    let used = text
        .iter()
        .rposition(|&byte| byte != 0)
        .map_or(0, |at| at + 1);
    used.next_multiple_of(16)..text.len() / 4 * 4
}

/// Unused bytes of a text segment.
struct Room {
    /// Where the constant goes: the last word.
    constant: usize,
    /// What is before it and still free, for veneers, the last one first.
    veneers: Range<usize>,
}

impl Room {
    /// The room `range` of `text` is, if it can hold the constant and is
    /// all zeros.
    fn new(text: &[u8], range: Range<usize>) -> Option<Self> {
        let constant = range.end.checked_sub(4).filter(|&at| at >= range.start)?;
        text[range.clone()]
            .iter()
            .all(|&byte| byte == 0)
            .then_some(Self {
                constant,
                veneers: range.start..constant,
            })
    }

    /// Makes the instruction at `at` load the constant into `register`, if
    /// it is within reach.
    fn load_at(&self, text: &mut [u8], at: usize, register: u32) -> Option<()> {
        let load = 0x1800_0000 | displacement::<19>(at, self.constant)? << 5 | register;
        put(text, at, load);
        put(text, self.constant, COUNTER_HZ as u32);
        Some(())
    }

    /// Makes the instruction at `site` branch to a new veneer that loads
    /// the constant into `register` and returns, if there is room for one
    /// within reach.
    fn veneer_for(&mut self, text: &mut [u8], site: usize, register: u32) -> Option<()> {
        let veneer = self
            .veneers
            .end
            .checked_sub(8)
            .filter(|&at| at >= self.veneers.start)?;
        let there = branch(site, veneer)?;
        let back = branch(veneer + 4, site + 4)?;
        self.load_at(text, veneer, register)?;
        put(text, veneer + 4, back);
        put(text, site, there);
        self.veneers.end = veneer;
        Some(())
    }
}

/// `B to`, for the instruction at `from`, if it reaches.
fn branch(from: usize, to: usize) -> Option<u32> {
    Some(0x1400_0000 | displacement::<26>(from, to)?)
}

/// How far `to` is from the instruction at `from`, in words, as the signed
/// immediate of `BITS` bits a PC-relative instruction holds, if it fits.
fn displacement<const BITS: u32>(from: usize, to: usize) -> Option<u32> {
    let words = (to as i64 - from as i64) / 4;
    let limit = 1 << (BITS - 1);
    (-limit..limit)
        .contains(&words)
        .then_some(words as u32 & ((1 << BITS) - 1))
}

fn put(text: &mut [u8], at: usize, word: u32) {
    text[at..at + 4].copy_from_slice(&word.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;
    const NOP: u32 = 0xD503_201F;
    /// Read-only data and data after the text, with zeros in it that are
    /// not the text's.
    const REST: usize = 0x2000;

    /// An NRO as elf2nro makes them: `text_size` bytes of text of which the
    /// program takes all but the last `fill`, which are zeros, then the
    /// other segments. It reads `CNTFRQ_EL0` at `sites` into the registers
    /// given.
    fn nro(text_size: usize, fill: usize, sites: &[(usize, u32)]) -> Vec<u8> {
        let mut nro = vec![0; text_size + REST];
        for at in (HEADER_SIZE..text_size - fill).step_by(4) {
            put(&mut nro, at, NOP);
        }
        put(&mut nro, 0, 0x1400_0020);
        nro[8..0x14].copy_from_slice(b"HOMEBREWNRO0");
        let size = nro.len() as u32;
        put(&mut nro, 0x18, size);
        put(&mut nro, 0x24, text_size as u32);
        for &(site, register) in sites {
            put(&mut nro, site, MRS_CNTFRQ_EL0 | register);
        }
        nro
    }

    fn sign_extend(immediate: u32, bits: u32) -> i64 {
        i64::from(((immediate << (32 - bits)) as i32) >> (32 - bits))
    }

    /// Runs `nro` from the instruction at `site` until it is past it: the
    /// register written with its value. Knows the instructions the module
    /// documentation names, and that code is only in the text segment.
    fn read(nro: &[u8], site: usize) -> (u32, u64) {
        let text = &nro[..u32_at(nro, 0x24).unwrap() as usize];
        let (mut pc, mut written) = (site, None);
        while pc != site + 4 {
            let word = u32_at(text, pc).expect("runs within the text");
            let relative = |words: i64| (pc as i64 + 4 * words) as usize;
            if word >> 26 == 0b00_0101 {
                pc = relative(sign_extend(word & 0x3FF_FFFF, 26));
            } else if word >> 24 == 0x18 {
                assert_eq!(written, None, "writes one register");
                let literal = relative(sign_extend(word >> 5 & 0x7_FFFF, 19));
                let value = u32_at(nro, literal).unwrap();
                written = Some((word & REGISTER, u64::from(value)));
                pc += 4;
            } else {
                panic!("{word:#x} at {pc:#x}");
            }
        }
        written.expect("writes a register")
    }

    /// `patched` differs from `original` only at `sites` and where
    /// `original` has room: the header's padding and the last `fill` bytes
    /// of the text.
    fn assert_rest_unchanged(original: &[u8], patched: &[u8], sites: &[(usize, u32)], fill: usize) {
        let text_size = original.len() - REST;
        assert_eq!(patched.len(), original.len());
        for at in (0..original.len()).step_by(4) {
            let free = HEADER_PADDING.contains(&at) || (text_size - fill..text_size).contains(&at);
            if !free && sites.iter().all(|&(site, _)| site != at) {
                assert_eq!(patched[at..at + 4], original[at..at + 4], "{at:#x}");
            }
        }
    }

    fn assert_console_frequency(patched: &[u8], sites: &[(usize, u32)]) {
        for &(site, register) in sites {
            assert_eq!(read(patched, site), (register, 19_200_000), "{site:#x}");
        }
    }

    /// Without a byte of fill in the text's last page.
    #[test]
    fn every_register_gets_the_consoles_frequency_in_a_program_without_fill() {
        let sites: Vec<(usize, u32)> = (0..31)
            .map(|register| (HEADER_SIZE + 0x40 * register as usize, register))
            .collect();
        let mut original = nro(0x1000, 0, &sites);
        // A read into XZR stays.
        put(&mut original, 0xF00, MRS_CNTFRQ_EL0 | XZR);
        let mut patched = original.clone();
        assert_eq!(
            patch_nro(&mut patched),
            Reads {
                patched: 31,
                left: 0
            }
        );
        assert_console_frequency(&patched, &sites);
        assert_rest_unchanged(&original, &patched, &sites, 0);
    }

    /// The first site is the last whose load reaches the constant in the
    /// header, the last ones reach the one in the fill, and those between
    /// go through veneers, more than the header has room for.
    #[test]
    fn sites_beyond_the_loads_reach_go_through_veneers() {
        let (text_size, fill) = (3 * MIB, 0x100);
        let in_reach = HEADER_SIZE - 4 + MIB;
        let mut sites: Vec<(usize, u32)> = (0..12)
            .map(|index| (in_reach + 4 * index, index as u32))
            .collect();
        sites.push((text_size - MIB, 29));
        sites.push((text_size - fill - 4, 30));
        let original = nro(text_size, fill, &sites);
        let mut patched = original.clone();
        assert_eq!(
            patch_nro(&mut patched),
            Reads {
                patched: sites.len(),
                left: 0
            }
        );
        assert_eq!(patched[in_reach + 3], 0x18, "a load reaches -1 MiB");
        assert_eq!(patched[in_reach + 7] >> 2, 0b00_0101, "but no further");
        assert_console_frequency(&patched, &sites);
        assert_rest_unchanged(&original, &patched, &sites, fill);
    }

    /// A text segment that is full has the header's padding for three
    /// veneers. What finds no room is left alone and counted.
    #[test]
    fn a_full_text_segment_has_the_headers_padding_and_no_more() {
        let sites: Vec<(usize, u32)> = (0..5)
            .map(|index| (2 * MIB + 8 * index, index as u32))
            .collect();
        let original = nro(4 * MIB, 0, &sites);
        let mut patched = original.clone();
        assert_eq!(
            patch_nro(&mut patched),
            Reads {
                patched: 3,
                left: 2
            }
        );
        let (reached, left) = sites.split_at(3);
        assert_console_frequency(&patched, reached);
        for &(site, _) in left {
            assert_eq!(patched[site..site + 4], original[site..site + 4]);
        }
        assert_rest_unchanged(&original, &patched, reached, 0);
    }

    /// Nothing is overwritten that a program may use: neither a header that
    /// has something where others have padding, nor the program's end.
    #[test]
    fn bytes_in_use_are_no_room() {
        let sites = [(HEADER_SIZE, 0)];
        // A dynamic symbol table, and a last page that ends in a literal
        // with zeros above it.
        let mut original = nro(0x1000, 12, &sites);
        put(&mut original, 0x78, 0x1234);
        let mut patched = original.clone();
        assert_eq!(
            patch_nro(&mut patched),
            Reads {
                patched: 0,
                left: 1
            }
        );
        assert_eq!(patched, original);
        // With fill after that literal, only the fill is written to.
        let mut original = nro(0x1000, 12 + 16, &sites);
        put(&mut original, 0x78, 0x1234);
        let mut patched = original.clone();
        assert_eq!(
            patch_nro(&mut patched),
            Reads {
                patched: 1,
                left: 0
            }
        );
        assert_console_frequency(&patched, &sites);
        assert_eq!(patched[0x60..0x80], original[0x60..0x80]);
        assert_rest_unchanged(&original, &patched, &sites, 16);
    }

    #[test]
    fn other_files_stay_as_they_are() {
        let mut elf = nro(0x1000, 0x100, &[(HEADER_SIZE, 0)]);
        elf[0x10..0x14].copy_from_slice(b"ELF0");
        // Text said to be longer than the file.
        let mut cut = nro(0x1000, 0x100, &[(HEADER_SIZE, 0)]);
        cut.truncate(0x800);
        for original in [elf, cut, b"short".to_vec(), Vec::new()] {
            let mut patched = original.clone();
            assert_eq!(patch_nro(&mut patched), Reads::default());
            assert_eq!(patched, original);
        }
    }
}
