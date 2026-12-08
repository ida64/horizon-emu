//! The EL3 translation regime's stage 1, with a cache of its results.

use std::collections::HashMap;

use super::{BusError, Core, Platform, Stop, ec};

const PAGE_SHIFT: u32 = 12;
const PAGE_MASK: u64 = (1 << PAGE_SHIFT) - 1;
/// Output address bits of a descriptor.
const ADDRESS: u64 = 0x0000_FFFF_FFFF_F000;
/// `TTBR0_EL3.BADDR`.
const TABLE_BASE: u64 = 0x0000_FFFF_FFFF_FFFE;

/// What an access is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Access {
    Read,
    Write,
    Fetch,
}

/// One translated 4 KiB page.
#[derive(Debug, Clone, Copy)]
struct Entry {
    /// Physical address of the page.
    page: u64,
    read_only: bool,
    execute_never: bool,
}

/// Translations since the last invalidation, by virtual page.
#[derive(Debug, Default, Clone)]
pub(super) struct Tlb(HashMap<u64, Entry>);

impl Tlb {
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }
}

/// Fault status codes (`ESR_ELx.ISS.DFSC`/`IFSC`) at a lookup level.
fn translation_fault(level: u32) -> u64 {
    0b00_0100 | u64::from(level)
}

fn access_flag_fault(level: u32) -> u64 {
    0b00_1000 | u64::from(level)
}

fn permission_fault(level: u32) -> u64 {
    0b00_1100 | u64::from(level)
}

/// A synchronous external abort on a translation table walk.
fn walk_abort(level: u32) -> u64 {
    0b01_0100 | u64::from(level)
}

/// A synchronous external abort, not on a walk.
pub(super) const EXTERNAL_ABORT: u64 = 0b01_0000;

/// `ESR_ELx.ISS.WnR`.
const WRITE_NOT_READ: u64 = 1 << 6;

/// Why a walk gave no translation.
enum WalkError {
    /// The fault status the abort reports.
    Status(u64),
    /// Something not modelled.
    Fault(String),
}

impl Core {
    /// The physical address `va` is for `access` to, or the abort the core
    /// takes.
    pub(super) fn translate(
        &mut self,
        platform: &mut impl Platform,
        va: u64,
        access: Access,
    ) -> Result<u64, Stop> {
        match self.lookup(platform, va, access) {
            Ok(pa) => Ok(pa),
            Err(WalkError::Status(status)) => Err(self.abort(platform, va, access, status)),
            Err(WalkError::Fault(what)) => Err(self.fault(what)),
        }
    }

    fn lookup(
        &mut self,
        platform: &mut impl Platform,
        va: u64,
        access: Access,
    ) -> Result<u64, WalkError> {
        if self.regs.sctlr & 1 == 0 {
            return Ok(va);
        }
        let entry = match self.tlb.0.get(&(va >> PAGE_SHIFT)) {
            Some(&entry) => entry,
            None => {
                let entry = self.walk(platform, va)?;
                self.tlb.0.insert(va >> PAGE_SHIFT, entry);
                entry
            }
        };
        let denied = match access {
            Access::Read => false,
            Access::Write => entry.read_only,
            Access::Fetch => entry.execute_never,
        };
        if denied {
            // \[assumption\] Reported at level 3, which a cached entry no
            // longer knows; the monitor's handlers do not look.
            return Err(WalkError::Status(permission_fault(3)));
        }
        Ok(entry.page | va & PAGE_MASK)
    }

    /// Takes the abort of `access` at `va` with fault status `status`.
    pub(super) fn abort(
        &mut self,
        platform: &mut impl Platform,
        va: u64,
        access: Access,
        status: u64,
    ) -> Stop {
        match access {
            Access::Fetch => self.take(platform, ec::INSTRUCTION_ABORT_SAME, status, Some(va)),
            Access::Read => self.take(platform, ec::DATA_ABORT_SAME, status, Some(va)),
            Access::Write => self.take(
                platform,
                ec::DATA_ABORT_SAME,
                status | WRITE_NOT_READ,
                Some(va),
            ),
        }
    }

    fn walk(&self, platform: &mut impl Platform, va: u64) -> Result<Entry, WalkError> {
        let tcr = self.regs.tcr;
        let size_offset = (tcr & 0x3F) as u32;
        if tcr >> 14 & 3 != 0 || !(16..=39).contains(&size_offset) {
            return Err(WalkError::Fault(format!(
                "TCR_EL3 {tcr:#x}: only the 4 KiB granule with T0SZ 16 to 39 is modelled"
            )));
        }
        let va_bits = 64 - size_offset;
        if va >> va_bits != 0 {
            return Err(WalkError::Status(translation_fault(0)));
        }
        let first_level = 4 - (va_bits - PAGE_SHIFT).div_ceil(9);
        // BADDR is aligned to the first table's size, which may be as
        // small as 64 bytes (the monitor's 8-entry level 1); bit 0 is CnP.
        let mut table = self.regs.ttbr0 & TABLE_BASE;
        let (mut read_only, mut execute_never) = (false, false);
        for level in first_level..=3 {
            let shift = PAGE_SHIFT + 9 * (3 - level);
            let index_bits = (va_bits - shift).min(9);
            let index = va >> shift & ((1 << index_bits) - 1);
            let descriptor = match platform.read(table + index * 8, 8) {
                Ok(descriptor) => descriptor,
                Err(BusError::Abort) => return Err(WalkError::Status(walk_abort(level))),
                Err(BusError::Unmodelled(what)) => {
                    return Err(WalkError::Fault(format!(
                        "translation table walk for {va:#x}: {what}"
                    )));
                }
            };
            let is_table_or_page = descriptor & 2 != 0;
            // Level 0 has no blocks with this granule, level 3 no tables.
            let invalid = descriptor & 1 == 0
                || (level == 3 && !is_table_or_page)
                || (level == 0 && !is_table_or_page);
            if invalid {
                return Err(WalkError::Status(translation_fault(level)));
            }
            if level < 3 && is_table_or_page {
                // APTable[1] removes write access, XNTable execution.
                read_only |= descriptor >> 62 & 1 != 0;
                execute_never |= descriptor >> 60 & 1 != 0;
                table = descriptor & ADDRESS;
                continue;
            }
            if descriptor >> 10 & 1 == 0 {
                return Err(WalkError::Status(access_flag_fault(level)));
            }
            read_only |= descriptor >> 7 & 1 != 0;
            execute_never |= descriptor >> 54 & 1 != 0;
            // SCTLR_EL3.WXN: writable memory is never executable.
            if self.regs.sctlr >> 19 & 1 != 0 && !read_only {
                execute_never = true;
            }
            let offset_mask = (1u64 << shift) - 1;
            let page = (descriptor & ADDRESS & !offset_mask | va & offset_mask) & !PAGE_MASK;
            return Ok(Entry {
                page,
                read_only,
                execute_never,
            });
        }
        unreachable!("level 3 always returns")
    }

    /// `AT S1E3R`/`S1E3W`: the `PAR_EL1` value for `va`: the physical
    /// address, or `F` with the fault status in `FST`.
    pub(super) fn address_translate(
        &mut self,
        platform: &mut impl Platform,
        va: u64,
        write: bool,
    ) -> Result<u64, Stop> {
        let access = if write { Access::Write } else { Access::Read };
        match self.lookup(platform, va, access) {
            Ok(pa) => Ok(pa & ADDRESS),
            Err(WalkError::Status(status)) => Ok(status << 1 | 1),
            Err(WalkError::Fault(what)) => Err(self.fault(what)),
        }
    }
}
