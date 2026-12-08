//! The system counter's control frame (`SYSCTR0`, `0x700F_0000`), as far as
//! a machine that runs the boot chain reaches it: the frequency the NX
//! bootloader records, and the start of the counter by the secure monitor.
//!
//! * `CNTCR` (`0x000`): zero, the counter not enabled, as the ARM generic
//!   timer architecture has it out of reset; the secure monitor requires
//!   that (TZPROG `0x1F0146C80`) before it starts the counter: `CNTCV`
//!   (`0x008`, `0x00C`, low and high word) from the boot config, zero on a
//!   production console, then `CNTCR` = 3 (`EN`, `HDBG`; `0x1F01E1344`).
//! * `CNTFID0` (`0x020`): the bootloader writes 19 200 000, the
//!   oscillator's rate (`0x40015250`, research §2.1); the monitor requires
//!   that value. Reads before the write refuse: the reset value is not
//!   public.
//! * `0xFD0`..`0xFFC`, the identification registers: \[inference\] zero,
//!   since the monitor requires all twelve to read zero (same check).
//!
//! What the CPU cluster's cores count is guest time since power-on at the
//! console's 19.2 MHz ([`crate::timer`]), whatever is written here: the
//! count the monitor starts from and the moment it starts the counter
//! (some 70 ms of guest time after power-on) are stored and change
//! nothing, and `CNTCV` reads refuse. Only a start from zero is accepted,
//! the one value the console's monitor writes, and writes of `CNTCV`
//! while the counter runs, or that stop it, are refused.

use super::regs::RegisterFile;

pub const BASE: u64 = 0x700F_0000;
pub const SIZE: u64 = 0x1000;

const CNTCR: u64 = 0x000;
const CNTCV: [u64; 2] = [0x008, 0x00C];
const CNTFID0: u64 = 0x020;
/// `CNTCR.EN` and `CNTCR.HDBG` (halt on debug, which no debugger here
/// raises).
const CNTCR_EN: u32 = 1 << 0;
const CNTCR_HDBG: u32 = 1 << 1;
const ID_REGISTERS: [u64; 12] = [
    0xFD0, 0xFD4, 0xFD8, 0xFDC, 0xFE0, 0xFE4, 0xFE8, 0xFEC, 0xFF0, 0xFF4, 0xFF8, 0xFFC,
];

pub struct Sysctr0 {
    registers: RegisterFile,
}

impl Sysctr0 {
    /// The frame as the SoC comes out of reset.
    pub fn power_on() -> Self {
        Self {
            registers: RegisterFile::strict(
                [(CNTCR, 0)]
                    .into_iter()
                    .chain(ID_REGISTERS.map(|register| (register, 0))),
            ),
        }
    }

    fn running(&self) -> bool {
        self.registers.get(CNTCR).unwrap_or(0) & CNTCR_EN != 0
    }
}

impl crate::bus::MmioDevice for Sysctr0 {
    fn read(&self, _core: usize, offset: u64, size: u8) -> Option<u64> {
        let offset = super::regs::word(offset, size)?;
        self.registers.get(offset).map(u64::from)
    }

    fn write(&self, _core: usize, offset: u64, size: u8, value: u64) -> Option<()> {
        let value = value as u32;
        match super::regs::word(offset, size)? {
            CNTFID0 => self.registers.set(CNTFID0, value),
            CNTCR if value & !(CNTCR_EN | CNTCR_HDBG) == 0 => {
                let starting = value & CNTCR_EN != 0;
                let from_zero = CNTCV
                    .iter()
                    .all(|&word| self.registers.get(word) == Some(0));
                if self.running() != starting && !(starting && from_zero) {
                    return None;
                }
                self.registers.set(CNTCR, value);
            }
            word if CNTCV.contains(&word) && !self.running() && value == 0 => {
                self.registers.set(word, value);
            }
            _ => return None,
        }
        Some(())
    }

    fn snapshot(&self) -> Option<&dyn crate::snapshot::Snapshot> {
        Some(&self.registers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::MmioDevice;

    #[test]
    fn frequency_is_stored_and_the_rest_refused() {
        let counter = Sysctr0::power_on();
        assert_eq!(counter.read(0, CNTCR, 4), Some(0));
        assert_eq!(counter.read(0, 0xFFC, 4), Some(0));
        assert_eq!(counter.read(0, CNTFID0, 4), None);
        assert_eq!(counter.write(0, CNTFID0, 4, 19_200_000), Some(()));
        assert_eq!(counter.read(0, CNTFID0, 4), Some(19_200_000));
        assert_eq!(counter.write(0, CNTCR, 4, 3), None, "count never set");
    }

    /// The secure monitor's start: the count set to zero, then `EN` and
    /// `HDBG`; after that the count is not written again.
    #[test]
    fn the_monitor_starts_the_counter_from_zero() {
        let counter = Sysctr0::power_on();
        assert_eq!(counter.write(0, CNTCV[0], 4, 5), None);
        counter.write(0, CNTCV[0], 4, 0).unwrap();
        counter.write(0, CNTCV[1], 4, 0).unwrap();
        counter.write(0, CNTCR, 4, 3).unwrap();
        assert_eq!(counter.read(0, CNTCR, 4), Some(3));
        assert_eq!(counter.write(0, CNTCV[0], 4, 0), None, "running");
        assert_eq!(counter.write(0, CNTCR, 4, 0), None, "stopping");
    }
}
