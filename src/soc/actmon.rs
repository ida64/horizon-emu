//! Activity monitor (`ACTMON`, `0x6000_C800`): counts how busy the SoC's
//! processors and memory clients are and interrupts on thresholds. The
//! secure monitor uses it to watch the BPMP once the boot chain has parked
//! it for good: an interrupt the first time the BPMP is active
//! (Atmosphère `actmon_api.cpp`, `StartMonitoringBpmp`, reference only),
//! which it takes as an attack and panics on; before it restarts the BPMP
//! itself, for SC7, it stops the watch (`StopMonitoringBpmp`).
//!
//! Registers, as that code names them: `GLB_PERIOD_CTRL` (`0x004`; the
//! sampling period and its unit), `COP_CTRL` (`0x0C0`; bit 31 enables the
//! BPMP's monitor), `COP_UPPER_WMARK` (`0x0C4`) and `COP_INTR_STATUS`
//! (`0x0E4`, write one to clear). They store what is written and do
//! nothing else: the BPMP's activity is not counted. \[inference\] Nothing
//! wakes the BPMP while the monitor watches it, so the interrupt would
//! never come. Values after reset: \[assumption\] zero, the block idle.
//! Other offsets are refused.

use super::regs::{RegisterFile, word};
use crate::{bus::MmioDevice, snapshot::Snapshot};

pub const BASE: u64 = 0x6000_C800;
pub const SIZE: u64 = 0x400;

const GLB_PERIOD_CTRL: u64 = 0x004;
const COP_CTRL: u64 = 0x0C0;
const COP_UPPER_WMARK: u64 = 0x0C4;
const COP_INTR_STATUS: u64 = 0x0E4;

pub struct Actmon {
    registers: RegisterFile,
}

impl Actmon {
    pub fn power_on() -> Self {
        Self {
            registers: RegisterFile::strict(
                [GLB_PERIOD_CTRL, COP_CTRL, COP_UPPER_WMARK, COP_INTR_STATUS]
                    .map(|offset| (offset, 0)),
            ),
        }
    }
}

impl MmioDevice for Actmon {
    fn read(&self, _core: usize, offset: u64, size: u8) -> Option<u64> {
        self.registers.get(word(offset, size)?).map(u64::from)
    }

    fn write(&self, _core: usize, offset: u64, size: u8, value: u64) -> Option<()> {
        let offset = word(offset, size)?;
        let value = value as u32;
        match offset {
            // No status bit is ever set: nothing to clear.
            COP_INTR_STATUS => self.registers.get(offset).map(drop),
            _ => {
                self.registers.get(offset)?;
                self.registers.set(offset, value);
                Some(())
            }
        }
    }

    fn snapshot(&self) -> Option<&dyn Snapshot> {
        Some(&self.registers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The monitor's start and stop of the watch on the BPMP.
    #[test]
    fn the_bpmp_watch_is_stored() {
        let actmon = Actmon::power_on();
        actmon.write(0, GLB_PERIOD_CTRL, 4, 1 << 8).unwrap();
        actmon.write(0, COP_UPPER_WMARK, 4, 0).unwrap();
        actmon.write(0, COP_CTRL, 4, 0xC004_0000).unwrap();
        assert_eq!(actmon.read(0, COP_CTRL, 4), Some(0xC004_0000));
        let status = actmon.read(0, COP_INTR_STATUS, 4).unwrap();
        actmon.write(0, COP_INTR_STATUS, 4, status).unwrap();
        assert_eq!(actmon.read(0, COP_INTR_STATUS, 4), Some(0));
        assert_eq!(actmon.read(0, 0x100, 4), None);
    }
}
