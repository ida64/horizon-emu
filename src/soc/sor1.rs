//! SOR1, the serial output resource behind the HDMI/DisplayPort output, as
//! far as the TSEC firmware uses it: four HDCP registers its Keygen stage
//! writes the TSEC key into and its SecureBoot stage reads back and zeroes
//! (both through the TSEC's BAR0; Phase-0 `soc.md` §1.4, `KG@0xbd7`,
//! `SB@0x18f4`). Offsets and names are hekate's (`t210.h`:
//! `SOR_DP_HDCP_BKSV_LSB` 0x1E8, `SOR_TMDS_HDCP_BKSV_LSB` 0x21C,
//! `SOR_TMDS_HDCP_CN_MSB` 0x208, `SOR_TMDS_HDCP_CN_LSB` 0x20C).
//!
//! The four are plain storage here, zero until written \[assumption\]: no
//! HDCP state machine is modelled, and nothing else of the output is. Any
//! other register refuses.

use super::regs::{RegisterFile, word};
use crate::{bus::MmioDevice, snapshot::Snapshot};

pub const BASE: u64 = 0x5458_0000;
/// Up to the page holding the four registers.
pub const SIZE: u64 = 0x1000;

const DP_HDCP_BKSV_LSB: u64 = 0x1E8;
const TMDS_HDCP_CN_MSB: u64 = 0x208;
const TMDS_HDCP_CN_LSB: u64 = 0x20C;
const TMDS_HDCP_BKSV_LSB: u64 = 0x21C;

pub struct Sor1 {
    registers: RegisterFile,
}

impl Default for Sor1 {
    fn default() -> Self {
        Self {
            registers: RegisterFile::strict(
                [
                    DP_HDCP_BKSV_LSB,
                    TMDS_HDCP_CN_MSB,
                    TMDS_HDCP_CN_LSB,
                    TMDS_HDCP_BKSV_LSB,
                ]
                .map(|register| (register, 0)),
            ),
        }
    }
}

impl MmioDevice for Sor1 {
    fn read(&self, _core: usize, offset: u64, size: u8) -> Option<u64> {
        self.registers.get(word(offset, size)?).map(u64::from)
    }

    fn write(&self, _core: usize, offset: u64, size: u8, value: u64) -> Option<()> {
        let register = word(offset, size)?;
        self.registers.get(register)?;
        self.registers.set(register, value as u32);
        Some(())
    }

    fn snapshot(&self) -> Option<&dyn Snapshot> {
        Some(&self.registers)
    }
}
