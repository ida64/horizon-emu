//! The secure monitor's processor: an AArch64 interpreter for EL3.
//!
//! The Tegra X1's Cortex-A57 cores run Nintendo's secure monitor (package1's
//! third PK11 section) at EL3. Apple silicon has no EL3, and
//! Hypervisor.framework gives a guest EL1 and EL0 only, so the monitor's
//! code runs here, one instruction at a time, as the Arm Architecture
//! Reference Manual for A-profile (ARM DDI 0487, "Arm ARM") specifies for
//! an ARMv8.0-A core in AArch64 state at EL3; the kernel's code runs on the
//! host core as before. A [`Core`] is the EL3 side of one CPU-cluster core:
//! its general-purpose registers while it runs the monitor, `PSTATE`, and
//! the system registers that belong to EL3 and EL2 (which the kernel never
//! sees), with the Cortex-A57's implementation-defined control registers.
//!
//! Everything else reaches the core through a [`Platform`]: physical
//! memory and devices (as a Secure master), the EL1 and EL0 system
//! registers and the SIMD registers the kernel shares with the monitor,
//! the exclusive monitor and event register shared by the cores, `WFI`,
//! and the reset vector.
//!
//! # Running
//!
//! [`Core::run`] executes until the monitor leaves EL3: an `ERET` to EL1
//! or EL0 in the Non-secure state ([`Exit::Lower`], the state to enter
//! being in [`Core::elr`], [`Core::spsr`] and the registers), a `WFI` that
//! powers the core down ([`Exit::PoweredDown`]), a stop request, or an
//! instruction or access nothing here models ([`Exit::Fault`]). An
//! exception from the kernel (its `SMC`) is entered with
//! [`Core::take_from_lower`]; a reset with [`Core::reset`].
//!
//! What the Arm ARM leaves to the implementation follows the Cortex-A57
//! (Cortex-A57 MPCore Technical Reference Manual, ARM DDI 0488, "the
//! TRM"). Not modelled, each stopping the core with a [`Fault`] that names
//! it: AArch32, EL2 and Secure EL1 as targets of an exception return, the
//! instructions of the A64 set the monitor does not use (most of
//! floating point and Advanced SIMD among them), asynchronous exceptions
//! taken at EL3 (the monitor runs with them masked), and debug.
//! Caches are not modelled: memory is coherent, so cache maintenance by
//! address or by set and way does nothing, and instruction fetches always
//! see the latest writes.
//!
//! # Translation
//!
//! The EL3 regime's stage 1 (`TTBR0_EL3`, `TCR_EL3`, `MAIR_EL3`) with the
//! 4 KiB granule, the one the monitor uses; with `SCTLR_EL3.M` clear,
//! addresses are physical. Translations are cached until a `TLBI` or a
//! write to a register that controls them. Permission faults are taken
//! for writes to read-only pages and fetches from execute-never ones.
//! Unaligned accesses complete byte by byte (`SCTLR_EL3.A` is never set
//! by the monitor).

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::arm64::SysReg;

mod exec;
mod mmu;
mod simd;
#[cfg(test)]
mod tests;

use mmu::Tlb;

/// Why a [`Platform`] did not complete an access.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BusError {
    /// The system answered with an error, as hardware does: the core takes
    /// a synchronous external abort.
    Abort,
    /// The access reached something the emulator does not model: the core
    /// stops with a [`Fault`] instead of inventing a value.
    Unmodelled(String),
}

/// What a `WFI` or `WFE` came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wake {
    /// The core runs on with the next instruction.
    Resume,
    /// The flow controller power-gated the core in its `WFI`: it lost its
    /// state and runs again only from reset.
    PowerDown,
    /// The machine is stopping.
    Stop,
}

/// What a core sees of the rest of the system. Accesses are physical,
/// little-endian, naturally aligned and Secure; `size` is 1, 2, 4 or 8
/// and a read returns the value zero-extended.
pub trait Platform {
    fn read(&mut self, address: u64, size: u8) -> Result<u64, BusError>;
    fn write(&mut self, address: u64, size: u8, value: u64) -> Result<(), BusError>;
    /// Reads the instruction at `address`; the default is [`Platform::read`].
    fn fetch(&mut self, address: u64) -> Result<u32, BusError> {
        self.read(address, 4).map(|word| word as u32)
    }
    /// A load-exclusive: reads like [`Platform::read`] and marks `address`
    /// in the global exclusive monitor for this core.
    fn load_exclusive(&mut self, address: u64, size: u8) -> Result<u64, BusError>;
    /// A store-exclusive: writes and returns `true` only if this core's
    /// mark from its last load-exclusive still stands; any write by another
    /// master to the marked location since has cleared it.
    fn store_exclusive(&mut self, address: u64, size: u8, value: u64) -> Result<bool, BusError>;
    /// Clears this core's mark (`CLREX`, exception entry and return).
    fn clear_exclusive(&mut self);
    /// An EL1 or EL0 system register, or a debug register: the kernel's
    /// state, which the monitor reads and sets up. `None`: not modelled.
    fn read_system_register(&mut self, register: SysReg) -> Option<u64>;
    fn write_system_register(&mut self, register: SysReg, value: u64) -> Option<()>;
    /// SIMD and floating-point register `index` (`V0`-`V31`), which the
    /// monitor shares with the kernel.
    fn simd_register(&mut self, index: u8) -> u128;
    fn set_simd_register(&mut self, index: u8, value: u128);
    /// `WFE`: returns when this core's event register is set (clearing
    /// it), or at any time sooner (a `WFE` may complete early).
    fn wait_for_event(&mut self) -> Wake;
    /// `SEV`: sets every core's event register; `SEVL` only this core's.
    fn send_event(&mut self, local: bool);
    /// `WFI`: returns when an interrupt is pending for the core or at any
    /// time sooner, or with [`Wake::PowerDown`] if the flow controller
    /// power-gates the core on this `WFI`.
    fn wait_for_interrupt(&mut self) -> Wake;
    /// Where the core starts after a reset (`RVBAR_EL3`): the secure boot
    /// registers' AArch64 reset vector.
    fn reset_vector(&mut self) -> Result<u64, String>;
    /// Whether the machine wants the core to stop; looked at now and then
    /// while the core runs.
    fn stop_requested(&mut self) -> bool;
    /// The `MPIDR_EL1` of the core.
    fn mpidr(&mut self) -> u64;
}

/// Why [`Core::run`] returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Exit {
    /// An exception return to EL1 or EL0 in the Non-secure state, AArch64:
    /// enter it at [`Core::elr`] with `PSTATE` from [`Core::spsr`].
    Lower,
    /// The core was power-gated in a `WFI`.
    PoweredDown,
    /// [`Platform::stop_requested`] or a wait answered [`Wake::Stop`].
    Stopped,
    /// The core cannot go on.
    Fault(Fault),
}

/// An instruction or access the interpreter does not model, or a state it
/// cannot continue from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fault {
    /// Virtual address of the instruction.
    pub pc: u64,
    pub what: String,
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EL3 at {:#x}: {}", self.pc, self.what)
    }
}

/// Instructions between two looks at [`Platform::stop_requested`].
const STOP_POLL: u64 = 1 << 14;

/// `PSTATE.{D,A,I,F}` bits as `SPSR` and `DAIF` hold them.
const DAIF_MASK: u64 = 0xF << 6;
const NZCV_MASK: u64 = 0xF << 28;
/// `SPSR.M` for EL3h.
const MODE_EL3H: u64 = 0b1101;

/// `ESR_ELx.IL`: a 32-bit instruction.
const IL: u64 = 1 << 25;

/// Exception classes taken to EL3.
mod ec {
    pub const SMC64: u64 = 0x17;
    pub const INSTRUCTION_ABORT_SAME: u64 = 0x21;
    pub const PC_ALIGNMENT: u64 = 0x22;
    pub const DATA_ABORT_SAME: u64 = 0x25;
    pub const SP_ALIGNMENT: u64 = 0x26;
}

/// Vector offsets from `VBAR_EL3`.
const VECTOR_CURRENT_SP0: u64 = 0x000;
const VECTOR_CURRENT_SPX: u64 = 0x200;
const VECTOR_LOWER_AARCH64: u64 = 0x400;
/// Offset of the FIQ entry within a vector group.
const VECTOR_FIQ: u64 = 0x100;
/// `SCR_EL3.FIQ`: FIQs are taken to EL3.
const SCR_FIQ: u64 = 1 << 2;
const VECTOR_TABLE_SIZE: u64 = 0x800;

/// Reset values of the Cortex-A57's EL3 registers that have one (TRM
/// "AArch64 register summary"): `SCTLR_EL3` with its RES1 bits, MMU and
/// caches off; `RMR_EL3.AA64` set, the core having reset into AArch64.
const SCTLR_EL3_RESET: u64 = 0x00C5_0838;
const RMR_EL3_RESET: u64 = 1;

/// Cortex-A57 cache identification (TRM "Cache Level ID Register" and
/// "Cache Size ID Register"): separate 48 KiB 3-way L1 instruction and
/// 32 KiB 2-way L1 data caches with 64-byte lines, a unified 2 MiB 16-way
/// L2 (the Tegra X1's size); level of unification inner shareable 1, of
/// coherency 2.
const CLIDR_EL1: u64 = 0x0A20_0023;
const CCSIDR_L1D: u64 = 0x701F_E00A;
const CCSIDR_L1I: u64 = 0x201F_E012;
const CCSIDR_L2: u64 = 0x70FF_E07A;

/// The EL3 registers, by encoding.
mod reg {
    use crate::arm64::SysReg;

    pub const SCTLR_EL3: SysReg = SysReg::new(3, 6, 1, 0, 0);
    pub const ACTLR_EL3: SysReg = SysReg::new(3, 6, 1, 0, 1);
    pub const SCR_EL3: SysReg = SysReg::new(3, 6, 1, 1, 0);
    pub const SDER32_EL3: SysReg = SysReg::new(3, 6, 1, 1, 1);
    pub const CPTR_EL3: SysReg = SysReg::new(3, 6, 1, 1, 2);
    pub const MDCR_EL3: SysReg = SysReg::new(3, 6, 1, 3, 1);
    pub const TTBR0_EL3: SysReg = SysReg::new(3, 6, 2, 0, 0);
    pub const TCR_EL3: SysReg = SysReg::new(3, 6, 2, 0, 2);
    pub const SPSR_EL3: SysReg = SysReg::new(3, 6, 4, 0, 0);
    pub const ELR_EL3: SysReg = SysReg::new(3, 6, 4, 0, 1);
    pub const SP_EL2: SysReg = SysReg::new(3, 6, 4, 1, 0);
    pub const AFSR0_EL3: SysReg = SysReg::new(3, 6, 5, 1, 0);
    pub const AFSR1_EL3: SysReg = SysReg::new(3, 6, 5, 1, 1);
    pub const ESR_EL3: SysReg = SysReg::new(3, 6, 5, 2, 0);
    pub const FAR_EL3: SysReg = SysReg::new(3, 6, 6, 0, 0);
    pub const MAIR_EL3: SysReg = SysReg::new(3, 6, 10, 2, 0);
    pub const AMAIR_EL3: SysReg = SysReg::new(3, 6, 10, 3, 0);
    pub const VBAR_EL3: SysReg = SysReg::new(3, 6, 12, 0, 0);
    pub const RVBAR_EL3: SysReg = SysReg::new(3, 6, 12, 0, 1);
    pub const RMR_EL3: SysReg = SysReg::new(3, 6, 12, 0, 2);
    pub const TPIDR_EL3: SysReg = SysReg::new(3, 6, 13, 0, 2);

    pub const SPSEL: SysReg = SysReg::new(3, 0, 4, 2, 0);
    pub const CURRENT_EL: SysReg = SysReg::new(3, 0, 4, 2, 2);
    pub const NZCV: SysReg = SysReg::new(3, 3, 4, 2, 0);
    pub const DAIF: SysReg = SysReg::new(3, 3, 4, 2, 1);
    pub const SP_EL0: SysReg = SysReg::new(3, 0, 4, 1, 0);
    pub const MPIDR_EL1: SysReg = SysReg::new(3, 0, 0, 0, 5);
    pub const CLIDR_EL1: SysReg = SysReg::new(3, 1, 0, 0, 1);
    pub const CCSIDR_EL1: SysReg = SysReg::new(3, 1, 0, 0, 0);
    pub const CSSELR_EL1: SysReg = SysReg::new(3, 2, 0, 0, 0);
    pub const PAR_EL1: SysReg = SysReg::new(3, 0, 7, 4, 0);

    /// Debug registers of the OS save and restore interface and the claim
    /// tags, which the monitor saves and restores around a core's power
    /// down and nothing else touches.
    pub const OSDTRRX_EL1: SysReg = SysReg::new(2, 0, 0, 0, 2);
    pub const MDCCINT_EL1: SysReg = SysReg::new(2, 0, 0, 2, 0);
    pub const OSDTRTX_EL1: SysReg = SysReg::new(2, 0, 0, 3, 2);
    pub const OSECCR_EL1: SysReg = SysReg::new(2, 0, 0, 6, 2);
    pub const OSDLR_EL1: SysReg = SysReg::new(2, 0, 1, 3, 4);
    pub const DBGCLAIMSET_EL1: SysReg = SysReg::new(2, 0, 7, 8, 6);
    pub const DBGCLAIMCLR_EL1: SysReg = SysReg::new(2, 0, 7, 9, 6);
    pub const DBGAUTHSTATUS_EL1: SysReg = SysReg::new(2, 0, 7, 14, 6);
    pub const DBGVCR32_EL2: SysReg = SysReg::new(2, 4, 0, 7, 0);
}

/// `DBGAUTHSTATUS_EL1` of a production console, \[assumption\]: every
/// kind of debug implemented and disabled by the authentication signals.
const DBGAUTHSTATUS: u64 = 0xAA;

/// The EL3 registers that steer what the core does.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct El3Registers {
    pub scr: u64,
    pub sctlr: u64,
    pub tcr: u64,
    pub ttbr0: u64,
    pub mair: u64,
    pub vbar: u64,
    pub elr: u64,
    pub spsr: u64,
    pub esr: u64,
    pub far: u64,
    pub rmr: u64,
}

impl El3Registers {
    fn reset() -> Self {
        Self {
            scr: 0,
            sctlr: SCTLR_EL3_RESET,
            tcr: 0,
            ttbr0: 0,
            mair: 0,
            vbar: 0,
            elr: 0,
            spsr: 0,
            esr: 0,
            far: 0,
            rmr: RMR_EL3_RESET,
        }
    }
}

/// The EL3 side of one CPU-cluster core; see the [module](self).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Core {
    /// `X0`-`X30`.
    pub x: [u64; 31],
    /// `SP_EL0`, which the monitor shares with the kernel: whoever enters
    /// the core loads it first and takes it back after.
    pub sp_el0: u64,
    sp_el3: u64,
    pub pc: u64,
    /// `PSTATE.NZCV` in bits 31:28 and `PSTATE.DAIF` in bits 9:6, as an
    /// `SPSR` holds them.
    nzcv: u64,
    daif: u64,
    /// `PSTATE.SP`: the stack pointer is `SP_EL3` rather than `SP_EL0`.
    spsel: bool,
    pub regs: El3Registers,
    /// Registers that only hold what is written to them, by encoding: the
    /// EL3 ones without an effect here, every EL2 one (EL2 runs nothing),
    /// the Cortex-A57's implementation-defined ones, and the debug
    /// registers in `reg`'s list.
    stored: BTreeMap<u16, u64>,
    /// `RMR_EL3.RR` was written: the next `WFI` resets the core.
    reset_requested: bool,
    #[serde(skip)]
    tlb: Tlb,
}

impl Core {
    /// A core out of a cold reset, which [`Core::reset`] then starts.
    pub fn new() -> Self {
        Self {
            x: [0; 31],
            sp_el0: 0,
            sp_el3: 0,
            pc: 0,
            nzcv: 0,
            daif: DAIF_MASK,
            spsel: true,
            regs: El3Registers::reset(),
            stored: BTreeMap::new(),
            reset_requested: false,
            tlb: Tlb::default(),
        }
    }

    /// A reset of the core: at the reset vector in EL3h with every
    /// interrupt masked, the EL3 registers at their reset values. A warm
    /// reset (`RMR_EL3.RR`) keeps the stored registers, as the debug and
    /// implementation-defined ones survive it; a power-on reset does not.
    pub fn reset(&mut self, platform: &mut impl Platform, cold: bool) -> Result<(), String> {
        self.pc = platform.reset_vector()?;
        self.nzcv = 0;
        self.daif = DAIF_MASK;
        self.spsel = true;
        self.regs = El3Registers::reset();
        self.reset_requested = false;
        if cold {
            self.stored.clear();
        }
        self.tlb.clear();
        platform.clear_exclusive();
        Ok(())
    }

    /// `ELR_EL3`: where an [`Exit::Lower`] enters the lower EL.
    pub fn elr(&self) -> u64 {
        self.regs.elr
    }

    /// `SPSR_EL3`: the `PSTATE` an [`Exit::Lower`] enters the lower EL with.
    pub fn spsr(&self) -> u64 {
        self.regs.spsr
    }

    /// Takes a synchronous exception from a lower EL in AArch64 (the
    /// kernel's `SMC`): `syndrome` into `ESR_EL3`, `preferred_return` into
    /// `ELR_EL3` (for an `SMC`, the instruction after it), `pstate` into
    /// `SPSR_EL3`; the core continues at `VBAR_EL3 + 0x400`. The caller has
    /// loaded `X0`-`X30` and [`Core::sp_el0`].
    pub fn take_from_lower(
        &mut self,
        platform: &mut impl Platform,
        syndrome: u64,
        preferred_return: u64,
        pstate: u64,
    ) {
        self.regs.spsr = pstate;
        self.regs.elr = preferred_return;
        self.regs.esr = syndrome;
        self.enter_el3(platform, VECTOR_LOWER_AARCH64);
    }

    /// Whether an FIQ goes to EL3 (`SCR_EL3.FIQ`). Taken from a lower EL,
    /// it is then not masked by that EL's `PSTATE.F`.
    pub fn takes_fiqs(&self) -> bool {
        self.regs.scr & SCR_FIQ != 0
    }

    /// Takes an FIQ from a lower EL in AArch64: `preferred_return` (the
    /// instruction the interrupted code would run next) into `ELR_EL3`,
    /// `pstate` into `SPSR_EL3`, `ESR_EL3` unchanged; the core continues
    /// at `VBAR_EL3 + 0x500`. The caller has loaded `X0`-`X30` and
    /// [`Core::sp_el0`].
    pub fn take_fiq_from_lower(
        &mut self,
        platform: &mut impl Platform,
        preferred_return: u64,
        pstate: u64,
    ) {
        self.regs.spsr = pstate;
        self.regs.elr = preferred_return;
        self.enter_el3(platform, VECTOR_LOWER_AARCH64 + VECTOR_FIQ);
    }

    /// The syndrome of an `SMC #immediate` from AArch64.
    pub fn smc_syndrome(immediate: u16) -> u64 {
        ec::SMC64 << 26 | IL | u64::from(immediate)
    }

    /// Value of an implementation-defined register (`S3_1_C15_*`,
    /// `S3_1_C11_*`) as the monitor last wrote it, which the kernel reads;
    /// `None` if it never did.
    pub fn implementation_register(&self, register: SysReg) -> Option<u64> {
        is_implementation_defined(register)
            .then(|| self.stored.get(&register.0).copied())
            .flatten()
    }

    /// Runs the core until it leaves EL3; see [`Exit`].
    pub fn run(&mut self, platform: &mut impl Platform) -> Exit {
        let mut until_poll = STOP_POLL;
        loop {
            until_poll -= 1;
            if until_poll == 0 {
                until_poll = STOP_POLL;
                if platform.stop_requested() {
                    return Exit::Stopped;
                }
            }
            match self.step(platform) {
                Ok(()) | Err(Stop::Exception) => {}
                Err(Stop::Exit(exit)) => return exit,
            }
        }
    }

    /// Current `PSTATE` as an `SPSR` holds it.
    fn pstate(&self) -> u64 {
        self.nzcv
            | self.daif
            | if self.spsel {
                MODE_EL3H
            } else {
                MODE_EL3H & !1
            }
    }

    /// Exception entry to EL3 at `offset` from `VBAR_EL3`; `SPSR_EL3`,
    /// `ELR_EL3` and `ESR_EL3` are set by the caller.
    fn enter_el3(&mut self, platform: &mut impl Platform, offset: u64) {
        platform.clear_exclusive();
        self.daif = DAIF_MASK;
        self.spsel = true;
        self.pc = self.regs.vbar + offset;
    }

    /// A synchronous exception at EL3 from the instruction at `self.pc`.
    /// An exception the vectors themselves take ends the run: the monitor
    /// cannot have meant it, and it would only repeat.
    fn take(
        &mut self,
        platform: &mut impl Platform,
        class: u64,
        iss: u64,
        far: Option<u64>,
    ) -> Stop {
        let vectors = self.regs.vbar..self.regs.vbar + VECTOR_TABLE_SIZE;
        if self.regs.vbar == 0 || vectors.contains(&self.pc) {
            return self.fault(format!(
                "exception (class {class:#x}, syndrome {iss:#x}{}) with no vector to take it",
                far.map(|far| format!(", address {far:#x}"))
                    .unwrap_or_default()
            ));
        }
        self.regs.spsr = self.pstate();
        self.regs.elr = self.pc;
        self.regs.esr = class << 26 | IL | iss;
        if let Some(far) = far {
            self.regs.far = far;
        }
        let offset = if self.spsel {
            VECTOR_CURRENT_SPX
        } else {
            VECTOR_CURRENT_SP0
        };
        self.enter_el3(platform, offset);
        Stop::Exception
    }

    fn fault(&self, what: String) -> Stop {
        Stop::Exit(Exit::Fault(Fault { pc: self.pc, what }))
    }

    /// `ERET`: to EL3 itself, or out of the interpreter.
    fn exception_return(&mut self, platform: &mut impl Platform) -> Result<(), Stop> {
        platform.clear_exclusive();
        let spsr = self.regs.spsr;
        if spsr & 0x10 != 0 {
            return Err(self.fault(format!("ERET to AArch32 (SPSR_EL3 {spsr:#x})")));
        }
        let target = spsr >> 2 & 3;
        match target {
            3 => {
                self.nzcv = spsr & NZCV_MASK;
                self.daif = spsr & DAIF_MASK;
                self.spsel = spsr & 1 != 0;
                self.pc = self.regs.elr;
                Ok(())
            }
            0 | 1 if self.regs.scr & 1 != 0 && self.regs.scr & 1 << 10 != 0 => {
                Err(Stop::Exit(Exit::Lower))
            }
            0 | 1 => Err(self.fault(format!(
                "ERET to EL{target} with SCR_EL3 {:#x}: Secure or AArch32 EL1 is not modelled",
                self.regs.scr
            ))),
            _ => Err(self.fault("ERET to EL2: EL2 is not modelled".into())),
        }
    }

    /// The value of a system register only stored here, or its reset value.
    fn stored(&self, register: SysReg) -> u64 {
        self.stored.get(&register.0).copied().unwrap_or(0)
    }

    /// `MRS`. `None`: a register nothing models.
    fn read_system(&mut self, platform: &mut impl Platform, register: SysReg) -> Option<u64> {
        let r = &self.regs;
        Some(match register {
            reg::SCTLR_EL3 => r.sctlr,
            reg::SCR_EL3 => r.scr,
            reg::TTBR0_EL3 => r.ttbr0,
            reg::TCR_EL3 => r.tcr,
            reg::MAIR_EL3 => r.mair,
            reg::VBAR_EL3 => r.vbar,
            reg::ELR_EL3 => r.elr,
            reg::SPSR_EL3 => r.spsr,
            reg::ESR_EL3 => r.esr,
            reg::FAR_EL3 => r.far,
            reg::RMR_EL3 => r.rmr,
            reg::RVBAR_EL3 => platform.reset_vector().ok()?,
            reg::SPSEL => u64::from(self.spsel),
            reg::CURRENT_EL => 3 << 2,
            reg::NZCV => self.nzcv,
            reg::DAIF => self.daif,
            reg::SP_EL0 => self.sp_el0,
            reg::MPIDR_EL1 => platform.mpidr(),
            reg::CLIDR_EL1 => CLIDR_EL1,
            reg::CCSIDR_EL1 => match platform.read_system_register(reg::CSSELR_EL1)? & 0xF {
                0 => CCSIDR_L1D,
                1 => CCSIDR_L1I,
                2 => CCSIDR_L2,
                _ => return None,
            },
            reg::DBGCLAIMSET_EL1 | reg::DBGCLAIMCLR_EL1 => self.stored(reg::DBGCLAIMSET_EL1),
            reg::DBGAUTHSTATUS_EL1 => DBGAUTHSTATUS,
            _ if is_stored(register) => self.stored(register),
            _ => return platform.read_system_register(register),
        })
    }

    /// `MSR`. `None`: a register nothing models.
    fn write_system(
        &mut self,
        platform: &mut impl Platform,
        register: SysReg,
        value: u64,
    ) -> Option<()> {
        let r = &mut self.regs;
        match register {
            reg::SCTLR_EL3 => {
                r.sctlr = value;
                self.tlb.clear();
            }
            reg::SCR_EL3 => r.scr = value,
            reg::TTBR0_EL3 => {
                r.ttbr0 = value;
                self.tlb.clear();
            }
            reg::TCR_EL3 => {
                r.tcr = value;
                self.tlb.clear();
            }
            reg::MAIR_EL3 => {
                r.mair = value;
                self.tlb.clear();
            }
            reg::VBAR_EL3 => r.vbar = value & !0x7FF,
            reg::ELR_EL3 => r.elr = value,
            reg::SPSR_EL3 => r.spsr = value,
            reg::ESR_EL3 => r.esr = value,
            reg::FAR_EL3 => r.far = value,
            reg::RMR_EL3 => {
                // AA64 is the only state a reset here can enter.
                if value & 1 == 0 {
                    return None;
                }
                r.rmr = value & 3;
                self.reset_requested = value & 2 != 0;
            }
            reg::SPSEL => self.spsel = value & 1 != 0,
            reg::NZCV => self.nzcv = value & NZCV_MASK,
            reg::DAIF => self.daif = value & DAIF_MASK,
            reg::SP_EL0 => self.sp_el0 = value,
            reg::DBGCLAIMSET_EL1 => {
                *self.stored.entry(reg::DBGCLAIMSET_EL1.0).or_default() |= value & 0xFF;
            }
            reg::DBGCLAIMCLR_EL1 => {
                *self.stored.entry(reg::DBGCLAIMSET_EL1.0).or_default() &= !(value & 0xFF);
            }
            reg::DBGAUTHSTATUS_EL1 => return None,
            _ if is_stored(register) => {
                self.stored.insert(register.0, value);
            }
            _ => return platform.write_system_register(register, value),
        }
        Some(())
    }
}

impl Default for Core {
    fn default() -> Self {
        Self::new()
    }
}

/// The Cortex-A57's implementation-defined registers: `CPUACTLR_EL1`,
/// `CPUECTLR_EL1`, `CPUMERRSR_EL1`, `L2MERRSR_EL1` (`S3_1_C15_C2_*`),
/// `L2ACTLR_EL1` (`S3_1_C15_C0_0`), `L2CTLR_EL1` and `L2ECTLR_EL1`
/// (`S3_1_C11_C0_2`, `_3`).
fn is_implementation_defined(register: SysReg) -> bool {
    register.op0() == 3
        && register.op1() == 1
        && (register.crn() == 15 || register.crn() == 11 && register.crm() == 0)
}

/// Whether `register` is one the core only stores (see [`Core`]).
fn is_stored(register: SysReg) -> bool {
    matches!(
        register,
        reg::ACTLR_EL3
            | reg::SDER32_EL3
            | reg::CPTR_EL3
            | reg::MDCR_EL3
            | reg::SP_EL2
            | reg::AFSR0_EL3
            | reg::AFSR1_EL3
            | reg::AMAIR_EL3
            | reg::TPIDR_EL3
            | reg::OSDTRRX_EL1
            | reg::MDCCINT_EL1
            | reg::OSDTRTX_EL1
            | reg::OSECCR_EL1
            | reg::OSDLR_EL1
            | reg::DBGVCR32_EL2
    ) || register.op0() == 3 && register.op1() == 4
        || is_implementation_defined(register)
}

/// How a step ended other than by completing.
enum Stop {
    /// A synchronous exception was taken at EL3: the core goes on at its
    /// vector.
    Exception,
    Exit(Exit),
}
