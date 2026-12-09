//! TSEC, the Tegra security co-processor: a Falcon microcontroller with
//! crypto extensions, `0x40000` bytes at `0x5450_0000` (Switchbrew "TSEC":
//! THI at `+0`, the Falcon at `+0x1000`, its SCP at `+0x1400`, TFBIF at
//! `+0x1600`, BAR0 at `+0x1700`, the Tegra glue at `+0x1800`).
//!
//! # The host interface
//!
//! What the BPMP drives is the Falcon's public host interface, with the
//! register layout and bit names of Switchbrew's "TSEC" register table:
//!
//! * interrupts: `IRQSSET`/`IRQSCLR` set and clear `IRQSTAT` bits,
//!   `IRQMSET`/`IRQMCLR` set and clear `IRQMASK` bits, `IRQMODE` and
//!   `IRQDEST` hold what is written. The engine's interrupt output is not
//!   wired to an interrupt controller: no public source gives its number
//!   on this SoC (Linux's `tegra210.dtsi` gives the node none), and
//!   neither package1ldr nor anything after it enables it \[inference\].
//! * `MAILBOX0`/`MAILBOX1`, `ITFEN`, `BOOTVEC` hold what is written.
//! * `IDLESTATE` bit 0 reads 1 while the processor runs.
//! * `DMACTL`: the scrubbing bits read 0, the memories are scrubbed (zero)
//!   at once. `REQUIRE_CTX` set makes transfers refuse: there is no
//!   context model.
//! * The DMA engine: `DMATRFCMD` reads `IDLE` (bit 1) at all times, as
//!   every transfer completes within its command write. The external
//!   address is `DMATRFBASE << 8` plus `DMATRFFBOFFS`, the Falcon-side
//!   offset `DMATRFMOFFS`. A code (`IMEM`) transfer moves one 256-byte
//!   block whatever the size field says \[inference: package1ldr issues
//!   0x10, size field 0, with a 0x100 stride\]; a data transfer moves
//!   `4 << SIZE` bytes (size field up to 6), either way (`WRITE`). The
//!   `SEC` and `CTXDMA` fields must be 0: secure transfers and context DMA
//!   are not modeled.
//! * `IMEMC`/`IMEMD`/`IMEMT` and `DMEMC`/`DMEMD`, port 0: programmed I/O
//!   at the byte offset in bits 15:2 of the control register, with
//!   auto-increment on write (bit 24) and read (bit 25). `IMEMC` bit 28
//!   uploads secret code: the page is secret once its last word is
//!   written (envytools `vm.rst`), can only be run after the boot ROM
//!   authenticated it, and reads back as `0xDEAD5EC1` through `IMEMD`.
//! * `CPUCTL`: `STARTCPU` alone starts the processor (see below); the
//!   register reads `HALTED` once the processor has stopped, 0 before
//!   and while it runs. The processor's own write of 0 (SecureBoot's, the
//!   only one) changes nothing \[assumption\].
//! * `HWCFG`: 0x80 pages of code memory and 0x40 of data memory (32 and
//!   16 KiB) \[inference: the 23.5.0 firmware puts its stack at the top
//!   of the data memory `HWCFG` gives, needs at least 0x4000 bytes there,
//!   scrubs it in a loop that only runs for a size field below 0x100, and
//!   fills code pages up to 0x8000; the unit's real sizes are not
//!   published\]. `HWCFG1` reads the core revision 5 in bits 3:0, which
//!   Keygen requires, and 0 elsewhere \[assumption\].
//!
//! The processor's own registers beyond the Falcon's, as the firmware of
//! package1 uses them (offsets from Switchbrew's table):
//!
//! * `SERRSTAT` (`+0x1244`) reads 0: no secure IO access ever errs here.
//! * `SCP_CTL1` (`+0x1404`), `SCP_CTL_LOCK` (`+0x140C`), `SCP_RND_CTL0`,
//!   `_CTL1`, `_CTL11` (`+0x1500`, `+0x1504`, `+0x152C`), `TEGRA_CTL`
//!   (`+0x1838`) hold what is written, 0 at reset \[assumption\]; they set
//!   up hardware whose behaviour here does not depend on them.
//! * `SCP_CTL_PKEY` (`+0x1418`): the request bit (0) reloads the KFUSE
//!   private key into the crypto unit at once, and bit 1 (loaded) reads
//!   set from then on \[assumption: the KFUSE block is ready, as
//!   package1ldr makes sure\].
//! * `SCP_RNG_STAT0` (`+0x1470`) bit 0 (ready) reads set once `SCP_CTL1`
//!   bit 12 enables the generator \[assumption\].
//! * `TFBIF_TRANSCFG` (`+0x1644`) holds what is written: a nibble per DMA
//!   port, whose value 1 sends the port's transfers past the SMMU to
//!   physical addresses (Switchbrew "TSEC_TFBIF_TRANSCFG"); SecureBoot
//!   writes `0x11111111`.
//! * BAR0 (`+0x1700` `CTL`, `+0x1704` `ADDR`, `+0x1708` `DATA`, `+0x170C`
//!   `TIMEOUT`): writing `CTL` with bit 31 and bit 0 (read) or bit 1
//!   (write), byte mask 0xF in bits 7:4, makes one 32-bit access at `ADDR`
//!   of the host1x side, which is where Keygen and SecureBoot reach the
//!   host1x magic and SOR1's HDCP registers; `CTL`'s status (bits 14:12)
//!   then reads 0, or 2 if nothing answers there \[assumption: the error
//!   code, from SecureBoot's handling of it\]. Other byte masks are
//!   refused.
//!
//! Everything else in the block (THI, the rest of the SCP, TFBIF and the
//! glue) is refused with a note.
//!
//! # Memory
//!
//! The DMA engine, the host's and the processor's, reaches memory through
//! the memory controller: past the SMMU when the port's `TFBIF_TRANSCFG`
//! nibble says so or the TSEC's address space is disabled in
//! `MC_SMMU_TSEC_ASID` (an enabled one is refused); DRAM directly, IRAM
//! and MMIO through the controller's AHB redirect aperture
//! `MC_IRAM_BOM..MC_IRAM_TOM`, which package1ldr opens from 0x4000_0000 to
//! 0x8000_0000 so that the TSEC reaches IRAM and all MMIO (Switchbrew
//! "Package1", 6.2.0+). That side of the bus is the machine's, through
//! [`TsecSoc`]. An address in neither, or one of the aperture where no
//! device answers, reads all ones and drops writes \[assumption: what
//! SecureBoot's own anti-tamper probes require of the hardware: it
//! shrinks the aperture and requires random addresses then to read
//! `0xFFFFFFFF` and keep no write, and requires the same of addresses
//! with no memory behind them\].
//!
//! # The processor
//!
//! What the host loads and starts runs on a Falcon version 5 core
//! ([`crate::falcon`]): its code is IMEM, mapped page by page as the
//! uploads say (a code transfer maps the page at the external offset, a
//! page written through `IMEMD` at the tag in `IMEMT`), its data is
//! DMEM, and its IO space is this block's registers: the processor's
//! address `a` is the register the host has at `0x1000 + (a >> 6)`, so
//! its mailboxes are the host's. `IRQSTAT` bits enabled in `IRQMASK` and
//! routed to the processor by `IRQDEST` interrupt it. `exit` and a trap
//! inside a trap handler stop it (`CPUCTL` reads `HALTED`, `IRQSTAT` gets
//! `HALT`), and the host may start it again at `BOOTVEC`.
//!
//! Its transfers (`xdld`, `xdst`) move between DMEM and external memory
//! as above, on the data port of `$xtargets` bits 10:8 \[inference: the
//! firmware leaves `$xtargets` 0\], complete when issued, so the waits
//! return at once; or, after `cxset`, to and from the crypto unit. The
//! crypto unit, the secure modes and the hidden boot ROM that
//! authenticates secret code before it runs are [`scp`]'s.
//!
//! \[decision\] The processor has no clock of its own here. It runs
//! inside the host's accesses of this block (`Tsec::advance`): at its
//! start and at every later read or write it goes as far as it can
//! without the host, which is until it stops, sleeps, or reads the same
//! IO register again with nothing changed (a firmware waiting for the
//! host's answer in a mailbox). So the host never sees it half way
//! through work that a console's Falcon, clocked at hundreds of MHz,
//! would have done within microseconds; work that takes a console
//! longer is done too early here. package1ldr starts the TSEC firmware
//! of package1 and spins without reading anything back (`tsec_boot`,
//! text 0xBB4): the whole firmware runs within its `CPUCTL` write, on
//! the BPMP's thread, and what it does to the SoC (the BPMP held in
//! reset and halted by the flow controller, its exception vectors set,
//! then released) has happened by the time the write returns.
//!
//! What the processor cannot do here is refused, and the host's access it
//! happened in with it.

mod scp;

use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use self::scp::{Redirect, Scp, Secrets};
use super::{Notes, mc::DeviceMemory};
use crate::{
    bus::MmioDevice,
    falcon,
    keys::KeySet,
    snapshot::{Snapshot, SnapshotError, decode, encode},
};

pub const BASE: u64 = 0x5450_0000;
pub const SIZE: u64 = 0x4_0000;

/// The TSEC's address space register in the memory controller (the public
/// Linux `tegra210.c` swgroup table: `tsec`, register 0x294).
pub const SMMU_TSEC_ASID: u64 = 0x294;

/// Where the Falcon's registers start, relative to [`BASE`].
const FALCON: u64 = 0x1000;

const IRQSSET: u64 = 0x1000;
const IRQSCLR: u64 = 0x1004;
const IRQSTAT: u64 = 0x1008;
const IRQMODE: u64 = 0x100C;
const IRQMSET: u64 = 0x1010;
const IRQMCLR: u64 = 0x1014;
const IRQMASK: u64 = 0x1018;
const IRQDEST: u64 = 0x101C;
const MAILBOX0: u64 = 0x1040;
const MAILBOX1: u64 = 0x1044;
const ITFEN: u64 = 0x1048;
const IDLESTATE: u64 = 0x104C;
const CPUCTL: u64 = 0x1100;
const BOOTVEC: u64 = 0x1104;
const HWCFG: u64 = 0x1108;
const DMACTL: u64 = 0x110C;
const DMATRFBASE: u64 = 0x1110;
const DMATRFMOFFS: u64 = 0x1114;
const DMATRFCMD: u64 = 0x1118;
const DMATRFFBOFFS: u64 = 0x111C;
const HWCFG1: u64 = 0x112C;
const IMEMC: u64 = 0x1180;
const IMEMD: u64 = 0x1184;
const IMEMT: u64 = 0x1188;
const DMEMC: u64 = 0x11C0;
const DMEMD: u64 = 0x11C4;
const SERRSTAT: u64 = 0x1244;
const SCP_CTL1: u64 = 0x1404;
const SCP_CTL_LOCK: u64 = 0x140C;
const SCP_CTL_PKEY: u64 = 0x1418;
const SCP_RNG_STAT0: u64 = 0x1470;
const SCP_RND_CTL0: u64 = 0x1500;
const SCP_RND_CTL1: u64 = 0x1504;
const SCP_RND_CTL11: u64 = 0x152C;
const TFBIF_TRANSCFG: u64 = 0x1644;
const BAR0_CTL: u64 = 0x1700;
const BAR0_ADDR: u64 = 0x1704;
const BAR0_DATA: u64 = 0x1708;
const BAR0_TIMEOUT: u64 = 0x170C;
const TEGRA_CTL: u64 = 0x1838;

const CPUCTL_STARTCPU: u32 = 1 << 1;
const CPUCTL_HALTED: u32 = 1 << 4;
const IRQ_HALT: u32 = 1 << 4;
const DMACTL_REQUIRE_CTX: u32 = 1 << 0;
const DMACTL_SCRUBBING: u32 = 3 << 1;
const DMATRFCMD_FULL: u32 = 1 << 0;
const DMATRFCMD_IDLE: u32 = 1 << 1;
const DMATRFCMD_SEC: u32 = 3 << 2;
const DMATRFCMD_IMEM: u32 = 1 << 4;
const DMATRFCMD_WRITE: u32 = 1 << 5;
const DMATRFCMD_SIZE_SHIFT: u32 = 8;
const DMATRFCMD_SIZE: u32 = 7 << DMATRFCMD_SIZE_SHIFT;
const DMATRFCMD_CTXDMA: u32 = 7 << 12;
/// `DMATRFMOFFS`: the offset field, wide enough for 64 KiB.
const DMATRFMOFFS_OFFS: u32 = 0xFFFF;
/// Memory port control: the byte offset (bits 15:2), auto-increment on
/// write and on read, secret upload.
const PORT_OFFSET: u32 = 0xFFFC;
const PORT_AINCW: u32 = 1 << 24;
const PORT_AINCR: u32 = 1 << 25;
const PORT_SECRET: u32 = 1 << 28;
/// What the ports do here; other control bits are refused.
const PORT_MODELED: u32 = PORT_OFFSET | PORT_AINCW | PORT_AINCR;
/// `IMEMT`'s tag field: a virtual page index.
const IMEMT_TAG: u32 = 0xFFFF;
/// What a secret code word reads as through `IMEMD` (envytools `vm.rst`).
const SECRET_WORD: u32 = 0xDEAD_5EC1;
const HWCFG1_CORE_REVISION: u32 = 5;
const SCP_CTL1_RNG_ENABLE: u32 = 1 << 12;
const SCP_PKEY_REQUEST: u32 = 1 << 0;
const SCP_PKEY_LOADED: u32 = 1 << 1;
const BAR0_READ: u32 = 1 << 0;
const BAR0_WRITE: u32 = 1 << 1;
const BAR0_BYTE_MASK: u32 = 0xF << 4;
const BAR0_STATUS: u32 = 7 << 12;
const BAR0_STATUS_ERROR: u32 = 2 << 12;
const BAR0_INIT: u32 = 1 << 31;

const IMEM_SIZE: usize = 0x8000;
const DMEM_SIZE: usize = 0x4000;
/// Bytes per code page.
const IMEM_BLOCK: usize = 0x100;

/// Memory controller registers the DMA path depends on.
const MC_IRAM_BOM: u64 = 0x65C;
const MC_IRAM_TOM: u64 = 0x660;
const MC_SMMU_ASID_ENABLE: u32 = 1 << 31;
const DRAM_BASE: u64 = 0x8000_0000;

/// Instructions the processor runs within one access of the host at most:
/// far more than the firmware of package1 needs, which runs to its end
/// within package1ldr's start.
const BUDGET: u64 = 500_000_000;

/// Why the AHB side did not complete an access.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AhbFault {
    /// No device answers at the address.
    NoDevice,
    /// The device there does not model the access.
    Refused(String),
}

/// The rest of the SoC as the TSEC reaches it: the AHB side of the memory
/// controller's IRAM aperture (IRAM and MMIO), and the same devices as
/// BAR0 reaches them.
///
/// Called from within the host's accesses of this block, on the thread
/// that made them.
pub trait TsecSoc: Send + Sync {
    /// Reads `buffer.len()` bytes at `address`. MMIO registers are read as
    /// single aligned 4-byte accesses.
    fn ahb_read(&self, address: u32, buffer: &mut [u8]) -> Result<(), AhbFault>;
    /// Writes `data` at `address`, likewise.
    fn ahb_write(&self, address: u32, data: &[u8]) -> Result<(), AhbFault>;
}

struct Wiring {
    soc: Arc<dyn TsecSoc>,
    secrets: Secrets,
}

/// A code page's entry in the processor's TLB.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Tlb {
    /// The virtual page the physical one is mapped at.
    virt: u16,
    flags: u8,
}

const TLB_USABLE: u8 = 1 << 0;
/// Mapped, but still being uploaded.
const TLB_BUSY: u8 = 1 << 1;
const TLB_SECRET: u8 = 1 << 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum Cpu {
    /// Out of reset, never started.
    Stopped,
    /// Executing what is loaded ([`crate::falcon`]).
    Running,
    /// In `sleep`, until an interrupt.
    Sleeping,
    /// Stopped by `exit` or a trap inside a trap handler.
    Exited,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct Bar0 {
    control: u32,
    address: u32,
    data: u32,
    timeout: u32,
}

#[derive(Serialize, Deserialize)]
struct State {
    irq_status: u32,
    irq_mode: u32,
    irq_mask: u32,
    irq_dest: u32,
    mailbox: [u32; 2],
    itfen: u32,
    bootvec: u32,
    dma_control: u32,
    dma_base: u32,
    dma_memory_offset: u32,
    dma_external_offset: u32,
    /// The last command's fields, without the status bits.
    dma_command: u32,
    imem_port: u32,
    imem_tag: u32,
    dmem_port: u32,
    imem: Vec<u8>,
    dmem: Vec<u8>,
    /// The code memory's page table: an entry per physical page.
    tlb: Vec<Tlb>,
    core: falcon::Falcon,
    scp: Scp,
    scp_control: u32,
    scp_lock: u32,
    scp_pkey: u32,
    random_control: [u32; 3],
    tegra_control: u32,
    transcfg: u32,
    bar0: Bar0,
    /// The processor waits for the host ([`Tsec::advance`]).
    waiting: bool,
    cpu: Cpu,
}

impl State {
    fn new(seed: u64) -> Self {
        Self {
            irq_status: 0,
            irq_mode: 0,
            irq_mask: 0,
            irq_dest: 0,
            mailbox: [0; 2],
            itfen: 0,
            bootvec: 0,
            dma_control: 0,
            dma_base: 0,
            dma_memory_offset: 0,
            dma_external_offset: 0,
            dma_command: 0,
            imem_port: 0,
            imem_tag: 0,
            dmem_port: 0,
            imem: vec![0; IMEM_SIZE],
            dmem: vec![0; DMEM_SIZE],
            tlb: vec![Tlb::default(); IMEM_SIZE / IMEM_BLOCK],
            core: falcon::Falcon::default(),
            scp: Scp::new(seed),
            scp_control: 0,
            scp_lock: 0,
            scp_pkey: 0,
            random_control: [0; 3],
            tegra_control: 0,
            transcfg: 0,
            bar0: Bar0::default(),
            waiting: false,
            cpu: Cpu::Stopped,
        }
    }
}

/// Where a transfer of external memory goes.
enum Route {
    /// The AHB side of the IRAM aperture, at this address.
    Ahb(u32),
    Dram,
    /// Nothing: reads all ones, writes dropped.
    Miss,
}

pub struct Tsec {
    state: Mutex<State>,
    /// The memory controller and DRAM as the TSEC's DMA engine reaches them.
    memory: DeviceMemory,
    wiring: OnceLock<Wiring>,
    notes: Arc<Notes>,
}

impl Tsec {
    /// `memory` is the TSEC's memory client ([`SMMU_TSEC_ASID`]); `seed`
    /// seeds its crypto unit's random numbers.
    pub fn new(memory: DeviceMemory, notes: Arc<Notes>, seed: u64) -> Self {
        Self {
            state: Mutex::new(State::new(seed)),
            memory,
            wiring: OnceLock::new(),
            notes,
        }
    }

    /// Connects the TSEC to the rest of the SoC and gives its crypto unit
    /// the key set's values of its hardware secrets ([`scp`]). Once per
    /// machine.
    pub fn connect(&self, soc: Arc<dyn TsecSoc>, keys: &KeySet) {
        let wiring = Wiring {
            soc,
            secrets: Secrets::from_key_set(keys),
        };
        if self.wiring.set(wiring).is_err() {
            panic!("the TSEC is connected once");
        }
    }

    fn served<T: Default>(&self, result: Result<T, String>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(note) => {
                self.notes.add(format!("TSEC: {note}"));
                self.notes.survey().then(T::default)
            }
        }
    }

    fn wiring(&self, what: &str) -> Result<&Wiring, String> {
        self.wiring
            .get()
            .ok_or_else(|| format!("{what} before the machine connected the TSEC to the SoC"))
    }

    fn mc_register(&self, offset: u64) -> Result<u32, String> {
        MmioDevice::read(self.memory.mc(), 0, offset, 4)
            .map(|value| value as u32)
            .ok_or_else(|| format!("memory controller register {offset:#x} unreadable"))
    }

    /// Where a transfer of `len` bytes at external `address` on DMA port
    /// `port` goes.
    fn route(&self, transcfg: u32, port: u32, address: u64, len: usize) -> Result<Route, String> {
        let physical = transcfg >> (4 * port) & 0xF == 1;
        if !physical && self.mc_register(SMMU_TSEC_ASID)? & MC_SMMU_ASID_ENABLE != 0 {
            return Err(format!(
                "DMA at {address:#x} through the SMMU (MC_SMMU_TSEC_ASID enabled) is not modeled"
            ));
        }
        let end = address + len as u64;
        let (bottom, top) = (
            u64::from(self.mc_register(MC_IRAM_BOM)?),
            u64::from(self.mc_register(MC_IRAM_TOM)?),
        );
        if bottom <= address && end <= top {
            if address < BASE + SIZE && BASE < end {
                return Err(format!("DMA at {address:#x} into the TSEC's own registers"));
            }
            return Ok(Route::Ahb(address as u32));
        }
        if address >= DRAM_BASE {
            return Ok(Route::Dram);
        }
        Ok(Route::Miss)
    }

    fn dma_read(
        &self,
        transcfg: u32,
        port: u32,
        address: u64,
        buffer: &mut [u8],
    ) -> Result<(), String> {
        let done = match self.route(transcfg, port, address, buffer.len())? {
            Route::Ahb(ahb) => self.wiring("DMA")?.soc.ahb_read(ahb, buffer),
            Route::Dram => self
                .memory
                .ram()
                .read(address, buffer)
                .ok_or(AhbFault::Refused("outside DRAM".into())),
            Route::Miss => Err(AhbFault::NoDevice),
        };
        match done {
            Ok(()) => Ok(()),
            Err(AhbFault::NoDevice) => {
                buffer.fill(0xFF);
                Ok(())
            }
            Err(AhbFault::Refused(why)) => Err(format!(
                "DMA read of {:#x} bytes at {address:#x}: {why}",
                buffer.len()
            )),
        }
    }

    fn dma_write(&self, transcfg: u32, port: u32, address: u64, data: &[u8]) -> Result<(), String> {
        let done = match self.route(transcfg, port, address, data.len())? {
            Route::Ahb(ahb) => self.wiring("DMA")?.soc.ahb_write(ahb, data),
            Route::Dram => self
                .memory
                .ram()
                .write(address, data)
                .ok_or(AhbFault::Refused("outside DRAM".into())),
            Route::Miss => Err(AhbFault::NoDevice),
        };
        match done {
            Ok(()) | Err(AhbFault::NoDevice) => Ok(()),
            Err(AhbFault::Refused(why)) => Err(format!(
                "DMA write of {:#x} bytes at {address:#x}: {why}",
                data.len()
            )),
        }
    }

    /// A read by the host: the processor, if it runs, has first gone as
    /// far as it can.
    fn read_register(&self, offset: u64) -> Result<u32, String> {
        let mut s = self.state.lock().unwrap();
        self.advance(&mut s)?;
        self.read_locked(&mut s, offset)
    }

    /// Runs the processor until it stops, sleeps, or waits for the host,
    /// for at most [`BUDGET`] instructions.
    ///
    /// It waits for the host when it reads an IO register twice in the
    /// same state with nothing written in between: it is then in a loop
    /// only a change from outside ends, and stands until the host writes
    /// a register.
    fn advance(&self, s: &mut State) -> Result<(), String> {
        if s.cpu == Cpu::Sleeping && s.vectors() != [false; 2] {
            s.cpu = Cpu::Running;
        }
        if s.cpu != Cpu::Running || s.waiting {
            return Ok(());
        }
        let mut core = std::mem::take(&mut s.core);
        let mut bus = CoreBus {
            tsec: self,
            s,
            polled: false,
            wrote: false,
            page: None,
        };
        let mut last_poll: Option<falcon::Falcon> = None;
        let mut result = Ok(());
        for _ in 0..BUDGET {
            bus.polled = false;
            bus.wrote = false;
            match core.step(&mut bus) {
                falcon::Step::Ran => {
                    if bus.wrote {
                        last_poll = None;
                    }
                    if bus.polled {
                        if last_poll.as_ref() == Some(&core) {
                            bus.s.waiting = true;
                            break;
                        }
                        last_poll = Some(core.clone());
                    }
                }
                falcon::Step::Exit => {
                    bus.s.cpu = Cpu::Exited;
                    bus.s.irq_status |= IRQ_HALT;
                    break;
                }
                falcon::Step::Sleep => {
                    bus.s.cpu = Cpu::Sleeping;
                    break;
                }
                falcon::Step::Stalled => {
                    bus.s.waiting = true;
                    break;
                }
                falcon::Step::Refused(why) => {
                    result = Err(why);
                    break;
                }
            }
        }
        s.core = core;
        result
    }

    fn read_locked(&self, s: &mut State, offset: u64) -> Result<u32, String> {
        Ok(match offset {
            IRQSTAT => s.irq_status,
            IRQMODE => s.irq_mode,
            IRQMASK => s.irq_mask,
            IRQDEST => s.irq_dest,
            MAILBOX0 => s.mailbox[0],
            MAILBOX1 => s.mailbox[1],
            ITFEN => s.itfen,
            // Bit 0: the processor is running.
            IDLESTATE => u32::from(s.cpu == Cpu::Running),
            CPUCTL => match s.cpu {
                Cpu::Stopped | Cpu::Running | Cpu::Sleeping => 0,
                Cpu::Exited => CPUCTL_HALTED,
            },
            HWCFG => (IMEM_SIZE / IMEM_BLOCK) as u32 | ((DMEM_SIZE / IMEM_BLOCK) as u32) << 9,
            HWCFG1 => HWCFG1_CORE_REVISION,
            BOOTVEC => s.bootvec,
            DMACTL => s.dma_control & !DMACTL_SCRUBBING,
            DMATRFBASE => s.dma_base,
            DMATRFMOFFS => s.dma_memory_offset,
            DMATRFFBOFFS => s.dma_external_offset,
            DMATRFCMD => s.dma_command | DMATRFCMD_IDLE,
            IMEMC => s.imem_port,
            IMEMT => s.imem_tag,
            DMEMC => s.dmem_port,
            IMEMD | DMEMD => {
                let (port, memory) = if offset == IMEMD {
                    (&mut s.imem_port, &s.imem)
                } else {
                    (&mut s.dmem_port, &s.dmem)
                };
                let at = (*port & PORT_OFFSET) as usize;
                let word = memory
                    .get(at..at + 4)
                    .ok_or_else(|| format!("memory port read at {at:#x}, past the memory"))?;
                let secret = offset == IMEMD && s.tlb[at / IMEM_BLOCK].flags & TLB_SECRET != 0;
                let value = if secret {
                    SECRET_WORD
                } else {
                    u32::from_le_bytes(word.try_into().unwrap())
                };
                if *port & PORT_AINCR != 0 {
                    *port = step(*port);
                }
                value
            }
            SERRSTAT => 0,
            SCP_CTL1 => s.scp_control,
            SCP_CTL_LOCK => s.scp_lock,
            SCP_CTL_PKEY => s.scp_pkey,
            SCP_RNG_STAT0 => u32::from(s.scp_control & SCP_CTL1_RNG_ENABLE != 0),
            SCP_RND_CTL0 => s.random_control[0],
            SCP_RND_CTL1 => s.random_control[1],
            SCP_RND_CTL11 => s.random_control[2],
            TFBIF_TRANSCFG => s.transcfg,
            BAR0_CTL => s.bar0.control,
            BAR0_ADDR => s.bar0.address,
            BAR0_DATA => s.bar0.data,
            BAR0_TIMEOUT => s.bar0.timeout,
            TEGRA_CTL => s.tegra_control,
            _ => return Err(format!("unmodeled read of +{offset:#x}")),
        })
    }

    /// A write by the host: the processor, if it runs, sees it at once.
    fn write_register(&self, offset: u64, value: u32) -> Result<(), String> {
        let mut s = self.state.lock().unwrap();
        self.advance(&mut s)?;
        self.write_locked(&mut s, offset, value, false)?;
        s.waiting = false;
        self.advance(&mut s)
    }

    /// A register write, by the host or (`from_core`) by the processor
    /// through its IO space.
    fn write_locked(
        &self,
        s: &mut State,
        offset: u64,
        value: u32,
        from_core: bool,
    ) -> Result<(), String> {
        match offset {
            IRQSSET => s.irq_status |= value,
            IRQSCLR => s.irq_status &= !value,
            IRQMODE => s.irq_mode = value,
            IRQMSET => s.irq_mask |= value,
            IRQMCLR => s.irq_mask &= !value,
            IRQDEST => s.irq_dest = value,
            MAILBOX0 => s.mailbox[0] = value,
            MAILBOX1 => s.mailbox[1] = value,
            ITFEN => s.itfen = value,
            BOOTVEC => s.bootvec = value,
            DMACTL => s.dma_control = value,
            DMATRFBASE => s.dma_base = value,
            DMATRFMOFFS => s.dma_memory_offset = value & DMATRFMOFFS_OFFS,
            DMATRFFBOFFS => s.dma_external_offset = value,
            DMATRFCMD => self.transfer(s, value)?,
            IMEMC | DMEMC => {
                let modeled = if offset == IMEMC {
                    PORT_MODELED | PORT_SECRET
                } else {
                    PORT_MODELED
                };
                if value & !modeled != 0 {
                    return Err(format!(
                        "memory port control {value:#x}: those bits are not modeled"
                    ));
                }
                if offset == IMEMC {
                    s.imem_port = value;
                } else {
                    s.dmem_port = value;
                }
            }
            IMEMT => s.imem_tag = value & IMEMT_TAG,
            IMEMD | DMEMD => {
                let (port, memory) = if offset == IMEMD {
                    (&mut s.imem_port, &mut s.imem)
                } else {
                    (&mut s.dmem_port, &mut s.dmem)
                };
                let control = *port;
                let at = (control & PORT_OFFSET) as usize;
                memory
                    .get_mut(at..at + 4)
                    .ok_or_else(|| format!("memory port write at {at:#x}, past the memory"))?
                    .copy_from_slice(&value.to_le_bytes());
                if control & PORT_AINCW != 0 {
                    *port = step(control);
                }
                if offset == IMEMD {
                    // The page takes its virtual index with its first
                    // word and is usable, or secret, with its last
                    // (`vm.rst`).
                    let entry = &mut s.tlb[at / IMEM_BLOCK];
                    match at % IMEM_BLOCK {
                        0 => {
                            *entry = Tlb {
                                virt: s.imem_tag as u16,
                                flags: TLB_BUSY,
                            }
                        }
                        0xFC if control & PORT_SECRET != 0 => entry.flags = TLB_SECRET,
                        0xFC => entry.flags = TLB_USABLE,
                        _ => {}
                    }
                }
            }
            CPUCTL if from_core => {
                if value != 0 {
                    return Err(format!("the processor's own write of {value:#x} to CPUCTL"));
                }
            }
            CPUCTL => {
                if value != CPUCTL_STARTCPU {
                    return Err(format!("CPUCTL {value:#x}: only STARTCPU alone is modeled"));
                }
                if matches!(s.cpu, Cpu::Running | Cpu::Sleeping) {
                    return Err("start of a processor that is running".into());
                }
                let entry = s.bootvec;
                s.core.start(entry);
                s.cpu = Cpu::Running;
                s.waiting = false;
            }
            SCP_CTL1 => s.scp_control = value,
            SCP_CTL_LOCK => s.scp_lock = value,
            SCP_CTL_PKEY => {
                s.scp_pkey = value;
                if value & SCP_PKEY_REQUEST != 0 {
                    s.scp_pkey |= SCP_PKEY_LOADED;
                }
            }
            SCP_RND_CTL0 => s.random_control[0] = value,
            SCP_RND_CTL1 => s.random_control[1] = value,
            SCP_RND_CTL11 => s.random_control[2] = value,
            TFBIF_TRANSCFG => s.transcfg = value,
            BAR0_ADDR => s.bar0.address = value,
            BAR0_DATA => s.bar0.data = value,
            BAR0_TIMEOUT => s.bar0.timeout = value,
            BAR0_CTL => self.bar0(s, value)?,
            TEGRA_CTL => s.tegra_control = value,
            _ => return Err(format!("unmodeled write of {value:#x} to +{offset:#x}")),
        }
        Ok(())
    }

    /// A `BAR0_CTL` write: the access it starts, done on return.
    fn bar0(&self, s: &mut State, control: u32) -> Result<(), String> {
        if control & BAR0_INIT == 0 {
            s.bar0.control = control;
            return Ok(());
        }
        if control & BAR0_BYTE_MASK != BAR0_BYTE_MASK {
            return Err(format!(
                "BAR0 access {control:#x}: partial byte masks are not modeled"
            ));
        }
        let soc = &self.wiring("BAR0 access")?.soc;
        let address = s.bar0.address;
        let done = match control & (BAR0_READ | BAR0_WRITE) {
            BAR0_READ => {
                let mut word = [0; 4];
                soc.ahb_read(address, &mut word)
                    .map(|()| s.bar0.data = u32::from_le_bytes(word))
            }
            BAR0_WRITE => soc.ahb_write(address, &s.bar0.data.to_le_bytes()),
            _ => return Err(format!("BAR0 access {control:#x}: neither read nor write")),
        };
        let status = match done {
            Ok(()) => 0,
            Err(AhbFault::NoDevice) => BAR0_STATUS_ERROR,
            Err(AhbFault::Refused(why)) => {
                return Err(format!("BAR0 access at {address:#x}: {why}"));
            }
        };
        s.bar0.control = control & !(BAR0_INIT | BAR0_STATUS) | status;
        Ok(())
    }

    /// A `DMATRFCMD` write: the transfer it describes, complete on return.
    fn transfer(&self, s: &mut State, command: u32) -> Result<(), String> {
        if command & (DMATRFCMD_SEC | DMATRFCMD_CTXDMA) != 0 {
            return Err(format!(
                "DMA command {command:#x}: secure and context DMA are not modeled"
            ));
        }
        if s.dma_control & DMACTL_REQUIRE_CTX != 0 {
            return Err("DMA with DMACTL REQUIRE_CTX set: no context is modeled".into());
        }
        let external = (u64::from(s.dma_base) << 8) + u64::from(s.dma_external_offset);
        let local = s.dma_memory_offset as usize;
        let write = command & DMATRFCMD_WRITE != 0;
        if command & DMATRFCMD_IMEM != 0 {
            if write || !local.is_multiple_of(IMEM_BLOCK) || local + IMEM_BLOCK > IMEM_SIZE {
                return Err(format!(
                    "code DMA command {command:#x} at IMEM {local:#x}: only block reads \
                     into the code memory are modeled"
                ));
            }
            self.dma_read(
                s.transcfg,
                0,
                external,
                &mut s.imem[local..local + IMEM_BLOCK],
            )?;
            // The page is mapped where the external offset says, and
            // complete.
            s.tlb[local / IMEM_BLOCK] = Tlb {
                virt: (s.dma_external_offset >> 8) as u16,
                flags: TLB_USABLE,
            };
        } else {
            let size = (command & DMATRFCMD_SIZE) >> DMATRFCMD_SIZE_SHIFT;
            if size > 6 {
                return Err(format!("data DMA command {command:#x}: size field {size}"));
            }
            let len = 4usize << size;
            if !local.is_multiple_of(len) || local + len > DMEM_SIZE {
                return Err(format!("data DMA of {len:#x} bytes at DMEM {local:#x}"));
            }
            let span = local..local + len;
            if write {
                self.dma_write(s.transcfg, 0, external, &s.dmem[span])?;
            } else {
                self.dma_read(s.transcfg, 0, external, &mut s.dmem[span])?;
            }
        }
        s.dma_command = command & !(DMATRFCMD_FULL | DMATRFCMD_IDLE);
        Ok(())
    }
}

impl State {
    /// Whether a pending, enabled interrupt line is routed to the
    /// processor's vector 0 and vector 1 (`IRQDEST`: bit n sends line n to
    /// the host, bit 16 + n picks the processor's second vector).
    fn vectors(&self) -> [bool; 2] {
        let active = self.irq_status & self.irq_mask & 0xFFFF;
        let own = active & !self.irq_dest;
        let second = self.irq_dest >> 16;
        [own & !second != 0, own & second != 0]
    }

    /// The TLB entries that map virtual page `virt`.
    fn mapped(&self, virt: u16) -> impl Iterator<Item = (usize, &Tlb)> {
        self.tlb
            .iter()
            .enumerate()
            .filter(move |(_, entry)| entry.flags != 0 && entry.virt == virt)
    }

    /// The physical page of the one secret page mapped at `virt`.
    fn secret_page(&self, virt: u16) -> Option<usize> {
        let mut found = self
            .mapped(virt)
            .filter(|(_, entry)| entry.flags & TLB_SECRET != 0);
        let (physical, _) = found.next()?;
        found.next().is_none().then_some(physical)
    }
}

/// The engine as its processor sees it.
struct CoreBus<'a> {
    tsec: &'a Tsec,
    s: &'a mut State,
    /// The instruction read an IO register.
    polled: bool,
    /// It wrote data or an IO register.
    wrote: bool,
    /// The virtual page last fetched from, and its physical page.
    page: Option<(u16, usize)>,
}

impl CoreBus<'_> {
    /// The register an address of the processor's IO space names: the one
    /// the host has at `0x1000 + (address >> 6)`. Bits 7:2 select among
    /// copies of the same register, which none modeled here has more than
    /// one of.
    fn register(address: u32) -> Result<u64, String> {
        if address & 3 != 0 || address >= 0x4_0000 {
            return Err(format!("IO address {address:#x}"));
        }
        Ok(FALCON + u64::from(address >> 6 & !3))
    }

    fn secrets(&self) -> Result<&Secrets, String> {
        Ok(&self.tsec.wiring("the crypto unit")?.secrets)
    }
}

impl falcon::Bus for CoreBus<'_> {
    fn fetch(&mut self, address: u32) -> falcon::Fetch {
        let virt = (address >> 8) as u16;
        let offset = (address & 0xFF) as usize;
        if let Some((cached, physical)) = self.page
            && cached == virt
        {
            return falcon::Fetch::Byte(self.s.imem[physical * IMEM_BLOCK + offset]);
        }
        let mut found = self.s.mapped(virt);
        let Some((physical, entry)) = found.next() else {
            return falcon::Fetch::NoHit;
        };
        if found.next().is_some() {
            return falcon::Fetch::MultiHit;
        }
        if entry.flags & TLB_USABLE != 0 {
            self.page = Some((virt, physical));
            falcon::Fetch::Byte(self.s.imem[physical * IMEM_BLOCK + offset])
        } else if entry.flags & TLB_BUSY != 0 {
            falcon::Fetch::Busy
        } else {
            falcon::Fetch::Secret
        }
    }

    fn data(&self) -> &[u8] {
        &self.s.dmem
    }

    fn store(&mut self, address: u32, bytes: &[u8]) {
        let at = address as usize;
        self.s.dmem[at..at + bytes.len()].copy_from_slice(bytes);
        self.wrote = true;
    }

    fn io_read(&mut self, address: u32) -> Result<u32, String> {
        self.polled = true;
        let offset = Self::register(address)?;
        self.tsec.read_locked(self.s, offset)
    }

    fn io_write(&mut self, address: u32, value: u32) -> Result<(), String> {
        self.wrote = true;
        self.page = None;
        let offset = Self::register(address)?;
        self.tsec.write_locked(self.s, offset, value, true)
    }

    fn tlb(&mut self, command: falcon::TlbCommand) -> u32 {
        self.page = None;
        match command {
            falcon::TlbCommand::Invalidate(physical) => {
                if let Some(entry) = self.s.tlb.get_mut(physical as usize)
                    && entry.flags & TLB_SECRET == 0
                {
                    *entry = Tlb::default();
                }
                0
            }
            falcon::TlbCommand::Physical(physical) => {
                self.s.tlb.get(physical as usize).map_or(0, |entry| {
                    u32::from(entry.flags) << 24 | u32::from(entry.virt) << 8
                })
            }
            falcon::TlbCommand::Virtual(address) => {
                let (mut physical, mut flags, mut matches) = (0, 0, 0);
                for (index, entry) in self.s.mapped((address >> 8) as u16) {
                    physical = index as u32;
                    flags |= u32::from(entry.flags);
                    matches += 1;
                }
                physical
                    | flags << 24
                    | if matches == 0 { 1 << 31 } else { 0 }
                    | if matches > 1 { 1 << 30 } else { 0 }
            }
        }
    }

    fn interrupts(&mut self) -> [bool; 2] {
        self.s.vectors()
    }

    fn crypto(&mut self, command: falcon::Crypto) -> Result<(), String> {
        match command {
            falcon::Crypto::Override(value) => self.s.scp.set_redirect(value),
            falcon::Crypto::Command(b2, b3) => {
                let secrets = &self.tsec.wiring("the crypto unit")?.secrets;
                self.s.scp.command(b2, b3, secrets)
            }
        }
    }

    fn crypto_special(&mut self, index: usize, value: Option<u32>) -> Result<u32, String> {
        match (index, value) {
            (0xA, None) => Ok(self.s.scp.cauth()),
            (0xA, Some(value)) => {
                self.s.scp.set_cauth(value);
                Ok(value)
            }
            _ => Err(format!(
                "crypto special register {index} ($cx) is not modelled"
            )),
        }
    }

    fn transfer(&mut self, transfer: falcon::Transfer) -> Result<(), String> {
        self.wrote = true;
        let local = transfer.local;
        let at = (local & 0xFFFF) as usize;
        let load = match transfer.kind {
            falcon::TransferKind::Code => {
                return Err(format!(
                    "{transfer:x?}: the processor's code transfers are not modelled"
                ));
            }
            falcon::TransferKind::Load => true,
            falcon::TransferKind::Store => false,
        };
        let redirect = self.s.scp.redirect(local);
        let len = match redirect {
            Some(Redirect::Register(_)) => 16,
            _ => {
                let size = local >> 16 & 7;
                if size > 6 {
                    return Err(format!("{transfer:x?}: size field {size}"));
                }
                4usize << size
            }
        };
        // A register's 16 bytes need only word alignment: SecureBoot keeps
        // a 16-byte mask at DMEM 0x2104 and moves it through `$c5`
        // (`SB@0xc36`). The bytes moved are the 16 at that address, the
        // object the compiler laid out there \[assumption: not the
        // aligned block around it\].
        let align = match redirect {
            Some(Redirect::Register(_)) => 4,
            _ => len.min(16),
        };
        if !at.is_multiple_of(align) || at + len > DMEM_SIZE {
            return Err(format!("{transfer:x?}: {len:#x} bytes at DMEM {at:#x}"));
        }
        let span = at..at + len;
        match redirect {
            Some(Redirect::Register(index)) => {
                if load {
                    let value = self.s.scp.register(index)?;
                    self.s.dmem[span].copy_from_slice(&value);
                } else {
                    let value = self.s.dmem[span].try_into().unwrap();
                    self.s.scp.set_register(index, value);
                }
            }
            Some(Redirect::Stream) => {
                if load {
                    let data = self.s.scp.drain(len)?;
                    self.s.dmem[span].copy_from_slice(&data);
                } else {
                    let secrets = &self.tsec.wiring("the crypto unit")?.secrets;
                    let data = self.s.dmem[span].to_vec();
                    self.s.scp.feed(&data, secrets)?;
                }
            }
            None => {
                let address = (u64::from(transfer.base) << 8) + u64::from(transfer.offset);
                let port = transfer.targets >> 8 & 7;
                let transcfg = self.s.transcfg;
                if load {
                    self.tsec
                        .dma_read(transcfg, port, address, &mut self.s.dmem[span])?;
                } else {
                    self.tsec
                        .dma_write(transcfg, port, address, &self.s.dmem[span])?;
                }
            }
        }
        Ok(())
    }

    fn wait(&mut self, _sub: u8) -> Result<(), String> {
        // Every transfer is complete when issued; a wait still counts
        // against `cxset`.
        self.s.scp.redirect(0);
        Ok(())
    }

    fn authenticate(&mut self, address: u32) -> Result<(), String> {
        self.page = None;
        let secrets = self.secrets()?.clone();
        let s = &mut *self.s;
        let cauth = s.scp.cauth();
        let (start, count) = (cauth & 0xFF, cauth >> 24);
        let physical: Vec<Option<usize>> = (start..start + count)
            .map(|virt| s.secret_page(virt as u16))
            .collect();
        let mut chunks: Vec<Option<&mut [u8]>> = s.imem.chunks_mut(IMEM_BLOCK).map(Some).collect();
        let mut pages: Vec<Option<&mut [u8]>> = physical
            .iter()
            .map(|page| page.and_then(|page| chunks[page].take()))
            .collect();
        s.scp.authenticate(address >> 8, &mut pages, &secrets)?;
        for page in physical.into_iter().flatten() {
            s.tlb[page].flags |= TLB_USABLE;
        }
        Ok(())
    }
}

/// A memory port's control after one auto-increment.
fn step(port: u32) -> u32 {
    port & !PORT_OFFSET | (port & PORT_OFFSET).wrapping_add(4) & PORT_OFFSET
}

impl MmioDevice for Tsec {
    fn read(&self, _core: usize, offset: u64, size: u8) -> Option<u64> {
        let result = if size == 4 && offset.is_multiple_of(4) {
            self.read_register(offset)
        } else {
            Err(format!("{size}-byte read at +{offset:#x}"))
        };
        self.served(result).map(u64::from)
    }

    fn write(&self, _core: usize, offset: u64, size: u8, value: u64) -> Option<()> {
        let result = if size == 4 && offset.is_multiple_of(4) {
            self.write_register(offset, value as u32)
        } else {
            Err(format!("{size}-byte write of {value:#x} at +{offset:#x}"))
        };
        self.served(result)
    }

    fn snapshot(&self) -> Option<&dyn Snapshot> {
        Some(self)
    }
}

/// Saves the registers, both memories, the processor and the crypto unit.
/// The wiring and the key set's values are the restoring machine's.
impl Snapshot for Tsec {
    fn save(&self) -> Result<Vec<u8>, SnapshotError> {
        encode(&*self.state.lock().unwrap())
    }

    fn restore(&self, state: &[u8]) -> Result<(), SnapshotError> {
        let state: State = decode("TSEC", state)?;
        if state.imem.len() != IMEM_SIZE
            || state.dmem.len() != DMEM_SIZE
            || state.tlb.len() != IMEM_SIZE / IMEM_BLOCK
        {
            return Err(SnapshotError::Corrupt(format!(
                "TSEC: memories of {:#x}/{:#x} bytes saved, {IMEM_SIZE:#x}/{DMEM_SIZE:#x} \
                 expected",
                state.imem.len(),
                state.dmem.len()
            )));
        }
        *self.state.lock().unwrap() = state;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
