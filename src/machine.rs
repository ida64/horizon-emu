//! The emulated console: DRAM holding the kernel image, the secure monitor,
//! the devices the kernel drives, and one host thread per started core.

mod bpmp;
mod es_patch;
mod gamecard_patch;
mod snapshot;
mod threads;

pub use self::bpmp::{
    BPMP_CORE, Bpmp, BpmpExit, Env, NeverWakes, Power, PowerDomain, PowerOn, Slice, TsecPort,
    WarmStart, apply_rom_bits, run, warm_start,
};
pub use self::es_patch::ForgedTickets;
pub use self::gamecard_patch::{Anchor, AnchorsReplaced};
pub use self::snapshot::SaveReport;
pub use self::threads::{GuestThread, KernelObject, ThreadCall, ThreadState};

use std::{
    cell::Cell,
    collections::{BTreeMap, HashMap},
    fmt, io,
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use crate::{
    arm64::{DataAbort, LoadStore, SysReg, SysRegAccess, TranslationRegime, exception_class},
    boot::{self, BootParams, CORE_COUNT, CoreEntry},
    bus::{Access, Bus, MmioDevice},
    clock::GuestClock,
    el3,
    gic::{self, Gic},
    hvf::{
        Exit, HvError, Vcpu, VcpuHandle, VcpuState, Vm,
        debug::{BreakpointError, DebugExit, GuestDebug, GuestRegisters},
    },
    image::{KernelImage, PAGE_SIZE},
    ipc,
    keys::KeySet,
    memory::GuestRam,
    package2,
    pmu::Pmu,
    secmon::{
        self, SecureMonitor, SmcEffect, Unimplemented,
        firmware::{Context, Cores, View},
    },
    snapshot::Snapshot,
    soc::{
        Panel, Screen, Soc,
        dc::{NoFrame, Pixel},
        emmc::{EmmcImages, ImageError},
        max77620::{BatteryBacked, PowerDown},
        mc::{self, DeviceMemory},
        sdcard::SdCardImage,
    },
    svc,
    timer::{PHYSICAL_TIMER_INTID, TimerRegister, Timers},
    uart::{self, Uart},
};

#[derive(Debug)]
pub enum MachineError {
    Ram(io::Error),
    /// The image's load range is not inside DRAM.
    ImageOutsideRam,
    Emmc(ImageError),
    Hypervisor(HvError),
    /// The boot ROM's hand-off cannot be applied.
    PowerOn(String),
}

impl fmt::Display for MachineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ram(error) => write!(f, "cannot allocate guest DRAM: {error}"),
            Self::ImageOutsideRam => {
                write!(f, "kernel image does not fit in DRAM at its load address")
            }
            Self::Emmc(error) => write!(f, "eMMC: {error}"),
            Self::Hypervisor(error) => write!(f, "hypervisor: {error}"),
            Self::PowerOn(error) => write!(f, "boot ROM hand-off: {error}"),
        }
    }
}

impl std::error::Error for MachineError {}

impl From<HvError> for MachineError {
    fn from(error: HvError) -> Self {
        Self::Hypervisor(error)
    }
}

/// Offset of the "synchronous exception from a lower EL using AArch64"
/// vector, where every supervisor call enters the kernel.
const LOWER_EL_SYNC_VECTOR: u64 = 0x400;

/// Image addresses, one per kernel known, of the `ERET` through which a 64-bit
/// supervisor call returns to its caller: the last instruction of the kernel's
/// dispatcher; the addresses below are those of 23.5.0
/// (0x800c5114, which the lower-EL synchronous handler branches to for
/// exception class `SVC64`). Just before it the dispatcher has restored the
/// caller's `ELR_EL1` and stack pointer; `X0`-`X7` are as the call's handler
/// (called at 0x800c51cc) left them, and `SP` is back at the top of the
/// thread's kernel stack. Calls that do not return (`ExitThread`,
/// `ExitProcess`) and calls the dispatcher refuses, which leave through the
/// user exception path and its own `ERET` at 0x800c5320, never get here.
const SVC_RETURNS: [u64; 2] = [
    0x800C_5588, // 23.6.0
    0x800C_5488, // 23.5.0
];
const ERET: u32 = 0xD69F_03E0;

/// At most this much of the memory a supervisor call names is captured.
pub const CALL_DATA_LIMIT: u64 = 0x1000;

/// Address of the thread-local region of the thread a core runs, which the
/// kernel sets when it switches threads (image 0x8009e590).
const TPIDRRO_EL0: SysReg = SysReg::new(3, 3, 13, 0, 3);
const SP_EL1: SysReg = SysReg::new(3, 4, 4, 1, 0);

/// Where kernel 23.5.0 keeps what identifies a process. The top of every
/// thread's kernel stack holds a block with a pointer to the thread object
/// (the supervisor call dispatcher loads `X18` from it at image 0x800c5134);
/// the thread points to its process (the context switch at 0x8009e590
/// compares these), and the process holds the name and program ID it was
/// created with (stored at 0x800948a0, for initial processes as for those of
/// `CreateProcess`) and its ID (which `GetProcessId` returns at 0x800bfd80).
/// The low half of that ID is what the context switch writes to
/// `CONTEXTIDR_EL1`.
mod kernel_layout {
    pub const STACK_TOP_THREAD: u64 = 0x20;
    pub const THREAD_PROCESS: u64 = 0x288;
    pub const PROCESS_NAME: u64 = 0x234;
    pub const PROCESS_NAME_SIZE: usize = 12;
    pub const PROCESS_PROGRAM_ID: u64 = 0x318;
    pub const PROCESS_ID: u64 = 0x320;
}

/// A process as the kernel describes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Process {
    pub id: u64,
    pub program_id: u64,
    name: [u8; kernel_layout::PROCESS_NAME_SIZE],
}

impl Process {
    /// The name the process was created with: that of its KIP for an initial
    /// process, else the one its creator passed to `CreateProcess`.
    pub fn name(&self) -> &str {
        let end = self.name.iter().position(|&byte| byte == 0);
        let name = &self.name[..end.unwrap_or(self.name.len())];
        str::from_utf8(name).unwrap_or("?")
    }
}

/// A code module of a process (its main program, an SDK library, an NRO),
/// found the way the firmware's crash reporter finds them: an executable
/// region of the process's address space is a module's code, and the
/// regions that follow it until the next code are its data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Module {
    pub base: u64,
    /// Bytes of its code.
    pub text_size: u64,
    /// Bytes from `base` to the end of its last data region.
    pub size: u64,
    /// The path the linker recorded at the start of its read-only data,
    /// if it did.
    pub name: Option<String>,
    /// The GNU build ID note in its read-only data, if there is one.
    pub build_id: Option<Vec<u8>>,
    /// Whether `base + [base + 4]` holds the `MOD0` header every Horizon
    /// module has: an executable region without it is not a module.
    pub mod0: bool,
}

/// What a core held when a thread of a process took an exception the
/// firmware does not service (anything but a supervisor call).
#[derive(Debug, Clone)]
pub struct ExceptionState {
    /// `ESR_EL1` of the exception.
    pub syndrome: u64,
    /// `FAR_EL1`: the address an abort or alignment fault reached for.
    pub address: u64,
    /// `ELR_EL1`: where the thread was.
    pub pc: u64,
    /// `X0`-`X30`.
    pub registers: [u64; 31],
    /// `SP_EL0`.
    pub sp: u64,
    /// `SPSR_EL1`: the thread's PSTATE.
    pub pstate: u64,
    /// Return addresses from the frame records on its stack.
    pub callers: Vec<u64>,
    /// The process's modules, by address.
    pub modules: Vec<Module>,
}

/// The thread that makes a supervisor call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Caller {
    /// `CONTEXTIDR_EL1`: the low half of the ID of the process whose address
    /// space is current.
    pub context: u64,
    /// Address of the thread's thread-local region (`TPIDRRO_EL0`), which
    /// tells the threads of one process apart.
    pub thread: u64,
}

impl Caller {
    /// The thread a core runs. Both registers are the kernel's to set and
    /// change only when it switches threads, so a core entering or leaving a
    /// supervisor call has the values of the thread that makes it.
    fn current(vcpu: &Vcpu) -> Result<Self, HvError> {
        Ok(Self {
            context: vcpu.sys_reg(SysReg::CONTEXTIDR_EL1)?,
            thread: vcpu.sys_reg(TPIDRRO_EL0)?,
        })
    }
}

/// Where a breakpoint or tracepoint sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// A kernel image address. It matches while the kernel runs at its load
    /// address and, once it has relocated itself, at the relocated address.
    Image(u64),
    /// A virtual address taken as it is, in whichever address space is
    /// current: the way to reach code outside the kernel image, such as a
    /// process.
    Virtual(u64),
}

impl fmt::Display for Place {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Image(address) => write!(f, "image {address:#x}"),
            Self::Virtual(address) => write!(f, "virtual {address:#x}"),
        }
    }
}

impl Place {
    /// Whether this place is at `pc` for a kernel slid by `slide`.
    fn is_at(self, pc: u64, slide: u64) -> bool {
        match self {
            Self::Image(image) => image.wrapping_add(slide) == pc,
            Self::Virtual(address) => address == pc,
        }
    }
}

/// A debugger's memory write: each time a core is about to execute `place`,
/// the low `size` bytes of `value` are stored, in the core's current
/// address space, at the address in general register `base` plus `offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Poke {
    pub place: Place,
    pub base: u8,
    pub offset: i64,
    pub size: u8,
    pub value: u64,
}

/// How many times slower than the host the console's processor runs, which
/// a fresh boot is held to until its program launcher is done
/// ([`PacingEnd::LauncherDone`]).
///
/// The firmware's boot leaves an ordering to the processor's speed. The
/// filesystem process (FS) hands the eMMC's clock over to the clock driver
/// (pcv) while the launcher (boot2) is still starting programs, and asks
/// pcv's `clkrst` for the eMMC's module (OpenSession 0x40000018) holding the
/// eMMC: FS's request threads wait for it. pcv's thread for `clkrst` asks
/// settings (`set:sys` 62) as it starts serving, and settings serves one
/// request at a time. If a program launched by then has settings open a
/// system save in that moment (bsdsocket's `set:sys` 183 opens save
/// 0x8000000000000052), settings waits for FS, FS for pcv and pcv for
/// settings, for good. The kernel's thread objects of a stopped boot show
/// exactly that (`--list-threads`, 4 of 65 boots at host speed). In a boot
/// that got through, pcv answered FS's eMMC request at 4.675 s and bsdsocket
/// sent request 183 at 4.706 s: pcv's part is paced by its regulators and
/// clocks in real time, the launcher's by the processor, and at host speed
/// the launcher is only just behind. On the console it is far behind
/// \[inference\]: the firmware is built against its processor.
///
/// The factor is \[assumption\]: the T210's Cortex-A57 cores at 1020 MHz
/// against a current host core, the figure the boot was slowed by until
/// commit 689076f, not measured against a console.
pub const CONSOLE_SLOWDOWN: u32 = 10;

/// Until when [`RunOptions::cpu_slowdown`] slows the processors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacingEnd {
    /// Throughout the run.
    Never,
    /// For this long from the start of the run.
    After(Duration),
    /// Until the boot's program launcher (`boot2`, program
    /// 0x0100000000000008) has ended, as the kernel's process objects tell,
    /// and at most for [`LAUNCHER_PACING_LIMIT`].
    LauncherDone,
}

/// The longest [`PacingEnd::LauncherDone`] slows a run, for one whose
/// launcher never ends or whose kernel's objects cannot be read
/// \[assumption\]: a paced boot's launcher is done well within it.
pub const LAUNCHER_PACING_LIMIT: Duration = Duration::from_secs(120);

#[derive(Clone, Copy)]
pub struct RunOptions<'a> {
    /// Wall-clock bound; the machine is stopped when it expires. Without
    /// one it runs until a core stops or `stop` is set.
    pub timeout: Option<Duration>,
    /// Stops the machine once it is set, from any thread.
    pub stop: &'a AtomicBool,
    /// Report every secure monitor call.
    pub trace_smc: bool,
    /// Report every supervisor call and its return. Costs two breakpoints.
    pub trace_svc: bool,
    /// How much of each buffer a request names, from its start, the
    /// supervisor-call reports carry ([`ipc::SHOWN_BUFFER_BYTES`] is what a
    /// trace line shows); at most [`CALL_DATA_LIMIT`] is read.
    pub buffer_bytes: u64,
    /// Report every device register access.
    pub trace_devices: bool,
    /// Answer device accesses nothing models (reads with zero, writes by
    /// dropping them) and report each, instead of stopping the machine.
    /// What the guest does afterwards is not what a console does: this is
    /// for listing what a guest wants, not for running it.
    pub survey: bool,
    /// How many times slower than the host the guest's processors run; 1 is
    /// as fast as the host goes. Everything else keeps real time: timers,
    /// the clock, and the waits drivers make for their hardware, as the
    /// console's processor sees them. See [`CONSOLE_SLOWDOWN`] for why a
    /// boot needs this.
    pub cpu_slowdown: u32,
    /// Until when the processors are slowed.
    pub cpu_slowdown_until: PacingEnd,
    /// Places that stop the machine when a core is about to execute them.
    pub breakpoints: &'a [Place],
    /// Places whose execution is reported without stopping.
    pub tracepoints: &'a [Place],
    /// Memory writes made on reaching a place. Each is reported like a
    /// tracepoint.
    pub pokes: &'a [Poke],
    /// Instructions to single-step, reporting each, between a breakpoint
    /// being reached and the machine stopping for it.
    pub steps_after_breakpoint: u32,
    /// When the machine stops, list the threads of the guest's processes
    /// from the kernel's own objects ([`RunReport::threads`]). Nothing is
    /// watched while the guest runs, so this does not change its timing.
    pub list_threads: bool,
    /// Have ES take stored tickets without checking their signatures, by
    /// a patch of its code in DRAM once it is loaded (see [`es_patch`]);
    /// reported as [`TraceEvent::ForgedTickets`].
    pub accept_forged_tickets: bool,
    /// With `--gamecard-research`: FS's game card trust anchors and the
    /// research chain's replacements, put in place in DRAM once FS is
    /// there (see [`gamecard_patch`]); reported as
    /// [`TraceEvent::GameCardAnchors`].
    pub game_card_anchors: Option<[Anchor; 3]>,
    /// Receives the reports, on the thread of the core they concern.
    pub trace: &'a (dyn Fn(TraceEvent<'_>) + Sync),
}

/// Something a run reports while it is in progress.
#[derive(Debug, Clone, Copy)]
pub enum TraceEvent<'a> {
    SecureMonitorCall {
        core: usize,
        immediate: u16,
        /// `X0`-`X7` at the call.
        arguments: [u64; 8],
        /// `X0`-`X7` the caller resumes with, when it does.
        results: [u64; 8],
        /// What the high-level emulated monitor made of it; `None` in a
        /// machine powered on, whose monitor runs its own code.
        effect: Option<SmcEffect>,
    },
    /// A thread made a supervisor call.
    SupervisorCall {
        core: usize,
        /// Immediate of the `SVC` instruction.
        id: u16,
        /// `X0`-`X7` at the call.
        arguments: [u64; 8],
        /// Address of the `SVC` instruction.
        pc: u64,
        caller: Caller,
        /// `None` when the kernel's description of the process is not where
        /// expected.
        process: Option<Process>,
        /// The memory [`svc::input`] names for the call, as far as it is
        /// mapped and up to a limit.
        data: &'a [u8],
        /// For a call that sends a request: the start of each buffer the
        /// request hands over.
        buffers: &'a [ipc::Contents],
    },
    /// A supervisor call returned to the thread that made it. Calls return
    /// in any order relative to those of other threads, and some never do.
    SupervisorReturn {
        core: usize,
        id: u16,
        /// `X0`-`X7` at the call.
        arguments: [u64; 8],
        /// `X0`-`X7` at the return.
        results: [u64; 8],
        caller: Caller,
        process: Option<Process>,
        /// The memory [`svc::output`] names for the call, likewise.
        data: &'a [u8],
        /// For a call that sent a request: the start of each buffer the
        /// answer brings or has filled.
        buffers: &'a [ipc::Contents],
    },
    /// A thread took an exception the kernel does not service as a call:
    /// an abort, an alignment fault, an undefined instruction or a `BRK`.
    /// The firmware treats each as a crash. Seen where supervisor calls
    /// are (with what watches those).
    UserException {
        core: usize,
        caller: Caller,
        process: Option<Process>,
        state: &'a ExceptionState,
    },
    /// The non-secure world reached for a secure-only peripheral or
    /// memory; the core takes an external abort into its own vectors.
    SecureAccess {
        core: usize,
        block: &'static str,
        address: u64,
        is_write: bool,
    },
    /// A tracepoint, or a breakpoint about to be stepped from, was reached.
    Reached {
        core: usize,
        at: CodeAddress,
        registers: [u64; 8],
    },
    DeviceAccess {
        core: usize,
        device: &'static str,
        address: u64,
        size: u8,
        is_write: bool,
        value: u64,
    },
    /// The console woke from sleep; `core` runs again.
    Woke { core: usize },
    /// The processors stopped being slowed: the boot's program launcher
    /// ended (`launcher_ended`), or the slowing's time is up.
    FullSpeed { launcher_ended: bool },
    /// What [`RunOptions::accept_forged_tickets`] did to ES.
    ForgedTickets(ForgedTickets),
    /// What [`RunOptions::game_card_anchors`] did to FS.
    GameCardAnchors(AnchorsReplaced),
    /// A survey answered a device access that nothing models.
    Unmodeled {
        core: usize,
        /// `None` where there is no device at all.
        device: Option<&'static str>,
        address: u64,
        size: u8,
        is_write: bool,
    },
    /// One instruction was single-stepped; `at` is the next one. With
    /// `exception_entry` the stepped instruction entered a kernel exception
    /// handler instead of completing.
    Stepped {
        core: usize,
        at: CodeAddress,
        exception_entry: bool,
    },
}

/// Why a core left the run loop.
#[derive(Debug, Clone, Copy)]
pub enum CoreStop {
    /// Another core stopped the machine, or the run timed out.
    Requested,
    /// The kernel issued the Panic SMC.
    KernelPanic {
        code: u32,
    },
    UnimplementedSmc(Unimplemented),
    /// The secure monitor gave up, as the console's would: on the console
    /// it stops everything with an error of its own.
    MonitorAbort(secmon::Abort),
    UnimplementedSysReg(SysRegAccess),
    /// Data access to a guest-physical address with nothing behind it.
    UnmappedAccess {
        address: u64,
        is_write: bool,
    },
    /// Access to a register or with a width the named device does not model.
    UnimplementedDevice {
        device: &'static str,
        address: u64,
        size: u8,
        is_write: bool,
    },
    /// Device access by an instruction form the abort syndrome does not describe.
    UndecodedAccess {
        address: u64,
        is_write: bool,
    },
    /// Instruction fetch from a guest-physical address with nothing behind it.
    UnmappedFetch {
        address: u64,
    },
    /// Exception to the hypervisor of a class that is not handled.
    UnhandledException {
        syndrome: u64,
    },
    /// The virtual timer fired; the kernel is not expected to arm it.
    VirtualTimer,
    UnknownExit(u32),
    Backend(HvError),
    /// The core's host thread panicked: an emulator bug, re-raised once the
    /// machine has stopped.
    HostPanic,
    /// A breakpoint was reached.
    Breakpoint {
        place: Place,
    },
    /// The requested breakpoints and tracepoints cannot be armed.
    CannotArm(BreakpointError),
    /// A [`Poke`]'s target is not mapped memory.
    CannotPoke {
        address: u64,
    },
    /// Supervisor call tracing was asked for, but the kernel image does not
    /// return from supervisor calls where the kernel this was written for
    /// does.
    UnknownSupervisorReturn,
    /// The BPMP cannot go on (an access or instruction not modelled, or a
    /// release of core 0 that is not); what it ran into is in the device
    /// notes.
    Bpmp {
        pc: u32,
    },
    /// The secure monitor's own code stopped at this address at EL3: an
    /// instruction or access the emulator does not model, or a state it
    /// cannot go on from; what it ran into is in the device notes.
    Monitor {
        pc: u64,
    },
    /// The secure monitor powered the core off (`CPU_OFF`, or `CPU_SUSPEND`
    /// for SC7): its thread ends, but the machine goes on. It is not
    /// reported; the core's next release from reset starts a new thread.
    PoweredOff,
}

impl fmt::Display for CoreStop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let direction = |is_write| if is_write { "write to" } else { "read of" };
        match *self {
            Self::Requested => write!(f, "stopped with the machine"),
            Self::KernelPanic { code } => write!(f, "kernel panic (Panic SMC, code {code:#x})"),
            Self::UnimplementedSmc(Unimplemented::Function { immediate, id }) => {
                write!(f, "SMC #{immediate} function {id:#010x} is not implemented")
            }
            Self::UnimplementedSmc(Unimplemented::ConfigItem(item)) => {
                write!(f, "GetConfig item {item} is not implemented")
            }
            Self::UnimplementedSmc(Unimplemented::Crypto(what)) => {
                write!(f, "secure monitor key operation is not available: {what}")
            }
            Self::MonitorAbort(why) => write!(f, "the secure monitor aborts: {why}"),
            Self::UnimplementedSmc(Unimplemented::Register { address, is_write }) => {
                write!(
                    f,
                    "{} register {address:#x} through the secure monitor is not implemented",
                    direction(is_write)
                )
            }
            Self::UnimplementedSysReg(access) => {
                write!(
                    f,
                    "trapped {} {:?} is not implemented",
                    direction(!access.is_read),
                    access.register
                )
            }
            Self::UnmappedAccess { address, is_write } => {
                write!(
                    f,
                    "{} physical {address:#x}, where no memory or device exists",
                    direction(is_write)
                )
            }
            Self::UnimplementedDevice {
                device,
                address,
                size,
                is_write,
            } => {
                write!(
                    f,
                    "{size}-byte {} {device} register at {address:#x} is not implemented",
                    direction(is_write)
                )
            }
            Self::UndecodedAccess { address, is_write } => write!(
                f,
                "{} device address {address:#x} by an instruction whose form the abort does not describe",
                direction(is_write)
            ),
            Self::UnmappedFetch { address } => {
                write!(
                    f,
                    "instruction fetch from physical {address:#x}, where no memory exists"
                )
            }
            Self::UnhandledException { syndrome } => {
                write!(
                    f,
                    "unhandled exception class {:#x} (syndrome {syndrome:#x})",
                    exception_class(syndrome)
                )
            }
            Self::VirtualTimer => write!(f, "virtual timer fired, which the kernel never arms"),
            Self::UnknownExit(reason) => write!(f, "unknown hypervisor exit reason {reason}"),
            Self::Backend(error) => write!(f, "hypervisor: {error}"),
            Self::HostPanic => write!(f, "emulator bug: the core's host thread panicked"),
            Self::Breakpoint { place } => write!(f, "breakpoint at {place}"),
            Self::CannotArm(error) => write!(f, "cannot arm breakpoints: {error}"),
            Self::CannotPoke { address } => {
                write!(
                    f,
                    "cannot poke virtual {address:#x}: it is not mapped memory"
                )
            }
            Self::UnknownSupervisorReturn => write!(
                f,
                "cannot trace supervisor calls: this kernel image has no ERET at any of \
                 {SVC_RETURNS:x?}, where the kernels that tracing knows return from them"
            ),
            Self::Bpmp { pc } => write!(f, "the BPMP stopped at {pc:#010x} (see the note)"),
            Self::Monitor { pc } => write!(
                f,
                "the secure monitor stopped at EL3 at {pc:#x} (see the note)"
            ),
            Self::PoweredOff => write!(f, "powered off by the secure monitor"),
        }
    }
}

/// A code address as the core sees it, and where that is in the kernel image
/// when the page it lies on is an unmodified image page.
#[derive(Debug, Clone, Copy)]
pub struct CodeAddress {
    pub address: u64,
    pub image: Option<u64>,
}

/// Final state of one core.
#[derive(Debug, Clone, Copy)]
pub struct CoreReport {
    pub core: usize,
    pub stop: CoreStop,
    /// `None` when the core's registers could not be read.
    pub state: Option<CoreState>,
}

#[derive(Debug, Clone, Copy)]
pub struct CoreState {
    pub pc: CodeAddress,
    pub lr: CodeAddress,
    pub pstate: u64,
    /// Last exception the guest took to its own EL1 vectors.
    pub esr_el1: u64,
    pub elr_el1: CodeAddress,
    pub far_el1: u64,
    /// `CONTEXTIDR_EL1`: which address space the core was in.
    pub context: u64,
    /// The process with that address space, when the kernel's description
    /// of it was found.
    pub process: Option<Process>,
}

/// What ended a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunEnd {
    /// This core stopped, and the machine with it.
    Core(usize),
    Timeout,
    /// [`RunOptions::stop`] was set.
    Requested,
    /// The firmware had the PMIC reset itself in software: every rail went
    /// down, and the console restarts or stays off as it says.
    PowerDown(PowerDown),
}

#[derive(Debug)]
pub struct RunReport {
    pub ended: RunEnd,
    /// One entry per started core, ordered by core index.
    pub cores: Vec<CoreReport>,
    /// Secure monitor calls served, by function name.
    pub smc_counts: BTreeMap<&'static str, u64>,
    /// Supervisor calls made and not returned from when the machine
    /// stopped, while they were being watched ([`RunOptions::trace_svc`]):
    /// what each waiting thread waits in. A thread that ended in
    /// `ExitThread` or whose process another ended is listed with its last
    /// call, and its return addresses are read from memory that may have
    /// been reused since. The threads of a process that ended itself
    /// (`ExitProcess`) are not listed.
    pub calls_in_progress: Vec<CallInProgress>,
    /// The threads of the guest's processes when the machine stopped, with
    /// [`RunOptions::list_threads`]; empty without it, or where the kernel's
    /// objects are not where kernel 23.5.0 keeps them.
    pub threads: Vec<GuestThread>,
}

/// A supervisor call that had not returned when the machine stopped.
#[derive(Debug, Clone)]
pub struct CallInProgress {
    pub caller: Caller,
    pub process: Option<Process>,
    /// Immediate of the `SVC` instruction.
    pub id: u16,
    /// `X0`-`X7` at the call.
    pub arguments: [u64; 8],
    /// Address of the `SVC` instruction.
    pub pc: u64,
    /// `X30` at the call: where the function that made it returns to.
    pub lr: u64,
    /// Return addresses further up, from the frame records on the
    /// thread's stack as they are when the machine stops; code built
    /// without frame pointers breaks the chain early.
    pub callers: Vec<u64>,
    /// How long before the stop the call was made.
    pub waited: Duration,
}

/// At most this many return addresses are taken from a waiting thread's
/// frame records.
const FRAME_CHAIN_LIMIT: usize = 16;

/// How much of a module's read-only data is searched for its path and
/// build ID.
const MODULE_IDENTITY_BYTES: usize = 0x2000;
/// How far back from the end of a module's read-only pages its build ID
/// note is searched for.
const BUILD_ID_SEARCH_BYTES: u64 = 8 << 20;

/// The name at the start of a module's read-only data (where the firmware's
/// crash reporter reads module names), in either layout seen: a zero word,
/// the length, then the path; or (firmware 23.5.0's system modules, e.g.
/// `bsdsocket`) a one word, three more words, the length at `0x10` and the
/// name at `0x14`. `None` if the data starts neither way.
fn module_path(rodata: &[u8]) -> Option<String> {
    let word = |at: usize| Some(u32::from_le_bytes(rodata.get(at..at + 4)?.try_into().ok()?));
    let at = match word(0)? {
        0 => 4,
        1 => 0x10,
        _ => return None,
    };
    let len = word(at)? as usize;
    if !(1..=0x200).contains(&len) {
        return None;
    }
    let bytes = rodata.get(at + 4..at + 4 + len)?;
    let bytes = &bytes[..bytes.iter().position(|&byte| byte == 0).unwrap_or(len)];
    (!bytes.is_empty()
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_graphic() || *byte == b' '))
    .then(|| String::from_utf8_lossy(bytes).into_owned())
}

/// The descriptor of the first GNU build ID note (`NT_GNU_BUILD_ID`, name
/// `GNU`) in `rodata`.
fn build_id(rodata: &[u8]) -> Option<Vec<u8>> {
    let word = |at: usize| u32::from_le_bytes(rodata[at..at + 4].try_into().unwrap());
    (0..rodata.len().saturating_sub(16))
        .step_by(4)
        .find_map(|at| {
            let len = word(at + 4) as usize;
            let found = word(at) == 4
                && word(at + 8) == 3
                && (16..=32).contains(&len)
                && &rodata[at + 12..at + 16] == b"GNU\0";
            found
                .then(|| rodata.get(at + 16..at + 16 + len).map(<[u8]>::to_vec))
                .flatten()
        })
}

/// What a machine starts from.
pub enum Firmware {
    /// The kernel, entered at EL1 on core 0 as the boot chain leaves it.
    Kernel(KernelImage),
    /// The boot ROM's hand-off: the boot chain runs, and the kernel is the
    /// one the secure monitor's cold boot takes from package2.
    PowerOn(PowerOn),
}

/// The secure monitor.
enum Monitor {
    /// High-level emulated, in a machine started at the kernel, which has
    /// no boot chain and so no monitor code to run.
    Emulated(SecureMonitor),
    /// Its own code on the EL3 interpreter, in a machine powered on: the
    /// cores' EL3 state, and the console's keys, with which the kernel the
    /// cold boot enters is taken from package2 for the tools.
    Firmware { cores: Cores, keys: KeySet },
}

pub struct Machine {
    // Dropped first: the VM must be gone before the memory it maps, which
    // lives until the last device sharing it is dropped.
    vm: Vm,
    ram: Arc<GuestRam>,
    /// The kernel: given at kernel entry, taken from package2 when the
    /// secure monitor's cold boot enters it in a machine powered on.
    /// Breakpoints, symbols and supervisor call tracing resolve against it
    /// once it is there.
    image: bpmp::Kernel,
    monitor: Monitor,
    /// Memory as the security engine, which the monitor drives, reaches it.
    engine_memory: DeviceMemory,
    /// Shared with the TSEC's view of the machine ([`TsecPort`]).
    bus: Arc<Bus>,
    gic: Arc<Gic>,
    /// Guest time, which every clock the guest sees counts.
    clock: Arc<GuestClock>,
    timers: Timers,
    /// Each core's performance monitor registers.
    pmus: [Mutex<Pmu>; CORE_COUNT],
    soc: Soc,
    signals: Arc<CoreSignals>,
    /// Parks the cores for a snapshot.
    pause: Pause,
    /// Where the cores of a restored machine pick up, for the next run.
    restored: Mutex<Option<[Option<ParkedCore>; CORE_COUNT]>>,
    /// The BPMP, in a machine powered on from the boot ROM's hand-off.
    bpmp: Option<bpmp::Bpmp>,
}

impl Machine {
    /// Builds the machine as `firmware` says, no core running. With
    /// [`Firmware::Kernel`] it is in its state at kernel entry, the image
    /// in DRAM, and its secure monitor high-level emulated. With
    /// [`Firmware::PowerOn`] it is as the boot ROM leaves it: the SoC out
    /// of reset ([`Soc::new`]), IRAM as the ROM wrote it, the BPMP at the
    /// bootloader's entry, DRAM empty; its run starts the BPMP, and each
    /// CPU-cluster core starts when it is released from reset, into the
    /// secure monitor's own code ([`crate::el3`]). `emmc` holds the
    /// contents of the eMMC module, if one is fitted, `sd_card` those of
    /// the microSD card, if one is in the slot, and `game_card` is the game
    /// card slot's controller chip and card, if the chip is fitted.
    /// `uart_output` receives what the guest sends to UART-A.
    pub fn new(
        firmware: Firmware,
        params: &BootParams,
        keys: KeySet,
        emmc: Option<EmmcImages>,
        sd_card: Option<SdCardImage>,
        game_card: Option<crate::soc::gamecard::Slot>,
        uart_output: Box<dyn io::Write + Send>,
    ) -> Result<Self, MachineError> {
        let size =
            usize::try_from(params.dram.bytes()).expect("DRAM size fits the host address space");
        let ram = Arc::new(GuestRam::new(boot::DRAM_BASE, size).map_err(MachineError::Ram)?);
        let image = bpmp::Kernel::default();
        let power_on = match firmware {
            Firmware::Kernel(kernel) => {
                ram.write(kernel.load_address(), kernel.bytes())
                    .ok_or(MachineError::ImageOutsideRam)?;
                image.set(kernel);
                None
            }
            Firmware::PowerOn(power_on) => Some(power_on),
        };
        let vm = Vm::new()?;
        // SAFETY: `ram` is a page-aligned mmap that outlives `vm`.
        unsafe { vm.map(ram.host_ptr(), ram.base(), ram.size())? };
        ram.watch_writes(crate::hvf::page_size(), crate::hvf::protect);

        let signals = Arc::new(CoreSignals::default());
        let gic = Arc::new(Gic::new(CORE_COUNT, {
            let signals = Arc::clone(&signals);
            Box::new(move |core| signals.notify(core))
        }));
        let clock = Arc::new(GuestClock::new());
        let timers = Timers::new(Arc::clone(&clock), {
            let gic = Arc::clone(&gic);
            Box::new(move |core, level| gic.set_line(core, PHYSICAL_TIMER_INTID, level))
        });
        let mut bus = Bus::default();
        bus.map(
            "UART-A",
            uart::UART_A_BASE,
            uart::REGISTER_BLOCK_SIZE,
            Box::new(UartPort(Uart::new(uart_output))),
        );
        bus.map(
            "interrupt distributor",
            gic::DISTRIBUTOR_BASE,
            gic::DISTRIBUTOR_SIZE,
            Box::new(gic::Distributor(Arc::clone(&gic))),
        );
        bus.map(
            "interrupt CPU interface",
            gic::CPU_INTERFACE_BASE,
            gic::CPU_INTERFACE_SIZE,
            Box::new(gic::CpuInterface(Arc::clone(&gic))),
        );
        let soc = Soc::new(
            params,
            &gic,
            &ram,
            &clock,
            emmc,
            sd_card,
            game_card,
            power_on
                .as_ref()
                .map_or(crate::soc::Start::Kernel, PowerOn::soc_start),
            &mut bus,
        )
        .map_err(MachineError::Emmc)?;
        let bus = Arc::new(bus);
        let bpmp = power_on
            .map(|power_on| bpmp::Bpmp::power_on(&power_on, &soc, &bus, &keys))
            .transpose()
            .map_err(MachineError::PowerOn)?;
        // Powered on, the interrupt controller comes out of reset and the
        // secure monitor sets it up; started at the kernel, it is as the
        // monitor leaves it.
        let monitor = if bpmp.is_some() {
            gic.reset();
            Monitor::Firmware {
                cores: Cores::default(),
                keys,
            }
        } else {
            Monitor::Emulated(SecureMonitor::new(params, keys))
        };

        Ok(Self {
            vm,
            engine_memory: DeviceMemory::new(&soc.mc, &ram, mc::SMMU_SE_ASID),
            ram,
            image,
            monitor,
            bus,
            gic,
            clock,
            timers,
            pmus: Default::default(),
            soc,
            signals,
            pause: Pause::default(),
            restored: Mutex::new(None),
            bpmp,
        })
    }

    /// Explanations left by devices that refused an access, oldest first.
    /// Each call returns the notes added since the previous one.
    pub fn device_notes(&self) -> Vec<String> {
        self.soc.notes.take()
    }

    /// Where each GPU channel stands, a line each.
    pub fn gpu_channels(&self) -> Vec<String> {
        self.soc.gpu_channels()
    }

    /// What the console's screen shows at this moment.
    pub fn screen(&self) -> Result<Screen, NoFrame> {
        self.soc.screen()
    }

    /// Point `(x, y)` of what the screen shows at this moment, without
    /// putting the whole picture together; see [`Soc::screen_pixel`].
    pub fn screen_pixel(&self, x: u32, y: u32) -> Result<Pixel, NoFrame> {
        self.soc.screen_pixel(x, y)
    }

    /// How the panel and its backlight stand, whether or not a picture
    /// can be composed.
    pub fn panel(&self) -> Panel {
        self.soc.panel()
    }

    /// Frames presented on the panel so far, see [`crate::soc::Soc::display_flips`].
    pub fn display_flips(&self) -> u64 {
        self.soc.display_flips()
    }

    /// Guest time: how long the machine has run, as its clocks count.
    pub fn guest_time(&self) -> Duration {
        self.clock.now()
    }

    /// Puts a finger on the touchscreen at `(x, y)` or moves it there
    /// (screen coordinates, 1280x720, origin top left), or lifts it with
    /// `None`. `false` if the touch controller is not scanning yet, so the
    /// change went unreported; see [`crate::soc::touch::TouchInput`].
    pub fn set_touch(&self, contact: Option<(u16, u16)>) -> bool {
        self.soc.touch_input.set_contact(contact)
    }

    /// Slides both Joy-Con onto their rails, or off them.
    pub fn seat_joycons(&self, seated: bool) {
        self.soc.seat_joycons(seated);
    }

    /// Whether the Joy-Con are on their rails.
    pub fn joycons_seated(&self) -> bool {
        self.soc.joycons.seated()
    }

    /// Holds a button of the Joy-Con, or lets go of it.
    pub fn press(&self, button: crate::soc::joycon::Button, held: bool) {
        self.soc.joycons.press(button, held);
    }

    /// Pushes an analog stick to `x`, `y` (each -1 to 1, right and up
    /// positive), see [`crate::soc::joycon::Controls::set_stick`].
    pub fn set_stick(&self, stick: crate::soc::joycon::Stick, x: f32, y: f32) {
        self.soc.joycons.set_stick(stick, x, y);
    }

    /// What a gamepad of the host does to the Joy-Con now, beside the
    /// buttons and sticks held through [`Machine::press`] and
    /// [`Machine::set_stick`]; see [`crate::soc::joycon::Controls::set_pad`].
    pub fn set_pad(&self, pad: crate::soc::joycon::Pad) {
        self.soc.joycons.set_pad(pad);
    }

    /// Holds an NFC tag over the right Joy-Con's reader, or takes it away.
    pub fn place_tag(&self, tag: Option<crate::soc::ntag::Ntag215>) {
        self.soc.joycons.place_tag(tag);
    }

    /// Holds the console's power button, or lets go of it.
    pub fn press_power(&self, held: bool) {
        self.soc.pmic.power_key(held);
    }

    /// What of this machine runs on through a power cycle: the PMIC's
    /// clock, on its backup battery. Taken once the run has ended in
    /// [`RunEnd::PowerDown`], for the machine built next.
    pub fn battery_backed(&self) -> BatteryBacked {
        self.soc.pmic.battery_backed()
    }

    /// Makes this machine, built and not run yet, the console a PMIC
    /// software reset ([`PowerDown::Restart`]) powers up again, with what
    /// the previous machine's [`Machine::battery_backed`] kept.
    pub fn power_up_from_reset(&self, kept: BatteryBacked) {
        self.soc.pmic.power_up_from_reset(kept);
    }

    /// The WiFi function of the console's radio.
    pub fn wifi(&self) -> &std::sync::Arc<crate::soc::bcm4356::Bcm4356Wifi> {
        self.soc
            .wifi
            .get()
            .expect("the SoC attaches its WiFi function when built")
    }

    /// What is in range of the console's Bluetooth radio: a Pro Controller
    /// once placed there, its buttons and its SYNC button.
    pub fn bluetooth(&self) -> &crate::soc::bluetooth_uart::Air {
        &self.soc.bluetooth
    }

    /// The kernel's two carveouts as the memory controller has them,
    /// `(base, size)`; a size of zero is none.
    pub fn kernel_carveouts(&self) -> [(u64, u64); mc::KERNEL_CARVEOUT_COUNT] {
        self.soc.mc.kernel_carveouts()
    }

    /// Enters the kernel on core 0 and runs until a core stops, the timeout
    /// expires or the caller asks for a stop.
    pub fn run(&self, options: RunOptions<'_>) -> RunReport {
        // How often a stop request is looked for, and stragglers are
        // re-kicked while the machine winds down.
        const KICK_INTERVAL: Duration = Duration::from_millis(10);

        self.soc.notes.set_survey(options.survey);
        let (reports, finished) = mpsc::channel();
        let session = Session {
            machine: self,
            options,
            pacing: AtomicBool::new(options.cpu_slowdown > 1),
            slide: OnceLock::new(),
            kernel_view: OnceLock::new(),
            calls: Mutex::new(HashMap::new()),
            processes: Mutex::new(HashMap::new()),
            stop: AtomicBool::new(false),
            started: AtomicUsize::new(0),
            switches: Default::default(),
            reports,
            smc_counts: Mutex::new(BTreeMap::new()),
        };

        let mut cores: Vec<CoreReport> = Vec::new();
        let mut ended = RunEnd::Timeout;
        thread::scope(|scope| {
            scope.spawn(|| self.timers.run(&session.stop));
            scope.spawn(|| self.soc.keep_time(&session.stop));
            if options.cpu_slowdown > 1 {
                scope.spawn(|| session.pace());
            }
            if options.accept_forged_tickets {
                scope.spawn(|| session.accept_forged_tickets());
            }
            if let Some(anchors) = &options.game_card_anchors {
                scope.spawn(|| session.replace_game_card_anchors(anchors));
            }
            match self.restored.lock().unwrap().take() {
                // A restored machine's guest time stood still since the
                // state was loaded; it goes on as its cores do.
                Some(parked) => {
                    for (core, parked) in parked.into_iter().enumerate() {
                        if let Some(ParkedCore::Running { cpu, debug }) = parked {
                            session.start_core(scope, core, Start::Restored { cpu, debug });
                        }
                    }
                    if session.powers_on() {
                        session.start_bpmp(scope);
                    }
                    self.clock.resume();
                }
                // Powered on: the BPMP runs the boot chain, which starts
                // core 0.
                None if session.powers_on() => session.start_bpmp(scope),
                None => session.start_core(
                    scope,
                    0,
                    Start::Entry(CoreEntry::primary(
                        self.image
                            .get()
                            .expect("a machine at kernel entry has its kernel")
                            .load_address(),
                    )),
                ),
            }
            let deadline = options.timeout.map(|timeout| Instant::now() + timeout);
            ended = loop {
                let left =
                    deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
                let wait = left.map_or(KICK_INTERVAL, |left| left.min(KICK_INTERVAL));
                if let Ok(first) = finished.recv_timeout(wait) {
                    let core = first.core;
                    cores.push(first);
                    break RunEnd::Core(core);
                }
                if let Some(down) = self.soc.pmic.power_down() {
                    break RunEnd::PowerDown(down);
                }
                if options.stop.load(Ordering::SeqCst) {
                    break RunEnd::Requested;
                }
                if left.is_some_and(|left| left.is_zero()) {
                    break RunEnd::Timeout;
                }
            };
            session.stop.store(true, Ordering::SeqCst);
            self.timers.wake();
            // A core reports only after any core it started is counted, so
            // `started` is final once every counted core has reported.
            while cores.len() < session.started.load(Ordering::SeqCst) {
                (0..CORE_COUNT).for_each(|core| self.signals.notify(core));
                cores.extend(finished.recv_timeout(KICK_INTERVAL).ok());
            }
        });
        self.pause.state.lock().unwrap().threads = [false; CORE_COUNT];
        cores.sort_by_key(|report| report.core);
        let stopped = Instant::now();
        let processes = session.processes.into_inner().unwrap();
        let mut calls_in_progress: Vec<CallInProgress> = session
            .calls
            .into_inner()
            .unwrap()
            .into_iter()
            .map(|(caller, call)| CallInProgress {
                caller,
                process: processes.get(&caller.context).copied(),
                id: call.id,
                arguments: call.arguments,
                pc: call.pc,
                lr: call.lr,
                callers: self.frame_chain(&call.regime, call.fp),
                waited: stopped.saturating_duration_since(call.made),
            })
            .collect();
        calls_in_progress.sort_by_key(|call| (call.caller.context, call.caller.thread));
        let threads = match session.kernel_view.get() {
            Some((regime, slide)) if options.list_threads => self.guest_threads(regime, *slide),
            _ => Vec::new(),
        };
        RunReport {
            ended,
            cores,
            smc_counts: session.smc_counts.into_inner().unwrap(),
            calls_in_progress,
            threads,
        }
    }

    /// Return addresses from the chain of AArch64 frame records (`X29`
    /// pointing at the caller's `X29` and `X30`) that starts at `fp`, up to
    /// [`FRAME_CHAIN_LIMIT`], until a record is unreadable or does not lie
    /// above the one before it, as frames on a descending stack do.
    fn frame_chain(&self, regime: &TranslationRegime, mut fp: u64) -> Vec<u64> {
        let mut callers = Vec::new();
        while fp != 0 && callers.len() < FRAME_CHAIN_LIMIT {
            let (Some(next), Some(returns)) = (
                self.read_virtual_u64(regime, fp),
                self.read_virtual_u64(regime, fp.wrapping_add(8)),
            ) else {
                break;
            };
            if returns == 0 {
                break;
            }
            callers.push(returns);
            if next <= fp {
                break;
            }
            fp = next;
        }
        callers
    }

    /// The modules of the process whose address space `regime` is.
    fn modules(&self, regime: &TranslationRegime) -> Vec<Module> {
        /// Descriptor bits: `AP[1]` (EL0 may access), `AP[2]` (read-only)
        /// and `UXN`.
        const EL0: u64 = 1 << 6;
        const READ_ONLY: u64 = 1 << 7;
        const UXN: u64 = 1 << 54;
        // Runs of contiguous pages the process reaches with one kind of
        // access: (start, end, executable, read-only).
        let mut runs: Vec<(u64, u64, bool, bool)> = Vec::new();
        for (va, size, descriptor) in regime.lower_mappings(|table| self.ram.read_u64(table)) {
            if descriptor & EL0 == 0 {
                continue;
            }
            let kind = (descriptor & UXN == 0, descriptor & READ_ONLY != 0);
            match runs.last_mut() {
                Some((_, end, executable, read_only))
                    if *end == va && (*executable, *read_only) == kind =>
                {
                    *end = va + size
                }
                _ => runs.push((va, va + size, kind.0, kind.1)),
            }
        }
        let read = |address: u64, len: u64| {
            let mut bytes = vec![0; len as usize];
            let filled = self.read_virtual(regime, address, &mut bytes);
            bytes.truncate(filled);
            bytes
        };
        let read_u32 = |address: u64| {
            let bytes = read(address, 4);
            Some(u32::from_le_bytes(bytes.try_into().ok()?))
        };
        let mut modules = Vec::new();
        for (index, &(base, text_end, executable, _)) in runs.iter().enumerate() {
            if !executable {
                continue;
            }
            // Its data: the runs right after it up to the next code; the
            // first, if read-only, is its read-only data.
            let mut end = text_end;
            let mut rodata_end = None;
            for &(start, run_end, next_executable, read_only) in &runs[index + 1..] {
                if start != end || next_executable {
                    break;
                }
                if end == text_end && read_only {
                    rodata_end = Some(run_end);
                }
                end = run_end;
            }
            let has_mod0 = |base: u64| {
                read_u32(base + 4).and_then(|offset| read_u32(base + u64::from(offset)))
                    == Some(u32::from_le_bytes(*b"MOD0"))
            };
            // An NRO's first page, its header, is mapped without execute
            // permission (seen for the browser's `.nrs` modules): the module
            // starts there, where its MOD0 offset is.
            let header = base - PAGE_SIZE;
            let base =
                if !has_mod0(base) && index > 0 && runs[index - 1].1 == base && has_mod0(header) {
                    header
                } else {
                    base
                };
            let mod0 = has_mod0(base);
            // The path is at the start of the read-only data. The build ID
            // note ends the read-only data segment, but the run of
            // read-only pages also holds the data the program made
            // read-only after relocating itself (`bsdsocket`: 9 pages), so
            // it is searched for from the run's end back, a bounded amount.
            let (name, build_id) = match rodata_end {
                Some(rodata_end) => {
                    let chunk = MODULE_IDENTITY_BYTES as u64;
                    let head = read(text_end, (rodata_end - text_end).min(chunk));
                    let found = build_id(&head).or_else(|| {
                        (1..=BUILD_ID_SEARCH_BYTES / chunk).find_map(|step| {
                            let at = rodata_end.checked_sub(step * chunk)?.max(text_end);
                            // Overlapping by a note's size, so that none
                            // straddles two chunks unseen.
                            build_id(&read(at, chunk + 64))
                        })
                    });
                    (module_path(&head), found)
                }
                None => (None, None),
            };
            modules.push(Module {
                base,
                text_size: text_end - base,
                size: end - base,
                name,
                build_id,
                mod0,
            });
        }
        modules
    }

    fn create_vcpu(&self, core: usize, start: &Start) -> Result<Vcpu<'_>, HvError> {
        let vcpu = Vcpu::new(&self.vm)?;
        vcpu.set_sys_reg(SysReg::MIDR_EL1, boot::MIDR_EL1)?;
        vcpu.set_sys_reg(SysReg::MPIDR_EL1, boot::mpidr_el1(core))?;
        match start {
            Start::Entry(entry) => self.start_vcpu(&vcpu, *entry)?,
            Start::Restored { cpu, .. } => vcpu.load_state(cpu)?,
            // The monitor's code sets the core up for the kernel.
            Start::Reset => {}
        }
        Ok(vcpu)
    }

    /// Puts a core where the high-level emulated monitor hands it to the
    /// kernel: at `entry` with the MMU off and interrupts masked. That is
    /// all the kernel relies on, when a core first starts and when one
    /// starts again after having been switched off; the rest of its state
    /// it sets up itself, so what a core that starts again still holds
    /// from before does not matter.
    fn start_vcpu(&self, vcpu: &Vcpu, entry: CoreEntry) -> Result<(), HvError> {
        vcpu.set_sys_reg(SysReg::SCTLR_EL1, boot::ENTRY_SCTLR_EL1)?;
        vcpu.set_pstate(boot::ENTRY_PSTATE)?;
        vcpu.set_pc(entry.pc)?;
        vcpu.set_gpr(0, entry.x0)
    }

    fn translation_regime(&self, vcpu: &Vcpu) -> Result<TranslationRegime, HvError> {
        Ok(TranslationRegime {
            sctlr: vcpu.sys_reg(SysReg::SCTLR_EL1)?,
            tcr: vcpu.sys_reg(SysReg::TCR_EL1)?,
            ttbr0: vcpu.sys_reg(SysReg::TTBR0_EL1)?,
            ttbr1: vcpu.sys_reg(SysReg::TTBR1_EL1)?,
        })
    }

    /// Carries out `poke`; the address it could not write to otherwise.
    fn poke(&self, vcpu: &Vcpu, poke: &Poke) -> Result<Result<(), u64>, HvError> {
        let address = vcpu.gpr(poke.base)?.wrapping_add_signed(poke.offset);
        let regime = self.translation_regime(vcpu)?;
        let bytes = poke.value.to_le_bytes();
        let written = bytes[..usize::from(poke.size)]
            .iter()
            .enumerate()
            .all(|(index, byte)| {
                regime
                    .translate(address.wrapping_add(index as u64), |table| {
                        self.ram.read_u64(table)
                    })
                    .and_then(|physical| self.ram.write(physical, &[*byte]))
                    .is_some()
            });
        Ok(if written { Ok(()) } else { Err(address) })
    }

    /// The instruction the core is about to execute, if its page is mapped RAM.
    fn current_instruction(&self, vcpu: &Vcpu) -> Result<Option<u32>, HvError> {
        self.instruction_at(vcpu, vcpu.pc()?)
    }

    /// The instruction at `address` in the core's current address space,
    /// if its page is mapped RAM.
    fn instruction_at(&self, vcpu: &Vcpu, address: u64) -> Result<Option<u32>, HvError> {
        let regime = self.translation_regime(vcpu)?;
        let mut instruction = [0; 4];
        Ok(regime
            .translate(address, |table| self.ram.read_u64(table))
            .and_then(|physical| self.ram.read(physical, &mut instruction))
            .map(|()| u32::from_le_bytes(instruction)))
    }

    /// Fills `buffer` from `address` in the address space of `regime`.
    /// Returns how much of it was filled: less than all where the range
    /// leaves mapped DRAM.
    fn read_virtual(&self, regime: &TranslationRegime, address: u64, buffer: &mut [u8]) -> usize {
        let mut done = 0;
        while done < buffer.len() {
            let at = address.wrapping_add(done as u64);
            let in_page = (PAGE_SIZE - at % PAGE_SIZE) as usize;
            let len = in_page.min(buffer.len() - done);
            let read = regime
                .translate(at, |table| self.ram.read_u64(table))
                .and_then(|physical| self.ram.read(physical, &mut buffer[done..done + len]));
            if read.is_none() {
                break;
            }
            done += len;
        }
        done
    }

    fn read_virtual_u64(&self, regime: &TranslationRegime, address: u64) -> Option<u64> {
        let mut value = [0; 8];
        (self.read_virtual(regime, address, &mut value) == value.len())
            .then(|| u64::from_le_bytes(value))
    }

    /// Up to `len` bytes, and no more than [`CALL_DATA_LIMIT`], at `address`
    /// in the core's current address space.
    fn call_data(&self, vcpu: &Vcpu, address: u64, len: u64) -> Result<Vec<u8>, HvError> {
        let regime = self.translation_regime(vcpu)?;
        let mut data = vec![0; len.min(CALL_DATA_LIMIT) as usize];
        let read = self.read_virtual(&regime, address, &mut data);
        data.truncate(read);
        Ok(data)
    }

    /// The process that the thread object at `thread` belongs to, if that is
    /// the process `context` (a `CONTEXTIDR_EL1` value) stands for. Anything
    /// else, such as a `thread` that is no thread object or belongs to no
    /// process, is `None`.
    fn process_of_thread(
        &self,
        regime: &TranslationRegime,
        thread: u64,
        context: u64,
    ) -> Option<Process> {
        use kernel_layout::*;

        // Kernel objects live in the upper half; a null or stray pointer
        // must not be followed into the process's own memory.
        let kernel_u64 = |address: u64| {
            (address >> 63 != 0)
                .then(|| self.read_virtual_u64(regime, address))
                .flatten()
        };
        let process = kernel_u64(thread.checked_add(THREAD_PROCESS)?)?;
        self.process_object(regime, process)
            .filter(|process| process.id as u32 == context as u32)
    }

    /// The thread object of the thread the core runs, read where the kernel
    /// keeps it for the core's exception level. Meaningless (but harmless to
    /// [`Machine::process_of_thread`]) before the kernel has threads.
    fn current_thread(
        &self,
        vcpu: &Vcpu,
        regime: &TranslationRegime,
    ) -> Result<Option<u64>, HvError> {
        const PSTATE_EL: u64 = 0b1100;
        if vcpu.pstate()? & PSTATE_EL != 0 {
            return Ok(Some(vcpu.gpr(18)?));
        }
        self.stack_top_thread(vcpu, regime)
    }

    /// The thread object named at the top of the core's kernel stack. `SP_EL1`
    /// is that top whenever the core is not inside the kernel: in a process,
    /// on the first instruction of an exception from one, and on the `ERET`
    /// back to one.
    fn stack_top_thread(
        &self,
        vcpu: &Vcpu,
        regime: &TranslationRegime,
    ) -> Result<Option<u64>, HvError> {
        let top = vcpu.sys_reg(SP_EL1)?;
        Ok(top
            .checked_add(kernel_layout::STACK_TOP_THREAD)
            .and_then(|address| self.read_virtual_u64(regime, address)))
    }

    /// `address` as the core's current address space maps it.
    fn code_address(&self, vcpu: &Vcpu, address: u64) -> Result<CodeAddress, HvError> {
        let regime = self.translation_regime(vcpu)?;
        Ok(CodeAddress {
            address,
            image: self.image_address(&regime, address),
        })
    }

    fn core_state(&self, vcpu: &Vcpu) -> Result<CoreState, HvError> {
        let regime = self.translation_regime(vcpu)?;
        let code = |address| CodeAddress {
            address,
            image: self.image_address(&regime, address),
        };
        let context = vcpu.sys_reg(SysReg::CONTEXTIDR_EL1)?;
        let thread = self.current_thread(vcpu, &regime)?;
        Ok(CoreState {
            pc: code(vcpu.pc()?),
            lr: code(vcpu.gpr(30)?),
            pstate: vcpu.pstate()?,
            esr_el1: vcpu.sys_reg(SysReg::ESR_EL1)?,
            elr_el1: code(vcpu.sys_reg(SysReg::ELR_EL1)?),
            far_el1: vcpu.sys_reg(SysReg::FAR_EL1)?,
            context,
            process: thread.and_then(|thread| self.process_of_thread(&regime, thread, context)),
        })
    }

    /// Maps a guest virtual code address back to its link-time image address.
    fn image_address(&self, regime: &TranslationRegime, address: u64) -> Option<u64> {
        let offset = address % PAGE_SIZE;
        let physical = regime.translate(address - offset, |table| self.ram.read_u64(table))?;
        let mut page = [0; PAGE_SIZE as usize];
        self.ram.read(physical, &mut page)?;
        Some(self.image.get()?.locate_page(&page)? + offset)
    }

    /// Value of a system register whose reads trap to the host. The
    /// Cortex-A57's implementation-defined control registers are the
    /// monitor's: what its code wrote, in a machine powered on.
    fn read_system_register(&self, core: usize, register: SysReg) -> Option<u64> {
        match (register, &self.monitor) {
            (SysReg::CPUACTLR_EL1 | SysReg::CPUECTLR_EL1, Monitor::Firmware { cores, .. }) => cores
                .cores[core]
                .lock()
                .unwrap()
                .implementation_register(register),
            (SysReg::CPUACTLR_EL1, Monitor::Emulated(_)) => Some(boot::CPUACTLR_EL1),
            (SysReg::CPUECTLR_EL1, Monitor::Emulated(_)) => Some(boot::CPUECTLR_EL1),
            _ => self.read_timer_or_pmu(core, register),
        }
    }

    /// The counter, the core's physical timer or performance monitor
    /// register `register`.
    fn read_timer_or_pmu(&self, core: usize, register: SysReg) -> Option<u64> {
        match timer_register(register) {
            Some(timer) => Some(self.timers.read(core, timer)),
            None => self.pmus[core].lock().unwrap().read(register),
        }
    }

    /// Applies a trapped system register write.
    fn write_system_register(&self, core: usize, register: SysReg, value: u64) -> Option<()> {
        match timer_register(register) {
            Some(timer) => self.timers.write(core, timer, value),
            None => self.pmus[core].lock().unwrap().write(register, value),
        }
    }
}

fn timer_register(register: SysReg) -> Option<TimerRegister> {
    match register {
        SysReg::CNTPCT_EL0 => Some(TimerRegister::Count),
        SysReg::CNTP_CTL_EL0 => Some(TimerRegister::Control),
        SysReg::CNTP_CVAL_EL0 => Some(TimerRegister::CompareValue),
        _ => None,
    }
}

struct UartPort(Uart);

impl MmioDevice for UartPort {
    fn read(&self, _core: usize, offset: u64, size: u8) -> Option<u64> {
        self.0.read(offset, size).map(u64::from)
    }

    fn write(&self, _core: usize, offset: u64, size: u8, value: u64) -> Option<()> {
        self.0.write(offset, size, u32::try_from(value).ok()?)
    }

    fn snapshot(&self) -> Option<&dyn Snapshot> {
        Some(&self.0)
    }
}

/// Lets any thread make a core re-evaluate its interrupt input, whether the
/// core is executing guest code or waiting in WFI.
#[derive(Default)]
struct CoreSignals([CoreSignal; CORE_COUNT]);

#[derive(Default)]
struct CoreSignal {
    /// The core's vCPU while it is inside the run loop; cleared, under this
    /// lock, before the vCPU is destroyed.
    vcpu: Mutex<Option<VcpuHandle>>,
    state: Mutex<SignalState>,
    wake: Condvar,
}

#[derive(Default)]
struct SignalState {
    /// [`CoreSignals::notify`] was called since the last wait returned.
    notified: bool,
    /// The core's thread is in [`CoreSignals::wait`].
    waiting: bool,
}

thread_local! {
    /// The core whose run loop this thread is in, between
    /// [`CoreSignals::attach`] and the detach after it.
    static OWN_CORE: Cell<Option<usize>> = const { Cell::new(None) };
}

impl CoreSignals {
    /// Called by `core`'s thread when its run loop takes up the vCPU
    /// (`Some`) and before it destroys it (`None`).
    fn attach(&self, core: usize, vcpu: Option<VcpuHandle>) {
        *self.0[core].vcpu.lock().unwrap() = vcpu;
        OWN_CORE.set(vcpu.map(|_| core));
    }

    fn notify(&self, core: usize) {
        let signal = &self.0[core];
        let waiting = {
            let mut state = signal.state.lock().unwrap();
            state.notified = true;
            state.waiting
        };
        signal.wake.notify_one();
        // A core in `wait` looks again at whatever it waits for, its
        // interrupt input included, before it enters the guest again; a
        // kick would only make that entry return at once. So does a core
        // whose own thread raised its input while serving an exit (a
        // write that unmasks a pending interrupt, a timer set in the
        // past). Any other core may be in the guest or on its way there.
        if !waiting
            && OWN_CORE.get() != Some(core)
            && let Some(vcpu) = *signal.vcpu.lock().unwrap()
        {
            vcpu.kick().expect("an attached vCPU is live");
        }
    }

    /// Makes `core` leave the guest if it is executing it, for its thread
    /// to look at the time.
    fn interrupt_run(&self, core: usize) {
        if let Some(vcpu) = *self.0[core].vcpu.lock().unwrap() {
            vcpu.kick().expect("an attached vCPU is live");
        }
    }

    /// Blocks until [`CoreSignals::notify`] has been called for `core` since
    /// the last wait returned. The caller looks again at what it waits for
    /// before it enters the guest: a notification that finds it here does
    /// not kick the vCPU.
    fn wait(&self, core: usize) {
        self.wait_at_most(core, None);
    }

    /// [`CoreSignals::wait`], but at most for `limit`.
    fn wait_at_most(&self, core: usize, limit: Option<Duration>) {
        let signal = &self.0[core];
        let mut state = signal.state.lock().unwrap();
        state.waiting = true;
        let mut state = match limit {
            None => signal
                .wake
                .wait_while(state, |state| !state.notified)
                .unwrap(),
            Some(limit) => {
                signal
                    .wake
                    .wait_timeout_while(state, limit, |state| !state.notified)
                    .unwrap()
                    .0
            }
        };
        state.notified = false;
        state.waiting = false;
    }
}

/// What a core left when it parked for a snapshot.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum ParkedCore {
    /// Running guest code: its registers.
    Running {
        cpu: Box<VcpuState>,
        debug: Box<GuestRegisters>,
    },
    /// Switched off (CPU_OFF), waiting to be started again.
    Off,
    /// The console asleep, waiting for a wake event.
    Asleep,
}

/// Parks the cores at a safe point: between two entries into the guest,
/// or where a core waits (switched off, asleep), and lets them go again.
#[derive(Default)]
struct Pause {
    /// Whether the cores are to park; changed with `state` held, read
    /// without it before every entry into the guest.
    requested: AtomicBool,
    state: Mutex<PauseState>,
    changed: Condvar,
}

#[derive(Default)]
struct PauseState {
    /// Cores with a thread in the current run.
    threads: [bool; CORE_COUNT],
    parked: [Option<ParkedCore>; CORE_COUNT],
}

/// How a core's thread starts it.
enum Start {
    /// Where the high-level emulated monitor hands it to the kernel.
    Entry(CoreEntry),
    /// Where it was when a snapshot was taken.
    Restored {
        cpu: Box<VcpuState>,
        debug: Box<GuestRegisters>,
    },
    /// Out of reset, into the secure monitor's own code.
    Reset,
}

/// How a core enters the secure monitor's code.
#[derive(Clone, Copy)]
enum Entering {
    /// From its reset.
    Reset,
    /// From the kernel's `SMC #immediate`.
    Smc(u16),
    /// From the kernel, by an FIQ.
    Fiq,
}

impl Pause {
    fn requested(&self) -> bool {
        self.requested.load(Ordering::SeqCst)
    }

    /// Called by `core`'s thread when it sees a pause requested: records
    /// what it leaves and blocks until the pause ends.
    fn park(&self, core: usize, parked: ParkedCore) {
        let mut state = self.state.lock().unwrap();
        state.parked[core] = Some(parked);
        self.changed.notify_all();
        while self.requested() {
            state = self.changed.wait(state).unwrap();
        }
        state.parked[core] = None;
    }
}

/// State shared by the core threads of one [`Machine::run`].
struct Session<'a> {
    machine: &'a Machine,
    options: RunOptions<'a>,
    /// Whether the processors are being slowed: from the start of the run
    /// while [`RunOptions::cpu_slowdown`] is above 1, until
    /// [`RunOptions::cpu_slowdown_until`] is reached.
    pacing: AtomicBool,
    stop: AtomicBool,
    started: AtomicUsize,
    /// Per core: whether it has a thread, and what a thread whose core was
    /// switched off is to start it with.
    switches: [Mutex<(bool, Option<CoreEntry>)>; CORE_COUNT],
    reports: mpsc::Sender<CoreReport>,
    smc_counts: Mutex<BTreeMap<&'static str, u64>>,
    /// Relocated minus image address of the kernel, once a core has been
    /// seen executing relocated kernel code.
    slide: OnceLock<u64>,
    /// A core's translation regime, whose kernel half every core shares,
    /// and the kernel's slide: taken at the first secure monitor call or
    /// `WFI` from the relocated kernel, or when a core stops, where
    /// [`RunOptions::list_threads`], [`PacingEnd::LauncherDone`] or
    /// [`RunOptions::accept_forged_tickets`] needs it.
    kernel_view: OnceLock<(TranslationRegime, u64)>,
    /// Supervisor calls that have not returned, by who made them. A thread
    /// is in one call at a time, so its next call replaces one that never
    /// returned.
    calls: Mutex<HashMap<Caller, Call>>,
    /// Processes seen making supervisor calls, by `CONTEXTIDR_EL1` value.
    /// The kernel takes process IDs from counters that only go up (image
    /// 0x80094130 and 0x80094bd0), so entries stay true.
    processes: Mutex<HashMap<u64, Process>>,
}

/// A supervisor call in progress.
struct Call {
    id: u16,
    /// `X0`-`X7` at the call.
    arguments: [u64; 8],
    /// Buffers of a request that its answer fills.
    filled: Vec<ipc::Buffer>,
    /// Address of the `SVC` instruction and `X30` at it.
    pc: u64,
    lr: u64,
    /// `X29` at the call and the caller's address space, from which the
    /// chain of frame records is read if the call is still in progress
    /// when the machine stops.
    fp: u64,
    regime: TranslationRegime,
    made: Instant,
}

/// Debug state of one core: the hardware facility and what this run wants
/// from it.
struct Probes {
    debug: GuestDebug,
    /// What is added to the image addresses of the armed breakpoints: zero
    /// while the kernel runs at its load address, the kernel's slide once it
    /// has relocated. `None` until they are first armed.
    offset: Option<u64>,
    /// The armed supervisor call breakpoints.
    svc: Option<SvcProbes>,
    /// Breakpoint being stepped from and steps still to take.
    stepping: Option<(Place, u32)>,
    /// Time the core still has to stand still for the guest code it ran,
    /// with [`RunOptions::cpu_slowdown`], less what the host already held
    /// it up by.
    pacing_debt: Duration,
    /// [`Vcpu::exec_time`] when the debt was last added to.
    paced_to: Duration,
    /// Time the host held the core up beyond what it owed, at most
    /// [`HOLD_UP_KEPT`]: set against the debt still to come.
    held_up: Duration,
}

/// How long a core runs guest code at most before it pays its pacing debt.
const PACING_SLICE: Duration = Duration::from_micros(100);

/// The most of the time a busy host held a slowed core up beyond its debt
/// that is set against the debt it runs up next, so that the core makes
/// up for the host's sleeps waking it late (by about 150 µs each on a
/// loaded host, against the 100 µs to 1 ms it owes at a time) without
/// running faster than the console's processor for longer than
/// `1 / (factor - 1)` of this. \[assumption\]: 1 ms, tens of times shorter
/// than the margin the boot's ordering has at host speed (about 30 ms,
/// see [`CONSOLE_SLOWDOWN`]).
const HOLD_UP_KEPT: Duration = Duration::from_millis(1);

/// How often a sleeping console looks for what would wake it.
const WAKE_POLL: Duration = Duration::from_millis(5);

/// Addresses of the two breakpoints supervisor call tracing takes.
#[derive(Clone, Copy)]
struct SvcProbes {
    /// The vector every call enters the kernel through.
    vector: u64,
    /// Whether the vector's first instruction is a `CLREX`, which the
    /// host carries out in place of the core (see [`pass_clrex`]).
    vector_clears_exclusives: bool,
    /// The kernel's one of [`SVC_RETURNS`] where the kernel has relocated it.
    returns: u64,
}

/// `CLREX`, whatever its (ignored) immediate.
const CLREX: u32 = 0xD503_305F;
const CLREX_IMMEDIATE: u32 = 0xF << 8;

impl<'env> Session<'env> {
    /// Whether the processors are being slowed at this moment.
    fn paced(&self) -> bool {
        self.pacing.load(Ordering::Relaxed)
    }

    /// While the processors are slowed, takes every core out of the guest
    /// each [`PACING_SLICE`] to pay what it owes, and ends the slowing
    /// where [`RunOptions::cpu_slowdown_until`] says.
    fn pace(&self) {
        // How often the kernel's processes are looked through for the
        // launcher.
        const LAUNCHER_POLL: Duration = Duration::from_millis(100);

        let started = Instant::now();
        let until = self.options.cpu_slowdown_until;
        let limit = match until {
            PacingEnd::Never => None,
            PacingEnd::After(span) => Some(span),
            PacingEnd::LauncherDone => Some(LAUNCHER_PACING_LIMIT),
        };
        let (mut launcher_seen, mut looked) = (false, started);
        while !self.stop.load(Ordering::SeqCst) {
            thread::sleep(PACING_SLICE);
            (0..CORE_COUNT).for_each(|core| self.machine.signals.interrupt_run(core));
            let now = Instant::now();
            let mut launcher_ended = false;
            if until == PacingEnd::LauncherDone && now - looked >= LAUNCHER_POLL {
                looked = now;
                if let Some((regime, slide)) = self.kernel_view.get() {
                    // Seen first, so that a kernel that has not started it
                    // yet does not count.
                    match self.machine.launcher_running(regime, *slide) {
                        Some(true) => launcher_seen = true,
                        Some(false) => launcher_ended = launcher_seen,
                        None => {}
                    }
                }
            }
            if launcher_ended || limit.is_some_and(|limit| now - started >= limit) {
                self.pacing.store(false, Ordering::Relaxed);
                (self.options.trace)(TraceEvent::FullSpeed { launcher_ended });
                return;
            }
        }
    }

    /// Takes the kernel's half of the address space and its slide from a
    /// core in the relocated kernel, once, where something needs them.
    fn note_kernel_view(&self, vcpu: &Vcpu) -> Result<(), HvError> {
        let wanted = self.options.list_threads
            || self.options.cpu_slowdown_until == PacingEnd::LauncherDone
            || self.options.accept_forged_tickets;
        if !wanted || self.kernel_view.get().is_some() {
            return Ok(());
        }
        let pc = vcpu.pc()?;
        if pc >> 63 == 0 {
            return Ok(());
        }
        let regime = self.machine.translation_regime(vcpu)?;
        if let Some(image) = self.machine.image_address(&regime, pc) {
            let _ = self.kernel_view.set((regime, pc.wrapping_sub(image)));
        }
        Ok(())
    }

    fn start_core<'scope>(
        &'env self,
        scope: &'scope thread::Scope<'scope, 'env>,
        core: usize,
        start: Start,
    ) {
        self.started.fetch_add(1, Ordering::SeqCst);
        self.switches[core].lock().unwrap().0 = true;
        self.machine.pause.state.lock().unwrap().threads[core] = true;
        scope.spawn(move || {
            // A core that dies without reporting would leave `run` waiting
            // for it forever, so a panic is reported before it propagates.
            let outcome =
                panic::catch_unwind(AssertUnwindSafe(|| self.run_core(scope, core, start)));
            let report = outcome.as_ref().copied().unwrap_or(CoreReport {
                core,
                stop: CoreStop::HostPanic,
                state: None,
            });
            // The receiver outlives the scope, so this cannot fail. A core
            // the monitor powered off does not end the run: it only stops
            // being counted.
            if matches!(report.stop, CoreStop::PoweredOff) {
                self.started.fetch_sub(1, Ordering::SeqCst);
            } else {
                let _ = self.reports.send(report);
            }
            if let Err(payload) = outcome {
                panic::resume_unwind(payload);
            }
        });
    }

    fn run_core<'scope>(
        &'env self,
        scope: &'scope thread::Scope<'scope, 'env>,
        core: usize,
        start: Start,
    ) -> CoreReport {
        let machine = self.machine;
        let failed = |error| CoreReport {
            core,
            stop: CoreStop::Backend(error),
            state: None,
        };
        let vcpu = match machine.create_vcpu(core, &start) {
            Ok(vcpu) => vcpu,
            Err(error) => return failed(error),
        };
        let mut probes = match GuestDebug::attach(&vcpu) {
            Ok(debug) => Probes {
                debug,
                offset: None,
                svc: None,
                stepping: None,
                pacing_debt: Duration::ZERO,
                paced_to: Duration::ZERO,
                held_up: Duration::ZERO,
            },
            Err(error) => return failed(error),
        };
        let from_reset = matches!(start, Start::Reset);
        if let Start::Restored { debug, .. } = start {
            probes.debug.set_guest_registers(*debug);
        }
        machine.signals.attach(core, Some(vcpu.handle()));
        // From its reset the core runs the monitor first, which takes it to
        // the kernel.
        let from_reset = if from_reset {
            self.enter_monitor(core, &vcpu, &mut probes.debug, Entering::Reset)
        } else {
            Ok(None)
        };
        let stop = match from_reset {
            Ok(Some(stop)) => stop,
            Err(error) => CoreStop::Backend(error),
            Ok(None) => loop {
                if self.stop.load(Ordering::SeqCst) {
                    break CoreStop::Requested;
                }
                if machine.pause.requested() {
                    let parked = match vcpu.save_state() {
                        Ok(cpu) => ParkedCore::Running {
                            cpu: Box::new(cpu),
                            debug: Box::new(probes.debug.guest_registers()),
                        },
                        Err(error) => break CoreStop::Backend(error),
                    };
                    machine.pause.park(core, parked);
                    continue;
                }
                match self.enter_guest(scope, core, &vcpu, &mut probes) {
                    Ok(None) => {}
                    Ok(Some(stop)) => break stop,
                    Err(error) => break CoreStop::Backend(error),
                }
            },
        };
        machine.signals.attach(core, None);
        if let CoreStop::PoweredOff = stop {
            // Detached first, so that a thread the core's next release
            // starts (which waits for this) never has its signals taken
            // away. A snapshot no longer waits for it.
            self.switches[core].lock().unwrap().0 = false;
            let mut pause = machine.pause.state.lock().unwrap();
            pause.threads[core] = false;
            machine.pause.changed.notify_all();
            return CoreReport {
                core,
                stop,
                state: None,
            };
        }
        let mut state = machine.core_state(&vcpu).ok();
        // What the core runs at this instant may not be a thread of the
        // process whose address space it is in; tracing may still know it.
        if let Some(state) = &mut state
            && state.process.is_none()
        {
            state.process = self.known_process(state.context);
        }
        // A run too short for a secure monitor call from the kernel.
        let _ = self.note_kernel_view(&vcpu);
        CoreReport { core, stop, state }
    }

    /// Runs the guest until its next exit and services that. `Ok(None)`
    /// means the core can be entered again.
    fn enter_guest<'scope>(
        &'env self,
        scope: &'scope thread::Scope<'scope, 'env>,
        core: usize,
        vcpu: &Vcpu,
        probes: &mut Probes,
    ) -> Result<Option<CoreStop>, HvError> {
        // An FIQ is the secure monitor's (a Group 0 interrupt): it takes
        // the core whatever the kernel's PSTATE masks, before the kernel
        // runs on.
        if self.machine.gic.fiq_asserted(core) {
            return self.enter_monitor(core, vcpu, &mut probes.debug, Entering::Fiq);
        }
        if let Some(stop) = self.arm(vcpu, probes)? {
            return Ok(Some(stop));
        }
        // Stepping off a reported breakpoint must execute its instruction,
        // not an interrupt handler that then returns to the breakpoint.
        let interrupt =
            self.machine.gic.irq_asserted(core) && !probes.debug.wants_interrupts_deferred(vcpu)?;
        vcpu.set_pending_irq(interrupt)?;
        let entered = Instant::now();
        let exit = probes.debug.run(vcpu)?;
        if self.paced() {
            // Standing still after running is running slowly, as far as
            // the guest can tell: its clocks go on. Only the time its own
            // code ran is stretched. Getting into and out of the guest
            // costs the host microseconds where the console's processor
            // spends nanoseconds on the device access that caused it, and
            // stretching that too makes whatever the console does to its
            // devices many times a second (its touch panel, its sensors)
            // more than one slowed core can do.
            //
            // A busy host already holds the core up, and that counts
            // towards the slowdown: the wall time of the run beyond the
            // guest code it ran (the host kernel's count of guest time
            // leaves out the time the core's thread was not scheduled
            // \[inference\]: `hv_vcpu_get_exec_time` is documented as the
            // vCPU's cumulative execution time), and the time a payment's
            // sleep overran. The debt never drops below zero; what the host
            // held the core up by beyond it is set against the next debt,
            // up to [`HOLD_UP_KEPT`]. Without this a loaded host slows the
            // guest by the factor on top of its own slowing: on one with
            // a load average near 20, the sleeps alone, waking about
            // 150 µs late every 100 µs to 1 ms owed, ran core 3 (where
            // the boot's system programs run) at a 22nd of its speed, and
            // boot2 ended after 60 to 120 s instead of about 20.
            let wall = entered.elapsed();
            let total = vcpu.exec_time()?;
            let ran = total - probes.paced_to;
            probes.paced_to = total;
            let held_up = wall.saturating_sub(ran) + probes.held_up;
            let owed = probes.pacing_debt + ran * (self.options.cpu_slowdown - 1);
            probes.pacing_debt = owed.saturating_sub(held_up);
            probes.held_up = held_up.saturating_sub(owed).min(HOLD_UP_KEPT);
            if probes.pacing_debt >= PACING_SLICE {
                let sleeping = Instant::now();
                thread::sleep(probes.pacing_debt);
                probes.held_up =
                    (sleeping.elapsed().saturating_sub(probes.pacing_debt)).min(HOLD_UP_KEPT);
                probes.pacing_debt = Duration::ZERO;
            }
        }
        match exit {
            DebugExit::Serviced => Ok(None),
            DebugExit::Guest(exit) => self.handle_exit(scope, core, vcpu, &mut probes.debug, exit),
            DebugExit::Breakpoint { pc } => self.breakpoint(core, vcpu, probes, pc),
            DebugExit::Step {
                pc,
                exception_entry,
            } => {
                let Some((breakpoint, left)) = probes.stepping.take() else {
                    return Ok(None);
                };
                let at = self.machine.code_address(vcpu, pc)?;
                (self.options.trace)(TraceEvent::Stepped {
                    core,
                    at,
                    exception_entry,
                });
                if left == 1 {
                    return Ok(Some(CoreStop::Breakpoint { place: breakpoint }));
                }
                probes.stepping = Some((breakpoint, left - 1));
                probes.debug.request_step();
                Ok(None)
            }
        }
    }

    /// Keeps the core's breakpoints where the kernel currently executes:
    /// at its load address until it relocates, at the relocated address
    /// after, and on the supervisor call path once the kernel has installed
    /// its vectors. `Ok(Some(_))` is why that cannot be done.
    fn arm(&self, vcpu: &Vcpu, probes: &mut Probes) -> Result<Option<CoreStop>, HvError> {
        let options = &self.options;
        let places = || {
            options
                .breakpoints
                .iter()
                .chain(options.tracepoints)
                .copied()
                .chain(options.pokes.iter().map(|poke| poke.place))
        };
        if places().next().is_some() {
            let offset = self.kernel_slide(vcpu)?.unwrap_or(0);
            if probes.offset != Some(offset) {
                for place in places() {
                    let address = match place {
                        Place::Image(image) => {
                            if let Some(previous) = probes.offset {
                                probes.debug.remove_breakpoint(image.wrapping_add(previous));
                            }
                            image.wrapping_add(offset)
                        }
                        // Stays where it was first armed.
                        Place::Virtual(_) if probes.offset.is_some() => continue,
                        Place::Virtual(address) => address,
                    };
                    if let Err(error) = probes.debug.add_breakpoint(address) {
                        return Ok(Some(CoreStop::CannotArm(error)));
                    }
                }
                probes.offset = Some(offset);
            }
        }
        if options.trace_svc && probes.svc.is_none() {
            let vector = vcpu
                .sys_reg(SysReg::VBAR_EL1)?
                .wrapping_add(LOWER_EL_SYNC_VECTOR);
            // The kernel's own vectors are the first ones in the upper half.
            // Both breakpoints are armed together, so that a core reports a
            // return only for calls it could also have reported.
            if vector >> 63 != 0
                && let Some(slide) = self.kernel_slide(vcpu)?
                && let Some(image) = self.machine.image.get()
            {
                let returns = SVC_RETURNS.into_iter().find(|address| {
                    let instruction = address
                        .checked_sub(image.load_address())
                        .and_then(|offset| image.bytes().get(offset as usize..)?.first_chunk());
                    instruction == Some(&ERET.to_le_bytes())
                });
                let Some(returns) = returns else {
                    return Ok(Some(CoreStop::UnknownSupervisorReturn));
                };
                let svc = SvcProbes {
                    vector,
                    vector_clears_exclusives: self
                        .machine
                        .instruction_at(vcpu, vector)?
                        .is_some_and(|word| word & !CLREX_IMMEDIATE == CLREX),
                    returns: returns.wrapping_add(slide),
                };
                for address in [svc.vector, svc.returns] {
                    if let Err(error) = probes.debug.add_breakpoint(address) {
                        return Ok(Some(CoreStop::CannotArm(error)));
                    }
                }
                probes.svc = Some(svc);
            }
        }
        Ok(None)
    }

    /// Relocated minus image address of the kernel, learned from the first
    /// core found executing relocated kernel code.
    fn kernel_slide(&self, vcpu: &Vcpu) -> Result<Option<u64>, HvError> {
        if let Some(&slide) = self.slide.get() {
            return Ok(Some(slide));
        }
        let pc = vcpu.pc()?;
        if pc >> 63 == 0 {
            return Ok(None);
        }
        let image = self.machine.code_address(vcpu, pc)?.image;
        Ok(image.map(|image| *self.slide.get_or_init(|| pc.wrapping_sub(image))))
    }

    fn breakpoint(
        &self,
        core: usize,
        vcpu: &Vcpu,
        probes: &mut Probes,
        pc: u64,
    ) -> Result<Option<CoreStop>, HvError> {
        let options = &self.options;
        // The core would next step off the breakpoint, one more exit; the
        // host does the instruction instead where it can, unless the core
        // is being stepped for a breakpoint of the user's.
        let passes = probes.stepping.is_none();
        match probes.svc {
            Some(svc) if svc.vector == pc => {
                let stop = self.supervisor_call(core, vcpu)?;
                if stop.is_none() && passes && svc.vector_clears_exclusives {
                    pass_clrex(vcpu, pc)?;
                }
                return Ok(stop);
            }
            Some(svc) if svc.returns == pc => {
                let stop = self.supervisor_return(core, vcpu)?;
                if stop.is_none() && passes {
                    pass_return_to_el0(vcpu)?;
                }
                return Ok(stop);
            }
            _ => {}
        }
        let offset = probes.offset.unwrap_or(0);
        for poke in options
            .pokes
            .iter()
            .filter(|poke| poke.place.is_at(pc, offset))
        {
            if let Err(address) = self.machine.poke(vcpu, poke)? {
                return Ok(Some(CoreStop::CannotPoke { address }));
            }
        }
        let stop = options
            .breakpoints
            .iter()
            .copied()
            .find(|place| place.is_at(pc, offset));
        if let Some(place) = stop
            && options.steps_after_breakpoint == 0
        {
            return Ok(Some(CoreStop::Breakpoint { place }));
        }
        let at = self.machine.code_address(vcpu, pc)?;
        (options.trace)(TraceEvent::Reached {
            core,
            at,
            registers: argument_registers(vcpu)?,
        });
        if let Some(place) = stop {
            probes.stepping = Some((place, options.steps_after_breakpoint));
            probes.debug.request_step();
        }
        Ok(None)
    }

    /// The core is on the first instruction of the kernel's handler for
    /// synchronous exceptions from a process.
    fn supervisor_call(&self, core: usize, vcpu: &Vcpu) -> Result<Option<CoreStop>, HvError> {
        // Aborts and trapped instructions from EL0 arrive here too.
        let syndrome = vcpu.sys_reg(SysReg::ESR_EL1)?;
        let class = exception_class(syndrome);
        if class != exception_class::SVC64 {
            // The firmware maps a process's memory before the process
            // touches it and never expects these from a process: each is
            // a crash.
            let crashes = [
                exception_class::UNKNOWN,
                exception_class::INSTRUCTION_ABORT_LOWER,
                exception_class::PC_ALIGNMENT,
                exception_class::DATA_ABORT_LOWER,
                exception_class::SP_ALIGNMENT,
                exception_class::BRK64,
            ];
            if crashes.contains(&class) {
                let caller = Caller::current(vcpu)?;
                let regime = self.machine.translation_regime(vcpu)?;
                let mut registers = [0; 31];
                for (index, register) in (0u8..).zip(&mut registers) {
                    *register = vcpu.gpr(index)?;
                }
                let state = ExceptionState {
                    syndrome,
                    address: vcpu.sys_reg(SysReg::FAR_EL1)?,
                    pc: vcpu.sys_reg(SysReg::ELR_EL1)?,
                    registers,
                    sp: vcpu.sys_reg(SysReg::SP_EL0)?,
                    pstate: vcpu.sys_reg(SysReg::SPSR_EL1)?,
                    callers: self.machine.frame_chain(&regime, registers[29]),
                    modules: self.machine.modules(&regime),
                };
                (self.options.trace)(TraceEvent::UserException {
                    core,
                    caller,
                    process: self.process(vcpu, caller.context)?,
                    state: &state,
                });
            }
            return Ok(None);
        }
        let id = syndrome as u16;
        let arguments = argument_registers(vcpu)?;
        let caller = Caller::current(vcpu)?;
        let data = match svc::input(id, &arguments, caller.thread) {
            Some((address, len)) => self.machine.call_data(vcpu, address, len)?,
            None => Vec::new(),
        };
        let process = self.process(vcpu, caller.context)?;
        let (given, filled) = match svc::session_handle(id, &arguments) {
            Some(_) => ipc::carried(&data),
            None => Default::default(),
        };
        let buffers = self.buffer_contents(vcpu, &given)?;
        let pc = vcpu.sys_reg(SysReg::ELR_EL1)?.wrapping_sub(4);
        let call = Call {
            id,
            arguments,
            filled,
            pc,
            lr: vcpu.gpr(30)?,
            fp: vcpu.gpr(29)?,
            regime: self.machine.translation_regime(vcpu)?,
            made: Instant::now(),
        };
        let mut calls = self.calls.lock().unwrap();
        if id == svc::EXIT_PROCESS {
            // None of the process's threads returns from its call.
            calls.retain(|waiting, _| waiting.context != caller.context);
        } else {
            calls.insert(caller, call);
        }
        drop(calls);
        (self.options.trace)(TraceEvent::SupervisorCall {
            core,
            id,
            arguments,
            pc,
            caller,
            process,
            data: &data,
            buffers: &buffers,
        });
        Ok(None)
    }

    /// The core is on the `ERET` that ends a supervisor call.
    fn supervisor_return(&self, core: usize, vcpu: &Vcpu) -> Result<Option<CoreStop>, HvError> {
        let caller = Caller::current(vcpu)?;
        let call = self.calls.lock().unwrap().remove(&caller);
        // A call that entered on a core whose breakpoints were not armed
        // yet was not reported; neither is its return.
        let Some(Call {
            id,
            arguments,
            mut filled,
            ..
        }) = call
        else {
            return Ok(None);
        };
        let data = match svc::output(id, &arguments, caller.thread) {
            Some((address, len)) => self.machine.call_data(vcpu, address, len)?,
            None => Vec::new(),
        };
        if svc::session_handle(id, &arguments).is_some() {
            filled.extend(ipc::carried(&data).0);
        }
        let buffers = self.buffer_contents(vcpu, &filled)?;
        (self.options.trace)(TraceEvent::SupervisorReturn {
            core,
            id,
            arguments,
            results: argument_registers(vcpu)?,
            caller,
            process: self.process(vcpu, caller.context)?,
            data: &data,
            buffers: &buffers,
        });
        Ok(None)
    }

    /// The start of each of `buffers` in the core's current address space.
    fn buffer_contents(
        &self,
        vcpu: &Vcpu,
        buffers: &[ipc::Buffer],
    ) -> Result<Vec<ipc::Contents>, HvError> {
        buffers
            .iter()
            .map(|&buffer| {
                let shown = buffer.size.min(self.options.buffer_bytes);
                let bytes = self.machine.call_data(vcpu, buffer.address, shown)?;
                Ok(ipc::Contents { buffer, bytes })
            })
            .collect()
    }

    fn known_process(&self, context: u64) -> Option<Process> {
        self.processes.lock().unwrap().get(&context).copied()
    }

    /// The process a supervisor call comes from or returns to, for a core at
    /// either end of the call, where its kernel stack is at its top.
    fn process(&self, vcpu: &Vcpu, context: u64) -> Result<Option<Process>, HvError> {
        if let Some(process) = self.known_process(context) {
            return Ok(Some(process));
        }
        let machine = self.machine;
        let regime = machine.translation_regime(vcpu)?;
        let process = machine
            .stack_top_thread(vcpu, &regime)?
            .and_then(|thread| machine.process_of_thread(&regime, thread, context));
        if let Some(process) = process {
            self.processes.lock().unwrap().insert(context, process);
        }
        Ok(process)
    }

    /// Services one exit. `Ok(None)` resumes the guest.
    fn handle_exit<'scope>(
        &'env self,
        scope: &'scope thread::Scope<'scope, 'env>,
        core: usize,
        vcpu: &Vcpu,
        debug: &mut GuestDebug,
        exit: Exit,
    ) -> Result<Option<CoreStop>, HvError> {
        let (syndrome, physical_address, virtual_address) = match exit {
            Exit::Canceled => return Ok(None),
            Exit::VtimerActivated => return Ok(Some(CoreStop::VirtualTimer)),
            Exit::Unknown(reason) => return Ok(Some(CoreStop::UnknownExit(reason))),
            Exit::Exception {
                syndrome,
                physical_address,
                virtual_address,
            } => (syndrome, physical_address, virtual_address),
        };
        match exception_class(syndrome) {
            exception_class::SMC64 => {
                self.secure_monitor_call(scope, core, vcpu, debug, syndrome as u16)
            }
            exception_class::SYSTEM_REGISTER => {
                self.system_register(core, vcpu, debug, SysRegAccess::from_syndrome(syndrome))
            }
            exception_class::DATA_ABORT_LOWER => {
                // An access to DRAM the read guard took is retried once a
                // cache brought it up to date; a write to DRAM whose write
                // permission the write watch took, once it is given back.
                if self.machine.ram.guard_fault(physical_address)
                    || self.machine.ram.write_fault(physical_address)
                {
                    return Ok(None);
                }
                self.device_access(core, vcpu, syndrome, physical_address, virtual_address)
            }
            exception_class::WFX => {
                // The kernel's idle loop, which a restored machine reaches
                // long before it next calls the secure monitor.
                self.note_kernel_view(vcpu)?;
                // ISS bit 0 distinguishes WFE, which may always complete at once.
                if syndrome & 1 == 0 {
                    self.wait_for_interrupt(core);
                }
                skip_instruction(vcpu)?;
                Ok(None)
            }
            exception_class::INSTRUCTION_ABORT_LOWER => Ok(Some(CoreStop::UnmappedFetch {
                address: physical_address,
            })),
            _ => Ok(Some(CoreStop::UnhandledException { syndrome })),
        }
    }

    /// WFI: parks the core until its interrupt input is asserted, whatever
    /// its PSTATE masks, the machine stops or a snapshot wants the core
    /// parked (a WFI may complete early).
    fn wait_for_interrupt(&self, core: usize) {
        let machine = self.machine;
        while !machine.gic.irq_asserted(core)
            && !machine.gic.fiq_asserted(core)
            && !self.stop.load(Ordering::SeqCst)
            && !machine.pause.requested()
        {
            machine.signals.wait(core);
        }
    }

    /// Counts a secure monitor call and traces it as asked.
    fn record_call(
        &self,
        core: usize,
        immediate: u16,
        arguments: [u64; 8],
        results: [u64; 8],
        effect: Option<SmcEffect>,
    ) {
        let name = secmon::function_name(immediate, arguments[0] as u32);
        *self.smc_counts.lock().unwrap().entry(name).or_default() += 1;
        if self.options.trace_smc {
            (self.options.trace)(TraceEvent::SecureMonitorCall {
                core,
                immediate,
                arguments,
                results,
                effect,
            });
        }
    }

    /// Runs the secure monitor's own code on `core`, in a machine powered
    /// on, entered `how`: from the core's reset, or from the kernel's
    /// `SMC` the vCPU is on. The kernel's registers go into the monitor
    /// and, when it returns to the kernel, back into the vCPU with where
    /// and how it returns. `Ok(Some(_))` if the core does not go back to
    /// the kernel: the monitor powered it off, the machine is stopping, or
    /// the monitor's code stopped on something not modelled.
    fn enter_monitor(
        &self,
        core: usize,
        vcpu: &Vcpu,
        debug: &mut GuestDebug,
        how: Entering,
    ) -> Result<Option<CoreStop>, HvError> {
        let machine = self.machine;
        let Monitor::Firmware { cores, keys } = &machine.monitor else {
            unreachable!("only a machine powered on runs the monitor's code");
        };
        let blocks = machine
            .soc
            .boot
            .as_ref()
            .expect("a machine powered on has the boot blocks");
        let mut cpu = cores.cores[core].lock().unwrap();
        let mut view = View {
            core,
            ram: &machine.ram,
            bus: &machine.bus,
            gic: &machine.gic,
            sb: &blocks.sb,
            flow: &blocks.flow,
            pmc: &machine.soc.pmc,
            cluster: &cores.cluster,
            context: Hosted {
                session: self,
                core,
                vcpu,
                debug,
                error: None,
            },
        };
        match how {
            Entering::Reset => {
                if let Err(why) = cpu.reset(&mut view, true) {
                    machine
                        .soc
                        .notes
                        .add(format!("core {core} out of reset: {why}"));
                    return Ok(Some(CoreStop::Monitor { pc: 0 }));
                }
            }
            Entering::Smc(_) | Entering::Fiq => {
                for (index, register) in (0u8..).zip(&mut cpu.x) {
                    *register = vcpu.gpr(index)?;
                }
                cpu.sp_el0 = vcpu.sys_reg(SysReg::SP_EL0)?;
                let pstate = vcpu.pstate()?;
                if let Entering::Smc(immediate) = how {
                    // An SMC trapped to the hypervisor reports the SMC
                    // itself as the return address; taken to EL3, the next
                    // instruction.
                    let preferred_return = vcpu.pc()?.wrapping_add(4);
                    let syndrome = el3::Core::smc_syndrome(immediate);
                    cpu.take_from_lower(&mut view, syndrome, preferred_return, pstate);
                } else if cpu.takes_fiqs() {
                    cpu.take_fiq_from_lower(&mut view, vcpu.pc()?, pstate);
                } else {
                    machine.soc.notes.add(format!(
                        "an FIQ for core {core}, which the secure monitor does not take \
                         (SCR_EL3.FIQ clear): not modelled"
                    ));
                    return Ok(Some(CoreStop::Monitor { pc: cpu.pc }));
                }
            }
        }
        let exit = cpu.run(&mut view);
        if let Some(error) = view.context.error.take() {
            return Err(error);
        }
        match exit {
            el3::Exit::Lower => {
                for (index, &register) in (0u8..).zip(&cpu.x) {
                    vcpu.set_gpr(index, register)?;
                }
                vcpu.set_sys_reg(SysReg::SP_EL0, cpu.sp_el0)?;
                vcpu.set_pc(cpu.elr())?;
                vcpu.set_pstate(cpu.spsr())?;
                if matches!(how, Entering::Reset) && machine.image.get().is_none() {
                    self.take_kernel(keys, cpu.elr());
                }
                Ok(None)
            }
            el3::Exit::PoweredDown => Ok(Some(CoreStop::PoweredOff)),
            el3::Exit::Stopped => Ok(Some(CoreStop::Requested)),
            el3::Exit::Fault(fault) => {
                machine
                    .soc
                    .notes
                    .add(format!("secure monitor on core {core}: {fault}"));
                Ok(Some(CoreStop::Monitor { pc: fault.pc }))
            }
        }
    }

    /// Makes the kernel the monitor's cold boot entered at `entry` the
    /// machine's ([`bpmp::Kernel`]): package2 as the NX bootloader left it
    /// in DRAM, which the monitor leaves there, unpacked as the monitor
    /// does and checked against what it placed. Breakpoints, symbols and
    /// supervisor call tracing resolve against it from then on; if it
    /// cannot be had, a note says why and they have none.
    fn take_kernel(&self, keys: &KeySet, entry: u64) {
        let machine = self.machine;
        let mut loaded = vec![0; package2::LOADED_SIZE_LIMIT];
        let kernel = machine
            .ram
            .read(package2::LOADED_ADDRESS, &mut loaded)
            .ok_or_else(|| "package2's place is not DRAM".to_string())
            .and_then(|()| package2::unpack(&loaded, keys).map_err(|error| error.to_string()))
            .and_then(|unpacked| {
                unpacked
                    .into_kernel_image()
                    .map_err(|error| error.to_string())
            })
            .and_then(|kernel| {
                let placed = machine.ram.equals(entry, kernel.bytes()) == Some(true);
                if kernel.load_address() != entry || !placed {
                    return Err(format!(
                        "package2's kernel, at {:#x}, is not what was entered",
                        kernel.load_address()
                    ));
                }
                Ok(kernel)
            });
        match kernel {
            Ok(kernel) => {
                machine.image.set(kernel);
            }
            Err(why) => machine.soc.notes.add(format!(
                "no kernel image for the tools from the secure monitor's entry at {entry:#x}: \
                 {why}"
            )),
        }
    }

    fn secure_monitor_call<'scope>(
        &'env self,
        scope: &'scope thread::Scope<'scope, 'env>,
        core: usize,
        vcpu: &Vcpu,
        debug: &mut GuestDebug,
        immediate: u16,
    ) -> Result<Option<CoreStop>, HvError> {
        self.note_kernel_view(vcpu)?;
        let mut registers = argument_registers(vcpu)?;
        let arguments = registers;
        let machine = self.machine;
        let secmon = match &machine.monitor {
            Monitor::Emulated(secmon) => secmon,
            Monitor::Firmware { .. } => {
                let stop = self.enter_monitor(core, vcpu, debug, Entering::Smc(immediate))?;
                if stop.is_none() {
                    registers = argument_registers(vcpu)?;
                }
                self.record_call(core, immediate, arguments, registers, None);
                return Ok(stop);
            }
        };
        let effect = secmon.call(
            core,
            immediate,
            &mut registers,
            &machine.bus,
            &machine.engine_memory,
        );
        self.record_call(core, immediate, arguments, registers, Some(effect));

        let restart = match effect {
            SmcEffect::Panic { code } => return Ok(Some(CoreStop::KernelPanic { code })),
            SmcEffect::Unimplemented(what) => return Ok(Some(CoreStop::UnimplementedSmc(what))),
            SmcEffect::Abort(why) => return Ok(Some(CoreStop::MonitorAbort(why))),
            SmcEffect::PowerOff => loop {
                if self.stop.load(Ordering::SeqCst) {
                    return Ok(Some(CoreStop::Requested));
                }
                if let Some(entry) = self.switches[core].lock().unwrap().1.take() {
                    break entry;
                }
                if machine.pause.requested() {
                    machine.pause.park(core, ParkedCore::Off);
                    continue;
                }
                machine.signals.wait(core);
            },
            SmcEffect::Sleep { entry, context } => {
                machine.soc.enter_sc7();
                while !machine.soc.wake_pending() {
                    if self.stop.load(Ordering::SeqCst) {
                        return Ok(Some(CoreStop::Requested));
                    }
                    if machine.pause.requested() {
                        machine.pause.park(core, ParkedCore::Asleep);
                        continue;
                    }
                    thread::sleep(WAKE_POLL);
                }
                (self.options.trace)(TraceEvent::Woke { core });
                CoreEntry::secondary(entry, context)
            }
            SmcEffect::Resume | SmcEffect::StartCore { .. } => {
                for (index, &register) in registers.iter().enumerate() {
                    vcpu.set_gpr(index as u8, register)?;
                }
                // An SMC trapped to the hypervisor reports the SMC itself
                // as the return address, unlike HVC.
                skip_instruction(vcpu)?;
                if let SmcEffect::StartCore {
                    core,
                    entry,
                    context,
                } = effect
                {
                    let entry = CoreEntry::secondary(entry, context);
                    let mut switch = self.switches[core].lock().unwrap();
                    if switch.0 {
                        // Its thread is waiting for this.
                        switch.1 = Some(entry);
                        drop(switch);
                        machine.signals.notify(core);
                    } else {
                        drop(switch);
                        self.start_core(scope, core, Start::Entry(entry));
                    }
                }
                return Ok(None);
            }
        };
        machine.start_vcpu(vcpu, restart).map(|()| None)
    }

    /// Emulates a trapped system register access: CPU identification and
    /// timer registers from the machine, debug registers from the core's
    /// shadow of them.
    fn system_register(
        &self,
        core: usize,
        vcpu: &Vcpu,
        debug: &mut GuestDebug,
        access: SysRegAccess,
    ) -> Result<Option<CoreStop>, HvError> {
        let machine = self.machine;
        let register = access.register;
        let done = if access.is_read {
            let value = machine
                .read_system_register(core, register)
                .or_else(|| debug.read_register(register));
            match value {
                Some(value) => Some(vcpu.set_gpr(access.rt, value)?),
                None => None,
            }
        } else {
            let value = vcpu.gpr(access.rt)?;
            machine
                .write_system_register(core, register, value)
                .or_else(|| debug.write_register(register, value))
        };
        match done {
            Some(()) => skip_instruction(vcpu).map(|()| None),
            None => Ok(Some(CoreStop::UnimplementedSysReg(access))),
        }
    }

    /// Completes a load or store that reached a device.
    fn device_access(
        &self,
        core: usize,
        vcpu: &Vcpu,
        syndrome: u64,
        address: u64,
        virtual_address: u64,
    ) -> Result<Option<CoreStop>, HvError> {
        let abort = DataAbort::from_syndrome(syndrome);
        let is_write = abort.is_write;
        // The non-secure world reaching for the secure world's: the bus
        // refuses it, and the core takes an external abort.
        if let Some(block) = crate::soc::apb_security::secure_only(address) {
            (self.options.trace)(TraceEvent::SecureAccess {
                core,
                block,
                address,
                is_write,
            });
            return vcpu
                .take_external_abort(virtual_address, is_write)
                .map(|()| None);
        }
        let described = abort
            .transfer
            .map(|transfer| LoadStore::single(!is_write, transfer));
        let decoded = match described {
            Some(access) => Some(access),
            None => self
                .machine
                .current_instruction(vcpu)?
                .and_then(LoadStore::decode),
        };
        let Some(access) = decoded.filter(|access| access.is_load != is_write) else {
            return Ok(Some(CoreStop::UndecodedAccess { address, is_write }));
        };

        let bus = &self.machine.bus;
        let mut address = address;
        for transfer in [Some(access.first), access.second].into_iter().flatten() {
            let size = transfer.size;
            let stored = match is_write {
                true => Some(transfer.stored(vcpu.gpr(transfer.rt)?)),
                false => None,
            };
            let outcome = match stored {
                Some(value) => match bus.write(core, address, size, value) {
                    Access::Done(()) => Access::Done(value),
                    Access::Unmapped => Access::Unmapped,
                    Access::Unimplemented(device) => Access::Unimplemented(device),
                },
                None => bus.read(core, address, size),
            };
            let unmodeled = match outcome {
                Access::Done(_) => None,
                Access::Unmapped => Some(None),
                Access::Unimplemented(device) => Some(Some(device)),
            };
            let value = match (outcome, unmodeled) {
                (Access::Done(value), _) => value,
                (_, Some(device)) if self.options.survey => {
                    (self.options.trace)(TraceEvent::Unmodeled {
                        core,
                        device,
                        address,
                        size,
                        is_write,
                    });
                    // A read is answered with zero; a write is dropped,
                    // and still traced with what it stored.
                    stored.unwrap_or(0)
                }
                (Access::Unimplemented(device), _) => {
                    return Ok(Some(CoreStop::UnimplementedDevice {
                        device,
                        address,
                        size,
                        is_write,
                    }));
                }
                (Access::Unmapped, _) => {
                    return Ok(Some(CoreStop::UnmappedAccess { address, is_write }));
                }
            };
            if !is_write {
                vcpu.set_gpr(transfer.rt, transfer.loaded(value))?;
            }
            if self.options.trace_devices {
                let device = bus.device_at(address).unwrap_or("?");
                (self.options.trace)(TraceEvent::DeviceAccess {
                    core,
                    device,
                    address,
                    size,
                    is_write,
                    value,
                });
            }
            address += u64::from(size);
        }
        if let Some(writeback) = access.writeback {
            vcpu.set_gpr(
                writeback.rn,
                vcpu.gpr(writeback.rn)?
                    .wrapping_add_signed(writeback.offset),
            )?;
        }
        skip_instruction(vcpu).map(|()| None)
    }
}

fn skip_instruction(vcpu: &Vcpu) -> Result<(), HvError> {
    vcpu.set_pc(vcpu.pc()?.wrapping_add(4))
}

/// Carries out the `CLREX` the core is on at `pc` in place of the core, as
/// supervisor call tracing does for the kernel's vector instead of
/// stepping off its breakpoint there. The instruction clears the core's
/// local exclusive monitor, which the core's next entry into the guest,
/// an exception return from the hypervisor, clears as well (Arm ARM
/// `AArch64.ExceptionReturn`), as the exit that ends a step would have.
/// What remains is moving on to the next instruction, from which
/// [`GuestDebug`] lets the core run on as from any other.
pub fn pass_clrex(vcpu: &Vcpu, pc: u64) -> Result<(), HvError> {
    vcpu.set_pc(pc.wrapping_add(4))
}

/// Carries out the `ERET` the core is on in place of the core, as
/// supervisor call tracing does for the kernel's return from a call, when
/// it returns to AArch64 at EL0 with no single step or illegal state
/// pending and to an untagged address, as every call returns: PSTATE
/// becomes `SPSR_EL1` and the PC `ELR_EL1`. The local exclusive monitor is
/// cleared and the event register set by the next entry, an exception
/// return too. `false`, nothing done, for any other return, which is left
/// for the core to step through.
pub fn pass_return_to_el0(vcpu: &Vcpu) -> Result<bool, HvError> {
    /// `M[4:0]`: AArch64 EL0 (with `SP_EL0`) is zero.
    const MODE: u64 = 0x1F;
    const ILLEGAL: u64 = 1 << 20;
    const SINGLE_STEP: u64 = 1 << 21;
    let spsr = vcpu.sys_reg(SysReg::SPSR_EL1)?;
    let elr = vcpu.sys_reg(SysReg::ELR_EL1)?;
    if spsr & (MODE | ILLEGAL | SINGLE_STEP) != 0 || elr & 3 != 0 || elr >> 48 != 0 {
        return Ok(false);
    }
    vcpu.set_pstate(spsr)?;
    vcpu.set_pc(elr)?;
    Ok(true)
}

/// `X0`-`X7`, the registers that carry call arguments and results.
fn argument_registers(vcpu: &Vcpu) -> Result<[u64; 8], HvError> {
    let mut registers = [0; 8];
    for (index, register) in registers.iter_mut().enumerate() {
        *register = vcpu.gpr(index as u8)?;
    }
    Ok(registers)
}

/// Longest a core in the secure monitor's `WFE` or `WFI` waits before it
/// looks again (another core's `SEV` or an interrupt ends it sooner).
const MONITOR_IDLE: Duration = Duration::from_micros(100);

/// `CNTFRQ_EL0`, which the monitor sets to the counter's frequency.
const CNTFRQ_EL0: SysReg = SysReg::new(3, 3, 14, 0, 0);

/// What a core's vCPU gives the secure monitor's code: the kernel's
/// system and SIMD registers, which the framework holds, its debug
/// registers, which [`GuestDebug`] shadows, and the counter, timer and
/// performance monitor registers, which the machine emulates.
struct Hosted<'a, 'env> {
    session: &'a Session<'env>,
    core: usize,
    vcpu: &'a Vcpu<'a>,
    debug: &'a mut GuestDebug,
    /// The first framework error, which ends the core's run.
    error: Option<HvError>,
}

impl Hosted<'_, '_> {
    fn failed(&mut self, error: HvError) {
        self.error.get_or_insert(error);
    }
}

impl Context for Hosted<'_, '_> {
    fn read_system_register(&mut self, register: SysReg) -> Option<u64> {
        if register == CNTFRQ_EL0 {
            return Some(crate::timer::COUNTER_HZ);
        }
        let machine = self.session.machine;
        self.debug
            .read_register(register)
            .or_else(|| machine.read_timer_or_pmu(self.core, register))
            .or_else(|| self.vcpu.sys_reg(register).ok())
    }

    fn write_system_register(&mut self, register: SysReg, value: u64) -> Option<()> {
        if register == CNTFRQ_EL0 {
            // The counter runs at that frequency, which nothing else sets.
            return (value == crate::timer::COUNTER_HZ).then_some(());
        }
        let machine = self.session.machine;
        self.debug
            .write_register(register, value)
            .or_else(|| machine.write_system_register(self.core, register, value))
            .or_else(|| self.vcpu.set_sys_reg(register, value).ok())
    }

    fn simd_register(&mut self, index: u8) -> u128 {
        match self.vcpu.simd_reg(index) {
            Ok(value) => value,
            Err(error) => {
                self.failed(error);
                0
            }
        }
    }

    fn set_simd_register(&mut self, index: u8, value: u128) {
        if let Err(error) = self.vcpu.set_simd_reg(index, value) {
            self.failed(error);
        }
    }

    fn idle(&mut self) {
        self.session
            .machine
            .signals
            .wait_at_most(self.core, Some(MONITOR_IDLE));
    }

    fn signal(&self, core: usize) {
        self.session.machine.signals.notify(core);
    }

    fn stop_requested(&mut self) -> bool {
        self.session.stop.load(Ordering::SeqCst) || self.error.is_some()
    }
}
