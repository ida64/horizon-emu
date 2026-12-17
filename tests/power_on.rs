//! The console's power-on, from the boot ROM to the kernel's entry, run on
//! the BPMP alone: no Hypervisor.framework VM, no CPU-cluster core.
//!
//! The boot ROM (high-level emulated) takes the BCT and package1 from the
//! eMMC's BOOT0, package1ldr runs on the interpreted BPMP and starts the
//! TSEC, whose firmware (modelled by what it leaves) decrypts PK11 and
//! restarts the BPMP at the NX bootloader; the bootloader checks the
//! hardware, releases CPU-cluster core 0 at the secure monitor, reads the
//! GPT and BCPKG2, initialises DRAM, loads package2 and halts the BPMP.
//! Core 0's part is the secure monitor's own code on the EL3 interpreter
//! ([`horizon_emu::el3`]), which runs here on a thread of its own as the
//! machine runs it, and ends with the kernel placed in DRAM and core 0's
//! exception return to it: the point where a machine would enter the
//! kernel on its vCPU.
//!
//! The kernel does not run here; the harness then does what its sleep
//! leaves the monitor to do: with the SoC as the kernel's drivers leave it
//! for sleep, `CPU_SUSPEND` on core 0. The monitor saves TZRAM and
//! restarts the BPMP on its own SC7 stub, which puts the SoC into SC7; a
//! wake comes at once, the boot ROM's warm path starts the warmboot
//! firmware on the BPMP, which releases core 0 at the monitor's resume
//! vector, and the monitor's resume gives core 0 back to the kernel where
//! it asked.
//!
//! The test records each stage of that chain as it is reached. It fails
//! if any stage up to [`REACHED`], the furthest the emulated chain is known
//! to get, is missed, and once the kernel's entry is reached, if any stage
//! at all is; either way with the device notes and the BPMP's trace (its
//! last instructions and MMIO accesses) of the stop. `--nocapture` shows
//! the stages of a run that passes.
//!
//! Inputs (required, as the unit tests that use them): `../prod_newer.keys`,
//! the 23.5.0 firmware's content archives in `../fw` (for the boot images,
//! installed as `install-boot` installs them) and the kernel package2 holds
//! as an ELF in `../fw_kernel/kernel_normal.elf` (`pkg2elf.py`).

use std::{
    fs::{File, OpenOptions},
    os::unix::fs::FileExt,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use horizon_emu::{
    arm64::SysReg,
    boot::{BootParams, CORE_COUNT, DRAM_BASE},
    bootrom,
    bus::{Access, Bus},
    clock::GuestClock,
    el3,
    gic::{self, Gic},
    image::KernelImage,
    keys::KeySet,
    machine::{Bpmp, Env, PowerDomain, PowerOn, Slice, WarmStart, warm_start},
    memory::GuestRam,
    nand::{self, boot_images::BootImages},
    secmon::{
        KERNEL_SMC, SLEEP_REQUIREMENTS,
        firmware::{Cluster, Context, View},
        function,
    },
    soc::{BootBlocks, Soc, emmc::EmmcImages, flow::CopStatus, irom::RomImage, medium::ImageFile},
};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../");

/// Instructions per look at the world outside the BPMP, as the machine's
/// run loop.
const SLICE: u64 = 4096;

/// Host time the whole chain may take. Guest time is host time; the
/// bootloader's own waits (PLL locks, eMMC, DRAM training delays) add up
/// to well under a second, the rest is interpretation.
const DEADLINE: Duration = Duration::from_secs(180);

/// How many instructions and MMIO accesses the BPMP's trace keeps.
const TRACE: usize = 128;

/// The NX bootloader's mailbox in IRAM (research §2.8): its own state, and
/// the monitor's.
const BOOTLOADER_STATE: u32 = 0xF8;
const MONITOR_STATE: u32 = 0xFC;

/// Where the boot ROM starts package1ldr (the BCT's entry point), and the
/// IRAM package1 is loaded into, up to the PK11 blob.
const PACKAGE1LDR_ENTRY: u32 = 0x4001_0040;
const PACKAGE1LDR: std::ops::Range<u32> = 0x4001_0000..0x4001_7000;
/// Where the PK11 plaintext's header lands once the TSEC has decrypted the
/// blob in place (package1ldr's PK11 parser, text 0xA10/0xA80).
const PK11_HEADER: u32 = 0x1_7000;
/// The NX bootloader's stub, where the BPMP restarts after the TSEC.
const NX_BOOTLOADER_STUB: std::ops::Range<u32> = 0x4002_E104..0x4003_0000;
/// The NX bootloader's code once its stub has decompressed it.
const NX_BOOTLOADER_MAIN: std::ops::Range<u32> = 0x4000_0200..0x4001_7A0E;
/// Where the bootloader releases core 0: the secure monitor's first
/// instruction.
const MONITOR_ENTRY: u64 = 0x4003_0000;

/// A stage of the chain, in the order a console reaches them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    /// The boot ROM accepted the BCT and package1 and handed the BPMP over.
    BootRomHandoff,
    /// The TSEC's firmware ran and the BPMP restarted at the NX
    /// bootloader's stub.
    NxBootloaderStub,
    /// The stub decompressed the bootloader and entered its main code.
    NxBootloaderMain,
    /// CPU-cluster core 0 released at the monitor's entry (after the
    /// hardware check, PMIC set-up and CPU power-up).
    Cpu0Released,
    /// The monitor's cold boot set its state (it no longer needs its IRAM
    /// image).
    MonitorReady,
    /// Bootloader state 1: GPT and BCPKG2 read, boot config handed over.
    BootConfigLoaded,
    /// Bootloader state 2: DRAM initialised.
    DramInitialised,
    /// Bootloader state 4: package2 in DRAM.
    Package2Loaded,
    /// The bootloader halted the BPMP through the flow controller.
    BpmpHalted,
    /// The monitor placed the kernel and gave core 0's entry at EL1.
    KernelEntry,
    /// The kernel's `CPU_SUSPEND`: the monitor saved TZRAM and the
    /// engine's context and restarted the BPMP on its SC7 stub.
    SystemSuspend,
    /// The stub put the SoC into SC7 (`DPD_ENABLE`).
    Sc7,
    /// A wake: the boot ROM's warm path started the BPMP on the warmboot
    /// firmware.
    Warmboot,
    /// The warmboot firmware released core 0 at the monitor's resume
    /// vector.
    Cpu0Resumed,
    /// The monitor's resume gave core 0 the kernel's entry and context of
    /// `CPU_SUSPEND`.
    KernelResumed,
}

/// The stages reached, with the guest time of each.
#[derive(Default)]
struct Progress {
    reached: Mutex<Vec<(Stage, Duration)>>,
}

impl Progress {
    fn reach(&self, stage: Stage, clock: &GuestClock) {
        let mut reached = self.reached.lock().unwrap();
        if !reached.iter().any(|&(done, _)| done == stage) {
            reached.push((stage, clock.now()));
        }
    }

    fn has(&self, stage: Stage) -> bool {
        self.reached
            .lock()
            .unwrap()
            .iter()
            .any(|&(done, _)| done == stage)
    }

    fn report(&self) -> String {
        self.reached
            .lock()
            .unwrap()
            .iter()
            .map(|(stage, at)| format!("  {stage:?} at {:.6} s guest time\n", at.as_secs_f64()))
            .collect()
    }
}

/// Sparse image files of a console's eMMC as `install-boot` leaves them:
/// a partitioned user area with package2 in its BCPKG2 partitions, and
/// both boot partitions with their BCTs and package1.
fn media(keys: &KeySet) -> (EmmcImages, [Vec<u8>; 2]) {
    // One directory per call: the tests of this file run in one process
    // at the same time, and each removes its directory.
    static CALLS: AtomicU32 = AtomicU32::new(0);
    let directory = std::env::temp_dir().join(format!(
        "horizon-emu-power-on-{}-{}",
        std::process::id(),
        CALLS.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let create = |name: &str| {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(directory.join(name))
            .unwrap()
    };
    let [user, boot0, boot1] = ["user.img", "boot0.img", "boot1.img"].map(create);
    // The files stay open; their names are not needed.
    std::fs::remove_dir_all(&directory).unwrap();
    nand::format_user_area(&user).unwrap();
    let boot_images = BootImages::load(Path::new(&format!("{ROOT}fw")), keys)
        .expect("required 23.5.0 firmware content archives in ../fw");
    boot_images.write_package2(&user).unwrap();
    boot_images.write_boot_partitions([&boot0, &boot1]).unwrap();
    let read = |file: &File| {
        let mut bytes = vec![0; file.metadata().unwrap().len() as usize];
        file.read_exact_at(&mut bytes, 0).unwrap();
        bytes
    };
    let boot_bytes = [read(&boot0), read(&boot1)];
    let image = |file: File, name: &str| ImageFile {
        file,
        path: directory.join(name),
    };
    let images = EmmcImages {
        user: image(user, "user.img"),
        boot: [
            Some(image(boot0, "boot0.img")),
            Some(image(boot1, "boot1.img")),
        ],
        writable: false,
        overlay: Default::default(),
    };
    (images, boot_bytes)
}

fn iram_word(blocks: &BootBlocks, offset: u32) -> u32 {
    blocks.iram.read(offset, 4).expect("mailbox inside IRAM")
}

/// What the run came to: the stages reached and, if it stopped short, why.
struct Outcome {
    progress: Arc<Progress>,
    stop: Option<String>,
    notes: Vec<String>,
    trace: Vec<String>,
    pc: u32,
}

impl Outcome {
    fn explain(&self) -> String {
        let mut text = format!("stages reached:\n{}", self.progress.report());
        if let Some(stop) = &self.stop {
            text += &format!("stopped: {stop}\nBPMP pc {:#010x}\n", self.pc);
        }
        for note in &self.notes {
            text += &format!("note: {note}\n");
        }
        // Delay loops read TIMERUS over and over: runs of accesses to one
        // register are shown once, and instructions already shown among
        // the last few (a loop going round) are counted instead.
        const LOOP: usize = 8;
        text += "BPMP trace (oldest first):\n";
        let mut shown: Vec<&str> = Vec::new();
        let mut looped = 0;
        let mut lines = self.trace.iter().peekable();
        while let Some(line) = lines.next() {
            if line.starts_with("at ") {
                if shown.iter().rev().take(LOOP).any(|seen| seen == line) {
                    looped += 1;
                    continue;
                }
                shown.push(line);
            }
            if looped > 0 {
                text += &format!("  … {looped} instructions round a loop\n");
                looped = 0;
            }
            let key = |line: &str| line.split(": ").next().unwrap_or(line).to_string();
            let mut repeats = 0;
            let mut last = line;
            while let Some(next) = lines.next_if(|next| key(next) == key(line)) {
                repeats += 1;
                last = next;
            }
            match repeats {
                0 => text += &format!("  {line}\n"),
                _ => text += &format!("  {line}\n  … {repeats} more, the last: {last}\n"),
            }
        }
        text
    }
}

/// The kernel's side of core 0, which nothing runs here: its system
/// registers hold what the monitor writes (the OS lock set, as after a
/// cold reset), its SIMD registers start zero.
struct Lower<'a> {
    system: std::collections::HashMap<u16, u64>,
    simd: [u128; 32],
    stop: &'a AtomicBool,
}

const OSLSR_EL1: SysReg = SysReg::new(2, 0, 1, 1, 4);

impl<'a> Lower<'a> {
    fn new(stop: &'a AtomicBool) -> Self {
        Self {
            system: [(OSLSR_EL1.0, 2)].into(),
            simd: [0; 32],
            stop,
        }
    }
}

impl Context for Lower<'_> {
    fn read_system_register(&mut self, register: SysReg) -> Option<u64> {
        Some(self.system.get(&register.0).copied().unwrap_or(0))
    }

    fn write_system_register(&mut self, register: SysReg, value: u64) -> Option<()> {
        if register == SysReg::OSLAR_EL1 {
            self.system.insert(OSLSR_EL1.0, (value & 1) << 1);
        }
        self.system.insert(register.0, value);
        Some(())
    }

    fn simd_register(&mut self, index: u8) -> u128 {
        self.simd[usize::from(index)]
    }

    fn set_simd_register(&mut self, index: u8, value: u128) {
        self.simd[usize::from(index)] = value;
    }

    fn idle(&mut self) {
        thread::sleep(Duration::from_micros(50));
    }

    fn signal(&self, _core: usize) {}

    fn stop_requested(&mut self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }
}

/// The chain with the boot ROM high-level emulated, or with `rom`, a dump
/// of it, run on the BPMP from its reset.
fn power_on(rom: Option<RomImage>) -> Outcome {
    let keys =
        KeySet::load(Path::new(&format!("{ROOT}prod_newer.keys"))).expect("required key file");
    let kernel = KernelImage::load(Path::new(&format!("{ROOT}fw_kernel/kernel_normal.elf")))
        .expect("required kernel ELF of 23.5.0's package2 in ../fw_kernel");
    let (emmc, boot_bytes) = media(&keys);

    // The boot ROM, as `power-on` runs it (src/main.rs `boot_rom`).
    let fuses = bootrom::Fuses::retail(
        *keys
            .secure_boot_key()
            .expect("secure_boot_key in the key set"),
        0,
        bootrom::ChipFuses::default(),
    );
    let power_on = match rom {
        Some(rom) => PowerOn::Rom { rom, fuses },
        None => {
            let mut iram = vec![0; bootrom::IRAM_SIZE];
            let handoff = bootrom::cold_boot(&boot_bytes[0], &boot_bytes[1], &fuses, 0, &mut iram)
                .expect("the boot ROM boots package1 from BOOT0");
            assert_eq!(handoff.entry, PACKAGE1LDR_ENTRY);
            PowerOn::Emulated {
                handoff,
                iram,
                fuses,
            }
        }
    };

    // The machine of `Machine::new` with `power_on`, without the VM; the
    // secure monitor runs on core 0 in the EL3 interpreter.
    let params = BootParams::default();
    let ram = Arc::new(GuestRam::new(DRAM_BASE, params.dram.bytes() as usize).unwrap());
    let gic = Arc::new(Gic::new(CORE_COUNT, Box::new(|_| {})));
    let clock = Arc::new(GuestClock::new());
    let mut bus = Bus::default();
    let soc = Soc::new(
        &params,
        &gic,
        &ram,
        &clock,
        Some(emmc),
        None,
        None,
        power_on.soc_start(),
        &mut bus,
    )
    .expect("the SoC builds on these images");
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
    let bus = Arc::new(bus);
    let bpmp = Bpmp::power_on(&power_on, &soc, &bus, &keys).expect("the hand-off applies");
    let blocks = soc
        .boot
        .as_ref()
        .expect("a SoC powered on has the boot blocks");
    bpmp.set_trace(TRACE);
    // As `Machine::new` powered on: the interrupt controller out of reset,
    // for the monitor to set up.
    gic.reset();
    let wake = WakesAtOnce {
        soc: &soc,
        bus: &bus,
        ram: &ram,
        bpmp: &bpmp,
        gic: &gic,
    };
    let env = Env {
        blocks,
        ram: &ram,
        bus: &bus,
        clock: &clock,
        notes: &soc.notes,
        power: &wake,
    };

    let progress = Arc::new(Progress::default());
    if bpmp.core().pc() == PACKAGE1LDR_ENTRY {
        progress.reach(Stage::BootRomHandoff, &clock);
    }
    let stop = AtomicBool::new(false);
    let cluster = Cluster::default();
    // Core 0's EL3 side, from one run in the monitor to the next.
    let cpu = Mutex::new(el3::Core::new());
    // What core 0's last run in the monitor came to.
    let core0 = Mutex::new(None::<Result<Stage, String>>);
    let started = Instant::now();
    let mut stopped = None;
    thread::scope(|scope| {
        scope.spawn(|| soc.keep_time(&stop));
        let run_core0 = |step: Step| {
            let (cpu, core0, cluster, kernel, stop) = (&cpu, &core0, &cluster, &kernel, &stop);
            let (ram, bus, gic, sb, flow, pmc) =
                (&ram, &bus, &gic, &blocks.sb, &blocks.flow, &soc.pmc);
            scope.spawn(move || {
                let mut view = View {
                    core: 0,
                    ram,
                    bus,
                    gic,
                    sb,
                    flow,
                    pmc,
                    cluster,
                    context: Lower::new(stop),
                };
                let result = monitor_step(step, &mut cpu.lock().unwrap(), &mut view, kernel);
                *core0.lock().unwrap() = Some(result);
            });
        };
        let (mut released, mut suspending) = (false, false);
        while stopped.is_none() {
            if started.elapsed() > DEADLINE {
                stopped = Some(format!("no further stage within {DEADLINE:?} of host time"));
                break;
            }
            let finished = core0.lock().unwrap().take();
            match finished {
                Some(Ok(stage)) => {
                    progress.reach(stage, &clock);
                    match stage {
                        Stage::KernelResumed => break,
                        Stage::KernelEntry => {
                            // The monitor went on only once the BPMP halted;
                            // the halt may have come after its last slice.
                            if blocks.flow.cop_status(false, false) != CopStatus::Running {
                                progress.reach(Stage::BpmpHalted, &clock);
                            }
                            if let Err(error) = prepare_sleep(&bus) {
                                stopped = Some(error);
                                break;
                            }
                            suspending = true;
                            run_core0(Step::Suspend);
                        }
                        _ => {}
                    }
                }
                Some(Err(error)) => {
                    stopped = Some(error);
                    break;
                }
                None => {}
            }
            let slice = bpmp.slice(&env, SLICE);
            let pc = bpmp.core().pc();
            // With a dump of the ROM: it has hidden itself and the BPMP
            // runs what it loaded, package1 at power-on and the warmboot
            // firmware (to the same place) after SC7.
            if blocks.sb.irom_hidden_from().is_some() && PACKAGE1LDR.contains(&pc) {
                progress.reach(Stage::BootRomHandoff, &clock);
                if progress.has(Stage::Sc7) {
                    progress.reach(Stage::Warmboot, &clock);
                }
            }
            if NX_BOOTLOADER_STUB.contains(&pc)
                && iram_word(blocks, PK11_HEADER).to_le_bytes() == *b"PK11"
            {
                progress.reach(Stage::NxBootloaderStub, &clock);
            }
            if progress.has(Stage::NxBootloaderStub) && NX_BOOTLOADER_MAIN.contains(&pc) {
                progress.reach(Stage::NxBootloaderMain, &clock);
            }
            if released && !progress.has(Stage::Sc7) && iram_word(blocks, MONITOR_STATE) != 0 {
                progress.reach(Stage::MonitorReady, &clock);
            }
            if progress.has(Stage::Cpu0Released) && !progress.has(Stage::Sc7) {
                for (state, stage) in [
                    (1, Stage::BootConfigLoaded),
                    (2, Stage::DramInitialised),
                    (4, Stage::Package2Loaded),
                ] {
                    if iram_word(blocks, BOOTLOADER_STATE) >= state {
                        progress.reach(stage, &clock);
                    }
                }
            }
            match slice {
                Slice::Ran | Slice::Halted(CopStatus::Running) => {}
                Slice::Paused | Slice::Held => thread::sleep(Duration::from_millis(1)),
                Slice::PoweredDown if suspending => progress.reach(Stage::Sc7, &clock),
                Slice::PoweredDown | Slice::Asleep => {
                    stopped = Some("the SoC entered SC7 before the kernel asked to sleep".into());
                }
                // Without a dump of the ROM the BPMP wakes at the warmboot.
                Slice::Woke => {
                    if bpmp.core().pc() == WARMBOOT_ENTRY {
                        progress.reach(Stage::Warmboot, &clock);
                    }
                }
                Slice::Halted(halt) => {
                    if progress.has(Stage::Package2Loaded) {
                        progress.reach(Stage::BpmpHalted, &clock);
                    }
                    match halt {
                        CopStatus::HaltedUntil(deadline) => {
                            thread::sleep(clock.until(deadline).min(Duration::from_millis(1)))
                        }
                        _ => thread::sleep(Duration::from_millis(1)),
                    }
                }
                Slice::Released { core: 0, entry } if progress.has(Stage::Warmboot) => {
                    if entry != RESUME_ENTRY {
                        stopped = Some(format!("core 0 released at {entry:#x} after SC7"));
                        continue;
                    }
                    progress.reach(Stage::Cpu0Resumed, &clock);
                    run_core0(Step::Resume);
                }
                Slice::Released { core: 0, entry } => {
                    if released {
                        stopped = Some(format!("core 0 released a second time, at {entry:#x}"));
                        continue;
                    }
                    released = true;
                    if entry != MONITOR_ENTRY {
                        stopped = Some(format!("core 0 released at {entry:#x}"));
                        continue;
                    }
                    progress.reach(Stage::Cpu0Released, &clock);
                    run_core0(Step::ColdBoot);
                }
                Slice::Released { core, entry } => {
                    stopped = Some(format!(
                        "core {core} released at {entry:#x}, which only the kernel asks for"
                    ));
                }
                Slice::Fault(fault) => stopped = Some(format!("BPMP: {fault}")),
            }
        }
        stop.store(true, Ordering::SeqCst);
    });
    Outcome {
        progress,
        stop: stopped,
        notes: soc.notes.take(),
        trace: bpmp.trace(),
        pc: bpmp.core().pc(),
    }
}

/// Where the warmboot firmware starts (its header's entry,
/// `warmboot-research` §6).
const WARMBOOT_ENTRY: u32 = 0x4001_0240;

/// Where the warmboot firmware releases core 0 after SC7: the monitor's
/// resume vector in TZRAM, which it leaves in `SECURE_SCRATCH34` for it.
const RESUME_ENTRY: u64 = 0x7C01_2800;

/// The kernel's `CPU_SUSPEND`: the power state its sleep handler passes
/// (SC7, as the monitor requires), and where and with what it asks to
/// resume. The kernel does not run here, so no code of its is at the
/// entry; the monitor only hands it back. The call is made as from EL1h
/// with every interrupt masked, at an address of the kernel's.
const SUSPEND_POWER_STATE: u64 = 0x0201_001B;
const SUSPEND_ENTRY: u64 = 0x8000_1000;
const SUSPEND_CONTEXT: u64 = 0x8000_2000;
const SUSPEND_CALL: u64 = 0x8000_0F00;
const KERNEL_PSTATE: u64 = 0x3C5;

/// What core 0 runs in the monitor next.
#[derive(Clone, Copy)]
enum Step {
    /// From its release by the NX bootloader to the kernel's entry.
    ColdBoot,
    /// The kernel's `CPU_SUSPEND`, until the core powers off.
    Suspend,
    /// From its release by the warmboot firmware back to the kernel.
    Resume,
}

/// Runs `step` on core 0 in the monitor; the stage it reaches.
fn monitor_step(
    step: Step,
    cpu: &mut el3::Core,
    view: &mut View<'_, Lower<'_>>,
    kernel: &KernelImage,
) -> Result<Stage, String> {
    let to_kernel =
        |cpu: &mut el3::Core, view: &mut View<'_, Lower<'_>>, what: &str| match cpu.run(view) {
            el3::Exit::Lower if cpu.spsr() & 0xF == 0b0101 => Ok(()),
            el3::Exit::Lower => Err(format!(
                "{what}: the monitor returns with SPSR {:#x}, not to EL1h",
                cpu.spsr()
            )),
            exit => Err(format!("{what} came to {exit:?}")),
        };
    match step {
        Step::ColdBoot => {
            cpu.reset(view, true)?;
            to_kernel(cpu, view, "the cold boot")?;
            if cpu.elr() != kernel.load_address() {
                return Err(format!(
                    "core 0 enters the kernel at {:#x}, not its first byte",
                    cpu.elr()
                ));
            }
            let mut placed = vec![0; kernel.bytes().len()];
            view.ram.read(kernel.load_address(), &mut placed).unwrap();
            if placed != kernel.bytes() {
                return Err("the kernel package2 holds is not fw_kernel/kernel_normal.elf".into());
            }
            Ok(Stage::KernelEntry)
        }
        Step::Suspend => {
            cpu.x = [0; 31];
            cpu.x[..4].copy_from_slice(&[
                function::CPU_SUSPEND.into(),
                SUSPEND_POWER_STATE,
                SUSPEND_ENTRY,
                SUSPEND_CONTEXT,
            ]);
            let syndrome = el3::Core::smc_syndrome(KERNEL_SMC);
            cpu.take_from_lower(view, syndrome, SUSPEND_CALL + 4, KERNEL_PSTATE);
            match cpu.run(view) {
                el3::Exit::PoweredDown => Ok(Stage::SystemSuspend),
                exit => Err(format!("CPU_SUSPEND came to {exit:?} (X0 {:#x})", cpu.x[0])),
            }
        }
        Step::Resume => {
            // Power-gated in its suspend: a cold reset.
            cpu.reset(view, true)?;
            to_kernel(cpu, view, "the resume")?;
            if (cpu.elr(), cpu.x[0]) != (SUSPEND_ENTRY, SUSPEND_CONTEXT) {
                return Err(format!(
                    "the resume enters the kernel at {:#x} with X0 {:#x}",
                    cpu.elr(),
                    cpu.x[0]
                ));
            }
            Ok(Stage::KernelResumed)
        }
    }
}

/// The SoC as the kernel leaves it for sleep: what the monitor checks
/// ([`SLEEP_REQUIREMENTS`]).
fn prepare_sleep(bus: &Bus) -> Result<(), String> {
    for (register, mask, required, what) in SLEEP_REQUIREMENTS {
        let Access::Done(value) = bus.read(0, register, 4) else {
            return Err(format!("{register:#x} ({what}) cannot be read"));
        };
        let value = value as u32;
        if value & mask != required
            && !matches!(
                bus.write(0, register, 4, (value & !mask | required).into()),
                Access::Done(())
            )
        {
            return Err(format!("{register:#x} ({what}) cannot be set for sleep"));
        }
    }
    Ok(())
}

/// The harness's SC7: the wake comes at once (the console's would be the
/// power key at the PMC; no kernel ran here to arm it), and the boot ROM's
/// warm path is the machine's (the high-level one; with a dump of the ROM
/// the BPMP runs the ROM instead and this is not asked).
struct WakesAtOnce<'a> {
    soc: &'a Soc,
    bus: &'a Bus,
    ram: &'a GuestRam,
    bpmp: &'a Bpmp,
    gic: &'a Gic,
}

impl PowerDomain for WakesAtOnce<'_> {
    fn wake_pending(&self) -> bool {
        true
    }

    fn power_lost(&self) {
        self.soc.enter_sc7();
        self.gic.reset();
    }

    fn warm_boot(&self) -> Result<WarmStart, String> {
        let fuses = self.bpmp.fuses().ok_or("the BPMP has no boot ROM fuses")?;
        warm_start(self.soc, self.bus, self.ram, fuses)
    }
}

/// The furthest stage the chain reaches today: raised as the models get it
/// further, up to [`Stage::KernelResumed`]. The next divergence is the
/// stop the test prints.
const REACHED: Stage = Stage::KernelResumed;

/// Fails unless `outcome` reached every stage up to `floor`, or all of
/// them if it got past it.
fn check(outcome: &Outcome, floor: Stage) {
    let explained = outcome.explain();
    let reached: Vec<Stage> = outcome
        .progress
        .reached
        .lock()
        .unwrap()
        .iter()
        .map(|&(stage, _)| stage)
        .collect();
    let complete = outcome.stop.is_none() && reached.contains(&Stage::KernelResumed);
    let floor = if complete {
        Stage::KernelResumed
    } else {
        floor
    };
    // Every stage up to the floor (the monitor's own state may come before
    // or after the bootloader's first).
    for stage in [
        Stage::BootRomHandoff,
        Stage::NxBootloaderStub,
        Stage::NxBootloaderMain,
        Stage::Cpu0Released,
        Stage::MonitorReady,
        Stage::BootConfigLoaded,
        Stage::DramInitialised,
        Stage::Package2Loaded,
        Stage::BpmpHalted,
        Stage::KernelEntry,
        Stage::SystemSuspend,
        Stage::Sc7,
        Stage::Warmboot,
        Stage::Cpu0Resumed,
        Stage::KernelResumed,
    ] {
        assert!(
            stage > floor || reached.contains(&stage),
            "{stage:?} never reached\n{explained}"
        );
    }
    println!("{explained}");
}

/// The chain on the BPMP, to the kernel's entry, then a sleep and a wake
/// through the monitor's SC7 stub and the warmboot firmware.
#[test]
fn power_on_runs_the_boot_chain_on_the_bpmp_alone() {
    check(&power_on(None), REACHED);
}

/// A dump of the T210 boot ROM, for the run that executes it. NVIDIA's
/// code is not part of this repository: the test runs where the file is.
const BOOT_ROM: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../t210_bootrom.bin");

/// The same chain with the boot ROM itself run on the BPMP from its reset
/// vector: at power-on (BCT, package1) and again at the wake (the saved
/// security engine context, the warmboot firmware).
#[test]
fn power_on_runs_the_boot_rom_itself() {
    let Ok(bytes) = std::fs::read(BOOT_ROM) else {
        eprintln!("{BOOT_ROM} absent: skipped");
        return;
    };
    let rom = RomImage::new(bytes).expect("a dump of the T210 boot ROM");
    check(&power_on(Some(rom)), REACHED);
}
