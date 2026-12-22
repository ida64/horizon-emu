//! Saving a running machine and building one back from what was saved.
//!
//! A snapshot is a directory:
//!
//! * `state.bin`: [`SavedMachine`], bincode: guest time, each core's
//!   registers, and every part's own state by name.
//! * `ram.bin`: DRAM, one byte of file per byte of DRAM, written sparse:
//!   64 KiB blocks of zeros are left as holes.
//!
//! A machine is restored by building it again from the same boot
//! parameters, kernel, keys and storage images, then loading the saved
//! state over it before it first runs; so what wires the parts together is
//! never saved, only what they hold. A part that cannot save its state
//! makes the snapshot fail rather than leave a half-restored console.

use std::{
    collections::BTreeSet,
    fs::{self, File},
    io,
    os::{fd::AsRawFd, unix::fs::FileExt},
    path::Path,
    sync::atomic::Ordering,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use super::{CORE_COUNT, Machine, Monitor, ParkedCore};
use crate::snapshot::{Snapshot, SnapshotError, decode, encode};

/// Bumped whenever [`SavedMachine`] or any part's saved form changes in a
/// way an older snapshot would not decode into.
const FORMAT_VERSION: u32 = 12;

/// Granule of the sparse RAM file.
const RAM_BLOCK: usize = 64 * 1024;

/// How long the cores get to reach a point where they can be parked.
const PARK_TIMEOUT: Duration = Duration::from_secs(5);

/// How often cores that have not parked yet are kicked again.
const KICK_INTERVAL: Duration = Duration::from_millis(10);

#[derive(Serialize, Deserialize)]
struct SavedMachine {
    version: u32,
    dram_bytes: u64,
    /// Guest time when the machine was paused.
    clock: Duration,
    cores: [Option<ParkedCore>; CORE_COUNT],
    /// Each part's state, by name, in the order they were saved.
    parts: Vec<(String, Vec<u8>)>,
}

/// What [`Machine::save_state`] did.
#[derive(Debug, Clone, Copy)]
pub struct SaveReport {
    /// Guest time at the snapshot.
    pub guest_time: Duration,
    /// Host time the machine stood still.
    pub paused_for: Duration,
    /// Bytes of DRAM written (not zero).
    pub ram_bytes: u64,
}

fn io_error(what: &str, path: &Path, error: io::Error) -> SnapshotError {
    SnapshotError::Io(format!("{what} {}: {error}", path.display()))
}

impl Machine {
    /// Saves the running machine into `dir`, which is created if missing:
    /// stops guest time, parks every core, lets each part finish what it
    /// is doing, writes it all, calls `beside` (for the caller's own files,
    /// such as copies of writable storage images, which have to be taken
    /// while nothing writes them), then lets the machine go on.
    ///
    /// Refused while a core is switched off or the console sleeps: the
    /// state of a core waiting there lives in its host thread, not in
    /// anything a restored machine can be given.
    pub fn save_state(
        &self,
        dir: &Path,
        beside: &mut dyn FnMut(&Path) -> io::Result<()>,
    ) -> Result<SaveReport, SnapshotError> {
        fs::create_dir_all(dir).map_err(|error| io_error("creating", dir, error))?;
        let paused = Instant::now();
        self.clock.pause();
        let result = self.park_cores().and_then(|cores| {
            let ram_bytes = self.write_state(dir, cores)?;
            beside(dir).map_err(|error| io_error("saving beside", dir, error))?;
            Ok(ram_bytes)
        });
        self.release_cores();
        let guest_time = self.clock.now();
        self.clock.resume();
        result.map(|ram_bytes| SaveReport {
            guest_time,
            paused_for: paused.elapsed(),
            ram_bytes,
        })
    }

    /// Loads the state saved in `dir` into this machine, freshly built from
    /// what the saved one was built from and not run yet. Its next
    /// [`Machine::run`] resumes the cores where they were.
    pub fn restore_state(&self, dir: &Path) -> Result<(), SnapshotError> {
        let path = dir.join("state.bin");
        let bytes = fs::read(&path).map_err(|error| io_error("reading", &path, error))?;
        let saved: SavedMachine = decode("machine", &bytes)?;
        if saved.version != FORMAT_VERSION {
            return Err(SnapshotError::Corrupt(format!(
                "format version {} where this build reads {FORMAT_VERSION}",
                saved.version
            )));
        }
        if saved.dram_bytes != self.ram.size() as u64 {
            return Err(SnapshotError::Corrupt(format!(
                "{:#x} bytes of DRAM saved, {:#x} here",
                saved.dram_bytes,
                self.ram.size()
            )));
        }
        if self.restored.lock().unwrap().is_some()
            || self.pause.state.lock().unwrap().threads != [false; CORE_COUNT]
        {
            return Err(SnapshotError::Unsupported(
                "restoring into a machine that has run".into(),
            ));
        }
        let parts = self.parts()?;
        let here: BTreeSet<&str> = parts.iter().map(|(name, _)| name.as_str()).collect();
        let there: BTreeSet<&str> = saved.parts.iter().map(|(name, _)| name.as_str()).collect();
        if here != there || here.len() != parts.len() || there.len() != saved.parts.len() {
            let missing: Vec<_> = there.difference(&here).collect();
            let new: Vec<_> = here.difference(&there).collect();
            return Err(SnapshotError::Corrupt(format!(
                "parts differ: saved but not here {missing:?}, here but not saved {new:?}"
            )));
        }
        self.clock.pause();
        self.clock.set(saved.clock);
        self.read_ram(dir)?;
        for (name, bytes) in &saved.parts {
            let (_, part) = parts
                .iter()
                .find(|(here, _)| here == name)
                .expect("the names were matched above");
            part.restore(bytes)?;
        }
        *self.restored.lock().unwrap() = Some(saved.cores);
        Ok(())
    }

    /// Every part with state of its own, by a name unique in the machine.
    fn parts(&self) -> Result<Vec<(String, &dyn Snapshot)>, SnapshotError> {
        let monitor: &dyn Snapshot = match &self.monitor {
            Monitor::Emulated(secmon) => secmon,
            Monitor::Firmware { cores, .. } => cores,
        };
        // The interrupt controller first: a restore goes in the same order,
        // and a part may drive its line on the restored controller.
        let mut parts: Vec<(String, &dyn Snapshot)> = vec![
            ("gic".into(), &*self.gic),
            ("timers".into(), &self.timers),
            ("secure monitor".into(), monitor),
        ];
        for (core, pmu) in self.pmus.iter().enumerate() {
            parts.push((format!("pmu{core}"), pmu));
        }
        if let Some(bpmp) = &self.bpmp {
            parts.push(("bpmp".into(), bpmp));
            // The kernel the cold boot took from package2, once it has.
            parts.push(("kernel".into(), &self.image));
        }
        for (name, device) in self.bus.devices() {
            let Some(part) = device.snapshot() else {
                return Err(SnapshotError::Unsupported(format!("device {name}")));
            };
            parts.push((name, part));
        }
        parts.extend(
            self.soc
                .snapshot_parts()
                .into_iter()
                .map(|(name, part)| (name.to_string(), part)),
        );
        Ok(parts)
    }

    /// Asks every core with a thread to park and waits until they have.
    fn park_cores(&self) -> Result<[Option<ParkedCore>; CORE_COUNT], SnapshotError> {
        let mut state = self.pause.state.lock().unwrap();
        if self.pause.requested() {
            return Err(SnapshotError::Unsupported(
                "a snapshot is being taken already".into(),
            ));
        }
        // A machine powered on may have only its BPMP running (before core
        // 0 is released, or in SC7), whose state its part saves.
        if state.threads == [false; CORE_COUNT] && self.bpmp.is_none() {
            return Err(SnapshotError::Unsupported(
                "a machine that is not running".into(),
            ));
        }
        self.pause.requested.store(true, Ordering::SeqCst);
        let deadline = Instant::now() + PARK_TIMEOUT;
        loop {
            let threads = state.threads;
            let waiting: Vec<usize> = (0..CORE_COUNT)
                .filter(|&core| threads[core] && state.parked[core].is_none())
                .collect();
            if waiting.is_empty() {
                break;
            }
            if Instant::now() >= deadline {
                return Err(SnapshotError::Unsupported(format!(
                    "cores {waiting:?} did not reach a point to park at within {PARK_TIMEOUT:?}"
                )));
            }
            drop(state);
            // Wakes a core out of WFI and out of the guest; one that was
            // about to enter it is kicked again on the next round.
            waiting.iter().for_each(|&core| self.signals.notify(core));
            state = self.pause.state.lock().unwrap();
            state = self
                .pause
                .changed
                .wait_timeout(state, KICK_INTERVAL)
                .unwrap()
                .0;
        }
        for (core, parked) in state.parked.iter().enumerate() {
            match parked {
                Some(ParkedCore::Off) => {
                    return Err(SnapshotError::Unsupported(format!(
                        "core {core} switched off"
                    )));
                }
                Some(ParkedCore::Asleep) => {
                    return Err(SnapshotError::Unsupported("the console asleep".into()));
                }
                _ => {}
            }
        }
        Ok(state.parked.clone())
    }

    fn release_cores(&self) {
        let _state = self.pause.state.lock().unwrap();
        self.pause.requested.store(false, Ordering::SeqCst);
        self.pause.changed.notify_all();
    }

    /// Lets the parts settle, then writes `state.bin` and `ram.bin`; the
    /// bytes of DRAM written.
    fn write_state(
        &self,
        dir: &Path,
        cores: [Option<ParkedCore>; CORE_COUNT],
    ) -> Result<u64, SnapshotError> {
        // Settling may write DRAM (the GPU writes back what it rendered),
        // so DRAM is saved after every part has.
        let saved = SavedMachine {
            version: FORMAT_VERSION,
            dram_bytes: self.ram.size() as u64,
            clock: self.clock.now(),
            cores,
            parts: save_parts(&self.parts()?)?,
        };
        let path = dir.join("state.bin");
        fs::write(&path, encode(&saved)?).map_err(|error| io_error("writing", &path, error))?;
        self.write_ram(dir)
    }

    fn write_ram(&self, dir: &Path) -> Result<u64, SnapshotError> {
        let path = dir.join("ram.bin");
        let failed = |error| io_error("writing", &path, error);
        // A new file, so that blocks of zeros are holes.
        let _ = fs::remove_file(&path);
        let file = File::create(&path).map_err(failed)?;
        file.set_len(self.ram.size() as u64).map_err(failed)?;
        // SAFETY: the mapping lives as long as `self.ram`; every core is
        // parked and every part has settled, so nothing writes it now.
        let ram = unsafe { std::slice::from_raw_parts(self.ram.host_ptr(), self.ram.size()) };
        let mut written = 0;
        let mut run: Option<usize> = None;
        for (index, block) in ram.chunks(RAM_BLOCK).enumerate() {
            let offset = index * RAM_BLOCK;
            let zero = block.iter().all(|&byte| byte == 0);
            match (run, zero) {
                (None, false) => run = Some(offset),
                (Some(start), true) => {
                    file.write_all_at(&ram[start..offset], start as u64)
                        .map_err(failed)?;
                    written += (offset - start) as u64;
                    run = None;
                }
                _ => {}
            }
        }
        if let Some(start) = run {
            file.write_all_at(&ram[start..], start as u64)
                .map_err(failed)?;
            written += (ram.len() - start) as u64;
        }
        Ok(written)
    }

    /// Fills DRAM from `ram.bin`, reading only the parts of the file that
    /// hold data; the rest of DRAM becomes zero.
    fn read_ram(&self, dir: &Path) -> Result<(), SnapshotError> {
        let path = dir.join("ram.bin");
        let failed = |error| io_error("reading", &path, error);
        let file = File::open(&path).map_err(failed)?;
        let size = self.ram.size();
        if file.metadata().map_err(failed)?.len() != size as u64 {
            return Err(SnapshotError::Corrupt(format!(
                "{} is not {size:#x} bytes",
                path.display()
            )));
        }
        // SAFETY: as in `write_ram`; no core has run yet.
        let ram = unsafe { std::slice::from_raw_parts_mut(self.ram.host_ptr(), size) };
        // Only the kernel image is in DRAM of a machine just built (zeroing
        // all of DRAM would make every page of it resident); the saved
        // machine may hold zeros there. A machine powered on has nothing
        // there yet.
        if self.bpmp.is_none()
            && let Some(kernel) = self.image.get()
        {
            let image = (kernel.load_address() - self.ram.base()) as usize;
            ram[image..image + kernel.bytes().len()].fill(0);
        }
        let fd = file.as_raw_fd();
        let mut offset = 0i64;
        while (offset as usize) < size {
            // SAFETY: plain system calls on an open descriptor.
            let data = unsafe { libc::lseek(fd, offset, libc::SEEK_DATA) };
            if data < 0 {
                let error = io::Error::last_os_error();
                // ENXIO: no data at or after `offset`.
                if error.raw_os_error() == Some(libc::ENXIO) {
                    break;
                }
                return Err(failed(error));
            }
            // SAFETY: as above.
            let hole = unsafe { libc::lseek(fd, data, libc::SEEK_HOLE) };
            if hole < 0 {
                return Err(failed(io::Error::last_os_error()));
            }
            let (start, end) = (data as usize, (hole as usize).min(size));
            file.read_exact_at(&mut ram[start..end], start as u64)
                .map_err(failed)?;
            offset = hole;
        }
        Ok(())
    }
}

/// Lets `parts` settle, then saves each, in order.
///
/// With the cores parked and guest time standing still no part begins
/// anything, so what a part does on its own is over for good once it was
/// asked to finish it. What it hands to another part meanwhile is not, if
/// that one was asked first: a host1x channel's run goes on to its DMAPUT
/// or an unmet wait and queues pictures and increments at NVENC, whose
/// thread guest time does not stop. NVENC hands nothing on: its increments
/// may meet the wait of a channel, which goes on only when time does. So
/// the second round finishes all that the first left, whatever the order
/// of the parts, and nothing moves after it.
fn save_parts(parts: &[(String, &dyn Snapshot)]) -> Result<Vec<(String, Vec<u8>)>, SnapshotError> {
    for _ in 0..2 {
        for (_, part) in parts {
            part.quiesce()?;
        }
    }
    parts
        .iter()
        .map(|(name, part)| Ok((name.clone(), part.save()?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{Arc, Condvar, Mutex, mpsc},
        thread,
    };

    use super::*;
    use crate::{
        boot::{BootParams, DRAM_BASE},
        bus::{Access, Bus, MmioDevice},
        clock::GuestClock,
        gic::Gic,
        memory::GuestRam,
        soc::{
            Soc, Start, host1x, host1x::Syncpoints, host1x_channel::Channel, mc, mc::DeviceMemory,
            nvenc,
        },
    };

    /// nvservices' syncpoint interrupt.
    const SYNCPOINT_INTID: u32 = 97;
    /// The first host1x channel's registers.
    const CHANNEL: u64 = 0x5000_0000;
    /// Device address 0 maps here for host1x (one 4 MiB SMMU section).
    const WINDOW: u64 = DRAM_BASE + 0x40_0000;
    const RING: u32 = 0x1000;

    /// `SETCLASS class` with no methods.
    fn setclass(class: u32) -> u32 {
        class << 6
    }

    /// The SoC, its bus and the interrupt controller as `Machine::new`
    /// wires them, without the VM a machine needs; the kernel has enabled
    /// the syncpoint interrupt towards core 0.
    struct Bench {
        gic: Arc<Gic>,
        ram: Arc<GuestRam>,
        clock: Arc<GuestClock>,
        bus: Bus,
        soc: Soc,
    }

    impl Bench {
        fn new() -> Self {
            let params = BootParams::default();
            let gic = Arc::new(Gic::new(CORE_COUNT, Box::new(|_| {})));
            let ram = Arc::new(GuestRam::new(DRAM_BASE, params.dram.bytes() as usize).unwrap());
            let clock = Arc::new(GuestClock::new());
            let mut bus = Bus::default();
            let soc = Soc::new(
                &params,
                &gic,
                &ram,
                &clock,
                None,
                None,
                None,
                Start::Kernel,
                &mut bus,
            )
            .unwrap();
            // Distributor on, the interrupt enabled and routed to core 0,
            // whose interface takes every priority.
            let intid = u64::from(SYNCPOINT_INTID);
            for (offset, size, value) in [
                (0x000, 4, 1),
                (0x100 + intid / 32 * 4, 4, 1 << (intid % 32)),
                (0x800 + intid, 1, 1),
            ] {
                gic.distributor_write(0, offset, size, value).unwrap();
            }
            for (offset, value) in [(0, 1), (4, 0xFF)] {
                gic.cpu_interface_write(0, offset, 4, value).unwrap();
            }
            for (register, value) in [
                (0x1C, 1),
                (0x20, 0xE008_0000),
                (mc::SMMU_HOST1X_ASID, 0x8000_0001),
            ] {
                soc.mc.write(0, register, 4, value).unwrap();
            }
            ram.write(DRAM_BASE, &0xC008_0400u32.to_le_bytes()).unwrap();
            Self {
                gic,
                ram,
                clock,
                bus,
                soc,
            }
        }

        /// The parts as `Machine::parts` lists them, as far as they are
        /// here.
        fn parts(&self) -> Vec<(String, &dyn Snapshot)> {
            let mut parts: Vec<(String, &dyn Snapshot)> = vec![("gic".into(), &*self.gic)];
            parts.extend(
                self.bus
                    .devices()
                    .map(|(name, device)| (name, device.snapshot().unwrap())),
            );
            parts.extend(
                self.soc
                    .snapshot_parts()
                    .into_iter()
                    .map(|(name, part)| (name.into(), part)),
            );
            parts
        }

        fn write(&self, address: u64, value: u32) {
            let done = self.bus.write(0, address, 4, value.into());
            assert_eq!(done, Access::Done(()), "{address:#x}");
        }

        /// Register `offset` of the host1x sync block.
        fn sync(&self, offset: u64, value: u32) {
            self.write(host1x::SYNC_BASE + offset, value);
        }

        fn syncpoint(&self, index: u64) -> u32 {
            match self.bus.read(0, host1x::SYNC_BASE + 0xF80 + index * 4, 4) {
                Access::Done(value) => value as u32,
                other => panic!("syncpoint {index}: {other:?}"),
            }
        }

        /// Puts `words` in a ring and has the channel whose registers
        /// `write` reaches run them.
        fn submit(&self, words: &[u32], write: impl Fn(u64, u32)) {
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            self.ram.write(WINDOW + u64::from(RING), &bytes).unwrap();
            let end = RING + bytes.len() as u32;
            for (register, value) in [
                (0x14, RING),
                (0x20, end + 4),
                (0x18, RING),
                (0x24, 7),
                (0x24, 0),
                (0x18, end),
            ] {
                write(register, value);
            }
        }
    }

    /// Whether core 0 has an interrupt to take from the interrupt
    /// controller as saved.
    fn interrupted(saved: &[(String, Vec<u8>)]) -> bool {
        let gic = Gic::new(CORE_COUNT, Box::new(|_| {}));
        let (_, state) = saved.iter().find(|(name, _)| name == "gic").unwrap();
        gic.restore(state).unwrap();
        gic.irq_asserted(0)
    }

    /// A channel feeds NVENC increments that wait for its operations while
    /// the snapshot is taken, and nvservices waits for the last of them:
    /// the restored machine has all of them counted and the interrupt
    /// that says so.
    #[test]
    fn a_restored_machine_has_the_interrupt_of_work_under_way_when_it_was_saved() {
        const GO: u64 = 20;
        const DONE: u64 = 21;
        const INCREMENTS: u32 = 0xFFFF;
        let saved = Bench::new();
        // DONE's threshold interrupt, enabled towards CPU0.
        saved.sync(0x1380 + DONE * 4, INCREMENTS);
        saved.sync(0xF20, 1 << DONE);
        // Wait for GO, then the increments (THI word 0, condition 1).
        let mut words = vec![setclass(1) | 8 << 16 | 1, (GO as u32) << 24 | 1];
        words.extend([setclass(nvenc::CLASS), 2 << 28 | INCREMENTS]);
        words.extend((0..INCREMENTS).map(|_| 1 << 8 | DONE as u32));
        saved.submit(&words, |register, value| {
            saved.write(CHANNEL + register, value)
        });
        // The channel goes on from the wait on a thread of its own.
        saved.sync(0xF60, 1 << GO);
        let submitted = Instant::now();
        while saved.syncpoint(DONE) == 0 {
            assert!(submitted.elapsed() < Duration::from_secs(10), "never ran");
            thread::yield_now();
        }
        saved.clock.pause();
        let state = save_parts(&saved.parts()).unwrap();
        assert!(
            interrupted(&state),
            "the interrupt controller was saved before the work was done"
        );

        let restored = Bench::new();
        restored.clock.pause();
        restored.clock.set(saved.clock.now());
        for ((name, part), (from, bytes)) in restored.parts().iter().zip(&state) {
            assert_eq!(name, from);
            part.restore(bytes).unwrap();
        }
        assert_eq!(restored.syncpoint(DONE), INCREMENTS);
        assert!(restored.gic.irq_asserted(0));
        // Acknowledged, the line falls: the two agree about it.
        restored.sync(0xE80, 1 << DONE);
        assert!(!restored.gic.irq_asserted(0));
    }

    /// An engine whose operation is done on a thread of its own, however
    /// guest time stands, and counts a syncpoint then.
    struct SlowEngine {
        syncpoints: Arc<Syncpoints>,
        pending: Mutex<usize>,
        done: Condvar,
    }

    impl SlowEngine {
        const TAKES: Duration = Duration::from_millis(50);

        fn start(self: &Arc<Self>, syncpoint: usize) {
            *self.pending.lock().unwrap() += 1;
            let engine = Arc::clone(self);
            thread::spawn(move || {
                thread::sleep(Self::TAKES);
                engine.syncpoints.add(syncpoint, 1);
                *engine.pending.lock().unwrap() -= 1;
                engine.done.notify_all();
            });
        }
    }

    impl Snapshot for SlowEngine {
        fn quiesce(&self) -> Result<(), SnapshotError> {
            let pending = self.pending.lock().unwrap();
            drop(self.done.wait_while(pending, |pending| *pending > 0));
            Ok(())
        }

        fn save(&self) -> Result<Vec<u8>, SnapshotError> {
            Ok(Vec::new())
        }

        fn restore(&self, _state: &[u8]) -> Result<(), SnapshotError> {
            Ok(())
        }
    }

    /// A channel in the middle of a run hands its engine an operation as
    /// the run ends, after the engine, listed before the channel, was asked
    /// to finish what it had.
    #[test]
    fn what_a_part_hands_to_one_listed_before_it_is_finished_before_anything_is_saved() {
        const DONE: usize = 9;
        let bench = Bench::new();
        let gic = Arc::clone(&bench.gic);
        let syncpoints = Arc::new(Syncpoints::new(Box::new(move |level| {
            gic.set_line(0, SYNCPOINT_INTID, level)
        })));
        let host1x = host1x::Host1xSync::new(Arc::clone(&syncpoints), Vec::new(), Vec::new());
        for (register, value) in [(0x1380 + DONE as u64 * 4, 1), (0xF20, 1 << DONE)] {
            host1x.write(0, register, 4, value).unwrap();
        }
        let engine = Arc::new(SlowEngine {
            syncpoints: Arc::clone(&syncpoints),
            pending: Mutex::new(0),
            done: Condvar::new(),
        });
        let (entered, running) = mpsc::channel();
        let run = Arc::clone(&engine);
        let channel = Channel::new(
            DeviceMemory::new(&bench.soc.mc, &bench.ram, mc::SMMU_HOST1X_ASID),
            syncpoints,
            Arc::clone(&bench.clock),
            // Method 0 holds the run up, method 1 starts the operation.
            Arc::new(move |_, offset, value| {
                match offset {
                    0 => {
                        entered.send(()).unwrap();
                        thread::sleep(SlowEngine::TAKES);
                    }
                    _ => run.start(value as usize),
                }
                Some(())
            }),
            Arc::default(),
        );
        let words = [setclass(nvenc::CLASS), 1 << 28 | 2, 0, DONE as u32];
        thread::scope(|scope| {
            scope.spawn(|| {
                bench.submit(&words, |register, value| {
                    channel.write(0, register, 4, value.into()).unwrap()
                })
            });
            running.recv_timeout(Duration::from_secs(10)).unwrap();
            bench.clock.pause();
            let parts: [(String, &dyn Snapshot); 4] = [
                ("gic".into(), &*bench.gic),
                ("engine".into(), &*engine),
                ("channel".into(), &channel),
                ("host1x".into(), &host1x),
            ];
            assert!(interrupted(&save_parts(&parts).unwrap()));
        });
    }
}
