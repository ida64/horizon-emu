//! The secure monitor's own code at EL3, in a machine powered on from the
//! boot ROM: what its cores see of the system while they run it on the
//! [`crate::el3`] interpreter.
//!
//! A core is in the monitor from its reset (the NX bootloader releasing
//! core 0, the monitor powering another on, the warmboot firmware
//! releasing core 0 after SC7) until the monitor's exception return to
//! the kernel, from each of the kernel's `SMC`s until the return from it,
//! and from each FIQ (a Group 0 interrupt: the security engine's, which
//! ends an asynchronous operation) until the return from its handler.
//! Its accesses are Secure ([`crate::bus::SECURE`]): DRAM directly,
//! everything else on the [`Bus`], the interrupt controller included.
//! What the machine and a test harness provide differently (the kernel's
//! system and SIMD registers, waiting) comes through a [`Context`].
//!
//! The cores share a global exclusive monitor ([`Cluster`]): a
//! load-exclusive marks the 64-byte granule it reads (the Cortex-A57's
//! exclusives reservation granule, TRM "Exclusive monitor"), any write by
//! another core to a marked granule clears that core's mark, and a
//! store-exclusive stores only while its core's mark stands, atomically
//! with the check. Writes the kernel makes on the host cores are not seen:
//! the monitor's exclusives are on its own memory in TZRAM, which the
//! kernel cannot reach. Each core has an event register, which `SEV`
//! sets for all and `WFE` waits for and clears.

use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

use crate::{
    arm64::SysReg,
    boot::{self, CORE_COUNT},
    bus::{self, Access, Bus},
    el3::{BusError, Core, Platform, Wake},
    gic::Gic,
    memory::GuestRam,
    snapshot::{Snapshot, SnapshotError, decode, encode},
    soc::{flow::FlowController, pmc::Pmc, sb::Sb},
};

/// Size of what one exclusive mark covers.
const GRANULE: u64 = 64;

/// What the cores share while they run the monitor.
#[derive(Default)]
pub struct Cluster {
    /// Per core, the granule its exclusive mark covers.
    marks: Mutex<[Option<u64>; CORE_COUNT]>,
    events: [AtomicBool; CORE_COUNT],
}

/// The EL3 side of each core of the CPU cluster between its runs in the
/// monitor, and what they share. Its snapshot is the cores' EL3 state:
/// a snapshot is taken with no core in the monitor (they park on their
/// way into the kernel), so no exclusive mark or event is outstanding.
#[derive(Default)]
pub struct Cores {
    pub cores: [Mutex<Core>; CORE_COUNT],
    pub cluster: Cluster,
}

impl Snapshot for Cores {
    fn save(&self) -> Result<Vec<u8>, SnapshotError> {
        let cores: Vec<Core> = self
            .cores
            .iter()
            .map(|core| core.lock().unwrap().clone())
            .collect();
        encode(&cores)
    }

    fn restore(&self, state: &[u8]) -> Result<(), SnapshotError> {
        let saved: Vec<Core> = decode("EL3 cores", state)?;
        if saved.len() != CORE_COUNT {
            return Err(SnapshotError::Corrupt(format!(
                "EL3 cores: {} saved, {CORE_COUNT} here",
                saved.len()
            )));
        }
        for (core, saved) in self.cores.iter().zip(saved) {
            *core.lock().unwrap() = saved;
        }
        Ok(())
    }
}

/// What a core's world provides beyond memory and devices.
pub trait Context {
    /// The kernel's EL1 and EL0 system registers and the debug registers;
    /// `None`: not modelled.
    fn read_system_register(&mut self, register: SysReg) -> Option<u64>;
    fn write_system_register(&mut self, register: SysReg, value: u64) -> Option<()>;
    fn simd_register(&mut self, index: u8) -> u128;
    fn set_simd_register(&mut self, index: u8, value: u128);
    /// Waits a little: until [`Context::signal`] for this core, or for a
    /// short while.
    fn idle(&mut self);
    /// Ends the [`Context::idle`] of `core`.
    fn signal(&self, core: usize);
    fn stop_requested(&mut self) -> bool;
}

/// One core's view of the system as the monitor runs on it.
pub struct View<'a, C> {
    pub core: usize,
    pub ram: &'a GuestRam,
    pub bus: &'a Bus,
    pub gic: &'a Gic,
    pub sb: &'a Sb,
    /// Which `WFI` powers the core off, and the partitions it takes.
    pub flow: &'a FlowController,
    pub pmc: &'a Pmc,
    pub cluster: &'a Cluster,
    pub context: C,
}

impl<C: Context> View<'_, C> {
    fn is_dram(&self, address: u64, size: u8) -> bool {
        let base = self.ram.base();
        address >= base && address + u64::from(size) <= base + self.ram.size() as u64
    }

    fn access<T>(&self, address: u64, access: Access<T>) -> Result<T, BusError> {
        match access {
            Access::Done(value) => Ok(value),
            Access::Unmapped => Err(BusError::Unmodelled(format!(
                "nothing is mapped at {address:#x}"
            ))),
            Access::Unimplemented(device) => Err(BusError::Unmodelled(format!(
                "{device} does not model {address:#x}"
            ))),
        }
    }

    /// The write itself, with the exclusive marks lock held.
    fn write_locked(&self, address: u64, size: u8, value: u64) -> Result<(), BusError> {
        if self.is_dram(address, size) {
            self.ram
                .write(address, &value.to_le_bytes()[..usize::from(size)])
                .expect("checked to be DRAM");
            return Ok(());
        }
        let done = self
            .bus
            .write(bus::SECURE | self.core, address, size, value);
        self.access(address, done)
    }

    /// Clears the marks of other cores on `address`'s granule.
    fn clear_others(&self, marks: &mut [Option<u64>; CORE_COUNT], address: u64) {
        let granule = address & !(GRANULE - 1);
        for (core, mark) in marks.iter_mut().enumerate() {
            if core != self.core && *mark == Some(granule) {
                *mark = None;
            }
        }
    }
}

impl<C: Context> Platform for View<'_, C> {
    fn read(&mut self, address: u64, size: u8) -> Result<u64, BusError> {
        if self.is_dram(address, size) {
            let mut bytes = [0; 8];
            self.ram
                .read(address, &mut bytes[..usize::from(size)])
                .expect("checked to be DRAM");
            return Ok(u64::from_le_bytes(bytes));
        }
        let read = self.bus.read(bus::SECURE | self.core, address, size);
        self.access(address, read)
    }

    fn write(&mut self, address: u64, size: u8, value: u64) -> Result<(), BusError> {
        let mut marks = self.cluster.marks.lock().unwrap();
        self.clear_others(&mut marks, address);
        self.write_locked(address, size, value)
    }

    fn load_exclusive(&mut self, address: u64, size: u8) -> Result<u64, BusError> {
        let mut marks = self.cluster.marks.lock().unwrap();
        let value = self.read(address, size)?;
        marks[self.core] = Some(address & !(GRANULE - 1));
        Ok(value)
    }

    fn store_exclusive(&mut self, address: u64, size: u8, value: u64) -> Result<bool, BusError> {
        let mut marks = self.cluster.marks.lock().unwrap();
        if marks[self.core].take() != Some(address & !(GRANULE - 1)) {
            return Ok(false);
        }
        self.clear_others(&mut marks, address);
        self.write_locked(address, size, value)?;
        Ok(true)
    }

    fn clear_exclusive(&mut self) {
        self.cluster.marks.lock().unwrap()[self.core] = None;
    }

    fn read_system_register(&mut self, register: SysReg) -> Option<u64> {
        self.context.read_system_register(register)
    }

    fn write_system_register(&mut self, register: SysReg, value: u64) -> Option<()> {
        self.context.write_system_register(register, value)
    }

    fn simd_register(&mut self, index: u8) -> u128 {
        self.context.simd_register(index)
    }

    fn set_simd_register(&mut self, index: u8, value: u128) {
        self.context.set_simd_register(index, value);
    }

    fn wait_for_event(&mut self) -> Wake {
        if self.cluster.events[self.core].swap(false, Ordering::SeqCst) {
            return Wake::Resume;
        }
        if self.context.stop_requested() {
            return Wake::Stop;
        }
        self.context.idle();
        self.cluster.events[self.core].store(false, Ordering::SeqCst);
        Wake::Resume
    }

    fn send_event(&mut self, local: bool) {
        if local {
            self.cluster.events[self.core].store(true, Ordering::SeqCst);
            return;
        }
        for (core, event) in self.cluster.events.iter().enumerate() {
            event.store(true, Ordering::SeqCst);
            self.context.signal(core);
        }
    }

    fn wait_for_interrupt(&mut self) -> Wake {
        if let Some(partitions) = self.flow.cpu_wfi(self.core) {
            self.pmc.power_gate(partitions);
            return Wake::PowerDown;
        }
        while !self.gic.irq_asserted(self.core) && !self.gic.fiq_asserted(self.core) {
            if self.context.stop_requested() {
                return Wake::Stop;
            }
            self.context.idle();
        }
        Wake::Resume
    }

    fn reset_vector(&mut self) -> Result<u64, String> {
        let vector = self.sb.aa64_reset_vector();
        if !vector.aarch64 {
            return Err(format!(
                "the reset vector {:#x} is for AArch32, which is not modelled",
                vector.address
            ));
        }
        Ok(vector.address)
    }

    fn stop_requested(&mut self) -> bool {
        self.context.stop_requested()
    }

    fn mpidr(&mut self) -> u64 {
        boot::mpidr_el1(self.core)
    }
}
