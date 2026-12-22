//! What Hypervisor.framework makes of a core's registers. A core's state
//! saved from one vCPU and loaded into another is the same state, SIMD
//! registers included (they go through a hand-written call). `CNTFRQ_EL0`
//! is the host's in every guest, and a program changed by
//! `homebrew::counter_frequency` runs on a core as if it were the
//! console's.
//! Hypervisor.framework allows one VM per process, so this is its own test
//! binary, and its tests take turns.

use std::sync::{Mutex, MutexGuard, PoisonError};

use horizon_emu::{
    arm64::{SysReg, exception_class},
    homebrew::counter_frequency::{Reads, patch_nro},
    hvf::{Exit, SAVED_SYS_REGS, Vcpu, VcpuState, Vm},
    memory::GuestRam,
    timer::COUNTER_HZ,
};

/// Held by the test that has the VM, from before it is made until after it
/// is gone.
fn vm_turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn state_round_trips_between_vcpus() {
    let _turn = vm_turn();
    let vm = Vm::new().unwrap();
    let source = Vcpu::new(&vm).unwrap();
    let mut wanted = source.save_state().unwrap();
    for (index, register) in wanted.x.iter_mut().enumerate() {
        *register = 0x1111_0000_0000_0000 | index as u64;
    }
    for (index, register) in wanted.q.iter_mut().enumerate() {
        *register = u128::from_le_bytes(std::array::from_fn(|byte| (index * 16 + byte) as u8));
    }
    wanted.pc = 0x8000_1234;
    wanted.fpcr = 0x0300_0000;
    wanted.fpsr = 0x0800_0000;
    for (register, value) in &mut wanted.sys {
        match SysReg(*register) {
            SysReg::TTBR0_EL1 => *value = 0x8123_4000,
            SysReg::VBAR_EL1 => *value = 0xFFFF_FF80_0008_0000,
            // TPIDRRO_EL0
            register if register == SysReg::new(3, 3, 13, 0, 3) => *value = 0x55_6666_7000,
            _ => {}
        }
    }
    source.load_state(&wanted).unwrap();
    let saved: VcpuState = source.save_state().unwrap();
    assert_eq!(saved, wanted);
    assert_eq!(saved.sys.len(), SAVED_SYS_REGS.len());
    drop(source);

    let target = Vcpu::new(&vm).unwrap();
    target.load_state(&saved).unwrap();
    assert_eq!(target.save_state().unwrap(), wanted);
}

const RAM_BASE: u64 = 0x8000_0000;
const RAM_SIZE: usize = 0x40_0000;
/// Where the program is; the vectors are at the start.
const PROGRAM: u64 = RAM_BASE + 0x4000;

const CNTFRQ_EL0: SysReg = SysReg::new(3, 3, 14, 0, 0);
const CNTKCTL_EL1: SysReg = SysReg::new(3, 0, 14, 1, 0);
/// `CNTKCTL_EL1.EL0PCTEN`: programs may read the counter, as homebrew does.
const EL0PCTEN: u64 = 1 << 0;
const EL0T: u64 = 0;
/// EL1h with D, A, I and F masked.
const EL1H_MASKED: u64 = 0x3C5;

const HVC: u32 = 0xD400_0002;
const SVC: u32 = 0xD400_0001;
/// Class of an `HVC` exit.
const HVC64: u32 = 0x16;
/// Entry of the vector table for synchronous exceptions from EL0.
const VECTOR_SYNC_EL0: u64 = 8;

unsafe extern "C" {
    /// libSystem; the host-side counterpart of the guest's `IC IVAU`.
    fn sys_icache_invalidate(start: *mut std::ffi::c_void, len: usize);
}

fn write_code(ram: &GuestRam, address: u64, code: &[u8]) {
    ram.write(address, code).unwrap();
    let offset = (address - RAM_BASE) as usize;
    // SAFETY: the write just checked the range.
    unsafe { sys_icache_invalidate(ram.host_ptr().add(offset).cast(), code.len()) };
}

/// Runs the guest from `offset` into the program at the exception level of
/// `pstate`, every register all ones, until its `SVC` or `HVC`; what
/// `X0` to `X30` are then.
fn run(vm: &Vm, pstate: u64, offset: usize) -> [u64; 31] {
    let vcpu = Vcpu::new(vm).unwrap();
    vcpu.set_sys_reg(SysReg::SCTLR_EL1, 0x30D0_0800).unwrap();
    vcpu.set_sys_reg(SysReg::VBAR_EL1, RAM_BASE).unwrap();
    vcpu.set_sys_reg(CNTKCTL_EL1, EL0PCTEN).unwrap();
    for index in 0..31 {
        vcpu.set_gpr(index, u64::MAX).unwrap();
    }
    vcpu.set_pstate(pstate).unwrap();
    vcpu.set_pc(PROGRAM + offset as u64).unwrap();
    let Exit::Exception { syndrome, .. } = vcpu.run().unwrap() else {
        panic!("no exception");
    };
    // At EL0 the `SVC` went to the vector, whose `HVC` names its entry.
    let entry = if pstate == EL0T { VECTOR_SYNC_EL0 } else { 0 };
    assert_eq!(
        (exception_class(syndrome), syndrome & 0xFFFF),
        (HVC64, entry),
        "ESR_EL1 {:#x}",
        vcpu.sys_reg(SysReg::ESR_EL1).unwrap()
    );
    std::array::from_fn(|index| vcpu.gpr(index as u8).unwrap())
}

/// A guest reads the host's frequency from `CNTFRQ_EL0`, at EL1 and at EL0
/// alike, and the framework gives no access to the register: the reason
/// `homebrew::counter_frequency` changes programs. Should this ever fail
/// because a guest reads the console's, that is no longer needed. The
/// program it changed reads the console's into each register and leaves the
/// others alone: with loads near the constant, and through veneers from
/// where a load does not reach it.
#[test]
fn a_patched_program_reads_the_consoles_counter_frequency() {
    const TEXT_SIZE: usize = 0x28_0000;
    /// Where reads are and into how many registers from `X0` on: into every
    /// one, and, more than 1 MiB from either end of the text, into more
    /// than the header has veneers for.
    const NEAR: (usize, usize) = (0x80, 31);
    const FAR: (usize, usize) = (0x14_0000, 8);
    let _turn = vm_turn();
    let vm = Vm::new().unwrap();
    let ram = GuestRam::new(RAM_BASE, RAM_SIZE).unwrap();
    // SAFETY: `ram` is a page-aligned mapping that outlives `vm`'s use of
    // it; every vCPU is gone before either is dropped.
    unsafe { vm.map(ram.host_ptr(), ram.base(), ram.size()).unwrap() };
    for entry in 0..16 {
        let code = HVC | entry << 5;
        write_code(
            &ram,
            RAM_BASE + 0x80 * u64::from(entry),
            &code.to_le_bytes(),
        );
    }

    let program = |end: u32| {
        let mut nro = vec![0; TEXT_SIZE];
        let mut put = |at: usize, word: u32| nro[at..at + 4].copy_from_slice(&word.to_le_bytes());
        put(0x10, u32::from_le_bytes(*b"NRO0"));
        put(0x18, TEXT_SIZE as u32);
        put(0x24, TEXT_SIZE as u32);
        for (start, count) in [NEAR, FAR] {
            for register in 0..count {
                put(start + 4 * register, 0xD53B_E000 | register as u32);
            }
            put(start + 4 * count, end);
        }
        nro
    };
    let expected = |count: usize, frequency: u64| -> [u64; 31] {
        std::array::from_fn(|index| if index < count { frequency } else { u64::MAX })
    };

    write_code(&ram, PROGRAM, &program(HVC));
    let host = run(&vm, EL1H_MASKED, NEAR.0)[0];
    println!("CNTFRQ_EL0 reads {host} in a guest");
    assert_ne!(host, COUNTER_HZ);
    let mut nro = program(SVC);
    write_code(&ram, PROGRAM, &nro);
    assert_eq!(run(&vm, EL0T, NEAR.0), expected(NEAR.1, host));
    {
        let vcpu = Vcpu::new(&vm).unwrap();
        assert!(vcpu.sys_reg(CNTFRQ_EL0).is_err());
        assert!(vcpu.set_sys_reg(CNTFRQ_EL0, COUNTER_HZ).is_err());
    }

    let reads = Reads {
        patched: NEAR.1 + FAR.1,
        left: 0,
    };
    assert_eq!(patch_nro(&mut nro), reads);
    write_code(&ram, PROGRAM, &nro);
    for (start, count) in [NEAR, FAR] {
        assert_eq!(run(&vm, EL0T, start), expected(count, COUNTER_HZ));
    }
}
