use std::collections::HashMap;

use super::*;

const OSLSR_EL1: SysReg = SysReg::new(2, 0, 1, 1, 4);

/// Physical memory from 0 and the rest of a core's world, for programs
/// run in a test.
struct Board {
    memory: Vec<u8>,
    system: HashMap<u16, u64>,
    simd: [u128; 32],
    exclusive: Option<u64>,
    reset_vector: u64,
}

impl Board {
    fn new(program: &[u32]) -> Self {
        let mut board = Self {
            memory: vec![0; 0x10_0000],
            system: HashMap::new(),
            simd: [0; 32],
            exclusive: None,
            reset_vector: 0,
        };
        board.load(0, program);
        board
    }

    fn load(&mut self, address: u64, words: &[u32]) {
        for (index, word) in words.iter().enumerate() {
            let at = address as usize + index * 4;
            self.memory[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }

    fn write_u64(&mut self, address: u64, value: u64) {
        let address = address as usize;
        self.memory[address..address + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn read_u64(&self, address: u64) -> u64 {
        let address = address as usize;
        u64::from_le_bytes(self.memory[address..address + 8].try_into().unwrap())
    }
}

impl Platform for Board {
    fn read(&mut self, address: u64, size: u8) -> Result<u64, BusError> {
        let start = address as usize;
        let bytes = self
            .memory
            .get(start..start + usize::from(size))
            .ok_or(BusError::Abort)?;
        let mut value = [0; 8];
        value[..bytes.len()].copy_from_slice(bytes);
        Ok(u64::from_le_bytes(value))
    }

    fn write(&mut self, address: u64, size: u8, value: u64) -> Result<(), BusError> {
        let start = address as usize;
        let bytes = self
            .memory
            .get_mut(start..start + usize::from(size))
            .ok_or(BusError::Abort)?;
        bytes.copy_from_slice(&value.to_le_bytes()[..usize::from(size)]);
        if self.exclusive == Some(address) {
            self.exclusive = None;
        }
        Ok(())
    }

    fn load_exclusive(&mut self, address: u64, size: u8) -> Result<u64, BusError> {
        let value = self.read(address, size)?;
        self.exclusive = Some(address);
        Ok(value)
    }

    fn store_exclusive(&mut self, address: u64, size: u8, value: u64) -> Result<bool, BusError> {
        if self.exclusive.take() != Some(address) {
            return Ok(false);
        }
        self.write(address, size, value)?;
        Ok(true)
    }

    fn clear_exclusive(&mut self) {
        self.exclusive = None;
    }

    fn read_system_register(&mut self, register: SysReg) -> Option<u64> {
        Some(self.system.get(&register.0).copied().unwrap_or(0))
    }

    /// `OSLAR_EL1` sets the lock `OSLSR_EL1` shows; the rest is storage.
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

    fn wait_for_event(&mut self) -> Wake {
        Wake::Resume
    }

    fn send_event(&mut self, _local: bool) {}

    fn wait_for_interrupt(&mut self) -> Wake {
        Wake::PowerDown
    }

    fn reset_vector(&mut self) -> Result<u64, String> {
        Ok(self.reset_vector)
    }

    fn stop_requested(&mut self) -> bool {
        false
    }

    fn mpidr(&mut self) -> u64 {
        0x8000_0000
    }
}

/// Runs `program` from address 0 until its `WFI` and returns the core.
fn run(program: &[u32], setup: impl FnOnce(&mut Core, &mut Board)) -> (Core, Board) {
    let mut board = Board::new(program);
    let mut core = Core::new();
    core.reset(&mut board, true).unwrap();
    setup(&mut core, &mut board);
    assert_eq!(core.run(&mut board), Exit::PoweredDown);
    (core, board)
}

const WFI: u32 = 0xD503_207F;

/// Instructions whose results the host's own Arm core gives for the same
/// inputs: each runs in the interpreter and natively, on operands that
/// reach the corner cases (carries, overflows, sign bits, zero).
#[test]
fn integer_instructions_match_the_host_core() {
    use std::arch::asm;

    type Native = fn(u64, u64, u64) -> (u64, u64);
    macro_rules! native {
        ($instruction:literal) => {{
            fn run(x1: u64, x2: u64, x3: u64) -> (u64, u64) {
                let (result, flags): (u64, u64);
                // SAFETY: register-only arithmetic.
                unsafe {
                    asm!(
                        "msr nzcv, {flags_in}",
                        $instruction,
                        "mrs {flags}, nzcv",
                        flags_in = in(reg) x3,
                        flags = out(reg) flags,
                        inout("x0") 0u64 => result,
                        in("x1") x1,
                        in("x2") x2,
                        in("x3") x3,
                    );
                }
                (result, flags)
            }
            run as Native
        }};
    }
    // Each instruction writes X0 from X1, X2 (and X3, also the NZCV it
    // starts with).
    let cases: [(u32, Native, &str); 36] = [
        (0xAB02_0020, native!("adds x0, x1, x2"), "adds x"),
        (0x2B02_0020, native!("adds w0, w1, w2"), "adds w"),
        (0xEB02_0020, native!("subs x0, x1, x2"), "subs x"),
        (0x6B02_0020, native!("subs w0, w1, w2"), "subs w"),
        (0xBA02_0020, native!("adcs x0, x1, x2"), "adcs x"),
        (0x7A02_0020, native!("sbcs w0, w1, w2"), "sbcs w"),
        (0xEB82_2C20, native!("subs x0, x1, x2, asr #11"), "subs asr"),
        (
            0xAB22_C820,
            native!("adds x0, x1, w2, sxtw #2"),
            "adds sxtw",
        ),
        (
            0x2B22_2420,
            native!("adds w0, w1, w2, uxth #1"),
            "adds uxth",
        ),
        (0xEA22_1C20, native!("bics x0, x1, x2, lsl #7"), "bics"),
        (0x6A42_7C20, native!("ands w0, w1, w2, lsr #31"), "ands lsr"),
        (0xCAE2_2820, native!("eon x0, x1, x2, ror #10"), "eon ror"),
        (0x9240_3C20, native!("and x0, x1, #0xffff"), "and imm"),
        (
            0xB201_C3E0,
            native!("mov x0, #0x8080808080808080"),
            "orr imm",
        ),
        (0x7203_0C20, native!("ands w0, w1, #0xe0000001"), "ands imm"),
        (0xF100_0820, native!("subs x0, x1, #2"), "subs imm"),
        (
            0x3150_0420,
            native!("adds w0, w1, #0x401, lsl #12"),
            "adds imm",
        ),
        (0xD344_7C20, native!("ubfx x0, x1, #4, #28"), "ubfx"),
        (0x9344_7C20, native!("sbfx x0, x1, #4, #28"), "sbfx"),
        (0x3317_1C40, native!("bfi w0, w2, #9, #8"), "bfi"),
        (0xB340_1C20, native!("bfxil x0, x1, #0, #8"), "bfxil"),
        (0x93C2_9420, native!("extr x0, x1, x2, #37"), "extr"),
        (0x1382_1420, native!("extr w0, w1, w2, #5"), "extr w"),
        (0x9AC2_0820, native!("udiv x0, x1, x2"), "udiv"),
        (0x1AC2_0C20, native!("sdiv w0, w1, w2"), "sdiv w"),
        (0x9AC2_2820, native!("asr x0, x1, x2"), "asrv"),
        (0x1AC2_2C20, native!("ror w0, w1, w2"), "rorv w"),
        (0xDAC0_1420, native!("cls x0, x1"), "cls"),
        (0x5AC0_1420, native!("cls w0, w1"), "cls w"),
        (0xDAC0_0020, native!("rbit x0, x1"), "rbit"),
        (0x5AC0_0420, native!("rev16 w0, w1"), "rev16 w"),
        (0xDAC0_0820, native!("rev32 x0, x1"), "rev32"),
        (0x9B42_7C20, native!("smulh x0, x1, x2"), "smulh"),
        (0x9BA2_8C20, native!("umsubl x0, w1, w2, x3"), "umsubl"),
        (0xFA42_A824, native!("ccmp x1, #2, #4, ge"), "ccmp"),
        (0xDA82_6420, native!("csneg x0, x1, x2, vs"), "csneg"),
    ];
    let values = [
        0,
        1,
        2,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFFF,
        0x7FFF_FFFF_FFFF_FFFF,
        0x8000_0000_0000_0000,
        u64::MAX,
        0x1234_5678_9ABC_DEF0,
        0xFEDC_BA98_0000_0041,
    ];
    let flags = [0, 0x2000_0000, 0x9000_0000, 0x6000_0000];
    for (encoding, native, name) in cases {
        for &x1 in &values {
            for &x2 in &values {
                for &x3 in &flags {
                    let (core, _) = run(&[encoding, WFI], |core, _| {
                        core.x[1] = x1;
                        core.x[2] = x2;
                        core.x[3] = x3;
                        core.nzcv = x3;
                    });
                    let expected = native(x1, x2, x3);
                    assert_eq!(
                        (core.x[0], core.nzcv),
                        expected,
                        "{name} with {x1:#x}, {x2:#x}, flags {x3:#x}"
                    );
                }
            }
        }
    }
}

#[test]
fn bit_masks_decode_as_the_architecture_says() {
    use super::exec::decode_bit_masks;
    // N=1 immr=0 imms=0b000111: eight ones.
    assert_eq!(decode_bit_masks(1, 7, 0, true, 64).map(|m| m.0), Some(0xFF));
    // 32-bit elements of 0xC0000003 (ones rotated right by 2).
    assert_eq!(
        decode_bit_masks(0, 0b000011, 2, true, 32).map(|m| m.0),
        Some(0xC000_0003)
    );
    // All ones is reserved for logical immediates.
    assert_eq!(decode_bit_masks(1, 0x3F, 0, true, 64), None);
}

/// The monitor's way into a lower EL: `SCR_EL3.NS` and `RW` set, `ERET`
/// to EL1h with the SMC's results in `X0`-`X3`.
#[test]
fn smc_enters_the_lower_el_vector_and_returns_to_el1() {
    // At 0x400 (VBAR 0): MOV X0, #0x55; MRS X1, ESR_EL3; MRS X2, ELR_EL3;
    // MRS X3, SPSR_EL3; ERET.
    let mut board = Board::new(&[]);
    board.load(
        0x400,
        &[
            0xD280_0AA0,
            0xD53E_5201,
            0xD53E_4022,
            0xD53E_4003,
            0xD69F_03E0,
        ],
    );
    let mut core = Core::new();
    core.reset(&mut board, true).unwrap();
    core.regs.vbar = 0;
    core.regs.scr = 1 | 1 << 10;
    core.take_from_lower(&mut board, Core::smc_syndrome(1), 0x8000_1004, 0x3C5);
    // The vector at VBAR 0 is a real vector here; exceptions would not be.
    assert_eq!(core.run(&mut board), Exit::Lower);
    assert_eq!(core.x[0], 0x55);
    assert_eq!(core.x[1], 0x17 << 26 | 1 << 25 | 1);
    assert_eq!((core.x[2], core.x[3]), (0x8000_1004, 0x3C5));
    assert_eq!((core.elr(), core.spsr()), (0x8000_1004, 0x3C5));
}

#[test]
fn eret_to_secure_el1_is_refused() {
    let (mut board, mut core) = (Board::new(&[0xD69F_03E0]), Core::new());
    core.reset(&mut board, true).unwrap();
    core.regs.spsr = 0x3C5;
    let Exit::Fault(fault) = core.run(&mut board) else {
        panic!("ran into the Secure world");
    };
    assert!(fault.what.contains("Secure"), "{fault}");
}

/// A page-table walk, a write to a read-only page taking a data abort to
/// the current-EL vector with the syndrome and fault address, and the
/// handler returning past the store.
#[test]
fn translation_and_permission_faults() {
    const VBAR: u64 = 0x8000;
    // TCR_EL3 T0SZ 25 (39 bits): first level 1. L1 @0x10000 -> L2
    // @0x11000 -> L3 @0x12000; VA 0x4000_0000 -> PA 0x20000 read-only,
    // VA 0x4000_1000 -> PA 0x21000 writable; VA 0 identity-mapped by an
    // L2 block for the code.
    let program = [
        // MOVZ X1, #0x4000, LSL #16; LDR X2, [X1]; STR X2, [X1, #0x1000];
        // STR X2, [X1]; WFI
        0xD2A8_0001,
        0xF940_0022,
        0xF908_0022,
        0xF900_0022,
        WFI,
    ];
    let mut board = Board::new(&program);
    let block = 1 | 1 << 10;
    let page = 3 | 1 << 10;
    board.write_u64(0x10000, 0x11000 | 3);
    board.write_u64(0x10000 + 8, 0x13000 | 3);
    board.write_u64(0x11000, block);
    board.write_u64(0x13000, 0x12000 | 3);
    board.write_u64(0x12000, 0x20000 | page | 1 << 7);
    board.write_u64(0x12000 + 8, 0x21000 | page);
    board.write_u64(0x20000, 0xABCD);
    // The handler at the current-EL SP_ELx synchronous vector: skip the
    // faulting store. MRS X9, ELR_EL3; ADD X9, X9, #4; MSR ELR_EL3, X9;
    // MRS X10, ESR_EL3; MRS X11, FAR_EL3; ERET.
    board.load(
        VBAR + 0x200,
        &[
            0xD53E_4029,
            0x9100_1129,
            0xD51E_4029,
            0xD53E_520A,
            0xD53E_600B,
            0xD69F_03E0,
        ],
    );
    let mut core = Core::new();
    core.reset(&mut board, true).unwrap();
    core.regs.vbar = VBAR;
    core.regs.tcr = 25;
    core.regs.ttbr0 = 0x10000;
    core.regs.sctlr |= 1;
    assert_eq!(core.run(&mut board), Exit::PoweredDown);
    assert_eq!(core.x[2], 0xABCD);
    assert_eq!(board.read_u64(0x21000), 0xABCD);
    // The store to the read-only page did nothing and aborted.
    assert_eq!(board.read_u64(0x20000), 0xABCD);
    assert_eq!(core.x[10] >> 26, 0x25);
    assert_eq!(core.x[10] & 0x7F, 1 << 6 | 0b00_1111);
    assert_eq!(core.x[11], 0x4000_0000);
}

/// The Cortex-A57 start-up the monitor's first instructions do: with the
/// OS lock set from a cold reset, unlock it and request a warm reset
/// through `RMR_EL3`; the `WFI` resets the core to the reset vector, where
/// the now unlocked OS lock lets it through.
#[test]
fn rmr_warm_reset_restarts_at_the_reset_vector() {
    let program = [
        // MRS X0, OSLSR_EL1; TBZ X0, #1, done; MSR OSLAR_EL1, XZR;
        // MOV X0, #3; MSR RMR_EL3, X0; WFI; done: ADD X5, X5, #1; WFI
        0xD530_1180,
        0x3608_00A0,
        0xD510_109F,
        0xD280_0060,
        0xD51E_C040,
        WFI,
        0x9100_04A5,
        WFI,
    ];
    let (core, board) = run(&program, |_, board| {
        // Locked, as after a cold reset.
        board.system.insert(OSLSR_EL1.0, 2);
    });
    assert_eq!(board.system[&OSLSR_EL1.0], 0);
    assert_eq!(core.x[5], 1);
    // RR is clear again after the reset; AA64 stays.
    assert_eq!(core.regs.rmr, 1);
}

/// LDXR/STXR succeed in sequence, and fail once the mark is gone.
#[test]
fn exclusives_fail_after_an_intervening_write() {
    let program = [
        // MOV X1, #0x1000; LDXR X2, [X1]; ADD X2, X2, #1; STXR W3, X2, [X1];
        // LDXR X2, [X1]; STR XZR, [X1]; STXR W4, X2, [X1]; WFI
        0xD282_0001,
        0xC85F_7C22,
        0x9100_0442,
        0xC803_7C22,
        0xC85F_7C22,
        0xF900_003F,
        0xC804_7C22,
        WFI,
    ];
    let (core, board) = run(&program, |_, board| board.write_u64(0x1000, 41));
    assert_eq!((core.x[3], core.x[4]), (0, 1));
    assert_eq!(board.read_u64(0x1000), 0);
}

/// The carry-less multiply the monitor's GHASH relies on.
#[test]
fn pmull_multiplies_polynomials() {
    // PMULL V2.1Q, V0.1D, V1.1D; PMULL2 V3.1Q, V0.2D, V1.2D; WFI
    let (_, board) = run(&[0x0EE1_E002, 0x4EE1_E003, WFI], |_, board| {
        board.simd[0] = 0x3 | 0x8000_0000_0000_0001u128 << 64;
        board.simd[1] = 0x5 | 0x3u128 << 64;
    });
    assert_eq!(board.simd[2], 0xF);
    assert_eq!(
        board.simd[3],
        0x8000_0000_0000_0001u128 ^ 0x8000_0000_0000_0001u128 << 1
    );
}
