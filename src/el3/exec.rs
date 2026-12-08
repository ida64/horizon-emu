//! Decoding and executing A64 instructions (Arm ARM C4, "A64 Instruction
//! Set Encoding"; the semantics of each as its pseudocode in C6 has it).

use super::mmu::{Access, EXTERNAL_ABORT};
use super::{BusError, Core, Exit, Platform, Stop, Wake, ec, reg};
use crate::arm64::SysReg;

/// Where execution goes after an instruction.
pub(super) enum Next {
    Sequential,
    Jump(u64),
    /// The instruction set the PC itself.
    Set,
}

pub(super) type Step = Result<Next, Stop>;

/// `len` bits of `i` from `shift`.
pub(super) fn bits(i: u32, shift: u32, len: u32) -> u32 {
    i >> shift & ((1 << len) - 1)
}

/// `len` bits of `i` from `shift`, sign-extended.
pub(super) fn signed(i: u32, shift: u32, len: u32) -> i64 {
    i64::from((i << (32 - shift - len)) as i32 >> (32 - len))
}

fn mask(sf: bool) -> u64 {
    if sf { u64::MAX } else { 0xFFFF_FFFF }
}

fn width(sf: bool) -> u32 {
    if sf { 64 } else { 32 }
}

/// `value` sign-extended from its low `bits` bits.
fn sign_extend(value: u64, bits: u32) -> u64 {
    if bits >= 64 {
        value
    } else {
        ((value << (64 - bits)) as i64 >> (64 - bits)) as u64
    }
}

fn ones(count: u32) -> u64 {
    if count >= 64 {
        u64::MAX
    } else {
        (1 << count) - 1
    }
}

fn rotate_right(value: u64, amount: u32, width: u32) -> u64 {
    let amount = amount % width;
    if amount == 0 {
        return value & ones(width);
    }
    (value >> amount | value << (width - amount)) & ones(width)
}

/// `AddWithCarry`: the result and `NZCV` as bits 31:28.
fn add_with_carry(x: u64, y: u64, carry: bool, sf: bool) -> (u64, u64) {
    let width = width(sf);
    let (x, y) = (x & mask(sf), y & mask(sf));
    let unsigned = u128::from(x) + u128::from(y) + u128::from(carry);
    let result = unsigned as u64 & mask(sf);
    let signed_sum = i128::from(sign_extend(x, width) as i64)
        + i128::from(sign_extend(y, width) as i64)
        + i128::from(carry);
    let n = result >> (width - 1) & 1;
    let z = u64::from(result == 0);
    let c = u64::from(unsigned != u128::from(result));
    let v = u64::from(signed_sum != i128::from(sign_extend(result, width) as i64));
    (result, n << 31 | z << 30 | c << 29 | v << 28)
}

/// `NZCV` of a logical result.
fn logical_flags(result: u64, sf: bool) -> u64 {
    let n = result >> (width(sf) - 1) & 1;
    let z = u64::from(result & mask(sf) == 0);
    n << 31 | z << 30
}

/// `DecodeBitMasks`: `(wmask, tmask)`, or `None` for a reserved value.
pub(super) fn decode_bit_masks(
    n: u32,
    imms: u32,
    immr: u32,
    immediate: bool,
    width: u32,
) -> Option<(u64, u64)> {
    let combined = n << 6 | (!imms & 0x3F);
    if combined == 0 {
        return None;
    }
    let length = 31 - combined.leading_zeros();
    if length < 1 {
        return None;
    }
    let levels = (1u32 << length) - 1;
    if immediate && imms & levels == levels {
        return None;
    }
    let (s, r) = (imms & levels, immr & levels);
    let diff = s.wrapping_sub(r) & levels;
    let esize = 1u32 << length;
    if esize > width {
        return None;
    }
    let welem = ones(s + 1);
    let telem = ones(diff + 1);
    let replicate = |element: u64| {
        let mut value = 0u64;
        let mut at = 0;
        while at < width {
            value |= element << at;
            at += esize;
        }
        value & ones(width)
    };
    Some((replicate(rotate_right(welem, r, esize)), replicate(telem)))
}

/// `ShiftReg`.
fn shift(value: u64, kind: u32, amount: u32, sf: bool) -> u64 {
    let width = width(sf);
    let value = value & mask(sf);
    match kind {
        0 => value << amount & mask(sf),
        1 => value >> amount,
        2 => ((sign_extend(value, width) as i64) >> amount) as u64 & mask(sf),
        _ => rotate_right(value, amount, width),
    }
}

/// `ExtendReg`.
fn extend(value: u64, option: u32, amount: u32) -> u64 {
    let extended = match option {
        0 => value & 0xFF,
        1 => value & 0xFFFF,
        2 => value & 0xFFFF_FFFF,
        3 => value,
        4 => sign_extend(value, 8),
        5 => sign_extend(value, 16),
        6 => sign_extend(value, 32),
        _ => value,
    };
    extended << amount
}

impl Core {
    pub(super) fn step(&mut self, p: &mut impl Platform) -> Result<(), Stop> {
        if self.pc & 3 != 0 {
            return Err(self.take(p, ec::PC_ALIGNMENT, 0, Some(self.pc)));
        }
        let pa = self.translate(p, self.pc, Access::Fetch)?;
        let instruction = match p.fetch(pa) {
            Ok(instruction) => instruction,
            Err(BusError::Abort) => {
                return Err(self.abort(p, self.pc, Access::Fetch, EXTERNAL_ABORT));
            }
            Err(BusError::Unmodelled(what)) => {
                return Err(self.fault(format!("instruction fetch at {pa:#x}: {what}")));
            }
        };
        match self.execute(p, instruction)? {
            Next::Sequential => self.pc = self.pc.wrapping_add(4),
            Next::Jump(target) => self.pc = target,
            Next::Set => {}
        }
        Ok(())
    }

    fn execute(&mut self, p: &mut impl Platform, i: u32) -> Step {
        match bits(i, 25, 4) {
            0b1000 | 0b1001 => self.data_immediate(i),
            0b1010 | 0b1011 => self.branch_system(p, i),
            0b0100 | 0b0110 | 0b1100 | 0b1110 => self.load_store(p, i),
            0b0101 | 0b1101 => self.data_register(i),
            0b0111 | 0b1111 => self.simd(p, i),
            _ => Err(self.undefined(i)),
        }
    }

    pub(super) fn undefined(&self, i: u32) -> Stop {
        self.fault(format!("instruction {i:#010x} is not modelled"))
    }

    /// `X[n]`, 31 reading zero.
    pub(super) fn xr(&self, n: u32) -> u64 {
        if n == 31 { 0 } else { self.x[n as usize] }
    }

    /// Writes `X[n]` (`W[n]` zero-extended when `sf` is clear); 31 is
    /// the zero register.
    pub(super) fn set_x(&mut self, n: u32, value: u64, sf: bool) {
        if n != 31 {
            self.x[n as usize] = value & mask(sf);
        }
    }

    fn sp(&self) -> u64 {
        if self.spsel { self.sp_el3 } else { self.sp_el0 }
    }

    /// `X[n]` with 31 the stack pointer.
    pub(super) fn xs(&self, n: u32) -> u64 {
        if n == 31 {
            self.sp()
        } else {
            self.x[n as usize]
        }
    }

    pub(super) fn set_xs(&mut self, n: u32, value: u64, sf: bool) {
        let value = value & mask(sf);
        match (n, self.spsel) {
            (31, true) => self.sp_el3 = value,
            (31, false) => self.sp_el0 = value,
            _ => self.x[n as usize] = value,
        }
    }

    fn condition_holds(&self, condition: u32) -> bool {
        let flag = |bit: u32| self.nzcv >> bit & 1 != 0;
        let (n, z, c, v) = (flag(31), flag(30), flag(29), flag(28));
        let result = match condition >> 1 {
            0 => z,
            1 => c,
            2 => n,
            3 => v,
            4 => c && !z,
            5 => n == v,
            6 => n == v && !z,
            _ => true,
        };
        if condition & 1 != 0 && condition != 0xF {
            !result
        } else {
            result
        }
    }

    // Data processing, immediate.

    fn data_immediate(&mut self, i: u32) -> Step {
        let sf = bits(i, 31, 1) != 0;
        let (rd, rn) = (bits(i, 0, 5), bits(i, 5, 5));
        match bits(i, 23, 3) {
            0b000 | 0b001 => {
                let immediate = signed(i, 5, 19) << 2 | i64::from(bits(i, 29, 2));
                let value = if bits(i, 31, 1) == 0 {
                    self.pc.wrapping_add_signed(immediate)
                } else {
                    (self.pc & !0xFFF).wrapping_add_signed(immediate << 12)
                };
                self.set_x(rd, value, true);
            }
            0b010 => {
                let immediate = u64::from(bits(i, 10, 12)) << (12 * bits(i, 22, 1));
                let (subtract, set_flags) = (bits(i, 30, 1) != 0, bits(i, 29, 1) != 0);
                let x = self.xs(rn);
                let (result, nzcv) = if subtract {
                    add_with_carry(x, !immediate, true, sf)
                } else {
                    add_with_carry(x, immediate, false, sf)
                };
                if set_flags {
                    self.nzcv = nzcv;
                    self.set_x(rd, result, sf);
                } else {
                    self.set_xs(rd, result, sf);
                }
            }
            0b100 => {
                let n = bits(i, 22, 1);
                if !sf && n != 0 {
                    return Err(self.undefined(i));
                }
                let Some((immediate, _)) =
                    decode_bit_masks(n, bits(i, 10, 6), bits(i, 16, 6), true, width(sf))
                else {
                    return Err(self.undefined(i));
                };
                let x = self.xr(rn);
                match bits(i, 29, 2) {
                    0 => self.set_xs(rd, x & immediate, sf),
                    1 => self.set_xs(rd, x | immediate, sf),
                    2 => self.set_xs(rd, x ^ immediate, sf),
                    _ => {
                        let result = x & immediate & mask(sf);
                        self.nzcv = logical_flags(result, sf);
                        self.set_x(rd, result, sf);
                    }
                }
            }
            0b101 => {
                let hw = bits(i, 21, 2);
                if !sf && hw > 1 {
                    return Err(self.undefined(i));
                }
                let position = hw * 16;
                let immediate = u64::from(bits(i, 5, 16)) << position;
                let value = match bits(i, 29, 2) {
                    0 => !immediate,
                    2 => immediate,
                    3 => self.xr(rd) & !(0xFFFF << position) | immediate,
                    _ => return Err(self.undefined(i)),
                };
                self.set_x(rd, value, sf);
            }
            0b110 => {
                let n = bits(i, 22, 1);
                if n != u32::from(sf) {
                    return Err(self.undefined(i));
                }
                let (immr, imms) = (bits(i, 16, 6), bits(i, 10, 6));
                let Some((wmask, tmask)) = decode_bit_masks(n, imms, immr, false, width(sf)) else {
                    return Err(self.undefined(i));
                };
                let (in_zero, extend) = match bits(i, 29, 2) {
                    0 => (true, true),
                    1 => (false, false),
                    2 => (true, false),
                    _ => return Err(self.undefined(i)),
                };
                let destination = if in_zero { 0 } else { self.xr(rd) };
                let source = self.xr(rn) & mask(sf);
                let bottom = destination & !wmask | rotate_right(source, immr, width(sf)) & wmask;
                let top = if extend {
                    if source >> imms & 1 != 0 { mask(sf) } else { 0 }
                } else {
                    destination
                };
                self.set_x(rd, top & !tmask | bottom & tmask, sf);
            }
            0b111 => {
                if bits(i, 29, 2) != 0 || bits(i, 21, 1) != 0 || bits(i, 22, 1) != u32::from(sf) {
                    return Err(self.undefined(i));
                }
                let lsb = bits(i, 10, 6);
                if !sf && lsb > 31 {
                    return Err(self.undefined(i));
                }
                let (high, low) = (self.xr(rn) & mask(sf), self.xr(bits(i, 16, 5)) & mask(sf));
                let value = if lsb == 0 {
                    low
                } else {
                    low >> lsb | high << (width(sf) - lsb)
                };
                self.set_x(rd, value, sf);
            }
            _ => return Err(self.undefined(i)),
        }
        Ok(Next::Sequential)
    }

    // Branches, exception generation and system instructions.

    fn branch_system(&mut self, p: &mut impl Platform, i: u32) -> Step {
        if i & 0x7C00_0000 == 0x1400_0000 {
            if bits(i, 31, 1) != 0 {
                self.set_x(30, self.pc.wrapping_add(4), true);
            }
            return Ok(Next::Jump(
                self.pc.wrapping_add_signed(signed(i, 0, 26) << 2),
            ));
        }
        if i & 0x7E00_0000 == 0x3400_0000 {
            let sf = bits(i, 31, 1) != 0;
            let zero = self.xr(bits(i, 0, 5)) & mask(sf) == 0;
            let taken = zero != (bits(i, 24, 1) != 0);
            return Ok(self.branch_if(taken, signed(i, 5, 19)));
        }
        if i & 0x7E00_0000 == 0x3600_0000 {
            let bit = bits(i, 31, 1) << 5 | bits(i, 19, 5);
            let set = self.xr(bits(i, 0, 5)) >> bit & 1 != 0;
            let taken = set == (bits(i, 24, 1) != 0);
            return Ok(self.branch_if(taken, signed(i, 5, 14)));
        }
        if i & 0xFF00_0010 == 0x5400_0000 {
            let taken = self.condition_holds(bits(i, 0, 4));
            return Ok(self.branch_if(taken, signed(i, 5, 19)));
        }
        if i & 0xFE00_0000 == 0xD600_0000 {
            return self.branch_register(p, i);
        }
        if i & 0xFF00_0000 == 0xD400_0000 {
            // SVC, HVC, SMC, BRK, HLT: nothing the monitor calls itself.
            return Err(self.undefined(i));
        }
        if i & 0xFFC0_0000 == 0xD500_0000 {
            return self.system(p, i);
        }
        Err(self.undefined(i))
    }

    fn branch_if(&self, taken: bool, offset: i64) -> Next {
        if taken {
            Next::Jump(self.pc.wrapping_add_signed(offset << 2))
        } else {
            Next::Sequential
        }
    }

    fn branch_register(&mut self, p: &mut impl Platform, i: u32) -> Step {
        let rn = bits(i, 5, 5);
        if bits(i, 0, 5) != 0 || bits(i, 10, 11) != 0b11111_000000 {
            return Err(self.undefined(i));
        }
        match bits(i, 21, 4) {
            0b0000 | 0b0010 => Ok(Next::Jump(self.xr(rn))),
            0b0001 => {
                let target = self.xr(rn);
                self.set_x(30, self.pc.wrapping_add(4), true);
                Ok(Next::Jump(target))
            }
            0b0100 if rn == 31 => {
                self.exception_return(p)?;
                Ok(Next::Set)
            }
            _ => Err(self.undefined(i)),
        }
    }

    fn system(&mut self, p: &mut impl Platform, i: u32) -> Step {
        let read = bits(i, 21, 1) != 0;
        let op0 = bits(i, 19, 2);
        let (op1, crn, crm, op2) = (bits(i, 16, 3), bits(i, 12, 4), bits(i, 8, 4), bits(i, 5, 3));
        let rt = bits(i, 0, 5);
        match (read, op0) {
            (false, 0) => self.hint_barrier_pstate(p, i, op1, crn, crm, op2),
            (false, 1) => self.system_instruction(p, i, op1, crn, crm, op2, rt),
            (_, 2 | 3) => {
                let register =
                    SysReg::new(op0 as u16, op1 as u16, crn as u16, crm as u16, op2 as u16);
                if read {
                    match self.read_system(p, register) {
                        Some(value) => self.set_x(rt, value, true),
                        None => {
                            return Err(self.fault(format!("MRS of {register:?} is not modelled")));
                        }
                    }
                } else {
                    let value = self.xr(rt);
                    if self.write_system(p, register, value).is_none() {
                        return Err(self
                            .fault(format!("MSR of {value:#x} to {register:?} is not modelled")));
                    }
                }
                Ok(Next::Sequential)
            }
            _ => Err(self.undefined(i)),
        }
    }

    fn hint_barrier_pstate(
        &mut self,
        p: &mut impl Platform,
        i: u32,
        op1: u32,
        crn: u32,
        crm: u32,
        op2: u32,
    ) -> Step {
        if bits(i, 0, 5) != 31 {
            return Err(self.undefined(i));
        }
        match (op1, crn) {
            (3, 2) => match crm << 3 | op2 {
                // WFE: an event the monitor waits for comes from another core.
                2 => {
                    if p.wait_for_event() == Wake::Stop {
                        return Err(Stop::Exit(Exit::Stopped));
                    }
                }
                3 => return self.wait_for_interrupt(p),
                4 => p.send_event(false),
                5 => p.send_event(true),
                // NOP, YIELD and the rest of the hint space.
                _ => {}
            },
            // CLREX, DSB, DMB, ISB: memory is coherent and every access in
            // order.
            (3, 3) => {
                if op2 == 2 {
                    p.clear_exclusive();
                }
            }
            (_, 4) => match (op1, op2) {
                (0, 5) => self.spsel = crm & 1 != 0,
                (3, 6) => self.daif |= u64::from(crm) << 6,
                (3, 7) => self.daif &= !(u64::from(crm) << 6),
                _ => return Err(self.undefined(i)),
            },
            _ => return Err(self.undefined(i)),
        }
        Ok(Next::Sequential)
    }

    fn wait_for_interrupt(&mut self, p: &mut impl Platform) -> Step {
        if self.reset_requested {
            // The warm reset RMR_EL3 asked for.
            if let Err(why) = self.reset(p, false) {
                return Err(self.fault(format!("warm reset: {why}")));
            }
            return Ok(Next::Set);
        }
        match p.wait_for_interrupt() {
            Wake::Resume => Ok(Next::Sequential),
            Wake::PowerDown => Err(Stop::Exit(Exit::PoweredDown)),
            Wake::Stop => Err(Stop::Exit(Exit::Stopped)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn system_instruction(
        &mut self,
        p: &mut impl Platform,
        i: u32,
        op1: u32,
        crn: u32,
        crm: u32,
        op2: u32,
        rt: u32,
    ) -> Step {
        match (op1, crn, crm, op2) {
            // IC IALLUIS, IC IALLU, IC IVAU: no instruction cache here.
            (0, 7, 1 | 5, 0) | (3, 7, 5, 1) => {}
            // DC by set/way (ISW, CSW, CISW) and by address (IVAC, CVAC,
            // CVAU, CIVAC): memory is coherent.
            (0, 7, 6 | 10 | 14, 2) | (0, 7, 6, 1) | (3, 7, 10 | 11 | 14, 1) => {}
            // AT S1E3R, AT S1E3W.
            (6, 7, 8, 0 | 1) => {
                let par = self.address_translate(p, self.xr(rt), op2 == 1)?;
                if p.write_system_register(reg::PAR_EL1, par).is_none() {
                    return Err(self.fault("PAR_EL1 is not modelled".into()));
                }
            }
            // TLBI ALLE3, ALLE3IS, VAE3, VAE3IS, VALE3, VALE3IS.
            (6, 8, 3 | 7, 0 | 1 | 5) => self.tlb.clear(),
            _ => return Err(self.undefined(i)),
        }
        Ok(Next::Sequential)
    }

    // Data processing, register.

    fn data_register(&mut self, i: u32) -> Step {
        let sf = bits(i, 31, 1) != 0;
        let (rd, rn, rm) = (bits(i, 0, 5), bits(i, 5, 5), bits(i, 16, 5));
        let op2 = bits(i, 21, 4);
        if bits(i, 28, 1) == 0 {
            if op2 & 0b1000 == 0 {
                // Logical, shifted register.
                let amount = bits(i, 10, 6);
                if !sf && amount > 31 {
                    return Err(self.undefined(i));
                }
                let mut operand = shift(self.xr(rm), bits(i, 22, 2), amount, sf);
                if bits(i, 21, 1) != 0 {
                    operand = !operand & mask(sf);
                }
                let x = self.xr(rn);
                let result = match bits(i, 29, 2) {
                    0 | 3 => x & operand,
                    1 => x | operand,
                    _ => x ^ operand,
                } & mask(sf);
                if bits(i, 29, 2) == 3 {
                    self.nzcv = logical_flags(result, sf);
                }
                self.set_x(rd, result, sf);
                return Ok(Next::Sequential);
            }
            let (subtract, set_flags) = (bits(i, 30, 1) != 0, bits(i, 29, 1) != 0);
            let (x, operand, extended) = if op2 & 1 == 0 {
                // Add/subtract, shifted register.
                let (kind, amount) = (bits(i, 22, 2), bits(i, 10, 6));
                if kind == 3 || (!sf && amount > 31) {
                    return Err(self.undefined(i));
                }
                (self.xr(rn), shift(self.xr(rm), kind, amount, sf), false)
            } else {
                // Add/subtract, extended register.
                let amount = bits(i, 10, 3);
                if bits(i, 22, 2) != 0 || amount > 4 {
                    return Err(self.undefined(i));
                }
                (
                    self.xs(rn),
                    extend(self.xr(rm), bits(i, 13, 3), amount),
                    true,
                )
            };
            let (result, nzcv) = if subtract {
                add_with_carry(x, !operand, true, sf)
            } else {
                add_with_carry(x, operand, false, sf)
            };
            if set_flags {
                self.nzcv = nzcv;
                self.set_x(rd, result, sf);
            } else if extended {
                self.set_xs(rd, result, sf);
            } else {
                self.set_x(rd, result, sf);
            }
            return Ok(Next::Sequential);
        }
        match op2 {
            0b0000 => {
                if bits(i, 10, 6) != 0 {
                    return Err(self.undefined(i));
                }
                let carry = self.nzcv >> 29 & 1 != 0;
                let operand = if bits(i, 30, 1) != 0 {
                    !self.xr(rm)
                } else {
                    self.xr(rm)
                };
                let (result, nzcv) = add_with_carry(self.xr(rn), operand, carry, sf);
                if bits(i, 29, 1) != 0 {
                    self.nzcv = nzcv;
                }
                self.set_x(rd, result, sf);
            }
            0b0010 => {
                if bits(i, 29, 1) == 0 || bits(i, 10, 1) != 0 || bits(i, 4, 1) != 0 {
                    return Err(self.undefined(i));
                }
                let operand = if bits(i, 11, 1) != 0 {
                    u64::from(rm)
                } else {
                    self.xr(rm)
                };
                self.nzcv = if self.condition_holds(bits(i, 12, 4)) {
                    let x = self.xr(rn);
                    if bits(i, 30, 1) != 0 {
                        add_with_carry(x, !operand, true, sf).1
                    } else {
                        add_with_carry(x, operand, false, sf).1
                    }
                } else {
                    u64::from(bits(i, 0, 4)) << 28
                };
            }
            0b0100 => {
                if bits(i, 29, 1) != 0 || bits(i, 11, 1) != 0 {
                    return Err(self.undefined(i));
                }
                let result = if self.condition_holds(bits(i, 12, 4)) {
                    self.xr(rn)
                } else {
                    let value = self.xr(rm);
                    match (bits(i, 30, 1), bits(i, 10, 1)) {
                        (0, 0) => value,
                        (0, _) => value.wrapping_add(1),
                        (_, 0) => !value,
                        _ => value.wrapping_neg(),
                    }
                };
                self.set_x(rd, result, sf);
            }
            0b0110 if bits(i, 30, 1) == 0 => {
                if bits(i, 29, 1) != 0 {
                    return Err(self.undefined(i));
                }
                let (x, y) = (self.xr(rn) & mask(sf), self.xr(rm) & mask(sf));
                let amount = (y % u64::from(width(sf))) as u32;
                let result = match bits(i, 10, 6) {
                    0b000010 => x.checked_div(y).unwrap_or(0),
                    0b000011 => {
                        let (x, y) = (
                            sign_extend(x, width(sf)) as i64,
                            sign_extend(y, width(sf)) as i64,
                        );
                        if y == 0 { 0 } else { x.wrapping_div(y) as u64 }
                    }
                    0b001000 => shift(x, 0, amount, sf),
                    0b001001 => shift(x, 1, amount, sf),
                    0b001010 => shift(x, 2, amount, sf),
                    0b001011 => shift(x, 3, amount, sf),
                    _ => return Err(self.undefined(i)),
                };
                self.set_x(rd, result, sf);
            }
            0b0110 => {
                if bits(i, 29, 1) != 0 || bits(i, 16, 5) != 0 {
                    return Err(self.undefined(i));
                }
                let x = self.xr(rn) & mask(sf);
                let result = match (bits(i, 10, 6), sf) {
                    (0b000000, true) => x.reverse_bits(),
                    (0b000000, false) => u64::from((x as u32).reverse_bits()),
                    (0b000001, _) => {
                        let swapped =
                            (x & 0x00FF_00FF_00FF_00FF) << 8 | (x >> 8 & 0x00FF_00FF_00FF_00FF);
                        swapped & mask(sf)
                    }
                    (0b000010, false) => u64::from((x as u32).swap_bytes()),
                    (0b000010, true) => {
                        u64::from((x as u32).swap_bytes())
                            | u64::from(((x >> 32) as u32).swap_bytes()) << 32
                    }
                    (0b000011, true) => x.swap_bytes(),
                    (0b000100, _) => u64::from(if sf {
                        x.leading_zeros()
                    } else {
                        (x as u32).leading_zeros()
                    }),
                    (0b000101, _) => {
                        let value = sign_extend(x, width(sf));
                        let same = if value >> 63 != 0 {
                            (!value).leading_zeros()
                        } else {
                            value.leading_zeros()
                        };
                        u64::from(same - 1 - (64 - width(sf)))
                    }
                    _ => return Err(self.undefined(i)),
                };
                self.set_x(rd, result, sf);
            }
            _ if op2 & 0b1000 != 0 => {
                if bits(i, 29, 2) != 0 {
                    return Err(self.undefined(i));
                }
                let ra = bits(i, 10, 5);
                let subtract = bits(i, 15, 1) != 0;
                let (x, y, a) = (self.xr(rn), self.xr(rm), self.xr(ra));
                let accumulate = |product: u64| {
                    if subtract {
                        a.wrapping_sub(product)
                    } else {
                        a.wrapping_add(product)
                    }
                };
                let result = match (bits(i, 21, 3), sf) {
                    (0b000, _) => accumulate(x.wrapping_mul(y)),
                    (0b001, true) => accumulate((i64::from(x as i32) * i64::from(y as i32)) as u64),
                    (0b101, true) => accumulate(u64::from(x as u32) * u64::from(y as u32)),
                    (0b010, true) if !subtract => {
                        ((i128::from(x as i64) * i128::from(y as i64)) >> 64) as u64
                    }
                    (0b110, true) if !subtract => ((u128::from(x) * u128::from(y)) >> 64) as u64,
                    _ => return Err(self.undefined(i)),
                };
                self.set_x(rd, result, sf);
            }
            _ => return Err(self.undefined(i)),
        }
        Ok(Next::Sequential)
    }

    // Loads and stores.

    /// Reads `size` bytes (1 to 8) at virtual `va`.
    pub(super) fn load(&mut self, p: &mut impl Platform, va: u64, size: u8) -> Result<u64, Stop> {
        if va % u64::from(size) == 0 {
            let pa = self.translate(p, va, Access::Read)?;
            let result = p.read(pa, size);
            return self.bus_result(p, va, Access::Read, result);
        }
        let mut value = 0;
        for index in 0..u64::from(size) {
            let pa = self.translate(p, va + index, Access::Read)?;
            let result = p.read(pa, 1);
            let byte = self.bus_result(p, va + index, Access::Read, result)?;
            value |= byte << (8 * index);
        }
        Ok(value)
    }

    /// Writes the low `size` bytes (1 to 8) of `value` at virtual `va`.
    pub(super) fn store(
        &mut self,
        p: &mut impl Platform,
        va: u64,
        size: u8,
        value: u64,
    ) -> Result<(), Stop> {
        if va % u64::from(size) == 0 {
            let pa = self.translate(p, va, Access::Write)?;
            let result = p.write(pa, size, value);
            return self.bus_result(p, va, Access::Write, result);
        }
        for index in 0..u64::from(size) {
            let pa = self.translate(p, va + index, Access::Write)?;
            let byte = value >> (8 * index) & 0xFF;
            let result = p.write(pa, 1, byte);
            self.bus_result(p, va + index, Access::Write, result)?;
        }
        Ok(())
    }

    fn bus_result<T>(
        &mut self,
        p: &mut impl Platform,
        va: u64,
        access: Access,
        result: Result<T, BusError>,
    ) -> Result<T, Stop> {
        match result {
            Ok(value) => Ok(value),
            Err(BusError::Abort) => Err(self.abort(p, va, access, EXTERNAL_ABORT)),
            Err(BusError::Unmodelled(what)) => Err(self.fault(format!(
                "{} at {va:#x}: {what}",
                if access == Access::Write {
                    "write"
                } else {
                    "read"
                }
            ))),
        }
    }

    /// The stack pointer as a base must be 16-byte aligned
    /// (`SCTLR_EL3.SA`).
    fn base(&mut self, p: &mut impl Platform, rn: u32) -> Result<u64, Stop> {
        let base = self.xs(rn);
        if rn == 31 && self.regs.sctlr >> 3 & 1 != 0 && base & 0xF != 0 {
            return Err(self.take(p, ec::SP_ALIGNMENT, 0, None));
        }
        Ok(base)
    }

    fn load_store(&mut self, p: &mut impl Platform, i: u32) -> Step {
        if i & 0x3F00_0000 == 0x0800_0000 {
            return self.exclusive(p, i);
        }
        if i & 0x3B00_0000 == 0x1800_0000 {
            return self.load_literal(p, i);
        }
        if i & 0x3A00_0000 == 0x2800_0000 {
            return self.pair(p, i);
        }
        if i & 0x3B00_0000 == 0x3800_0000 || i & 0x3B00_0000 == 0x3900_0000 {
            return self.single(p, i);
        }
        if i & 0xBF80_0000 == 0x0D00_0000 || i & 0xBF80_0000 == 0x0D80_0000 {
            return self.simd_single_structure(p, i);
        }
        Err(self.undefined(i))
    }

    fn exclusive(&mut self, p: &mut impl Platform, i: u32) -> Step {
        let size = 1u8 << bits(i, 30, 2);
        let (o2, load, o1, o0) = (
            bits(i, 23, 1),
            bits(i, 22, 1) != 0,
            bits(i, 21, 1),
            bits(i, 15, 1),
        );
        let (rs, rn, rt) = (bits(i, 16, 5), bits(i, 5, 5), bits(i, 0, 5));
        let sf = size == 8;
        let address = self.base(p, rn)?;
        if o1 != 0 {
            return Err(self.undefined(i));
        }
        if o2 != 0 {
            // LDAR, STLR: ordered, and every access here is.
            if o0 == 0 {
                return Err(self.undefined(i));
            }
            if load {
                let value = self.load(p, address, size)?;
                self.set_x(rt, value, true);
            } else {
                let value = self.xr(rt);
                self.store(p, address, size, value)?;
            }
            return Ok(Next::Sequential);
        }
        if address % u64::from(size) != 0 {
            let access = if load { Access::Read } else { Access::Write };
            // An exclusive access must be aligned: an alignment fault.
            return Err(self.abort(p, address, access, 0b10_0001));
        }
        if load {
            let pa = self.translate(p, address, Access::Read)?;
            let result = p.load_exclusive(pa, size);
            let value = self.bus_result(p, address, Access::Read, result)?;
            self.set_x(rt, value, true);
        } else {
            let pa = self.translate(p, address, Access::Write)?;
            let value = self.xr(rt);
            let result = p.store_exclusive(pa, size, value);
            let stored = self.bus_result(p, address, Access::Write, result)?;
            self.set_x(rs, u64::from(!stored), false);
        }
        let _ = sf;
        Ok(Next::Sequential)
    }

    fn load_literal(&mut self, p: &mut impl Platform, i: u32) -> Step {
        let address = self.pc.wrapping_add_signed(signed(i, 5, 19) << 2);
        let rt = bits(i, 0, 5);
        let opc = bits(i, 30, 2);
        if bits(i, 26, 1) != 0 {
            let size = match opc {
                0 => 4,
                1 => 8,
                2 => 16,
                _ => return Err(self.undefined(i)),
            };
            let value = self.load_vector(p, address, size)?;
            p.set_simd_register(rt as u8, value);
            return Ok(Next::Sequential);
        }
        match opc {
            0 => {
                let value = self.load(p, address, 4)?;
                self.set_x(rt, value, true);
            }
            1 => {
                let value = self.load(p, address, 8)?;
                self.set_x(rt, value, true);
            }
            2 => {
                let value = self.load(p, address, 4)?;
                self.set_x(rt, sign_extend(value, 32), true);
            }
            // PRFM: no caches to prefetch into.
            _ => {}
        }
        Ok(Next::Sequential)
    }

    /// Reads `size` bytes (4, 8 or 16) into the low end of a vector.
    pub(super) fn load_vector(
        &mut self,
        p: &mut impl Platform,
        va: u64,
        size: u8,
    ) -> Result<u128, Stop> {
        Ok(match size {
            16 => {
                let low = self.load(p, va, 8)?;
                let high = self.load(p, va + 8, 8)?;
                u128::from(low) | u128::from(high) << 64
            }
            _ => u128::from(self.load(p, va, size)?),
        })
    }

    pub(super) fn store_vector(
        &mut self,
        p: &mut impl Platform,
        va: u64,
        size: u8,
        value: u128,
    ) -> Result<(), Stop> {
        match size {
            16 => {
                self.store(p, va, 8, value as u64)?;
                self.store(p, va + 8, 8, (value >> 64) as u64)
            }
            _ => self.store(p, va, size, value as u64),
        }
    }

    fn pair(&mut self, p: &mut impl Platform, i: u32) -> Step {
        let opc = bits(i, 30, 2);
        let vector = bits(i, 26, 1) != 0;
        let mode = bits(i, 23, 2);
        let load = bits(i, 22, 1) != 0;
        let (rt2, rn, rt) = (bits(i, 10, 5), bits(i, 5, 5), bits(i, 0, 5));
        let (size, sign) = match (vector, opc) {
            (false, 0) => (4u8, false),
            (false, 1) if load && mode != 0 => (4, true),
            (false, 2) => (8, false),
            (true, 0) => (4, false),
            (true, 1) => (8, false),
            (true, 2) => (16, false),
            _ => return Err(self.undefined(i)),
        };
        let offset = signed(i, 15, 7) * i64::from(size);
        let base = self.base(p, rn)?;
        let address = if mode == 1 {
            base
        } else {
            base.wrapping_add_signed(offset)
        };
        let second = address + u64::from(size);
        if vector {
            if load {
                let first = self.load_vector(p, address, size)?;
                let other = self.load_vector(p, second, size)?;
                p.set_simd_register(rt as u8, first);
                p.set_simd_register(rt2 as u8, other);
            } else {
                let first = p.simd_register(rt as u8);
                let other = p.simd_register(rt2 as u8);
                self.store_vector(p, address, size, first & vector_mask(size))?;
                self.store_vector(p, second, size, other & vector_mask(size))?;
            }
        } else if load {
            let first = self.load(p, address, size)?;
            let other = self.load(p, second, size)?;
            let extend = |value: u64| if sign { sign_extend(value, 32) } else { value };
            self.set_x(rt, extend(first), true);
            self.set_x(rt2, extend(other), true);
        } else {
            let (first, other) = (self.xr(rt), self.xr(rt2));
            self.store(p, address, size, first)?;
            self.store(p, second, size, other)?;
        }
        if mode == 1 || mode == 3 {
            self.set_xs(rn, base.wrapping_add_signed(offset), true);
        }
        Ok(Next::Sequential)
    }

    fn single(&mut self, p: &mut impl Platform, i: u32) -> Step {
        let size_bits = bits(i, 30, 2);
        let vector = bits(i, 26, 1) != 0;
        let opc = bits(i, 22, 2);
        let (rn, rt) = (bits(i, 5, 5), bits(i, 0, 5));
        // Scale (log2 of the access size) and what the access is.
        let scale = if vector && opc & 2 != 0 {
            if size_bits != 0 {
                return Err(self.undefined(i));
            }
            4
        } else {
            size_bits
        };
        enum Kind {
            Store,
            Load,
            /// Sign-extending load into a register of 64 (true) or 32 bits.
            LoadSigned(bool),
            Prefetch,
        }
        let kind = if vector {
            if opc & 1 != 0 {
                Kind::Load
            } else {
                Kind::Store
            }
        } else {
            match (opc, size_bits) {
                (0, _) => Kind::Store,
                (1, _) => Kind::Load,
                (2, 3) => Kind::Prefetch,
                (2, _) => Kind::LoadSigned(true),
                (3, 0..=1) => Kind::LoadSigned(false),
                _ => return Err(self.undefined(i)),
            }
        };
        let size = 1u8 << scale;
        let (address, writeback) = if bits(i, 24, 1) != 0 {
            let base = self.base(p, rn)?;
            (base.wrapping_add(u64::from(bits(i, 10, 12)) << scale), None)
        } else if bits(i, 21, 1) == 0 {
            let offset = signed(i, 12, 9);
            let base = self.base(p, rn)?;
            match bits(i, 10, 2) {
                // Unscaled, and unprivileged (the same at EL3).
                0 | 2 => (base.wrapping_add_signed(offset), None),
                1 => (base, Some(base.wrapping_add_signed(offset))),
                _ => {
                    let address = base.wrapping_add_signed(offset);
                    (address, Some(address))
                }
            }
        } else if bits(i, 10, 2) == 2 {
            let option = bits(i, 13, 3);
            if option & 2 == 0 {
                return Err(self.undefined(i));
            }
            let amount = if bits(i, 12, 1) != 0 { scale } else { 0 };
            let offset = extend(self.xr(bits(i, 16, 5)), option, amount);
            (self.base(p, rn)?.wrapping_add(offset), None)
        } else {
            return Err(self.undefined(i));
        };
        match kind {
            Kind::Prefetch => {}
            Kind::Store if vector => {
                let value = p.simd_register(rt as u8) & vector_mask(size);
                self.store_vector(p, address, size, value)?;
            }
            Kind::Load if vector => {
                let value = self.load_vector(p, address, size)?;
                p.set_simd_register(rt as u8, value);
            }
            Kind::Store => {
                let value = self.xr(rt);
                self.store(p, address, size, value)?;
            }
            Kind::Load => {
                let value = self.load(p, address, size)?;
                self.set_x(rt, value, true);
            }
            Kind::LoadSigned(wide) => {
                let value = sign_extend(self.load(p, address, size)?, u32::from(size) * 8);
                self.set_x(rt, value, wide);
            }
        }
        if let Some(address) = writeback {
            self.set_xs(rn, address, true);
        }
        Ok(Next::Sequential)
    }
}

/// The low `size` bytes of a vector.
pub(super) fn vector_mask(size: u8) -> u128 {
    if size >= 16 {
        u128::MAX
    } else {
        (1u128 << (u32::from(size) * 8)) - 1
    }
}
