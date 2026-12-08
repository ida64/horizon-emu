//! The Advanced SIMD instructions the monitor uses: its AES-GCM's
//! carry-less multiplications and table lookups, and moves between the
//! vector and general-purpose registers. Anything else stops the core.

use super::exec::{Next, Step, bits, vector_mask};
use super::{Core, Platform};

/// `AdvSIMDExpandImm`: the 64-bit pattern, or `None` for a floating-point
/// `FMOV` (not modelled).
fn expand_immediate(op: u32, cmode: u32, imm8: u64) -> Option<u64> {
    let replicate32 = |value: u64| value | value << 32;
    let replicate16 = |value: u64| replicate32(value | value << 16);
    Some(match cmode >> 1 {
        0b000..=0b011 => replicate32(imm8 << (8 * (cmode >> 1))),
        0b100 => replicate16(imm8),
        0b101 => replicate16(imm8 << 8),
        0b110 if cmode & 1 == 0 => replicate32(imm8 << 8 | 0xFF),
        0b110 => replicate32(imm8 << 16 | 0xFFFF),
        _ if cmode & 1 == 0 && op == 0 => u64::from_le_bytes([imm8 as u8; 8]),
        _ if cmode & 1 == 0 => (0..8).fold(0, |value, bit| {
            value
                | if imm8 >> bit & 1 != 0 {
                    0xFF << (8 * bit)
                } else {
                    0
                }
        }),
        _ => return None,
    })
}

/// Carry-less multiplication of two 64-bit polynomials.
fn polynomial_multiply(x: u64, y: u64, element_bits: u32) -> u128 {
    let mut product = 0u128;
    for bit in 0..element_bits {
        if y >> bit & 1 != 0 {
            product ^= u128::from(x) << bit;
        }
    }
    product
}

impl Core {
    pub(super) fn simd(&mut self, p: &mut impl Platform, i: u32) -> Step {
        let q = bits(i, 30, 1) != 0;
        let (rd, rn, rm) = (
            bits(i, 0, 5) as u8,
            bits(i, 5, 5) as u8,
            bits(i, 16, 5) as u8,
        );
        let width_mask = if q { u128::MAX } else { u128::from(u64::MAX) };

        // Advanced SIMD modified immediate: MOVI, MVNI, ORR, BIC.
        if i & 0x9FF8_0C00 == 0x0F00_0400 {
            let (op, cmode) = (bits(i, 29, 1), bits(i, 12, 4));
            let imm8 = u64::from(bits(i, 16, 3) << 5 | bits(i, 5, 5));
            let Some(pattern) = expand_immediate(op, cmode, imm8) else {
                return Err(self.undefined(i));
            };
            let pattern = u128::from(pattern) | u128::from(pattern) << 64;
            let combining = cmode < 0b1100 && cmode & 1 != 0;
            let value = match (combining, op) {
                (false, 0) => pattern,
                (false, _) if cmode == 0b1110 => pattern,
                (false, _) => !pattern,
                (true, 0) => p.simd_register(rd) | pattern,
                (true, _) => p.simd_register(rd) & !pattern,
            };
            p.set_simd_register(rd, value & width_mask);
            return Ok(Next::Sequential);
        }

        // Advanced SIMD shift by immediate: SHL, SSHR, USHR.
        if i & 0x9F80_0400 == 0x0F00_0400 && bits(i, 19, 4) != 0 {
            let immh = bits(i, 19, 4);
            let element = 8u32 << (31 - immh.leading_zeros());
            if element == 64 && !q {
                return Err(self.undefined(i));
            }
            let immediate = bits(i, 16, 7);
            let (unsigned, opcode) = (bits(i, 29, 1) != 0, bits(i, 11, 5));
            let source = p.simd_register(rn);
            let lanes = if q { 128 } else { 64 } / element;
            let element_mask = (1u128 << element) - 1;
            let mut result = 0u128;
            for lane in 0..lanes {
                let value = source >> (lane * element) & element_mask;
                let shifted = match (unsigned, opcode) {
                    (false, 0b01010) => value << (immediate - element) & element_mask,
                    (true, 0b00000) => value >> (2 * element - immediate),
                    (false, 0b00000) => {
                        let amount = 2 * element - immediate;
                        let signed = (value << (128 - element)) as i128 >> (128 - element);
                        (signed >> amount) as u128 & element_mask
                    }
                    _ => return Err(self.undefined(i)),
                };
                result |= shifted << (lane * element);
            }
            p.set_simd_register(rd, result);
            return Ok(Next::Sequential);
        }

        // Advanced SIMD three same, logical: AND, BIC, ORR, ORN, EOR,
        // BSL, BIT, BIF.
        if i & 0x9F20_FC00 == 0x0E20_1C00 {
            let (x, y) = (p.simd_register(rn), p.simd_register(rm));
            let d = p.simd_register(rd);
            let value = match (bits(i, 29, 1), bits(i, 22, 2)) {
                (0, 0) => x & y,
                (0, 1) => x & !y,
                (0, 2) => x | y,
                (0, _) => x | !y,
                (_, 0) => x ^ y,
                (_, 1) => (x & d) | (y & !d),
                (_, 2) => (x & y) | (d & !y),
                (_, _) => (d & y) | (x & !y),
            };
            p.set_simd_register(rd, value & width_mask);
            return Ok(Next::Sequential);
        }

        // PMULL, PMULL2.
        if i & 0xBF20_FC00 == 0x0E20_E000 {
            let half = |value: u128| {
                if q {
                    (value >> 64) as u64
                } else {
                    value as u64
                }
            };
            let (x, y) = (half(p.simd_register(rn)), half(p.simd_register(rm)));
            let value = match bits(i, 22, 2) {
                0b11 => polynomial_multiply(x, y, 64),
                0b00 => (0..8).fold(0u128, |value, lane| {
                    let product =
                        polynomial_multiply(x >> (8 * lane) & 0xFF, y >> (8 * lane) & 0xFF, 8);
                    value | product << (16 * lane)
                }),
                _ => return Err(self.undefined(i)),
            };
            p.set_simd_register(rd, value);
            return Ok(Next::Sequential);
        }

        // TBL, TBX.
        if i & 0xBFE0_8C00 == 0x0E00_0000 {
            let registers = bits(i, 13, 2) + 1;
            let table: Vec<u8> = (0..registers)
                .flat_map(|index| {
                    p.simd_register(((u32::from(rn) + index) % 32) as u8)
                        .to_le_bytes()
                })
                .collect();
            let indices = p.simd_register(rm).to_le_bytes();
            let extension = bits(i, 12, 1) != 0;
            let mut result = if extension {
                p.simd_register(rd).to_le_bytes()
            } else {
                [0; 16]
            };
            let lanes = if q { 16 } else { 8 };
            for lane in 0..lanes {
                match table.get(usize::from(indices[lane])) {
                    Some(&byte) => result[lane] = byte,
                    None if !extension => result[lane] = 0,
                    None => {}
                }
            }
            p.set_simd_register(rd, u128::from_le_bytes(result) & width_mask);
            return Ok(Next::Sequential);
        }

        // EXT.
        if i & 0xBFE0_8400 == 0x2E00_0000 {
            let position = bits(i, 11, 4);
            if !q && position > 7 {
                return Err(self.undefined(i));
            }
            let bytes = if q { 16 } else { 8 };
            let (low, high) = (p.simd_register(rn), p.simd_register(rm));
            let low = low.to_le_bytes();
            let high = high.to_le_bytes();
            let mut result = [0u8; 16];
            for (lane, byte) in result.iter_mut().take(bytes).enumerate() {
                let index = lane + position as usize;
                *byte = if index < bytes {
                    low[index]
                } else {
                    high[index - bytes]
                };
            }
            p.set_simd_register(rd, u128::from_le_bytes(result));
            return Ok(Next::Sequential);
        }

        // Advanced SIMD copy: DUP, INS, SMOV, UMOV.
        if i & 0x9FE0_8400 == 0x0E00_0400 {
            return self.copy(p, i, q, rd, rn);
        }

        // FMOV between a general-purpose register and a vector's low or
        // high doubleword or low word.
        if i & 0x7F20_FC00 == 0x1E20_0000 {
            let sf = bits(i, 31, 1) != 0;
            let key = (sf, bits(i, 22, 2), bits(i, 19, 2), bits(i, 16, 3));
            let rd = u32::from(rd);
            match key {
                (false, 0b00, 0b00, 0b110) => {
                    self.set_x(rd, p.simd_register(rn) as u64, false);
                }
                (true, 0b01, 0b00, 0b110) => self.set_x(rd, p.simd_register(rn) as u64, true),
                (true, 0b10, 0b01, 0b110) => {
                    self.set_x(rd, (p.simd_register(rn) >> 64) as u64, true);
                }
                (false, 0b00, 0b00, 0b111) => {
                    p.set_simd_register(rd as u8, u128::from(self.xr(rn.into()) as u32));
                }
                (true, 0b01, 0b00, 0b111) => {
                    p.set_simd_register(rd as u8, u128::from(self.xr(rn.into())));
                }
                (true, 0b10, 0b01, 0b111) => {
                    let low = p.simd_register(rd as u8) & u128::from(u64::MAX);
                    p.set_simd_register(rd as u8, low | u128::from(self.xr(rn.into())) << 64);
                }
                _ => return Err(self.undefined(i)),
            }
            return Ok(Next::Sequential);
        }
        Err(self.undefined(i))
    }

    fn copy(&mut self, p: &mut impl Platform, i: u32, q: bool, rd: u8, rn: u8) -> Step {
        let imm5 = bits(i, 16, 5);
        if imm5 & 0xF == 0 {
            return Err(self.undefined(i));
        }
        let size = imm5.trailing_zeros();
        let element = 8u32 << size;
        let element_mask = (1u128 << element) - 1;
        let index = imm5 >> (size + 1);
        let width_mask = if q { u128::MAX } else { u128::from(u64::MAX) };
        let (op, imm4) = (bits(i, 29, 1), bits(i, 11, 4));
        match (op, imm4) {
            (0, 0b0000) | (0, 0b0001) => {
                let value = if imm4 == 0 {
                    p.simd_register(rn) >> (index * element) & element_mask
                } else {
                    u128::from(self.xr(rn.into())) & element_mask
                };
                let lanes = if q { 128 } else { 64 } / element;
                let result =
                    (0..lanes).fold(0u128, |result, lane| result | value << (lane * element));
                p.set_simd_register(rd, result & width_mask);
            }
            (0, 0b0011) => {
                let value = u128::from(self.xr(rn.into())) & element_mask;
                let shift = index * element;
                let current = p.simd_register(rd);
                p.set_simd_register(rd, current & !(element_mask << shift) | value << shift);
            }
            (0, 0b0101) | (0, 0b0111) => {
                let value = (p.simd_register(rn) >> (index * element) & element_mask) as u64;
                let signed = imm4 == 0b0101;
                if signed {
                    let extended = ((value << (64 - element)) as i64 >> (64 - element)) as u64;
                    self.set_x(rd.into(), extended, q);
                } else {
                    if (element == 64) != q {
                        return Err(self.undefined(i));
                    }
                    self.set_x(rd.into(), value, element == 64);
                }
            }
            (1, _) => {
                let source_index = imm4 >> size;
                let value = p.simd_register(rn) >> (source_index * element) & element_mask;
                let shift = index * element;
                let current = p.simd_register(rd);
                p.set_simd_register(rd, current & !(element_mask << shift) | value << shift);
            }
            _ => return Err(self.undefined(i)),
        }
        Ok(Next::Sequential)
    }

    /// LD1 and ST1 (single structure) of one lane, with or without
    /// post-index.
    pub(super) fn simd_single_structure(&mut self, p: &mut impl Platform, i: u32) -> Step {
        let (q, load, replicate) = (bits(i, 30, 1), bits(i, 22, 1) != 0, bits(i, 21, 1) != 0);
        let (opcode, s, size) = (bits(i, 13, 3), bits(i, 12, 1), bits(i, 10, 2));
        let (rn, rt) = (bits(i, 5, 5), bits(i, 0, 5) as u8);
        if replicate || opcode & 1 != 0 {
            // More than one register, or LD1R: not modelled.
            return Err(self.undefined(i));
        }
        let (bytes, index) = match opcode >> 1 {
            0 => (1u32, q << 3 | s << 2 | size),
            1 if size & 1 == 0 => (2, q << 2 | s << 1 | size >> 1),
            2 if size == 0 => (4, q << 1 | s),
            2 if size == 1 && s == 0 => (8, q),
            _ => return Err(self.undefined(i)),
        };
        let address = self.xs(rn);
        let shift = index * bytes * 8;
        let element_mask = vector_mask(bytes as u8);
        if load {
            let value = u128::from(self.load(p, address, bytes as u8)?);
            let current = p.simd_register(rt);
            p.set_simd_register(rt, current & !(element_mask << shift) | value << shift);
        } else {
            let value = (p.simd_register(rt) >> shift & element_mask) as u64;
            self.store(p, address, bytes as u8, value)?;
        }
        if bits(i, 23, 1) != 0 {
            let rm = bits(i, 16, 5);
            let step = if rm == 31 {
                u64::from(bytes)
            } else {
                self.xr(rm)
            };
            self.set_xs(rn, address.wrapping_add(step), true);
        }
        Ok(Next::Sequential)
    }
}
