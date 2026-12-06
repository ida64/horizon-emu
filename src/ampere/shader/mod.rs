//! Shader model 8.6 instructions: their fields, and a disassembler that
//! prints them as NVIDIA's disassembler does.
//!
//! # Encoding
//!
//! An instruction is 128 bits (two little-endian 64-bit words, the first
//! holding bits 0-63). Field positions are those of Mesa's NAK compiler
//! [public: Mesa `src/nouveau/compiler/nak/sm70_encode.rs`, MIT], which
//! encodes shader models 7.0 to 8.9 the same way:
//!
//! | bits | field |
//! |---|---|
//! | 0-8 | operation |
//! | 9-11 | operand form of an ALU operation ([`Form`]) |
//! | 12-14, 15 | guard predicate and its negation (7: PT, no guard) |
//! | 16-23 | destination register (255: RZ; 6 bits for a uniform one, 63: URZ) |
//! | 24-31 | source A |
//! | 32-63 | source in the second slot: register (32-39), immediate (32-63), constant (offset 38-53, bank 54-58) or uniform register (32-37) |
//! | 64-71 | source in the third slot: register |
//! | 72-104 | operation-specific |
//! | 105-121 | scheduling: stall cycles, yield, barriers, wait mask |
//! | 122-125 | reuse flags of sources A, B and C (bit 122 + source) |
//!
//! Operations 0x080-0x0bf are the uniform datapath's: their registers are
//! uniform registers (UR0-UR62, URZ) and their predicates uniform ones
//! (UP0-UP6, UPT), guard included.
//!
//! Modifier bits follow the slot an operand is in: source A negation 72
//! and absolute value 73, the second slot's 63 and 62, the third slot's
//! 75 and 74. Operations that use any of these bits for something else
//! say so (in `disasm`).
//!
//! # Disassembly
//!
//! [`disassemble`] gives the text NVIDIA's disassembler gives, without
//! its terminating semicolon, for the operations it knows, and `None`
//! for the others. The rules are checked against `sm_86.corpus`: 3883
//! instructions and their disassembly (the module's tests). Where the
//! corpus does not show a rule, the source of what is printed is given
//! at it.

mod disasm;
#[cfg(test)]
mod tests;

pub use disasm::disassemble;

/// One instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Instruction(pub u128);

impl Instruction {
    /// The instruction in the two 64-bit words it is stored as.
    pub fn from_words(low: u64, high: u64) -> Self {
        Self(u128::from(high) << 64 | u128::from(low))
    }

    /// Bits `low..low + count` (`count` at most 64).
    pub fn field(self, low: u32, count: u32) -> u64 {
        ((self.0 >> low) & ((1u128 << count) - 1)) as u64
    }

    pub fn bit(self, index: u32) -> bool {
        (self.0 >> index) & 1 != 0
    }

    /// The operation (bits 0-8).
    pub fn operation(self) -> u16 {
        self.field(0, 9) as u16
    }

    /// The operand form of an ALU operation (bits 9-11).
    pub fn form(self) -> Form {
        match self.field(9, 3) {
            1 => Form::RegisterRegister,
            2 => Form::RegisterImmediate,
            3 => Form::RegisterConstant,
            4 => Form::ImmediateRegister,
            5 => Form::ConstantRegister,
            6 => Form::UniformRegister,
            7 => Form::RegisterUniform,
            _ => Form::None,
        }
    }

    /// Whether the operation is one of the uniform datapath.
    pub fn is_uniform(self) -> bool {
        (0x080..0x0c0).contains(&self.operation())
    }
}

/// Where an ALU operation's sources B and C are: in the second slot (bits
/// 32-63) or the third (bits 64-71). The first named is B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// Bits 9-11 hold 0: not an ALU form.
    None,
    /// B a register in the second slot, C a register in the third (1).
    RegisterRegister,
    /// B a register in the third slot, C an immediate (2).
    RegisterImmediate,
    /// B a register in the third slot, C a constant (3).
    RegisterConstant,
    /// B an immediate, C a register in the third slot (4).
    ImmediateRegister,
    /// B a constant, C a register in the third slot (5).
    ConstantRegister,
    /// B a uniform register, C a register in the third slot (6).
    UniformRegister,
    /// B a register in the third slot, C a uniform register (7).
    RegisterUniform,
}
