//! The disassembler against NVIDIA's disassembly of the instructions in
//! `sm_86.corpus`.

use super::{Instruction, disassemble};

const CORPUS: &str = include_str!("sm_86.corpus");

/// Operations every instance of which in the corpus the disassembler
/// knows. `CS2R` (0x005) is not one: the corpus reads performance
/// counters whose register names are not established here. Nor is `BRA`
/// (0x147): its `.DIV`/`.CONV` forms are not modeled.
const KNOWN: &[u16] = &[
    0x002, 0x007, 0x008, 0x009, 0x00b, 0x00c, 0x010, 0x011, 0x012, 0x016, 0x017, 0x019, 0x020,
    0x021, 0x023, 0x024, 0x025, 0x027, 0x082, 0x087, 0x08c, 0x090, 0x091, 0x092, 0x096, 0x099,
    0x0a4, 0x0a5, 0x0b9, 0x100, 0x104, 0x105, 0x106, 0x107, 0x108, 0x109, 0x110, 0x111, 0x112,
    0x113, 0x118, 0x119, 0x141, 0x145, 0x148, 0x14d, 0x160, 0x161, 0x163, 0x164, 0x166, 0x167,
    0x16c, 0x16d, 0x16f, 0x170, 0x180, 0x181, 0x182, 0x183, 0x184, 0x185, 0x186, 0x187, 0x188,
    0x189, 0x1c3,
];

/// The corpus: address, instruction, disassembly.
fn corpus() -> impl Iterator<Item = (u64, Instruction, &'static str)> {
    CORPUS
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let (address, rest) = line.split_once(' ').expect("an address");
            let (word, text) = rest.split_once(' ').expect("an instruction");
            (
                u64::from_str_radix(address, 16).expect("hex address"),
                Instruction(u128::from_str_radix(word, 16).expect("hex instruction")),
                text,
            )
        })
}

#[test]
fn disassembly_is_nvidias() {
    let mut wrong = Vec::new();
    let mut missing = Vec::new();
    let mut known = 0;
    for (address, instruction, expected) in corpus() {
        match disassemble(instruction, address) {
            Some(text) => {
                known += 1;
                if text != expected {
                    wrong.push(format!(
                        "{:032x}\n  NVIDIA {expected}\n  here   {text}",
                        instruction.0
                    ));
                }
            }
            None if KNOWN.contains(&instruction.operation()) => {
                missing.push(format!("{:032x} {expected}", instruction.0));
            }
            None => {}
        }
    }
    assert!(
        wrong.is_empty() && missing.is_empty(),
        "{} of {known} disassembled differently:\n{}\n{} of known operations not disassembled:\n{}",
        wrong.len(),
        wrong.join("\n"),
        missing.len(),
        missing.join("\n")
    );
}
