//! The disassembler: an instruction as NVIDIA's disassembler prints it.
//!
//! Each operation's rules are read off the corpus (see the module tests)
//! and its fields off Mesa's NAK encoder (`sm70_encode.rs`, named at each
//! operation by its `Op` type). The general rules:
//!
//! * text is `[guard ]MNEMONIC[.MODIFIERS][ operand, operand...]`, the
//!   guard `@Pn`/`@!Pn` unless it is PT;
//! * a register read with its reuse flag set is followed by `.reuse`, after
//!   the absolute value bars when it has them (`|R6|.reuse`);
//! * integer immediates print in hex, signed (`-0x1`) where the operation
//!   treats them as signed; float immediates in decimal as C's `%.20g`
//!   prints them, except integral values of at least 2^31, which print as
//!   `%.20e` does (`1.84467440737095516160e+19`) and infinities, which
//!   print as `+INF`/`-INF` followed by a space; a double-precision
//!   operation's 32-bit immediate is the high word of its double;
//! * constants print as `c[bank][offset]`, `c[URn][offset]` when bit 91
//!   says the bank is in a uniform register;
//! * negation prints `-`, or `~` where it means bitwise complement (the
//!   `.X` forms of integer additions, logic operations).

use super::{Form, Instruction};

/// The modifier bits of the operand slots: negation and absolute value of
/// source A, of the second slot and of the third.
const A_NEG: u32 = 72;
const A_ABS: u32 = 73;
const SECOND_NEG: u32 = 63;
const SECOND_ABS: u32 = 62;
const THIRD_NEG: u32 = 75;
const THIRD_ABS: u32 = 74;

/// The modifier bits an operation gives their slot meaning, as a mask of
/// bit numbers (bit `n - 62` for bit `n`).
#[derive(Clone, Copy)]
struct Modifiers(u16);

impl Modifiers {
    const NONE: Self = Self(0);
    /// Negation of every slot: integer operations.
    const NEGATION: Self = Self::of(&[A_NEG, SECOND_NEG, THIRD_NEG]);
    /// Negation and absolute value of every slot: float operations.
    const ALL: Self = Self::of(&[A_NEG, A_ABS, SECOND_NEG, SECOND_ABS, THIRD_NEG, THIRD_ABS]);

    const fn of(bits: &[u32]) -> Self {
        let mut mask = 0;
        let mut index = 0;
        while index < bits.len() {
            mask |= 1 << (bits[index] - 62);
            index += 1;
        }
        Self(mask)
    }

    fn has(self, bit: u32) -> bool {
        self.0 & (1 << (bit - 62)) != 0
    }
}

/// How an immediate prints.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Imm {
    /// Hex, negative values with a minus sign.
    Signed,
    /// Hex, as unsigned.
    Hex,
    /// A 32-bit float.
    Float,
    /// The high word of a double.
    DoubleHigh,
}

/// Which source.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    B,
    C,
}

/// Where a source is.
enum Slot {
    /// The second slot as a register.
    SecondRegister,
    /// The third slot as a register.
    ThirdRegister,
    Immediate,
    Constant,
    UniformRegister,
}

struct Text {
    w: Instruction,
    uniform: bool,
    modifiers: Modifiers,
    /// The negation sign.
    negation: char,
}

impl Text {
    fn new(w: Instruction) -> Self {
        Self {
            w,
            uniform: w.is_uniform(),
            modifiers: Modifiers::NONE,
            negation: '-',
        }
    }

    fn with(mut self, modifiers: Modifiers) -> Self {
        self.modifiers = modifiers;
        self
    }

    fn complement(mut self) -> Self {
        self.negation = '~';
        self
    }

    fn field(&self, low: u32, count: u32) -> u64 {
        self.w.field(low, count)
    }

    fn bit(&self, index: u32) -> bool {
        self.w.bit(index)
    }

    /// Register `index` of the operation's file.
    fn reg(&self, index: u64) -> String {
        if self.uniform {
            uniform_register(index & 0x3f)
        } else if index == 255 {
            "RZ".into()
        } else {
            format!("R{index}")
        }
    }

    fn pred(&self, index: u64) -> String {
        match (self.uniform, index) {
            (false, 7) => "PT".into(),
            (true, 7) => "UPT".into(),
            (false, _) => format!("P{index}"),
            (true, _) => format!("UP{index}"),
        }
    }

    /// The predicate source at `low` with its negation bit `not`.
    fn pred_src(&self, low: u32, not: u32) -> String {
        let name = self.pred(self.field(low, 3));
        if self.bit(not) {
            format!("!{name}")
        } else {
            name
        }
    }

    fn dst(&self) -> String {
        self.reg(self.field(16, 8))
    }

    /// The predicate destination at `low`, if it is not PT.
    fn pred_dst(&self, low: u32) -> Option<String> {
        let index = self.field(low, 3);
        (index != 7).then(|| self.pred(index))
    }

    fn reuse(&self, source: u32) -> &'static str {
        if self.bit(122 + source) { ".reuse" } else { "" }
    }

    /// `name` with the slot's modifiers and reuse flag.
    fn modified(&self, name: String, neg: u32, abs: u32, reuse: &str) -> String {
        let name = if self.modifiers.has(abs) && self.bit(abs) {
            format!("|{name}|{reuse}")
        } else {
            format!("{name}{reuse}")
        };
        if self.modifiers.has(neg) && self.bit(neg) {
            format!("{}{name}", self.negation)
        } else {
            name
        }
    }

    fn a(&self) -> String {
        self.modified(self.reg(self.field(24, 8)), A_NEG, A_ABS, self.reuse(0))
    }

    fn slot(&self, source: Source) -> Slot {
        use Form::*;
        match (self.w.form(), source) {
            (RegisterRegister, Source::B) => Slot::SecondRegister,
            (RegisterImmediate | RegisterConstant | RegisterUniform, Source::B) => {
                Slot::ThirdRegister
            }
            (ImmediateRegister, Source::B) | (RegisterImmediate, Source::C) => Slot::Immediate,
            (ConstantRegister, Source::B) | (RegisterConstant, Source::C) => Slot::Constant,
            (UniformRegister, Source::B) | (RegisterUniform, Source::C) => Slot::UniformRegister,
            _ => Slot::ThirdRegister,
        }
    }

    /// Source B or C; an immediate prints as `imm` says.
    fn source(&self, source: Source, imm: Imm) -> String {
        self.source_part(source, imm, "")
    }

    /// Source B or C with `part` (a byte or half selection such as `.B1`)
    /// after a register's name.
    fn source_part(&self, source: Source, imm: Imm, part: &str) -> String {
        let reuse = self.reuse(if source == Source::B { 1 } else { 2 });
        match self.slot(source) {
            Slot::SecondRegister => self.modified(
                self.reg(self.field(32, 8)) + part,
                SECOND_NEG,
                SECOND_ABS,
                reuse,
            ),
            Slot::ThirdRegister => self.modified(
                self.reg(self.field(64, 8)) + part,
                THIRD_NEG,
                THIRD_ABS,
                reuse,
            ),
            Slot::Immediate => immediate(self.field(32, 32) as u32, imm),
            Slot::Constant => self.modified(self.constant(), SECOND_NEG, SECOND_ABS, ""),
            Slot::UniformRegister => self.modified(
                uniform_register(self.field(32, 6)) + part,
                SECOND_NEG,
                SECOND_ABS,
                "",
            ),
        }
    }

    fn b(&self, imm: Imm) -> String {
        self.source(Source::B, imm)
    }

    fn c(&self, imm: Imm) -> String {
        self.source(Source::C, imm)
    }

    /// Whether source B or C is register `index` with no modifier.
    fn is_register(&self, source: Source, index: u64) -> bool {
        match self.slot(source) {
            Slot::SecondRegister => self.field(32, 8) == index && !self.bit(SECOND_NEG),
            Slot::ThirdRegister => self.field(64, 8) == index && !self.bit(THIRD_NEG),
            _ => false,
        }
    }

    /// Source B's immediate, if it is one.
    fn b_immediate(&self) -> Option<u32> {
        matches!(self.slot(Source::B), Slot::Immediate).then(|| self.field(32, 32) as u32)
    }

    /// The constant of the second slot.
    fn constant(&self) -> String {
        let offset = self.field(38, 16);
        if self.bit(91) {
            format!("c[{}][{offset:#x}]", uniform_register(self.field(32, 6)))
        } else {
            format!("c[{:#x}][{offset:#x}]", self.field(54, 5))
        }
    }

    /// The text of the instruction.
    fn finish(&self, mnemonic: &str, operands: &[String]) -> String {
        let mut text = self.guard();
        text.push_str(mnemonic);
        if !operands.is_empty() {
            text.push(' ');
            text.push_str(&operands.join(", "));
        }
        text
    }

    fn guard(&self) -> String {
        let index = self.field(12, 3);
        let not = self.bit(15);
        if index == 7 && !not {
            return String::new();
        }
        format!("@{}{} ", if not { "!" } else { "" }, self.pred(index))
    }
}

fn uniform_register(index: u64) -> String {
    if index == 63 {
        "URZ".into()
    } else {
        format!("UR{index}")
    }
}

fn immediate(value: u32, imm: Imm) -> String {
    match imm {
        Imm::Signed => signed_hex(i64::from(value as i32)),
        Imm::Hex => format!("{value:#x}"),
        Imm::Float => {
            let value = f32::from_bits(value);
            if value.is_nan() {
                return if value.is_sign_negative() {
                    "-QNAN"
                } else {
                    "+QNAN"
                }
                .into();
            }
            float(f64::from(value))
        }
        Imm::DoubleHigh => float(f64::from_bits(u64::from(value) << 32)),
    }
}

fn signed_hex(value: i64) -> String {
    if value < 0 {
        format!("-{:#x}", value.unsigned_abs())
    } else {
        format!("{value:#x}")
    }
}

/// A float as the disassembler prints it (see the module documentation).
fn float(value: f64) -> String {
    if value.is_infinite() {
        return if value > 0.0 { "+INF " } else { "-INF " }.into();
    }
    if value.fract() == 0.0 && value.abs() >= 2f64.powi(31) {
        c_exponent(value, 20)
    } else {
        c_general(value, 20)
    }
}

/// C's `%.{precision}e`.
fn c_exponent(value: f64, precision: usize) -> String {
    let text = format!("{value:.precision$e}");
    let (mantissa, exponent) = text.split_once('e').expect("exponent form");
    with_c_exponent(mantissa, exponent.parse().expect("an exponent"))
}

fn with_c_exponent(mantissa: &str, exponent: i32) -> String {
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.unsigned_abs())
}

/// C's `%.{precision}g`.
fn c_general(value: f64, precision: usize) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let text = format!("{value:.0$e}", precision - 1);
    let (mantissa, exponent) = text.split_once('e').expect("exponent form");
    let exponent: i32 = exponent.parse().expect("an exponent");
    if exponent < -4 || exponent >= precision as i32 {
        with_c_exponent(strip_zeros(mantissa), exponent)
    } else {
        let decimals = (precision as i32 - 1 - exponent) as usize;
        strip_zeros(&format!("{value:.decimals$}")).into()
    }
}

/// `text` without trailing zeros after its decimal point, and without
/// the point if nothing follows it.
fn strip_zeros(text: &str) -> &str {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        text
    }
}

const INTEGER_COMPARE: [&str; 8] = ["F", "LT", "EQ", "LE", "GT", "NE", "GE", "T"];
const FLOAT_COMPARE: [&str; 16] = [
    "F", "LT", "EQ", "LE", "GT", "NE", "GE", "NUM", "NAN", "LTU", "EQU", "LEU", "GTU", "NEU",
    "GEU", "T",
];
const PREDICATE_OPERATION: [&str; 4] = ["AND", "OR", "XOR", "?"];
const ROUNDING: [&str; 4] = ["", ".RM", ".RP", ".RZ"];

/// The instruction at `address` as NVIDIA's disassembler prints it,
/// without the terminating semicolon; `None` for an operation this
/// disassembler does not know.
pub fn disassemble(w: Instruction, address: u64) -> Option<String> {
    let t = Text::new(w);
    Some(match w.operation() {
        0x002 => mov(t),
        0x005 => cs2r(t)?,
        0x007 | 0x087 => select(t),
        0x008 => fsel(t),
        0x009 => fmnmx(t),
        0x00b => fsetp(t),
        0x00c | 0x08c => isetp(t),
        0x010 | 0x090 => iadd3(t),
        0x011 | 0x091 => lea(t),
        0x012 | 0x092 => lop3(t),
        0x016 | 0x096 => prmt(t),
        0x017 => imnmx(t),
        0x019 | 0x099 => shf(t),
        0x020 => fmul(t),
        0x021 => fadd(t),
        0x023 => ffma(t),
        0x024 | 0x025 | 0x027 | 0x0a4 | 0x0a5 | 0x0a7 => imad(t),
        0x082 => umov(t),
        0x0b9 => uldc(t),
        0x100 => flo(t),
        0x104 | 0x110 => f2f(t),
        0x105 | 0x111 => f2i(t),
        0x106 | 0x112 => i2f(t),
        0x107 | 0x113 => frnd(t),
        0x108 => mufu(t)?,
        0x109 => popc(t),
        0x118 => t.finish("NOP", &[]),
        0x119 => s2r(t, false)?,
        0x1c3 => s2r(t, true)?,
        0x141 => bsync(t),
        0x145 => bssy(t, address),
        // With bit 91 set it is BRA.DIV/BRA.CONV, not modeled.
        0x147 if !w.bit(91) => bra(t, address),
        0x148 => warpsync(t),
        0x14d => exit(t),
        0x182 => ldc(t),
        0x180 => global_memory(t, "LD", Access::GenericLoad),
        0x181 => global_memory(t, "LDG", Access::Load),
        0x185 => global_memory(t, "ST", Access::GenericStore),
        0x186 => global_memory(t, "STG", Access::Store),
        0x183 => local_memory(t, "LDL", false, true),
        0x184 => local_memory(t, "LDS", false, false),
        0x187 => local_memory(t, "STL", true, true),
        0x188 => local_memory(t, "STS", true, false),
        0x189 => shfl(t),
        0x160 | 0x161 => texture(t, Texture::Tex),
        0x163 | 0x164 => texture(t, Texture::Tld4),
        0x166 | 0x167 => texture(t, Texture::Tld),
        0x16c | 0x16d => texture(t, Texture::Txd),
        0x16f | 0x170 => txq(t),
        _ => return None,
    })
}

/// The name of an operation that has a uniform twin.
fn name(t: &Text, plain: &str) -> String {
    if t.uniform {
        format!("U{plain}")
    } else {
        plain.into()
    }
}

/// `MOV`: NAK `OpMov`; bits 72-75 are the quad lane mask, printed when
/// not all four.
fn mov(t: Text) -> String {
    let mut operands = vec![t.dst(), t.b(Imm::Hex)];
    let lanes = t.field(72, 4);
    if lanes != 0xf {
        operands.push(format!("{lanes:#x}"));
    }
    t.finish("MOV", &operands)
}

/// `UMOV` (NAK `OpMov`, uniform): a register (form 6) or an immediate.
fn umov(t: Text) -> String {
    let source = if t.w.form() == Form::UniformRegister {
        uniform_register(t.field(32, 6))
    } else {
        immediate(t.field(32, 32) as u32, Imm::Hex)
    };
    t.finish("UMOV", &[t.dst(), source])
}

/// `IADD3` (NAK `OpIAdd3`, `OpIAdd3X`): carry outs at 81 and 84, `.X`
/// (bit 74) with carry ins at 87 and 77.
fn iadd3(t: Text) -> String {
    let x = t.bit(74);
    let t = if x { t.complement() } else { t }.with(Modifiers::NEGATION);
    let mut operands = vec![t.dst()];
    if let Some(first) = t.pred_dst(81) {
        operands.push(first);
        operands.extend(t.pred_dst(84));
    } else if let Some(second) = t.pred_dst(84) {
        operands.push(t.pred(7));
        operands.push(second);
    }
    operands.extend([t.a(), t.b(Imm::Signed), t.c(Imm::Signed)]);
    if x {
        operands.extend([t.pred_src(87, 90), t.pred_src(77, 80)]);
    }
    let mnemonic = name(&t, "IADD3") + if x { ".X" } else { "" };
    t.finish(&mnemonic, &operands)
}

/// `IMAD` (0x024), `IMAD.WIDE` (0x025), `IMAD.HI` (0x027) and their
/// uniform twins (NAK `OpIMad`, `OpIMad64`): bit 73 signed, 74 `.X` with
/// its carry in at 87, carry out at 81. Without `.X` the disassembler
/// names special cases of the plain form: `.MOV` (A and B RZ, or B the
/// immediate 1 and C RZ), `.IADD` (signed, B the immediate 1), `.SHL`
/// (unsigned, B an immediate power of two, C RZ).
fn imad(t: Text) -> String {
    let signed = t.bit(73);
    let x = t.bit(74);
    let t = if x { t.complement() } else { t }.with(Modifiers::NEGATION);
    let mut mnemonic = name(&t, "IMAD")
        + match t.w.operation() & 0x7f {
            0x25 => ".WIDE",
            0x27 => ".HI",
            _ => "",
        };
    let mut alias = "";
    if t.w.operation() & 0x7f == 0x24 && !x {
        let rz = if t.uniform { 63 } else { 255 };
        let a_rz = t.field(24, 8) == rz && !t.bit(A_NEG);
        let c_rz = t.is_register(Source::C, rz);
        let b = t.b_immediate();
        let moves_c = a_rz && t.is_register(Source::B, rz) && t.w.form() != Form::RegisterUniform;
        if moves_c || (b == Some(1) && c_rz) {
            alias = ".MOV";
        } else if b == Some(1) && signed {
            alias = ".IADD";
        } else if b.is_some_and(u32::is_power_of_two) && c_rz && !signed {
            alias = ".SHL";
        }
    }
    mnemonic.push_str(alias);
    if !signed {
        mnemonic.push_str(".U32");
    }
    if x {
        mnemonic.push_str(".X");
    }
    let mut operands = vec![t.dst()];
    operands.extend(t.pred_dst(81));
    operands.extend([t.a(), t.b(Imm::Signed), t.c(Imm::Signed)]);
    if x {
        operands.push(t.pred_src(87, 90));
    }
    t.finish(&mnemonic, &operands)
}

/// `LEA` (NAK `OpLea`, `OpLeaX`): `.HI` (bit 80) takes the high word from
/// C, unless `.SX32` (bit 73) sign-extends A; `.X` (74) with its carry in
/// at 87; carry out at 81; the shift in bits 75-79, which leaves the third
/// slot no negation.
fn lea(t: Text) -> String {
    let (hi, x, sx32) = (t.bit(80), t.bit(74), t.bit(73));
    let t = if x { t.complement() } else { t }.with(Modifiers::of(&[A_NEG, SECOND_NEG]));
    let mut mnemonic = name(&t, "LEA");
    for (on, modifier) in [(hi, ".HI"), (x, ".X"), (sx32, ".SX32")] {
        if on {
            mnemonic.push_str(modifier);
        }
    }
    let mut operands = vec![t.dst()];
    operands.extend(t.pred_dst(81));
    operands.extend([t.a(), t.b(Imm::Hex)]);
    if hi && !sx32 {
        operands.push(t.c(Imm::Hex));
    }
    operands.push(format!("{:#x}", t.field(75, 5)));
    if x {
        operands.push(t.pred_src(87, 90));
    }
    t.finish(&mnemonic, &operands)
}

/// `LOP3.LUT` (NAK `OpLop3`): the table in bits 72-79, `.PAND` bit 80,
/// predicate out at 81 (printed before the register), predicate in at
/// 87. Only the second slot has a negation (complement) bit.
fn lop3(t: Text) -> String {
    let t = t.complement().with(Modifiers::of(&[SECOND_NEG]));
    let mut operands = Vec::new();
    operands.extend(t.pred_dst(81));
    operands.extend([
        t.dst(),
        t.a(),
        t.b(Imm::Hex),
        t.c(Imm::Hex),
        format!("{:#x}", t.field(72, 8)),
        t.pred_src(87, 90),
    ]);
    let mnemonic = name(&t, "LOP3") + ".LUT" + if t.bit(80) { ".PAND" } else { "" };
    t.finish(&mnemonic, &operands)
}

/// `SHF` (NAK `OpShf`): right (76), wrap (75), the type (73-74: S64,
/// U64, S32, U32), `.HI` (80). No negations.
fn shf(t: Text) -> String {
    let mut mnemonic = name(&t, "SHF") + if t.bit(76) { ".R" } else { ".L" };
    if t.bit(75) {
        mnemonic.push_str(".W");
    }
    mnemonic.push_str([".S64", ".U64", ".S32", ".U32"][t.field(73, 2) as usize]);
    if t.bit(80) {
        mnemonic.push_str(".HI");
    }
    let operands = [t.dst(), t.a(), t.b(Imm::Hex), t.c(Imm::Hex)];
    t.finish(&mnemonic, &operands)
}

/// `PRMT` (NAK `OpPrmt`): the mode in bits 72-74. No negations.
fn prmt(t: Text) -> String {
    let mode = [".F4E", ".B4E", ".RC8", ".ECL", ".ECR", ".RC16", ".?"];
    let mut mnemonic = name(&t, "PRMT");
    if let Some(index) = (t.field(72, 3) as usize).checked_sub(1) {
        mnemonic.push_str(mode[index]);
    }
    let operands = [t.dst(), t.a(), t.b(Imm::Hex), t.c(Imm::Hex)];
    t.finish(&mnemonic, &operands)
}

/// `SEL`/`USEL` (NAK `OpSel`): the predicate at 87.
fn select(t: Text) -> String {
    let t = t.with(Modifiers::NEGATION);
    let operands = [t.dst(), t.a(), t.b(Imm::Hex), t.pred_src(87, 90)];
    t.finish(&name(&t, "SEL"), &operands)
}

/// `ISETP`/`UISETP` (NAK `OpISetP`): the comparison in 76-78, signed 73,
/// the combining operation in 74-75, `.EX` (72) with its low comparison
/// predicate at 68, destinations at 81 and 84, accumulator at 87.
/// Immediates print signed whatever the comparison.
fn isetp(t: Text) -> String {
    let ex = t.bit(72);
    let t = t.with(Modifiers::of(&[SECOND_NEG, THIRD_NEG]));
    let mut mnemonic = format!(
        "{}.{}",
        name(&t, "ISETP"),
        INTEGER_COMPARE[t.field(76, 3) as usize]
    );
    if !t.bit(73) {
        mnemonic.push_str(".U32");
    }
    mnemonic.push('.');
    mnemonic.push_str(PREDICATE_OPERATION[t.field(74, 2) as usize]);
    if ex {
        mnemonic.push_str(".EX");
    }
    let mut operands = vec![
        t.pred(t.field(81, 3)),
        t.pred(t.field(84, 3)),
        t.a(),
        t.b(Imm::Signed),
        t.pred_src(87, 90),
    ];
    if ex {
        operands.push(t.pred_src(68, 71));
    }
    t.finish(&mnemonic, &operands)
}

/// `IMNMX` (NAK `OpIMnMx`): signed 73, the minimum-selecting predicate at
/// 87. Immediates print signed when the comparison is.
fn imnmx(t: Text) -> String {
    let signed = t.bit(73);
    let t = t.with(Modifiers::NEGATION);
    let imm = if signed { Imm::Signed } else { Imm::Hex };
    let operands = [t.dst(), t.a(), t.b(imm), t.pred_src(87, 90)];
    t.finish(if signed { "IMNMX" } else { "IMNMX.U32" }, &operands)
}

/// The rounding, saturation and denormal modifiers of a float operation:
/// `.FTZ` (80), `.DNZ` (76, where `dnz`), the rounding (78-79), `.SAT`
/// (77).
fn float_modifiers(t: &Text, dnz: bool) -> String {
    let mut modifiers = String::new();
    if t.bit(80) {
        modifiers.push_str(".FTZ");
    }
    if dnz && t.bit(76) {
        modifiers.push_str(".DNZ");
    }
    modifiers.push_str(ROUNDING[t.field(78, 2) as usize]);
    if t.bit(77) {
        modifiers.push_str(".SAT");
    }
    modifiers
}

/// `FFMA` (NAK `OpFFma`).
fn ffma(t: Text) -> String {
    let t = t.with(Modifiers::ALL);
    let operands = [t.dst(), t.a(), t.b(Imm::Float), t.c(Imm::Float)];
    t.finish(&format!("FFMA{}", float_modifiers(&t, true)), &operands)
}

/// `FADD` (NAK `OpFAdd`): its second source is the C of an `FFMA` with B
/// one, so its reuse flag is C's (bit 124) even when it is a register in
/// the second slot (form 1).
fn fadd(t: Text) -> String {
    let t = t.with(Modifiers::ALL);
    let second = match t.w.form() {
        Form::RegisterRegister => {
            t.modified(t.reg(t.field(32, 8)), SECOND_NEG, SECOND_ABS, t.reuse(2))
        }
        Form::ImmediateRegister => immediate(t.field(32, 32) as u32, Imm::Float),
        _ => t.c(Imm::Float),
    };
    let operands = [t.dst(), t.a(), second];
    t.finish(&format!("FADD{}", float_modifiers(&t, false)), &operands)
}

/// `FMUL` (NAK `OpFMul`): the scale in bits 84-86, 4 for none.
fn fmul(t: Text) -> String {
    let t = t.with(Modifiers::ALL);
    let scale = [".?", ".D8", ".D4", ".D2", "", ".M8", ".M4", ".M2"][t.field(84, 3) as usize];
    let operands = [t.dst(), t.a(), t.b(Imm::Float)];
    t.finish(
        &format!("FMUL{}{scale}", float_modifiers(&t, true)),
        &operands,
    )
}

/// `FSETP` (NAK `OpFSetP`): the comparison in 76-79, `.FTZ` 80, as
/// `ISETP` otherwise.
fn fsetp(t: Text) -> String {
    let t = t.with(Modifiers::ALL);
    let mnemonic = format!(
        "FSETP.{}{}.{}",
        FLOAT_COMPARE[t.field(76, 4) as usize],
        if t.bit(80) { ".FTZ" } else { "" },
        PREDICATE_OPERATION[t.field(74, 2) as usize]
    );
    let operands = [
        t.pred(t.field(81, 3)),
        t.pred(t.field(84, 3)),
        t.a(),
        t.b(Imm::Float),
        t.pred_src(87, 90),
    ];
    t.finish(&mnemonic, &operands)
}

/// `FSEL` (NAK `OpFSel`).
fn fsel(t: Text) -> String {
    let t = t.with(Modifiers::ALL);
    let operands = [t.dst(), t.a(), t.b(Imm::Float), t.pred_src(87, 90)];
    t.finish(if t.bit(80) { "FSEL.FTZ" } else { "FSEL" }, &operands)
}

/// `FMNMX` (NAK `OpFMnMx`): `.FTZ` 80, `.NAN` 81, `.XORSIGN` 82.
fn fmnmx(t: Text) -> String {
    let t = t.with(Modifiers::ALL);
    let mut mnemonic = String::from("FMNMX");
    for (bit, modifier) in [(80, ".FTZ"), (81, ".NAN"), (82, ".XORSIGN")] {
        if t.bit(bit) {
            mnemonic.push_str(modifier);
        }
    }
    let operands = [t.dst(), t.a(), t.b(Imm::Float), t.pred_src(87, 90)];
    t.finish(&mnemonic, &operands)
}

/// `MUFU` (NAK `OpMuFu`): the function in bits 74-77; the 64H forms take
/// the high word of a double.
fn mufu(t: Text) -> Option<String> {
    const FUNCTIONS: [&str; 10] = [
        "COS", "SIN", "EX2", "LG2", "RCP", "RSQ", "RCP64H", "RSQ64H", "SQRT", "TANH",
    ];
    let t = t.with(Modifiers::of(&[
        SECOND_NEG, SECOND_ABS, THIRD_NEG, THIRD_ABS,
    ]));
    let function = *FUNCTIONS.get(t.field(74, 4) as usize)?;
    let imm = if function.ends_with("64H") {
        Imm::DoubleHigh
    } else {
        Imm::Float
    };
    let operands = [t.dst(), t.b(imm)];
    Some(t.finish(&format!("MUFU.{function}"), &operands))
}

/// `POPC` (NAK `OpPopC`).
fn popc(t: Text) -> String {
    let t = t.complement().with(Modifiers::of(&[SECOND_NEG, THIRD_NEG]));
    let operands = [t.dst(), t.b(Imm::Hex)];
    t.finish("POPC", &operands)
}

/// `FLO` (NAK `OpFlo`): signed 73, `.SH` 74, predicate out at 81.
fn flo(t: Text) -> String {
    let t = t.complement().with(Modifiers::of(&[SECOND_NEG, THIRD_NEG]));
    let mut operands = vec![t.dst()];
    operands.extend(t.pred_dst(81));
    operands.push(t.b(Imm::Hex));
    let mnemonic = format!(
        "FLO{}{}",
        if t.bit(73) { "" } else { ".U32" },
        if t.bit(74) { ".SH" } else { "" }
    );
    t.finish(&mnemonic, &operands)
}

/// Name of system register `index`: those the corpus shows, those the
/// Maxwell interpreter reads with the same numbers (`maxwell::shader`,
/// `S2R`: 18, 19, 29, 32), and the clocks next to SR_CLOCKLO; `None`
/// for others, whose names are not established here.
fn system_register(index: u64) -> Option<&'static str> {
    Some(match index {
        0 => "SR_LANEID",
        3 => "SR_VIRTID",
        18 => "SR_Y_DIRECTION",
        19 => "SR_THREAD_KILL",
        29 => "SR_INVOCATION_INFO",
        32 => "SR_TID",
        33 => "SR_TID.X",
        34 => "SR_TID.Y",
        35 => "SR_TID.Z",
        37 => "SR_CTAID.X",
        38 => "SR_CTAID.Y",
        39 => "SR_CTAID.Z",
        56 => "SR_EQMASK",
        57 => "SR_LTMASK",
        58 => "SR_LEMASK",
        59 => "SR_GTMASK",
        60 => "SR_GEMASK",
        67 => "SR_VIRTUALSMID",
        80 => "SR_CLOCKLO",
        81 => "SR_CLOCKHI",
        82 => "SR_GLOBALTIMERLO",
        83 => "SR_GLOBALTIMERHI",
        255 => "SRZ",
        _ => return None,
    })
}

/// `S2R`, or `S2UR` into a uniform register (NAK `OpS2R`): the register
/// in bits 72-79.
fn s2r(t: Text, uniform: bool) -> Option<String> {
    let (mnemonic, dst) = if uniform {
        ("S2UR", uniform_register(t.field(16, 6)))
    } else {
        ("S2R", t.dst())
    };
    let register = system_register(t.field(72, 8))?;
    Some(t.finish(mnemonic, &[dst, register.into()]))
}

/// `CS2R` (NAK `OpCS2R`): bit 80 clear for `.32`.
fn cs2r(t: Text) -> Option<String> {
    let mnemonic = if t.bit(80) { "CS2R" } else { "CS2R.32" };
    let register = system_register(t.field(72, 8))?;
    Some(t.finish(mnemonic, &[t.dst(), register.into()]))
}

/// Load sizes of `LDC`/`ULDC` (bits 73-75).
const CONSTANT_SIZE: [&str; 8] = [".U8", ".S8", ".U16", ".S16", "", ".64", ".?", ".?"];

/// `LDC` (NAK `OpLdc`): the size, the mode (78-79), the bank (54-58) and
/// a signed 16-bit offset (38-53) from register A, which prints only when
/// it is not RZ or the offset is 0.
fn ldc(t: Text) -> String {
    let mode = ["", ".IL", ".IS", ".ISL"][t.field(78, 2) as usize];
    let base = t.field(24, 8);
    let offset = t.field(38, 16);
    let bank = t.field(54, 5);
    let address = if base == 255 && offset != 0 {
        format!("{offset:#x}")
    } else {
        let offset = offset as u16 as i16;
        match offset {
            0 => t.reg(base),
            ..0 => format!("{}+-{:#x}", t.reg(base), offset.unsigned_abs()),
            _ => format!("{}+{offset:#x}", t.reg(base)),
        }
    };
    let mnemonic = format!("LDC{}{mode}", CONSTANT_SIZE[t.field(73, 3) as usize]);
    t.finish(&mnemonic, &[t.dst(), format!("c[{bank:#x}][{address}]")])
}

/// `ULDC` (NAK `OpLdc`, uniform).
fn uldc(t: Text) -> String {
    let mnemonic = format!("ULDC{}", CONSTANT_SIZE[t.field(73, 3) as usize]);
    let constant = format!("c[{:#x}][{:#x}]", t.field(54, 5), t.field(38, 16));
    t.finish(&mnemonic, &[t.dst(), constant])
}

/// A branch target: the offset (signed, in words) after the instruction.
fn target(t: &Text, address: u64, count: u32) -> u64 {
    let offset = t.field(34, count) as i64;
    let offset = (offset << (64 - count)) >> (64 - count);
    address.wrapping_add(16).wrapping_add_signed(offset * 4)
}

/// `BRA` (NAK `OpBra`): `.U` (32), the condition at 87, the target in
/// bits 34-81.
fn bra(t: Text, address: u64) -> String {
    let mut operands = Vec::new();
    let condition = t.pred_src(87, 90);
    if condition != "PT" {
        operands.push(condition);
    }
    operands.push(format!("{:#x}", target(&t, address, 48)));
    t.finish(if t.bit(32) { "BRA.U" } else { "BRA" }, &operands)
}

/// `BSSY` (NAK `OpBSSy`): the convergence barrier in bits 16-19, the
/// target in 34-63.
fn bssy(t: Text, address: u64) -> String {
    let operands = [
        format!("B{}", t.field(16, 4)),
        format!("{:#x}", target(&t, address, 30)),
    ];
    t.finish("BSSY", &operands)
}

/// `BSYNC` (NAK `OpBSync`): the barrier, the condition at 87.
fn bsync(t: Text) -> String {
    let mut operands = vec![format!("B{}", t.field(16, 4))];
    let condition = t.pred_src(87, 90);
    if condition != "PT" {
        operands.push(condition);
    }
    t.finish("BSYNC", &operands)
}

/// `EXIT` (NAK `OpExit`): the condition at 87.
fn exit(t: Text) -> String {
    let condition = t.pred_src(87, 90);
    let operands = if condition == "PT" {
        vec![]
    } else {
        vec![condition]
    };
    t.finish("EXIT", &operands)
}

/// `WARPSYNC` (NAK `OpWarpSync`): the mask a register (form 1) or an
/// immediate, `.EXCLUSIVE` bit 86, the condition at 87.
fn warpsync(t: Text) -> String {
    let mut operands = Vec::new();
    let condition = t.pred_src(87, 90);
    if condition != "PT" {
        operands.push(condition);
    }
    operands.push(if t.w.form() == Form::RegisterRegister {
        t.reg(t.field(32, 8))
    } else {
        format!("{:#x}", t.field(32, 32))
    });
    t.finish(
        if t.bit(86) {
            "WARPSYNC.EXCLUSIVE"
        } else {
            "WARPSYNC"
        },
        &operands,
    )
}

/// Float sizes (bits 75-76 for a destination, 84-85 for a source).
const FLOAT_SIZE: [&str; 4] = [".?", ".F16", ".F32", ".F64"];
/// Integer rounding of `F2I` and `FRND` (bits 78-79).
const INTEGER_ROUNDING: [&str; 4] = ["", ".FLOOR", ".CEIL", ".TRUNC"];

fn integer_type(signed: bool, size: u64) -> String {
    format!("{}{}", if signed { ".S" } else { ".U" }, 8 << size)
}

/// Source B of a conversion: a register with the byte (8-bit types) or
/// half (16-bit) that bits 60-61 select, as `.B1`-`.B3`, `.H1`.
fn converted(t: &Text, bits: u64, imm: Imm) -> String {
    let select = t.field(60, 2);
    let part = match (select, bits) {
        (0, _) => String::new(),
        (_, 8) => format!(".B{select}"),
        _ => format!(".H{select}"),
    };
    t.source_part(Source::B, imm, &part)
}

/// `I2F` (NAK `OpI2F`; 0x112 when a type has 64 bits): the destination
/// size (75-76, F32 unnamed), the source's signedness (74) and size
/// (84-85, S32 unnamed), the rounding.
fn i2f(t: Text) -> String {
    let t = t.with(Modifiers::of(&[SECOND_NEG, THIRD_NEG]));
    let (destination, signed, size) = (t.field(75, 2), t.bit(74), t.field(84, 2));
    let mut mnemonic = String::from("I2F");
    if destination != 2 {
        mnemonic.push_str(FLOAT_SIZE[destination as usize]);
    }
    if !(signed && size == 2) {
        mnemonic.push_str(&integer_type(signed, size));
    }
    mnemonic.push_str(ROUNDING[t.field(78, 2) as usize]);
    let operands = [t.dst(), converted(&t, 8 << size, Imm::Signed)];
    t.finish(&mnemonic, &operands)
}

/// `F2I` (NAK `OpF2I`; 0x111 when a type has 64 bits): `.FTZ` (80), the
/// destination's signedness (72) and size (75-76, S32 unnamed), the
/// source size (84-85, F32 unnamed), the rounding, `.NTZ` (77).
fn f2i(t: Text) -> String {
    let t = t.with(Modifiers::of(&[
        SECOND_NEG, SECOND_ABS, THIRD_NEG, THIRD_ABS,
    ]));
    let (signed, destination, source) = (t.bit(72), t.field(75, 2), t.field(84, 2));
    let mut mnemonic = String::from("F2I");
    if t.bit(80) {
        mnemonic.push_str(".FTZ");
    }
    if !(signed && destination == 2) {
        mnemonic.push_str(&integer_type(signed, destination));
    }
    if source != 2 {
        mnemonic.push_str(FLOAT_SIZE[source as usize]);
    }
    mnemonic.push_str(INTEGER_ROUNDING[t.field(78, 2) as usize]);
    if t.bit(77) {
        mnemonic.push_str(".NTZ");
    }
    let bits = if source == 1 { 16 } else { 32 };
    let operands = [t.dst(), converted(&t, bits, Imm::Float)];
    t.finish(&mnemonic, &operands)
}

/// `F2F` (NAK `OpF2F`; 0x110 when a type has 64 bits): `.FTZ`, both
/// sizes always named (BF16 when bit 77 is set), the rounding.
fn f2f(t: Text) -> String {
    let t = t.with(Modifiers::of(&[
        SECOND_NEG, SECOND_ABS, THIRD_NEG, THIRD_ABS,
    ]));
    let source = t.field(84, 2);
    let destination = if t.bit(77) {
        ".BF16"
    } else {
        FLOAT_SIZE[t.field(75, 2) as usize]
    };
    let mnemonic = format!(
        "F2F{}{destination}{}{}",
        if t.bit(80) { ".FTZ" } else { "" },
        FLOAT_SIZE[source as usize],
        ROUNDING[t.field(78, 2) as usize]
    );
    let bits = if source == 1 { 16 } else { 32 };
    let operands = [t.dst(), converted(&t, bits, Imm::Float)];
    t.finish(&mnemonic, &operands)
}

/// `FRND` (NAK `OpFRnd`; 0x113 for F64): `.FTZ`, the size (75-76, F32
/// unnamed), the integer rounding.
fn frnd(t: Text) -> String {
    let t = t.with(Modifiers::of(&[
        SECOND_NEG, SECOND_ABS, THIRD_NEG, THIRD_ABS,
    ]));
    let size = t.field(75, 2);
    let mnemonic = format!(
        "FRND{}{}{}",
        if t.bit(80) { ".FTZ" } else { "" },
        if size == 2 {
            ""
        } else {
            FLOAT_SIZE[size as usize]
        },
        INTEGER_ROUNDING[t.field(78, 2) as usize]
    );
    let operands = [t.dst(), t.b(Imm::Float)];
    t.finish(&mnemonic, &operands)
}

/// `SHFL` (NAK `OpShfl`): the mode (58-59), the lane a register (32,
/// forms 1 and 2) or an immediate (53-57), the clamp a register (64,
/// forms 1 and 4) or an immediate (40-52), the in-bounds predicate at
/// 81. The corpus shows no reuse flag printed for it.
fn shfl(t: Text) -> String {
    let form = t.field(9, 3);
    let lane = if matches!(form, 1 | 2) {
        t.reg(t.field(32, 8))
    } else {
        format!("{:#x}", t.field(53, 5))
    };
    let clamp = if matches!(form, 1 | 4) {
        t.reg(t.field(64, 8))
    } else {
        format!("{:#x}", t.field(40, 13))
    };
    let mode = ["IDX", "UP", "DOWN", "BFLY"][t.field(58, 2) as usize];
    let operands = [
        t.pred(t.field(81, 3)),
        t.dst(),
        t.reg(t.field(24, 8)),
        lane,
        clamp,
    ];
    t.finish(&format!("SHFL.{mode}"), &operands)
}

/// Memory access sizes (bits 73-75).
const ACCESS_SIZE: [&str; 8] = [".U8", ".S8", ".U16", ".S16", "", ".64", ".128", ".U.128"];

/// The eviction priority (bits 84-86, NAK `set_eviction_priority`;
/// normal unnamed).
fn eviction(t: &Text) -> &'static str {
    [".EF", "", ".EL", ".LU", ".EU", ".NA", ".?", ".?"][t.field(84, 3) as usize]
}

/// An address: register A (with `wide`, a stride), the uniform register
/// at `uniform` (when given and not URZ), the signed 24-bit offset at
/// `offset`; `RZ` when all are absent.
fn address(t: &Text, wide: &str, uniform: Option<u32>, offset: u32) -> String {
    let mut parts = Vec::new();
    let base = t.field(24, 8);
    if base != 255 {
        parts.push(format!("R{base}{wide}"));
    }
    if let Some(low) = uniform {
        let index = t.field(low, 6);
        if index != 63 {
            parts.push(uniform_register(index));
        }
    }
    let offset = ((t.field(offset, 24) as i64) << 40) >> 40;
    if offset != 0 {
        parts.push(signed_hex(offset));
    }
    if parts.is_empty() {
        "RZ".into()
    } else {
        parts.join("+")
    }
}

/// What a global or generic memory access is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Access {
    Load,
    Store,
    GenericLoad,
    GenericStore,
}

/// `LDG`, `STG`, `LD`, `ST` (NAK `OpLd`, `OpSt`): `.E` (72: a 64-bit
/// address), the eviction priority, `.LTC128B` (69, loads), the size, the
/// order and scope (77-80: 4 `.CONSTANT`, 5 `.STRONG.SM`, 7
/// `.STRONG.GPU`, 0xa `.STRONG.SYS`; NAK `set_mem_order` for SM 8.0 and
/// later). With bit 91 a uniform register at 32 (loads) or 64 (stores)
/// adds to the address, and register A prints `.64` (bit 90) or `.U32`;
/// with bit 101 that uniform register is instead the memory descriptor,
/// `desc[URn][address]`. A store's data is at 32, the offset at 40,
/// except for generic accesses without a uniform register, whose offset
/// is at 32 and stored data at 64. Global loads end with a predicate
/// encoded backwards at 64 (7 minus the field, NAK
/// `set_rev_pred_src`), negated by 67, printed unless PT.
fn global_memory(t: Text, mnemonic: &str, access: Access) -> String {
    const ORDER: [&str; 16] = [
        "",
        ".?",
        ".?",
        ".?",
        ".CONSTANT",
        ".STRONG.SM",
        ".?",
        ".STRONG.GPU",
        ".?",
        ".?",
        ".STRONG.SYS",
        ".?",
        ".?",
        ".?",
        ".?",
        ".?",
    ];
    let store = matches!(access, Access::Store | Access::GenericStore);
    let generic = matches!(access, Access::GenericLoad | Access::GenericStore);
    let (uniform, descriptor) = (t.bit(91), t.bit(101));
    let mut mnemonic = String::from(mnemonic);
    if t.bit(72) {
        mnemonic.push_str(".E");
    }
    mnemonic.push_str(eviction(&t));
    if t.bit(69) && !store {
        mnemonic.push_str(".LTC128B");
    }
    mnemonic.push_str(ACCESS_SIZE[t.field(73, 3) as usize]);
    mnemonic.push_str(ORDER[t.field(77, 4) as usize]);
    let wide = if t.bit(90) {
        ".64"
    } else if uniform && !descriptor {
        ".U32"
    } else {
        ""
    };
    let late = generic && !uniform;
    let offset = if late { 32 } else { 40 };
    let uniform_at = if store { 64 } else { 32 };
    let place = if descriptor {
        format!(
            "desc[{}][{}]",
            uniform_register(t.field(uniform_at, 6)),
            address(&t, wide, None, offset)
        )
    } else {
        format!(
            "[{}]",
            address(&t, wide, uniform.then_some(uniform_at), offset)
        )
    };
    let mut operands = Vec::new();
    if store {
        operands.push(place);
        operands.push(t.reg(t.field(if late { 64 } else { 32 }, 8)));
    } else {
        operands.push(t.dst());
        operands.push(place);
        if !generic {
            let index = 7 - t.field(64, 3);
            let not = t.bit(67);
            if index != 7 || not {
                operands.push(format!("{}{}", if not { "!" } else { "" }, t.pred(index)));
            }
        }
    }
    t.finish(&mnemonic, &operands)
}

/// `LDS`, `STS`, `LDL`, `STL` (NAK `OpLd`, `OpSt`): the eviction priority
/// (local only), the size, register A with the stride of bits 78-79
/// (`.X4`, `.X8`, `.X16`), with bit 91 a uniform register at 32 (loads)
/// or 64 (stores), the offset at 40; a store's data at 32.
fn local_memory(t: Text, mnemonic: &str, store: bool, local: bool) -> String {
    let mut mnemonic = String::from(mnemonic);
    if local {
        mnemonic.push_str(eviction(&t));
    }
    mnemonic.push_str(ACCESS_SIZE[t.field(73, 3) as usize]);
    let stride = ["", ".X4", ".X8", ".X16"][t.field(78, 2) as usize];
    let uniform = t.bit(91).then_some(if store { 64 } else { 32 });
    let place = format!("[{}]", address(&t, stride, uniform, 40));
    let operands = if store {
        [place, t.reg(t.field(32, 8))]
    } else {
        [t.dst(), place]
    };
    t.finish(&mnemonic, &operands)
}

/// Which texture operation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Texture {
    Tex,
    Tld,
    Tld4,
    Txd,
}

/// The texture an operation names, after its sources: from a constant
/// buffer (form 5: bank 54-58, then the 14-bit index of the handle at
/// 40-53, both as the raw fields), through a uniform register (form 7:
/// the register at 40-45, then bits 54-58), or bindless (form 1, `.B`:
/// the handle is in the sources; nothing printed).
fn texture_handle(t: &Text) -> Vec<String> {
    match t.field(9, 3) {
        5 => vec![
            format!("{:#x}", t.field(54, 5)),
            format!("{:#x}", t.field(40, 14)),
        ],
        7 => vec![
            uniform_register(t.field(40, 6)),
            format!("{:#x}", t.field(54, 5)),
        ],
        _ => Vec::new(),
    }
}

/// The second destination (64), the first (16), source A; the texture
/// operations print their destinations in that order.
fn texture_registers(t: &Text) -> Vec<String> {
    vec![t.reg(t.field(64, 8)), t.dst(), t.reg(t.field(24, 8))]
}

/// The channel mask (72-75), printed when not all four.
fn channel_mask(t: &Text) -> Option<String> {
    let mask = t.field(72, 4);
    (mask != 0xf).then(|| format!("{mask:#x}"))
}

/// `TEX`, `TLD`, `TLD4`, `TXD` (NAK `OpTex`, `OpTld`, `OpTld4`, `OpTxd`;
/// the bindless form one above the constant one): `.SCR` (60, not
/// `TXD`), `TLD4`'s component (87-88, `.R` to `.A`), `.B` when bindless,
/// the level of detail (87-89 for `TEX` and `TLD`: `.LZ`, `.LB`, `.LL`,
/// `.LC`, `.LB.LC`), `.AOFFI` (76; `TLD4` 76-77 with `.PTP`), `.DC` (78,
/// `TEX` and `TLD4`), `.MS` (78, `TLD`), `.NDV` (77, `TEX`), the
/// eviction priority (not `TLD`). Then the destinations, sources A and B
/// (B omitted when RZ: the corpus shows it so for `TLD`), the texture,
/// the dimension (61-63) and the channel mask.
fn texture(t: Text, operation: Texture) -> String {
    const DIMENSION: [&str; 8] = [
        "1D",
        "2D",
        "3D",
        "CUBE",
        "ARRAY_1D",
        "ARRAY_2D",
        "?",
        "ARRAY_CUBE",
    ];
    const LEVEL_OF_DETAIL: [&str; 8] = ["", ".LZ", ".LB", ".LL", ".LC", ".LB.LC", ".?", ".?"];
    let bindless = t.w.form() == Form::RegisterRegister;
    let mut mnemonic = String::from(match operation {
        Texture::Tex => "TEX",
        Texture::Tld => "TLD",
        Texture::Tld4 => "TLD4",
        Texture::Txd => "TXD",
    });
    if operation != Texture::Txd && t.bit(60) {
        mnemonic.push_str(".SCR");
    }
    if operation == Texture::Tld4 {
        mnemonic.push_str([".R", ".G", ".B", ".A"][t.field(87, 2) as usize]);
        if bindless {
            mnemonic.push_str(".B");
        }
        mnemonic.push_str(["", ".AOFFI", ".PTP", ".?"][t.field(76, 2) as usize]);
        if t.bit(78) {
            mnemonic.push_str(".DC");
        }
    } else {
        if bindless {
            mnemonic.push_str(".B");
        }
        if matches!(operation, Texture::Tex | Texture::Tld) {
            mnemonic.push_str(LEVEL_OF_DETAIL[t.field(87, 3) as usize]);
        }
        if t.bit(76) {
            mnemonic.push_str(".AOFFI");
        }
        if t.bit(78) {
            match operation {
                Texture::Tex => mnemonic.push_str(".DC"),
                Texture::Tld => mnemonic.push_str(".MS"),
                _ => {}
            }
        }
        if operation == Texture::Tex && t.bit(77) {
            mnemonic.push_str(".NDV");
        }
    }
    if operation != Texture::Tld {
        mnemonic.push_str(eviction(&t));
    }
    let mut operands = texture_registers(&t);
    let b = t.field(32, 8);
    if b != 255 {
        operands.push(t.reg(b));
    }
    operands.extend(texture_handle(&t));
    operands.push(DIMENSION[t.field(61, 3) as usize].into());
    operands.extend(channel_mask(&t));
    t.finish(&mnemonic, &operands)
}

/// `TXQ` (NAK `OpTxq`; 0x370 bindless): the query (62-63), the texture,
/// the channel mask.
fn txq(t: Text) -> String {
    const QUERY: [&str; 4] = [
        "TEX_HEADER_DIMENSION",
        "TEX_HEADER_TEXTURE_TYPE",
        "TEX_HEADER_SAMPLER_POS",
        "?",
    ];
    let mut operands = texture_registers(&t);
    operands.push(QUERY[t.field(62, 2) as usize].into());
    operands.extend(texture_handle(&t));
    operands.extend(channel_mask(&t));
    let bindless = t.w.form() == Form::RegisterRegister;
    t.finish(if bindless { "TXQ.B" } else { "TXQ" }, &operands)
}
