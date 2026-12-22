//! Depth comparisons with references outside 0..1 (`TEX.DC`, `TEXS.DC`,
//! `TLD4.DC`, `TLD4S.DC`), of textures in memory and of depth buffers the
//! Metal renderer holds.

use super::super::Engines;
use super::super::RendererKind::{self, Metal, Software};
use super::super::texture::format::DepthFormat;
use super::{Frame, SIZE, program_bytes, reference_offset};

/// The depth textures, one per entry of [`FORMATS`], and the header pools.
const TEXTURES: u64 = 0x50_0000;
const TEXTURE_STRIDE: u32 = 0x1_0000;
const POOLS: u64 = 0x68_0000;

/// Each depth format: `SET_ZT_FORMAT`, then of the texture header that
/// samples it COMPONENTS, the data types of R and G (2 UNORM, 4 UINT,
/// 7 FLOAT) and the source of the swizzle that is the depth (2 R, 3 G).
const FORMATS: [(u32, u32, u32, u32, u32); 6] = [
    (0x13, 0x3a, 2, 2, 2), // Z16
    (0x14, 0x29, 4, 2, 3), // Z24S8
    (0x15, 0x2a, 2, 2, 2), // X8Z24
    (0x16, 0x2b, 2, 4, 2), // S8Z24
    (0x0a, 0x2f, 7, 7, 2), // ZF32
    (0x19, 0x30, 7, 4, 2), // ZF32_X24S8
];

/// The comparisons at level zero, of the coordinates in a register pair
/// (bits 8-15) with the reference in a register (20-27), to the registers
/// from bits 0-7 on (one, or two for `TLD4S`); texture handle c2\[0x20\].
const INSTRUCTIONS: [(&str, u64); 4] = [
    ("TEX.LZ.DC", 0xc0bc_0080_a007_0000),
    ("TEXS.LZ.DC", 0xd8c0_008f_f007_0000),
    ("TLD4.DC", 0xc83c_0080_a007_0000),
    ("TLD4S.DC", 0xdf04_008f_f007_0000),
];

/// What the functions NEVER, LESS, EQUAL, LEQUAL, GREATER, NOTEQUAL,
/// GEQUAL and ALWAYS give for a reference less than, equal to, greater
/// than and unordered with the depth.
const LESS: [u8; 8] = [0, 255, 0, 255, 0, 255, 0, 255];
const EQUAL: [u8; 8] = [0, 0, 255, 255, 0, 0, 255, 255];
const GREATER: [u8; 8] = [0, 0, 0, 0, 255, 255, 255, 255];
const UNORDERED: [u8; 8] = [0, 0, 0, 0, 0, 255, 0, 255];

/// A frame of 8x8-pixel quads by `kind`, a row per format and a column
/// per function, each the color `instruction` gives comparing, in a depth
/// texture of 1 in its left half and 0 in its right half: 1.05 with 1,
/// -0.05 with 0, NaN with 0, and 0.5 with 1. The textures are in memory,
/// or, `held`, depth buffers cleared just before. A pixel of each quad.
fn compared(kind: RendererKind, instruction: u64, held: bool) -> [[[u8; 4]; 8]; 6] {
    let mut frame = Frame::sized_with(SIZE, SIZE, kind);
    let vs = program_bytes(
        0x0401,
        // Imap: attribute 0 x, y, z; Omap: position x, y, z.
        &[(0x18, 0x07), (0x35, 0x70)],
        &[
            0,
            0xefd8_7f80_0807_ff00, // ALD R0, a[0x80]
            0xefd8_7f80_0847_ff01, // ALD R1, a[0x84]
            0xefd8_7f80_0887_ff02, // ALD R2, a[0x88]
            0,
            0xeff0_7f80_0707_ff00, // AST a[0x70], R0
            0xeff0_7f80_0747_ff01, // AST a[0x74], R1
            0xeff0_7f80_0787_ff02, // AST a[0x78], R2
            0,
            0xe300_0000_0007_000f, // EXIT
            0xe240_0fff_ff07_000f, // BRA to itself
            0x50b0_0000_0007_0f00, // NOP
        ],
    );
    let mov = |rd: u64, v: f32| 0x010000000007f000u64 | (u64::from(v.to_bits()) << 20) | rd;
    let compare = |rd: u64, ra: u64, rb: u64| instruction | rd | ra << 8 | rb << 20;
    let ps = program_bytes(
        0x1402,
        &[(0x48, 15)],
        &[
            0,
            mov(6, 0.25),
            mov(7, 0.5),
            mov(8, 0.75),
            0,
            mov(9, 0.5),
            mov(10, 1.05),
            mov(11, -0.05),
            0,
            mov(12, f32::NAN),
            mov(13, 0.5),
            compare(0, 6, 10),
            0,
            compare(1, 8, 11),
            compare(2, 8, 12),
            compare(3, 6, 13),
            0,
            0xe300_0000_0007_000f, // EXIT
            0xe240_0fff_ff07_000f, // BRA to itself
            0x50b0_0000_0007_0f00, // NOP
        ],
    );
    frame.program(1, 0, &vs);
    frame.program(5, 0x800, &ps);
    let words =
        |words: [u32; 8]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
    for (row, (zeta, components, r, g, source)) in (0u32..).zip(FORMATS) {
        let address = TEXTURES as u32 + row * TEXTURE_STRIDE;
        if held {
            for (offset, value) in [
                (0x0fe0, 0),
                (0x0fe4, address),
                (0x0fe8, zeta),
                (0x0fec, 0),
                (0x1228, SIZE),
                (0x122c, SIZE),
                (0x1230, 1),
                (0x1538, 1),
                (0x0e00, 1),
                (0x0e08, SIZE << 16),
            ] {
                frame.method(offset, value);
            }
            for (x0, x1, depth) in [(0, SIZE / 2, 1.0f32), (SIZE / 2, SIZE, 0.0)] {
                frame.method(0x0e04, x0 | x1 << 16);
                frame.method(0x0d90, depth.to_bits());
                frame.method(0x19d0, 1); // CLEAR_SURFACE Z
            }
            frame.method(0x0e00, 0);
            frame.method(0x1538, 0);
        } else {
            let format = DepthFormat::from_raw(zeta).unwrap();
            let bytes = format.bytes_per_pixel();
            let mut texel = vec![0; bytes as usize];
            format.write_depth(1.0, &mut texel);
            for y in 0..SIZE {
                for x in 0..SIZE / 2 {
                    let offset = reference_offset(x * bytes, y, SIZE * bytes, 0);
                    frame.ram.put(u64::from(address) + offset, &texel);
                }
            }
        }
        let swizzle = source << 19 | source << 22 | source << 25 | source << 28;
        let tic = [
            components | r << 7 | g << 10 | 2 << 13 | 2 << 16 | swizzle,
            address,
            3 << 21,
            0,
            (SIZE - 1) | 1 << 23 | 7 << 29,
            (SIZE - 1) | 1 << 31,
            0,
            0,
        ];
        frame.ram.put(POOLS + 32 * u64::from(row), &words(tic));
    }
    for function in 0..8 {
        // Clamp to edge, DEPTH_COMPARE; linear, no mips.
        let tsc = [
            2 | 2 << 3 | 2 << 6 | 1 << 9 | function << 10,
            2 | 2 << 4 | 1 << 6,
            15 << 20,
            0,
            0,
            0,
            0,
            0,
        ];
        frame
            .ram
            .put(POOLS + 0x1000 + 32 * u64::from(function), &words(tsc));
    }
    for (offset, value) in [
        (0x1574, 0),
        (0x1578, POOLS as u32),
        (0x157c, 15),
        (0x155c, 0),
        (0x1560, POOLS as u32 + 0x1000),
        (0x1564, 15),
    ] {
        frame.method(offset, value);
    }
    for row in 0..6u32 {
        for function in 0..8u32 {
            let cell = u64::from(8 * row + function);
            let mut handles = vec![0u8; 0x40];
            handles[0x20..0x24].copy_from_slice(&(row | function << 20).to_le_bytes());
            frame.constants(4, 2, 0x30_0000 + 0x100 * cell, &handles);
            let [x0, y0] = [function, row].map(|i| i as f32 / 4.0 - 1.0);
            let (x1, y1) = (x0 + 0.25, y0 + 0.25);
            let quad = [x0, y0, 0.0, x1, y0, 0.0, x1, y1, 0.0, x0, y1, 0.0];
            frame.vertices(0x40_0000 + 0x100 * cell, 12, &quad, &[(0, 0x02)]);
            frame.method(0x1618, 7); // BEGIN quads
            frame.method(0x0d74, 0);
            frame.method(0x0d78, 4);
            frame.method(0x1614, 0);
        }
    }
    frame.channel.flush(&frame.ram).unwrap();
    // Gathered comparisons are the software renderer's in both.
    if let Some(metal) = &frame.channel.hooks.metal
        && [INSTRUCTIONS[0].1, INSTRUCTIONS[1].1].contains(&instruction)
    {
        assert_eq!(metal.fallbacks(), (48, vec![]), "Metal drew everything");
        // The 24-bit ones; Z16 and ZF32 are sampled through views.
        let composites = if held { 3 } else { 0 };
        assert_eq!(metal.composites(), composites, "sampled from held buffers");
    }
    std::array::from_fn(|row| {
        std::array::from_fn(|function| frame.pixel(8 * function as u32 + 4, 8 * row as u32 + 4))
    })
}

/// A reference beyond 0..1 is clamped before it is compared with UNORM
/// depth, so that a receiver behind a shadow map's far plane passes LEQUAL
/// against the 1 the map was cleared to, and a NaN one is 0; float depth
/// is compared with the reference as it is. Sampled and gathered, from
/// memory and from held depth buffers, on both renderers.
#[test]
fn references_are_clamped_for_unorm_depth_only() {
    for kind in [Software, Metal] {
        if kind == Metal && !super::super::metal::available() {
            continue;
        }
        for (name, instruction) in INSTRUCTIONS {
            for held in [false, true] {
                let pixels = compared(kind, instruction, held);
                for (row, (zeta, ..)) in FORMATS.into_iter().enumerate() {
                    let format = DepthFormat::from_raw(zeta).unwrap();
                    let expected = if format.is_unorm() {
                        [EQUAL, EQUAL, EQUAL, LESS]
                    } else {
                        [GREATER, LESS, UNORDERED, LESS]
                    };
                    for (function, pixel) in pixels[row].into_iter().enumerate() {
                        assert_eq!(
                            pixel,
                            expected.map(|results| results[function]),
                            "{kind:?} {name} held {held} {format:?} function {function}"
                        );
                    }
                }
            }
        }
    }
}
