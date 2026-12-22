//! Where the guest's viewport cuts what is drawn (`SET_VIEWPORT_CLIP_CONTROL`
//! GEOMETRY_CLIP), and the precision the depth test compares in: both
//! renderers against pixels and depths worked out here.

use super::super::Engines;
use super::super::RendererKind::{self, Metal, Software};
use super::super::texture::format::DepthFormat;
use super::{D3D_2X1, DEPTH, Frame, SIZE, program_bytes, reference_offset};

/// The color of every draw here, as `Frame::pixel` reads it.
const DRAWN: [u8; 4] = [255, 128, 64, 255];
const CLEARED: [u8; 4] = [0, 0, 0, 255];

/// The renderers this machine has.
fn renderers() -> impl Iterator<Item = RendererKind> {
    [Software, Metal]
        .into_iter()
        .filter(|&kind| kind == Software || super::super::metal::available())
}

/// A pixel program that writes `color`.
fn color_program(color: [f32; 4]) -> Vec<u8> {
    let mov =
        |rd: usize| 0x010000000007f000u64 | (u64::from(color[rd].to_bits()) << 20) | rd as u64;
    program_bytes(
        0x1402,
        &[(0x48, 15)],
        &[
            0,
            mov(0),
            mov(1),
            mov(2),
            0,
            mov(3),
            0xe300_0000_0007_000f, // EXIT
            0xe240_0fff_ff07_000f, // BRA to itself
        ],
    )
}

/// Binds a vertex program that hands attribute 0 on as the position and a
/// pixel program that writes [`DRAWN`].
fn bind_programs(frame: &mut Frame) {
    let vs = program_bytes(
        0x0401,
        // Imap: attribute 0 x, y, z, w; Omap: position x, y, z, w.
        &[(0x18, 0x0f), (0x35, 0xf0)],
        &[
            0,
            0xefd8_7f80_0807_ff00, // ALD R0, a[0x80]
            0xefd8_7f80_0847_ff01, // ALD R1, a[0x84]
            0xefd8_7f80_0887_ff02, // ALD R2, a[0x88]
            0,
            0xefd8_7f80_08c7_ff03, // ALD R3, a[0x8c]
            0xeff0_7f80_0707_ff00, // AST a[0x70], R0
            0xeff0_7f80_0747_ff01, // AST a[0x74], R1
            0,
            0xeff0_7f80_0787_ff02, // AST a[0x78], R2
            0xeff0_7f80_07c7_ff03, // AST a[0x7c], R3
            0xe300_0000_0007_000f, // EXIT
            0,
            0xe240_0fff_ff07_000f, // BRA to itself
            0x50b0_0000_0007_0f00, // NOP
            0x50b0_0000_0007_0f00, // NOP
        ],
    );
    frame.program(1, 0, &vs);
    frame.program(5, 0x800, &color_program([1.0, 0.5, 0.25, 1.0]));
}

/// Draws clip-space `vertices` with `topology` (4 triangles, 0 points,
/// 7 quads).
fn draw(frame: &mut Frame, topology: u32, vertices: &[[f32; 4]]) {
    frame.vertices(0x40_0000, 16, vertices.as_flattened(), &[(0, 0x01)]);
    frame.method(0x1618, topology);
    frame.method(0x0d74, 0);
    frame.method(0x0d78, vertices.len() as u32);
    frame.method(0x1614, 0);
}

/// Writes everything back; Metal must have made the `draws` draws, their
/// vertices shaded on the GPU when `native`.
fn finish(frame: &mut Frame, draws: u64, native: bool) {
    frame.channel.settle(&frame.ram).unwrap();
    if let Some(metal) = &frame.channel.hooks.metal {
        assert_eq!(metal.fallbacks(), (draws, vec![]), "Metal drew");
        if native {
            assert_eq!(metal.cpu_vertices(), vec![], "on the native path");
        }
    }
}

/// Sets viewport 0 to the window rectangle `left, top` to `right, bottom`
/// (rows down; `flip`: y up), depth as the clip z, and GEOMETRY_CLIP to
/// `mode`.
fn set_viewport(frame: &mut Frame, [left, top, right, bottom]: [f32; 4], flip: bool, mode: u32) {
    let half = [(right - left) / 2.0, (bottom - top) / 2.0];
    for (offset, value) in [
        (0x0a00, half[0]),
        (0x0a04, if flip { -half[1] } else { half[1] }),
        (0x0a08, 1.0),
        (0x0a0c, left + half[0]),
        (0x0a10, top + half[1]),
        (0x0a14, 0.0),
    ] {
        frame.method(offset, value.to_bits());
    }
    frame.method(0x0d7c, 1); // SET_VIEWPORT_Z_CLIP 0..w
    frame.method(0x193c, 0x1d | mode << 11);
}

/// Two triangles over the rectangle of normalized device coordinates
/// `x` by `y`, at w 1 and `z`.
fn rectangle(x: [f32; 2], y: [f32; 2], z: f32) -> [[f32; 4]; 6] {
    [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)].map(|(i, j)| [x[i], y[j], z, 1.0])
}

/// The pixels a frame shows drawn, as rows of `#` and `.`.
fn picture(is_drawn: impl Fn(u32, u32) -> bool) -> Vec<String> {
    (0..SIZE)
        .map(|y| {
            (0..SIZE)
                .map(|x| if is_drawn(x, y) { '#' } else { '.' })
                .collect()
        })
        .collect()
}

fn drawn(frame: &Frame) -> Vec<String> {
    picture(|x, y| {
        let pixel = frame.pixel(x, y);
        assert!(pixel == DRAWN || pixel == CLEARED, "{x},{y}: {pixel:?}");
        pixel == DRAWN
    })
}

/// Triangles reaching past a viewport smaller than the target and the
/// scissor are cut at its edges in the modes that clip x and y (2 and 3),
/// at the pixel centers a fractional edge leaves inside (one on the left
/// or top edge is, one on the right or bottom edge is not), and drawn
/// whole in mode 5.
#[test]
fn triangles_are_cut_at_the_viewport() {
    for viewport in [
        [16.0f32, 8.0, 48.0, 40.0],
        // Centers on the left and on the right edge; between centers.
        [16.5, 8.25, 40.5, 30.75],
        // Partly outside the target.
        [40.0, -12.0, 80.0, 20.0],
    ] {
        for flip in [false, true] {
            for mode in [2, 3, 5] {
                // Four strips across twice the viewport's width and height.
                let mesh: Vec<[f32; 4]> = (0..4)
                    .flat_map(|i| {
                        let y = i as f32 - 2.0;
                        rectangle([-2.0, 2.0], [y, y + 1.0], 0.5)
                    })
                    .collect();
                let [left, top, right, bottom] = viewport;
                let grow = if mode == 5 { 0.5 } else { 0.0 };
                let (dx, dy) = ((right - left) * grow, (bottom - top) * grow);
                let expected = picture(|x, y| {
                    let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
                    (left - dx <= x && x < right + dx) && (top - dy <= y && y < bottom + dy)
                });
                for kind in renderers() {
                    let mut frame = Frame::sized_with(SIZE, SIZE, kind);
                    bind_programs(&mut frame);
                    set_viewport(&mut frame, viewport, flip, mode);
                    draw(&mut frame, 4, &mesh);
                    finish(&mut frame, 1, true);
                    assert_eq!(
                        drawn(&frame),
                        expected,
                        "{kind:?} viewport {viewport:?} flip {flip} mode {mode}"
                    );
                }
            }
        }
    }
}

/// A draw whose viewport lies outside the target draws nothing, but its
/// vertex program still runs: what it stores in global memory arrives.
#[test]
fn a_viewport_outside_the_target_keeps_the_stores_of_the_vertices() {
    const STORED: u32 = 0x48_0000;
    let mov = |rd: u64, v: u32| 0x010000000007f000u64 | u64::from(v) << 20 | rd;
    let vs = program_bytes(
        0x0401,
        // Imap: attribute 0 x, y; Omap: position x, y.
        &[(0x18, 0x03), (0x35, 0x30)],
        &[
            0,
            0xefd8_7f80_0807_ff00, // ALD R0, a[0x80]
            0xefd8_7f80_0847_ff01, // ALD R1, a[0x84]
            0xeff0_7f80_0707_ff00, // AST a[0x70], R0
            0,
            0xeff0_7f80_0747_ff01, // AST a[0x74], R1
            mov(4, STORED),
            mov(5, 0),
            0,
            mov(6, 0x1234_5678),
            0xeedc_2000_0007_0406, // STG [R4:R5], R6
            0xe300_0000_0007_000f, // EXIT
            0,
            0xe240_0fff_ff07_000f, // BRA to itself
            0x50b0_0000_0007_0f00, // NOP
            0x50b0_0000_0007_0f00, // NOP
        ],
    );
    let mesh = [
        rectangle([-1.0, 0.0], [-1.0, 1.0], 0.5),
        rectangle([0.0, 1.0], [-1.0, 1.0], 0.5),
    ];
    for kind in renderers() {
        let mut frame = Frame::sized_with(SIZE, SIZE, kind);
        bind_programs(&mut frame);
        frame.program(1, 0xa00, &vs);
        set_viewport(&mut frame, [80.0, 0.0, 112.0, 32.0], false, 3);
        draw(&mut frame, 4, mesh.as_flattened());
        frame.channel.settle(&frame.ram).unwrap();
        assert_eq!(drawn(&frame), picture(|_, _| false), "{kind:?}");
        assert_eq!(frame.ram.word(u64::from(STORED)), 0x1234_5678, "{kind:?}");
    }
}

/// A viewport edge between the samples of a pixel cuts the samples past
/// it: 2X1_D3D's sample 0 is at (12/16, 12/16) of a pixel, sample 1 at
/// (4/16, 4/16).
#[test]
fn a_viewport_edge_divides_the_samples_of_a_pixel() {
    let viewport @ [left, top, right, bottom] = [10.5f32, 8.5, 40.5, 30.5];
    let mesh: Vec<[f32; 4]> = [-2.0, 0.0]
        .into_iter()
        .flat_map(|y| rectangle([-2.0, 2.0], [y, y + 2.0], 0.5))
        .collect();
    for kind in renderers() {
        let mut frame = Frame::sized_with(2 * SIZE, SIZE, kind);
        bind_programs(&mut frame);
        set_viewport(&mut frame, viewport, false, 3);
        for (offset, value) in [
            (0x15d0, 5), // SET_ANTI_ALIAS 2X1_D3D
            (0x1534, 1),
            (0x11e0, D3D_2X1),
            (0x11e4, D3D_2X1),
            (0x11e8, D3D_2X1),
            (0x11ec, D3D_2X1),
            (0x0754, 1),
            (0x0ff4, SIZE << 16),
            (0x0ff8, SIZE << 16),
        ] {
            frame.method(offset, value);
        }
        draw(&mut frame, 4, &mesh);
        finish(&mut frame, 1, true);
        for (sample, at) in [0.75, 0.25].into_iter().enumerate() {
            let expected = picture(|x, y| {
                let (x, y) = (x as f32 + at, y as f32 + at);
                (left..right).contains(&x) && (top..bottom).contains(&y)
            });
            assert_eq!(
                picture(|x, y| frame.pixel(2 * x + sample as u32, y) == DRAWN),
                expected,
                "{kind:?} sample {sample}"
            );
        }
    }
}

/// A point with its center outside the viewport is dropped in the modes
/// that clip x and y, and one with its center inside (or on an edge)
/// keeps its whole square, the part outside the viewport included; mode 5
/// draws them all. What decides is the viewport, not the target.
#[test]
fn points_are_kept_or_dropped_whole_at_the_viewport() {
    // Window positions, all on pixel centers but for one on an edge.
    let inside_the_target = [
        [17.5f32, 20.5],
        [14.5, 30.5],
        [46.5, 12.5],
        [49.5, 20.5],
        [24.5, 9.5],
        [32.5, 6.5],
        [24.5, 38.5],
        [32.5, 41.5],
        [16.0, 36.5],
    ];
    // The first two are centered in the viewport but outside the target.
    let across_the_target = [
        [65.5, 10.5],
        [50.5, -1.5],
        [38.5, 5.5],
        [41.5, 12.5],
        [50.5, 21.5],
        [58.5, 18.5],
        [70.5, 14.5],
    ];
    for (viewport, points) in [
        ([16.0f32, 8.0, 48.0, 40.0], &inside_the_target[..]),
        ([40.0, -12.0, 80.0, 20.0], &across_the_target[..]),
    ] {
        let [left, top, right, bottom] = viewport;
        let vertices: Vec<[f32; 4]> = points
            .iter()
            .enumerate()
            .map(|(i, &[x, y])| {
                // Not all at w 1.
                let w = (1 << (i % 3)) as f32;
                let ndc = [
                    (x - left) / (right - left) * 2.0 - 1.0,
                    (y - top) / (bottom - top) * 2.0 - 1.0,
                ];
                [ndc[0] * w, ndc[1] * w, 0.5 * w, w]
            })
            .collect();
        for (sprite, mode) in [(0, 2), (0, 3), (0, 5), (1, 2), (1, 3), (1, 5)] {
            // Squares of 5 pixels.
            let expected = picture(|x, y| {
                points.iter().any(|&[px, py]| {
                    let inside = (left..=right).contains(&px) && (top..=bottom).contains(&py);
                    // Without sprites, around the center of its pixel.
                    let px = if sprite == 0 { px.floor() + 0.5 } else { px };
                    let (dx, dy) = (x as f32 + 0.5 - px, y as f32 + 0.5 - py);
                    (inside || mode == 5) && (-2.5..2.5).contains(&dx) && (-2.5..2.5).contains(&dy)
                })
            });
            for kind in renderers() {
                let mut frame = Frame::sized_with(SIZE, SIZE, kind);
                bind_programs(&mut frame);
                set_viewport(&mut frame, viewport, false, mode);
                frame.method(0x1518, 5f32.to_bits()); // SET_POINT_SIZE
                frame.method(0x1520, sprite); // SET_POINT_SPRITE
                draw(&mut frame, 0, &vertices);
                finish(&mut frame, 1, true);
                assert_eq!(
                    drawn(&frame),
                    expected,
                    "{kind:?} viewport {viewport:?} sprite {sprite} mode {mode}"
                );
            }
        }
    }
}

/// How a draw of `depth_drawn_twice` tests its depth.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Stage {
    /// After the program.
    Late,
    /// `SET_API_MANDATED_EARLY_Z`.
    Early,
    /// With a stencil test that always passes.
    Stencil,
}

/// Window depths, one per quarter of the target: coded in 16 or 24 bits
/// some round up, others down.
const DEPTHS: [f32; 4] = [0.5, 0.75, 0.15, 0.3];

/// Draws the four [`DEPTHS`] into a depth buffer of `SET_ZT_FORMAT` `raw`,
/// as one mesh or, not `native`, a quad each, then the depths `again`
/// makes of them with the test `function`. Returns, by quarter, whether
/// the second draw shows, and the stored depth (the bits of a float, or
/// the UNORM code).
fn depth_drawn_twice(
    kind: RendererKind,
    raw: u32,
    stage: Stage,
    native: bool,
    function: u32,
    again: fn(f32) -> f32,
) -> [(bool, u32); 4] {
    let format = DepthFormat::from_raw(raw).unwrap();
    let bytes = format.bytes_per_pixel();
    let mut frame = Frame::sized_with(SIZE, SIZE, kind);
    bind_programs(&mut frame);
    set_viewport(&mut frame, [0.0, 0.0, SIZE as f32, SIZE as f32], false, 3);
    for (offset, value) in [
        (0x0fe0, (DEPTH >> 32) as u32),
        (0x0fe4, DEPTH as u32),
        (0x0fe8, raw),
        (0x0fec, 0),
        (0x1228, SIZE),
        (0x122c, SIZE),
        (0x1230, 1),
        (0x1538, 1),
        (0x12cc, 1),     // SET_DEPTH_TEST
        (0x130c, 0x207), // SET_DEPTH_FUNC ALWAYS
        (0x12e8, 1),     // SET_DEPTH_WRITE
        (0x0210, u32::from(stage == Stage::Early)),
        (0x1380, u32::from(stage == Stage::Stencil)),
        (0x1384, 0x1e00), // SET_STENCIL_OP_FAIL, ZFAIL, ZPASS KEEP
        (0x1388, 0x1e00),
        (0x138c, 0x1e00),
        (0x1390, 0x207), // SET_STENCIL_FUNC ALWAYS
    ] {
        frame.method(offset, value);
    }
    let quads = |depth: fn(f32) -> f32| {
        [0, 1, 2, 3].map(|i| {
            let x = i as f32 / 2.0 - 1.0;
            rectangle([x, x + 0.5], [-1.0, 1.0], depth(DEPTHS[i]))
        })
    };
    let draw = |frame: &mut Frame, depth: fn(f32) -> f32| {
        if native {
            draw(frame, 4, quads(depth).as_flattened());
        } else {
            for quad in quads(depth) {
                draw(frame, 4, &quad);
            }
        }
    };
    draw(&mut frame, |depth| depth);
    frame.method(0x130c, function);
    frame.program(5, 0x900, &color_program([0.0, 0.0, 1.0, 1.0]));
    draw(&mut frame, again);
    finish(&mut frame, if native { 2 } else { 8 }, native);
    [0, 1, 2, 3].map(|i| {
        let (x, y) = (16 * i + 8, 32);
        let shown = match frame.pixel(x, y) {
            DRAWN => false,
            [0, 0, 255, 255] => true,
            other => panic!("{other:?}"),
        };
        let at = DEPTH + reference_offset(x * bytes, y, SIZE * bytes, 0);
        let texel = frame.ram.bytes(at, bytes as usize);
        let word = texel
            .iter()
            .take(4)
            .rev()
            .fold(0, |word, &byte| word << 8 | u32::from(byte));
        let stored = match format {
            DepthFormat::Z24S8 => word >> 8,
            DepthFormat::X8Z24 | DepthFormat::S8Z24 => word & 0xff_ffff,
            _ => word,
        };
        (shown, stored)
    })
}

/// The depth test compares depths at the precision the buffer stores
/// [public: Direct3D 11.3 functional specification, 17.11 "Depth
/// Comparison"]: the same geometry drawn twice is EQUAL, LEQUAL and
/// GEQUAL to itself, and neither LESS, GREATER nor NOTEQUAL, in every
/// format, wherever the test is made; in 16 bits so are depths one f32
/// apart, which a float buffer tells apart.
#[test]
fn depths_are_compared_as_the_buffer_stores_them() {
    // OGL_LESS, EQUAL, LEQUAL, GREATER, NOTEQUAL, GEQUAL: whether a depth
    // equal to the stored one passes, and whether a greater one does.
    let functions = [
        (0x201, false, false),
        (0x202, true, false),
        (0x203, true, false),
        (0x204, false, true),
        (0x205, false, true),
        (0x206, true, true),
    ];
    for raw in [0x0a, 0x13, 0x14, 0x15, 0x16, 0x19] {
        let format = DepthFormat::from_raw(raw).unwrap();
        // The code of a depth: rounded to nearest [public: Direct3D 11.3,
        // 3.2.3.6 "FLOAT -> UNORM"].
        let code = |depth: f32| {
            let steps = match format {
                DepthFormat::Z16Unorm => 65535.0,
                DepthFormat::Z24S8 | DepthFormat::X8Z24 | DepthFormat::S8Z24 => 16777215.0,
                _ => return depth.to_bits(),
            };
            (f64::from(depth) * steps + 0.5) as u32
        };
        for stage in [Stage::Late, Stage::Early, Stage::Stencil] {
            if stage == Stage::Stencil && !format.has_stencil() {
                continue;
            }
            for (function, equal, greater) in functions {
                for kind in renderers() {
                    for native in [false, true] {
                        let what = format!(
                            "{kind:?} {format:?} {stage:?} native {native} function {function:#x}"
                        );
                        let same =
                            depth_drawn_twice(kind, raw, stage, native, function, |depth| depth);
                        let expected = DEPTHS.map(|depth| (equal, code(depth)));
                        assert_eq!(same, expected, "{what}: the same depth");
                        let next =
                            depth_drawn_twice(kind, raw, stage, native, function, f32::next_up);
                        let expected = DEPTHS.map(|depth| match format {
                            DepthFormat::Z16Unorm => (equal, code(depth)),
                            _ if format.is_unorm() => {
                                let next = code(depth.next_up());
                                let passes = if next > code(depth) { greater } else { equal };
                                (passes, if passes { next } else { code(depth) })
                            }
                            _ if greater => (true, code(depth.next_up())),
                            _ => (false, code(depth)),
                        });
                        assert_eq!(next, expected, "{what}: the next depth");
                    }
                }
            }
        }
    }
}
