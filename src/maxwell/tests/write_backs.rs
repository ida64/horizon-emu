//! When what the Metal renderer holds reaches guest memory (`metal`,
//! "What reaches guest memory, and when"): write-backs queued at signals
//! that the renderer waits past before they are finished, and targets
//! held on demand whose memory stays theirs, gets another use or is
//! unmapped.
//!
//! The renderer is called directly, so that nothing finishes a queued
//! write-back between two steps (`Channel::call` polls for those the GPU
//! has done).

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use super::super::RendererKind::Metal;
use super::super::metal::{self, Coherent, Renderer, blit::Blit};
use super::super::multisample::Samples;
use super::super::resources::{Tracked, Writes};
use super::super::surface::{Layout, Rect, Surface};
use super::super::texture::format::{ColorFormat, DepthFormat};
use super::super::two_d::Tap;
use super::super::{Engines, GpuMemory, Release, Unmodeled, WatchMark};
use super::{Frame, Ram, SIZE, program_bytes};
use crate::memory::{DramGuard, GuestRam, exempt};

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];

/// Where the channel's signals release their semaphore.
const SEMAPHORE: u64 = 0x40;

/// An RGBA8 pitch surface of `width` by `height` texels at `address`.
fn target(address: u64, width: u32, height: u32) -> Surface {
    Surface {
        address,
        width,
        height,
        bytes_per_pixel: 4,
        layout: Layout::Pitch { pitch: width * 4 },
    }
}

fn whole(surface: &Surface) -> Rect {
    Rect {
        x0: 0,
        y0: 0,
        x1: surface.width,
        y1: surface.height,
    }
}

fn bytes(surface: &Surface) -> usize {
    (surface.width * surface.height * 4) as usize
}

/// Whether every texel in `held` is `texel`.
fn filled(held: &[u8], texel: [u8; 4]) -> bool {
    held.chunks(4).all(|held| held == texel)
}

/// A Metal renderer over `memory`, used as a channel's engines use it.
struct Machine<M> {
    memory: M,
    writes: Writes,
    renderer: Renderer,
}

impl<M: GpuMemory> Machine<M> {
    /// `None` without a Metal device.
    fn new(memory: M) -> Option<Self> {
        Some(Machine {
            memory,
            writes: Writes::default(),
            renderer: Renderer::new()?,
        })
    }

    fn tracked(&self) -> Tracked<'_> {
        Tracked {
            memory: &self.memory,
            writes: &self.writes,
        }
    }

    /// Runs `step` with memory as the channel's engines are given it.
    fn engine<T>(&self, step: impl FnOnce(&dyn GpuMemory) -> T) -> T {
        step(&Coherent {
            memory: &self.tracked(),
            renderer: &self.renderer,
            writes: &self.writes,
        })
    }

    fn clear(&self, surface: Surface, rect: Rect, texel: [u8; 4]) {
        let color = texel.map(|c| f32::from(c) / 255.0);
        let cleared = self.engine(|memory| {
            self.renderer.clear(
                memory,
                &self.writes,
                (surface, ColorFormat::Rgba8Unorm),
                Samples::SINGLE,
                rect,
                color,
                0xF,
            )
        });
        assert_eq!(cleared, Ok(true));
    }

    /// Sets every bit of a Z32F depth buffer to those of `texel`.
    fn clear_depth(&self, surface: Surface, texel: [u8; 4]) {
        let cleared = self.engine(|memory| {
            self.renderer.clear_depth(
                memory,
                &self.writes,
                (surface, DepthFormat::Z32Float),
                Samples::SINGLE,
                whole(&surface),
                |held| held.copy_from_slice(&texel),
            )
        });
        assert_eq!(cleared, Ok(true));
    }

    /// The channel signals: whether the release is queued behind
    /// write-backs (else it is made here).
    fn signal(&self) -> bool {
        let release = Release::Write {
            address: SEMAPHORE,
            bytes: vec![1, 0, 0, 0],
        };
        let now = self
            .renderer
            .release(&self.tracked(), &self.writes, release);
        match now.unwrap() {
            Some(Release::Write { address, bytes }) => {
                self.memory.write(address, &bytes).unwrap();
                false
            }
            Some(Release::Increment(_)) => unreachable!("a semaphore was released"),
            None => true,
        }
    }

    /// The channel has nothing more to run.
    fn idle(&self) {
        let done = self.renderer.complete(&self.tracked(), &self.writes, true);
        assert_eq!(done, Ok(()));
    }

    /// An engine of the channel reads `surface`.
    fn read(&self, surface: &Surface) -> Vec<u8> {
        let mut held = vec![0; bytes(surface)];
        self.engine(|memory| memory.read(surface.address, &mut held))
            .unwrap();
        held
    }

    fn settle(&self) -> Result<(), Unmodeled> {
        self.renderer
            .settle_for_snapshot(&self.tracked(), &self.writes)
    }
}

/// A frame with a red target whose write-back a signal has queued, and
/// what the renderer staged of it at the start of its first arena chunk.
fn queued_red_target(size: usize) -> Option<(Machine<Ram>, Surface)> {
    let machine = Machine::new(Ram::new(size))?;
    let red = target(0x1_0000, 128, 128);
    machine.clear(red, whole(&red), RED);
    assert!(machine.signal(), "the write-back is queued");
    Some((machine, red))
}

/// A blit whose columns and rows go where the arena hands out space next.
fn blit(machine: &Machine<Ram>, source: Surface, destination: Surface) {
    let line: Vec<Tap> = (0..source.width)
        .map(|i| Tap::new(f64::from(i) + 0.5, false, 0, source.width))
        .collect();
    let done = machine.engine(|memory| {
        machine.renderer.blit(
            memory,
            &machine.writes,
            &Blit {
                source,
                destination,
                format: ColorFormat::Rgba8Unorm,
                rect: whole(&destination),
                loaded: whole(&source),
                columns: &line,
                rows: &line,
                filtered: false,
            },
        )
    });
    assert_eq!(done, Ok(true), "Metal did the blit");
}

/// The bytes a signal staged reach memory though the renderer waited for
/// the GPU before they were taken, and recorded more work after: for a
/// target of the channel an engine reads, and as a draw waits whose frame
/// has piled up data.
#[test]
fn queued_write_backs_outlive_a_wait_for_the_gpu() {
    for read in [true, false] {
        let Some((machine, red)) = queued_red_target(0x5_0000) else {
            return;
        };
        let green = target(0x2_0000, 128, 128);
        machine.clear(green, whole(&green), GREEN);
        if read {
            assert!(filled(&machine.read(&green), GREEN));
        } else {
            machine.renderer.wait_as_a_draw();
        }
        blit(&machine, green, target(0x3_0000, 128, 128));
        machine.idle();
        let held = machine.memory.bytes(red.address, bytes(&red));
        assert!(filled(&held, RED), "engine read {read}: {:?}", &held[..16]);
        assert_eq!(machine.memory.word(SEMAPHORE), 1);
    }
}

/// The bytes a signal staged reach memory though the GPU has long done
/// its work and the arena goes round its chunks meanwhile: two targets of
/// a chunk's size are staged after them.
#[test]
fn queued_write_backs_keep_their_arena_chunk() {
    const CHUNK: u64 = 16 << 20;
    let Some((machine, red)) = queued_red_target(0x10_0000 + 2 * CHUNK as usize) else {
        return;
    };
    for index in 0..2 {
        let green = target(0x10_0000 + index * CHUNK, 2048, 2048);
        machine.clear(green, whole(&green), GREEN);
        assert!(machine.signal());
        machine.renderer.gpu_idle();
    }
    machine.idle();
    let held = machine.memory.bytes(red.address, bytes(&red));
    assert!(filled(&held, RED), "{:?}", &held[..16]);
}

/// A report of ZPASS_PIXEL_CNT queued at a signal holds what its draws
/// counted, though an engine reads another target of the channel before
/// the report is written.
#[test]
fn queued_reports_keep_their_counts() {
    if !metal::available() {
        return;
    }
    const REPORT: u64 = 0x48_0000;
    let mut frame = Frame::sized_with(SIZE, SIZE, Metal);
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
    let ps = program_bytes(
        0x1402,
        &[(0x48, 15)],
        &[
            0,
            0x0103_f800_0007_f000, // MOV32I R0, 1.0
            0x0103_f800_0007_f001, // MOV32I R1, 1.0
            0x0103_f800_0007_f002, // MOV32I R2, 1.0
            0,
            0x0103_f800_0007_f003, // MOV32I R3, 1.0
            0xe300_0000_0007_000f, // EXIT
            0xe240_0fff_ff07_000f, // BRA to itself
        ],
    );
    frame.program(1, 0, &vs);
    frame.program(5, 0x800, &ps);
    // 24 by 40 pixels.
    let quad = [
        -0.5, -0.5, 0.0, 0.25, -0.5, 0.0, 0.25, 0.75, 0.0, -0.5, 0.75, 0.0,
    ];
    frame.vertices(0x40_0000, 12, &quad, &[(0, 0x02)]);
    for (offset, value) in [
        (0x1514, 1), // SET_ZPASS_PIXEL_COUNT ENABLE
        (0x1530, 1), // CLEAR_REPORT_VALUE ZPASS_PIXEL_CNT
        (0x1618, 7),
        (0x0d74, 0),
        (0x0d78, 4),
        (0x1614, 0),
        // SET_REPORT_SEMAPHORE: REPORT_ONLY of ZPASS_PIXEL_CNT, one word.
        (0x1b00, 0),
        (0x1b04, REPORT as u32),
        (0x1b08, 0),
        (0x1b0c, 2 | 2 << 23 | 1 << 28),
    ] {
        frame.method(offset, value);
    }
    let release = Release::Write {
        address: SEMAPHORE,
        bytes: vec![1, 0, 0, 0],
    };
    let now = frame.channel.release(&frame.ram, release);
    assert_eq!(now, Ok(None), "the report is queued");

    let hooks = &frame.channel.hooks;
    let renderer = hooks.metal.as_ref().unwrap();
    let engine = Coherent {
        memory: &Tracked {
            memory: &frame.ram,
            writes: &hooks.writes,
        },
        renderer,
        writes: &hooks.writes,
    };
    let other = target(0x50_0000, 64, 64);
    let cleared = renderer.clear(
        &engine,
        &hooks.writes,
        (other, ColorFormat::Rgba8Unorm),
        Samples::SINGLE,
        whole(&other),
        [1.0, 0.0, 0.0, 1.0],
        0xF,
    );
    assert_eq!(cleared, Ok(true));
    let mut held = vec![0; bytes(&other)];
    engine.read(other.address, &mut held).unwrap();
    assert!(filled(&held, RED));

    frame.channel.idle(&frame.ram).unwrap();
    assert_eq!(frame.ram.word(REPORT), 24 * 40);
}

/// Bytes per page of [`Mapped`]'s page table.
const PAGE: u64 = 64 << 10;
/// Where its DRAM starts, and its bytes: GPU page n lies n pages into it
/// until it is mapped elsewhere.
const DRAM: u64 = 0x8000_0000;
const DRAM_BYTES: usize = 0x10_0000;

/// Engine memory as a channel of the machine has it: DRAM with the write
/// watch and the read guard, through a page table.
struct Mapped {
    ram: Arc<GuestRam>,
    pages: Mutex<HashMap<u64, u64>>,
    /// Whether DRAM takes read guards.
    guards: bool,
}

/// What DRAM holds at first; no byte of a page is as in [`RED`].
fn before(address: u64) -> u8 {
    (address * 7 + address / 256) as u8 % 199 + 1
}

impl Mapped {
    fn new(guards: bool) -> Mapped {
        let ram = Arc::new(GuestRam::new(DRAM, DRAM_BYTES).unwrap());
        let fill: Vec<u8> = (0..DRAM_BYTES as u64).map(before).collect();
        ram.write(DRAM, &fill).unwrap();
        ram.watch_writes(crate::hvf::page_size(), |_, _, _| true);
        Mapped {
            ram,
            pages: Mutex::new(
                (0..DRAM_BYTES as u64 / PAGE)
                    .map(|n| (n, DRAM + n * PAGE))
                    .collect(),
            ),
            guards,
        }
    }

    /// The guest maps the pages of `surface` to DRAM at `dram`, or to
    /// nothing.
    fn map(&self, surface: &Surface, dram: Option<u64>) {
        let mut pages = self.pages.lock().unwrap();
        for n in 0..(bytes(surface) as u64).div_ceil(PAGE) {
            let page = surface.address / PAGE + n;
            match dram {
                Some(dram) => pages.insert(page, dram + n * PAGE),
                None => pages.remove(&page),
            };
        }
    }

    /// `piece(DRAM address, range of the bytes)` for each page's part of
    /// `len` bytes at `address`; `None` where one is not mapped or `piece`
    /// gives none.
    fn pieces(
        &self,
        address: u64,
        len: usize,
        mut piece: impl FnMut(u64, Range<usize>) -> Option<()>,
    ) -> Option<()> {
        let _exempt = exempt();
        let mut done = 0;
        while done < len {
            let at = address + done as u64;
            let dram = *self.pages.lock().unwrap().get(&(at / PAGE))? + at % PAGE;
            let count = ((PAGE - at % PAGE) as usize).min(len - done);
            piece(dram, done..done + count)?;
            done += count;
        }
        Some(())
    }

    /// What DRAM holds where the GPU's `address` was mapped at first.
    fn dram(&self, address: u64, len: usize) -> Vec<u8> {
        let _exempt = exempt();
        let mut held = vec![0; len];
        self.ram.read(DRAM + address, &mut held).unwrap();
        held
    }
}

impl GpuMemory for Mapped {
    fn read(&self, address: u64, buffer: &mut [u8]) -> Option<()> {
        self.pieces(address, buffer.len(), |dram, range| {
            self.ram.read(dram, &mut buffer[range])
        })
    }

    fn write(&self, address: u64, data: &[u8]) -> Option<()> {
        self.pieces(address, data.len(), |dram, range| {
            self.ram.write(dram, &data[range])
        })
    }

    fn watch(&self, address: u64, len: usize) -> Option<WatchMark> {
        let mut first = None;
        let mut placement = 0;
        self.pieces(address, len, |dram, range| {
            let mark = self.ram.watch(dram, range.len())?;
            first.get_or_insert(mark);
            placement = placement * 31 + dram % 0x1000_0000 / PAGE;
            Some(())
        })?;
        Some(WatchMark {
            dram: first?,
            placement,
        })
    }

    fn unwritten_since(&self, address: u64, len: usize, mark: WatchMark) -> bool {
        let mut placement = 0;
        let unwritten = self.pieces(address, len, |dram, range| {
            placement = placement * 31 + dram % 0x1000_0000 / PAGE;
            self.ram
                .unwritten_since(dram, range.len(), mark.dram)
                .then_some(())
        });
        unwritten.is_some() && placement == mark.placement
    }

    fn guard(&self, address: u64, len: usize) -> Option<DramGuard> {
        let mut guard: Option<DramGuard> = None;
        self.guards.then_some(())?;
        self.pieces(address, len, |dram, range| {
            let piece = self.ram.guard(dram, range.len())?;
            match &mut guard {
                Some(guard) => guard.merge(piece),
                None => guard = Some(piece),
            }
            Some(())
        })?;
        guard
    }
}

impl Machine<Mapped> {
    /// Someone outside the channel is about to look at the DRAM first
    /// mapped at `surface`.
    fn reveal(&self, surface: &Surface) -> Result<(), Unmodeled> {
        let start = DRAM + surface.address;
        let end = start + bytes(surface) as u64;
        self.renderer
            .reveal(&self.tracked(), &self.writes, start, end)
    }

    /// The memory of `surface` as the display would see it.
    fn seen(&self, surface: &Surface) -> Vec<u8> {
        assert_eq!(self.reveal(surface), Ok(()));
        self.memory.dram(surface.address, bytes(surface))
    }
}

/// A target cleared whole and held on demand reaches memory when someone
/// looks after the channel has synchronized: a colour target and a depth
/// buffer, new, and cleared once more after the memory had another use.
#[test]
fn targets_cleared_whole_reach_memory_in_a_later_epoch() {
    for depth in [false, true] {
        let Some(machine) = Machine::new(Mapped::new(true)) else {
            return;
        };
        let surface = target(0x1_0000, 128, 256);
        let clear = |texel| {
            if depth {
                machine.clear_depth(surface, texel);
            } else {
                machine.clear(surface, whole(&surface), texel);
            }
            machine.signal();
            assert!(
                !filled(
                    &machine.memory.dram(surface.address, bytes(&surface)),
                    texel
                ),
                "held on demand"
            );
            machine.writes.synchronize();
        };
        clear(RED);
        if depth {
            // No one outside is told of a depth buffer: an engine reads it.
            assert!(filled(&machine.read(&surface), RED), "new depth buffer");
        } else {
            assert!(filled(&machine.seen(&surface), RED), "new target");
        }
        let other = vec![77; bytes(&surface)];
        machine
            .memory
            .ram
            .write(DRAM + surface.address, &other)
            .unwrap();
        machine.writes.synchronize();
        clear(GREEN);
        assert_eq!(machine.settle(), Ok(()));
        let held = machine.memory.dram(surface.address, bytes(&surface));
        assert!(filled(&held, GREEN), "cleared again, depth {depth}");
        // And over a target rendered to but not written back since.
        clear(RED);
        machine
            .memory
            .ram
            .write(DRAM + surface.address, &other)
            .unwrap();
        machine.writes.synchronize();
        clear(GREEN);
        assert_eq!(machine.settle(), Ok(()));
        let held = machine.memory.dram(surface.address, bytes(&surface));
        assert!(
            filled(&held, GREEN),
            "cleared over a held one, depth {depth}"
        );
    }
}

/// Targets of another shape drawn to over a rendered one keep what is
/// rendered to them, though the first one's queued write-back lands in
/// their memory after they were made: one that takes the first one's
/// texels, and one cleared whole that the first one reaches beyond.
#[test]
fn targets_over_a_queued_write_back_reach_memory() {
    for cleared_whole in [false, true] {
        let Some(machine) = Machine::new(Mapped::new(true)) else {
            return;
        };
        let first = target(0x1_0000, 128, 256);
        machine.clear(first, whole(&first), RED);
        let second = target(0x1_0000, 256, 64);
        let half = Rect {
            y1: 32,
            ..whole(&second)
        };
        machine.clear(
            second,
            if cleared_whole { whole(&second) } else { half },
            GREEN,
        );
        machine.signal();
        machine.writes.synchronize();
        let held = machine.seen(&first);
        let green = 256 * 4 * if cleared_whole { 64 } else { 32 };
        assert!(
            filled(&held[..green], GREEN),
            "cleared whole {cleared_whole}"
        );
        assert!(filled(&held[green..], RED), "cleared whole {cleared_whole}");
    }
}

/// Memory next to a target in a page of the write watch may be written
/// without the target being taken for reused: two targets that share a
/// page both reach memory.
#[test]
fn targets_sharing_a_page_reach_memory() {
    let Some(machine) = Machine::new(Mapped::new(true)) else {
        return;
    };
    // 60 KiB each: the second starts 4 KiB before the end of a page.
    let first = target(0x1_0000, 128, 120);
    let second = target(0x1_F000, 128, 120);
    machine.clear(first, whole(&first), RED);
    machine.clear(second, whole(&second), GREEN);
    machine.signal();
    machine.writes.synchronize();
    assert!(filled(&machine.seen(&first), RED));
    assert!(filled(&machine.seen(&second), GREEN));
}

/// A write beside a target cleared whole leaves the target its own also
/// where its GPU address and the DRAM behind it lie differently far into
/// a page of the write watch, whose first and last page in DRAM then hold
/// bytes of its neighbours.
#[test]
fn a_write_beside_a_target_keeps_it_wherever_its_memory_lies() {
    let Some(machine) = Machine::new(Mapped::new(true)) else {
        return;
    };
    // The target and what follows it, mapped 4 KiB further into DRAM.
    let surface = target(0x1_0000, 128, 256);
    let dram = 0x1_1000;
    machine
        .memory
        .map(&target(surface.address, 128, 384), Some(DRAM + dram));
    machine.clear(surface, whole(&surface), RED);
    machine.signal();
    let end = surface.address + bytes(&surface) as u64;
    for beside in [surface.address - 0x100, end + 0x100] {
        let at = DRAM + dram + beside - surface.address;
        machine.memory.ram.write(at, &[0xEE; 4]).unwrap();
    }
    assert_eq!(machine.settle(), Ok(()));
    assert!(filled(&machine.memory.dram(dram, bytes(&surface)), RED));
}

/// Memory of a target held on demand that was given another use since the
/// channel signaled is not written, whether or not the channel has
/// synchronized since: what another device wrote stays, for the target
/// too, and so does all memory that is mapped where the target was, or
/// not at all.
#[test]
fn memory_given_another_use_after_the_signal_is_left_alone() {
    let surface = target(0x1_0000, 128, 256);
    // A target cleared whole, and one memory was read for (cleared in part).
    for rect in [
        whole(&surface),
        Rect {
            y1: 9,
            ..whole(&surface)
        },
    ] {
        for synchronized in [false, true] {
            let what = format!("{rect:?} synchronized {synchronized}");
            let rendered = || {
                let machine = Machine::new(Mapped::new(true))?;
                machine.clear(surface, rect, RED);
                machine.signal();
                if synchronized {
                    machine.writes.synchronize();
                }
                Some(machine)
            };
            let untouched = |machine: &Machine<Mapped>, from: u64| {
                let held = machine.memory.dram(from, bytes(&surface));
                held.iter()
                    .zip(from..)
                    .all(|(&byte, at)| byte == before(at))
            };

            // Another device writes the middle of the target's memory.
            let Some(machine) = rendered() else {
                return;
            };
            let written = [0xEE; 64];
            machine.memory.ram.write(DRAM + 0x2_0000, &written).unwrap();
            let held = machine.seen(&surface);
            assert!(held[0x1_0000..].starts_with(&written), "{what}");
            assert!(!filled(&held[..4], RED), "{what}: written beside it");
            // The target holds that too when next drawn to: the rows that
            // are written back with a cleared one are memory's.
            let row = Rect {
                y1: 1,
                ..whole(&surface)
            };
            machine.clear(surface, row, GREEN);
            assert_eq!(machine.settle(), Ok(()));
            let held = machine.memory.dram(surface.address, bytes(&surface));
            assert!(filled(&held[..512], GREEN), "{what}");
            let mut beside = held[512..0x1_0000].iter().zip(surface.address + 512..);
            assert!(
                beside.all(|(&byte, at)| byte == before(at)),
                "{what}: stale"
            );

            // The buffer is unmapped.
            let machine = rendered().unwrap();
            machine.memory.map(&surface, None);
            assert_eq!(machine.reveal(&surface), Ok(()), "{what}: unmapped");
            assert_eq!(machine.settle(), Ok(()), "{what}: unmapped");
            assert!(untouched(&machine, surface.address), "{what}: unmapped");

            // Another buffer, holding the same bytes, is mapped there.
            let machine = rendered().unwrap();
            let same = machine.memory.dram(surface.address, bytes(&surface));
            machine.memory.ram.write(DRAM + 0x8_0000, &same).unwrap();
            machine.memory.map(&surface, Some(DRAM + 0x8_0000));
            assert_eq!(machine.reveal(&surface), Ok(()), "{what}: mapped anew");
            assert!(untouched(&machine, surface.address), "{what}: mapped anew");
            assert!(
                machine.memory.dram(0x8_0000, bytes(&surface)) == same,
                "{what}: the other buffer written"
            );
        }
    }
}

/// A channel that ended between signals, its memory unmapped, leaves
/// nothing to refuse: what it rendered since, and the write-backs and the
/// release still queued, are forgotten when the machine settles.
#[test]
fn an_ended_channel_settles() {
    let Some(machine) = Machine::new(Mapped::new(false)) else {
        return;
    };
    let queued = target(0x1_0000, 128, 128);
    machine.clear(queued, whole(&queued), RED);
    assert!(
        machine.signal(),
        "not guarded, so written back at the signal"
    );
    let unsignaled = target(0x3_0000, 128, 128);
    machine.clear(unsignaled, whole(&unsignaled), GREEN);
    machine.memory.pages.lock().unwrap().clear();
    assert_eq!(machine.settle(), Ok(()));
    let held = machine.memory.dram(0, DRAM_BYTES);
    assert!(held.iter().zip(0..).all(|(&byte, at)| byte == before(at)));
}
