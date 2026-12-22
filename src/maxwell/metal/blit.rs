//! 2D blits on the GPU: texels copied or filtered from one surface the
//! renderer holds to another, with no look at the guest memory of either.
//!
//! The 2D class ([`super::super::two_d`]) hands [`Renderer::blit`] the
//! blits between surfaces of one UNORM format. It works out which source
//! columns each destination column takes, which rows each row, and their
//! weights, for its software path and for this one. The kernel here
//! ([`BLIT_SOURCE`]) reads and writes texels as unsigned words, through
//! views of the two textures (a resident's texture holds its surface's
//! bytes: `format::pixel_format`). Where each texel takes one texel of the
//! source it moves the word; where the blit filters, it decodes,
//! interpolates and encodes the word's fields with the operations of the
//! software path in the same order, so both paths write the same bytes.
//!
//! The 2D class addresses texels. A multisampled surface holds its
//! pixels' samples as texels ([`super::super::multisample`]), and its
//! resident holds each sample in a layer; the kernel reads and writes
//! the layer and pixel of a texel as the packing kernel does
//! (`PACK_SOURCE`). A sample-grid reduction (the blit that resolves a
//! multisampled target, taking the mean of both texels of each pixel of a
//! 2X1 target) so averages two layers.
//!
//! The source must be resident already, and current with no look at
//! guest memory (rendered to since its last write-back, or known to
//! equal memory): any other surface stays with the software path, which
//! reads only the texels the blit takes. The destination becomes
//! resident and dirty, written back as rendered targets are (see the
//! module documentation of [`super`]: at the channel's next signal, or
//! on demand if it is held with samples): the blit is work of the
//! channel like a draw, and no one learns that it is done before the
//! channel signals. The blit does not write the source back: a
//! multisampled target that only its reductions read stays on the GPU.

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLDevice, MTLLibrary,
    MTLPixelFormat, MTLSize, MTLTexture, MTLTextureType,
};

use super::super::resources::Writes;
use super::super::surface::{Rect, Surface};
use super::super::texture::format::ColorFormat;
use super::super::two_d::Tap;
use super::super::{GpuMemory, Unmodeled};
use super::{ComputePipeline, Content, MetalTexture, Renderer, State, extent, overlap};

/// A blit between texels of one format: texel (`rect.x0 + i`,
/// `rect.y0 + j`) of `destination` becomes what `columns[i]` and `rows[j]`
/// take of `source`.
pub struct Blit<'a> {
    pub source: Surface,
    pub destination: Surface,
    /// The format of both surfaces, a UNORM one.
    pub format: ColorFormat,
    /// The destination texels written, inside the surface.
    pub rect: Rect,
    /// The source texels the taps count within, inside the surface.
    pub loaded: Rect,
    /// The source columns of each column of `rect`.
    pub columns: &'a [Tap],
    /// The source rows of each row of `rect`.
    pub rows: &'a [Tap],
    /// Whether the taps' weights count; if not, each takes its first texel.
    pub filtered: bool,
}

/// The words of the kernel ([`BLIT_SOURCE`] `BlitWords`): the destination
/// rectangle in texels, the source texel the taps count from, log2 of the
/// samples per pixel in x and y of the source and of the destination,
/// whether the blit filters, and the bit position and width of a texel's
/// fields ([`ColorFormat::fields`]); and the bits set in every texel
/// written: an unused alpha field, which reads as 1.
#[repr(C)]
struct BlitWords {
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
    source: [u32; 2],
    source_log2: [u32; 2],
    destination_log2: [u32; 2],
    filtered: u32,
    fields: [[u32; 2]; 4],
    ones: u32,
}

/// The blit kernel: one thread per destination texel. A texel of a
/// surface with samples is a sample of a pixel: the sample from the
/// texel's place in its pixel's block, as `multisample::Samples::cell`
/// places them, in the layer of that sample. `decode` and `encode` are
/// `unorm_to_f32` and `f32_to_unorm` bit for bit: MSL's division is
/// correctly rounded [public: Apple, Metal Shading Language Specification,
/// table 8.1], and the product of a value in [0, 1] and `limit`, which the
/// software path has exactly in `f64`, is rounded in integers.
const BLIT_SOURCE: &str = r#"#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
struct Tap { uint first, second; float weight; };
struct Field { uint shift, width; };
struct BlitWords { uint x0, y0, width, height, sx, sy, slx, sly, dlx, dly, filtered; Field fields[4]; uint ones; };
static inline uint layer(uint x, uint y, uint lx, uint ly) {
    const uint cx = x & ((1u << lx) - 1u), cy = y & ((1u << ly) - 1u);
    return (cx & 1u) | ((cy & 1u) << 1) | ((cx & 2u) << 1) | ((cy & 2u) << 2);
}
static inline uint4 load(texture2d_array<uint, access::read> source, constant BlitWords& p, uint column, uint row) {
    const uint x = p.sx + column, y = p.sy + row;
    return source.read(uint2(x >> p.slx, y >> p.sly), layer(x, y, p.slx, p.sly));
}
static inline float decode(uint4 texel, uint shift, uint limit) {
    return float((texel[shift >> 5] >> (shift & 31u)) & limit) / float(limit);
}
static inline uint encode(float value, uint limit) {
    const uint bits = as_type<uint>(value);
    const ulong product = ulong((bits & 0x7FFFFFu) | 0x800000u) * limit;
    // The product's fraction bits; the product is below 2^40, so any
    // position past that (value 0 has the lowest exponent) rounds it to 0.
    const uint fraction = min(150u - (bits >> 23), 63u);
    return uint((product + (1ul << (fraction - 1u))) >> fraction);
}
static inline float between(float a, float b, float weight) { return a + (b - a) * weight; }
kernel void blit(texture2d_array<uint, access::read> source [[texture(0)]], texture2d_array<uint, access::write> destination [[texture(1)]], const device Tap* columns [[buffer(0)]], const device Tap* rows [[buffer(1)]], constant BlitWords& p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.width || g.y >= p.height) { return; }
    const Tap u = columns[g.x], v = rows[g.y];
    uint4 texel = load(source, p, u.first, v.first);
    if (p.filtered != 0u) {
        const uint4 a = texel, b = load(source, p, u.second, v.first);
        const uint4 c = load(source, p, u.first, v.second), d = load(source, p, u.second, v.second);
        texel = uint4(0u);
        for (uint k = 0u; k < 4u; k++) {
            const uint shift = p.fields[k].shift, limit = (1u << p.fields[k].width) - 1u;
            if (limit == 0u) { continue; }
            const float top = between(decode(a, shift, limit), decode(b, shift, limit), u.weight);
            const float bottom = between(decode(c, shift, limit), decode(d, shift, limit), u.weight);
            texel[shift >> 5] |= encode(between(top, bottom, v.weight), limit) << (shift & 31u);
        }
    }
    texel.x |= p.ones;
    const uint x = p.x0 + g.x, y = p.y0 + g.y;
    destination.write(texel, uint2(x >> p.dlx, y >> p.dly), layer(x, y, p.dlx, p.dly));
}
"#;

/// The texture's layers as an array of unsigned words of `raw`'s size:
/// its texels' bits.
fn words(texture: &MetalTexture, raw: MTLPixelFormat) -> Result<Retained<MetalTexture>, Unmodeled> {
    let (levels, layers) = (NSRange::new(0, 1), NSRange::new(0, texture.arrayLength()));
    // SAFETY: the first level and every layer of the texture.
    unsafe {
        texture.newTextureViewWithPixelFormat_textureType_levels_slices(
            raw,
            MTLTextureType::Type2DArray,
            levels,
            layers,
        )
    }
    .ok_or_else(|| Unmodeled("Metal: no raw view of a blit surface".into()))
}

fn bytes_of_taps(taps: &[Tap]) -> &[u8] {
    // SAFETY: a tap is three 4-byte fields, so has no padding, and any byte
    // is a valid u8.
    unsafe { std::slice::from_raw_parts(taps.as_ptr().cast(), std::mem::size_of_val(taps)) }
}

/// Whether a surface with `log2` samples per pixel holds whole pixels,
/// as its resident's layers do.
fn whole_pixels(surface: &Surface, [lx, ly]: [u32; 2]) -> bool {
    surface.width.trailing_zeros() >= lx && surface.height.trailing_zeros() >= ly
}

impl Renderer {
    /// A blit on the GPU; `Ok(false)` if it is left to the software path
    /// (nothing was changed then): the source is not held on the GPU as a
    /// color target or may differ from guest memory unrendered, or Metal
    /// has no texture of the format.
    ///
    /// A resident serves whatever color format it was rendered with:
    /// formats of one texel size at one surface name the same bytes.
    pub fn blit(
        &self,
        memory: &dyn GpuMemory,
        writes: &Writes,
        blit: &Blit,
    ) -> Result<bool, Unmodeled> {
        let (source, destination) = (blit.source, blit.destination);
        let raw = match source.bytes_per_pixel {
            1 => MTLPixelFormat::R8Uint,
            2 => MTLPixelFormat::R16Uint,
            4 => MTLPixelFormat::R32Uint,
            8 => MTLPixelFormat::RG32Uint,
            16 => MTLPixelFormat::RGBA32Uint,
            _ => return Ok(false),
        };
        let made = Content::Color(blit.format);
        if destination.bytes_per_pixel != source.bytes_per_pixel
            || made.pixel_format().is_none()
            || blit.rect.is_empty()
            || overlap(extent(&source), extent(&destination))
        {
            return Ok(false);
        }
        // The resident of a surface (format, samples) and whether it is
        // current with no look at memory.
        let held = |surface: Surface| {
            let state = self.state.lock().unwrap();
            state
                .residents
                .iter()
                .find(|r| r.surface == surface && matches!(r.format, Content::Color(_)))
                .map(|r| ((r.format, r.log2), r.current(writes)))
        };
        let Some((from, true)) = held(source) else {
            return Ok(false);
        };
        let to = held(destination).map_or((made, [0, 0]), |(to, _)| to);
        if !whole_pixels(&source, from.1) || !whole_pixels(&destination, to.1) {
            return Ok(false);
        }
        // Both current on the GPU; the destination with no look at memory
        // where the blit replaces all of it.
        let whole = Rect {
            x0: 0,
            y0: 0,
            x1: destination.width,
            y1: destination.height,
        };
        self.residents(memory, writes, &[(destination, to.0)], to.1, blit.rect == whole)?;
        self.residents(memory, writes, &[(source, from.0)], from.1, false)?;
        let mut state = self.state.lock().unwrap();
        let index = |state: &State, surface: Surface, (format, log2): (Content, [u32; 2])| {
            state
                .residents
                .iter()
                .position(|r| r.surface == surface && r.format == format && r.log2 == log2)
        };
        // Making one current may have dropped the other (`trim_residents`).
        let (Some(from_index), Some(to_index)) = (
            index(&state, source, from),
            index(&state, destination, to),
        ) else {
            return Ok(false);
        };
        let source_view = words(&state.residents[from_index].texture, raw)?;
        let destination_view = words(&state.residents[to_index].texture, raw)?;
        let pipeline = state.blit_pipeline()?;
        let (columns, columns_offset) = state.arena.alloc(bytes_of_taps(blit.columns))?;
        let (rows, rows_offset) = state.arena.alloc(bytes_of_taps(blit.rows))?;
        let rect = blit.rect;
        let fields = blit.format.fields();
        let words = BlitWords {
            x0: rect.x0,
            y0: rect.y0,
            width: rect.x1 - rect.x0,
            height: rect.y1 - rect.y0,
            source: [blit.loaded.x0, blit.loaded.y0],
            source_log2: from.1,
            destination_log2: to.1,
            filtered: u32::from(blit.filtered),
            fields: fields.map(|(shift, width)| [shift.into(), width.into()]),
            // The UNORM formats with such a field are 32 bits, X8 on top.
            ones: if blit.format.alpha_unused() { 0xFF << 24 } else { 0 },
        };
        debug_assert!(blit.columns.len() == words.width as usize);
        debug_assert!(blit.rows.len() == words.height as usize);
        let command = state.command()?;
        let encoder = command
            .computeCommandEncoder()
            .ok_or_else(|| Unmodeled("Metal: no compute encoder".into()))?;
        encoder.setComputePipelineState(&pipeline);
        // SAFETY: the kernel's bindings: the two views, a tap per column
        // and per row of the grid, and the words.
        unsafe {
            encoder.setTexture_atIndex(Some(&source_view), 0);
            encoder.setTexture_atIndex(Some(&destination_view), 1);
            encoder.setBuffer_offset_atIndex(Some(&columns), columns_offset, 0);
            encoder.setBuffer_offset_atIndex(Some(&rows), rows_offset, 1);
            let bytes =
                NonNull::new((&words as *const BlitWords).cast_mut().cast()).expect("non-null");
            encoder.setBytes_length_atIndex(bytes, std::mem::size_of::<BlitWords>(), 2);
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: words.width as usize,
                height: words.height as usize,
                depth: 1,
            },
            MTLSize {
                width: 16,
                height: 16,
                depth: 1,
            },
        );
        encoder.endEncoding();
        // The pixels holding the texels written.
        let [lx, ly] = to.1;
        let pixels = Rect {
            x0: rect.x0 >> lx,
            y0: rect.y0 >> ly,
            x1: rect.x1.div_ceil(1 << lx),
            y1: rect.y1.div_ceil(1 << ly),
        };
        let newly = state.rendered(to_index, pixels, writes);
        self.dirtied(newly);
        Ok(true)
    }

    /// Makes a color surface resident, as a draw to it does.
    #[cfg(test)]
    pub(in super::super) fn hold(
        &self,
        memory: &dyn GpuMemory,
        writes: &Writes,
        (surface, format): (Surface, ColorFormat),
        log2: [u32; 2],
    ) -> Result<bool, Unmodeled> {
        let content = Content::Color(format);
        if content.pixel_format().is_none() || !whole_pixels(&surface, log2) {
            return Ok(false);
        }
        self.residents(memory, writes, &[(surface, content)], log2, false)?;
        Ok(true)
    }
}

impl State {
    /// The blit kernel (made once).
    fn blit_pipeline(&mut self) -> Result<Retained<ComputePipeline>, Unmodeled> {
        if let Some(pipeline) = &self.blit_pipeline {
            return Ok(pipeline.clone());
        }
        let gpu = Renderer::gpu();
        let library = self.library(gpu, BLIT_SOURCE.to_string())?;
        let function = library
            .newFunctionWithName(&NSString::from_str("blit"))
            .ok_or_else(|| Unmodeled("Metal: no blit function".into()))?;
        let pipeline = gpu
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| Unmodeled(format!("Metal: blit pipeline: {e}")))?;
        self.blit_pipeline = Some(pipeline.clone());
        Ok(pipeline)
    }
}
