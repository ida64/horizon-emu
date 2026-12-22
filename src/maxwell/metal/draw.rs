//! Draws on the GPU, in two phases. [`Renderer::gather`] takes what comes
//! from guest memory, with the renderer's state unlocked: reading it may
//! flush. [`Renderer::encode`] makes the pipeline and records the commands
//! with it locked. A stage that cannot go on says who draws instead
//! ([`Refusal`]).

use std::borrow::Cow;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2_metal::{
    MTLCullMode, MTLDepthClipMode, MTLIndexType, MTLPixelFormat, MTLPrimitiveType,
    MTLRenderCommandEncoder, MTLScissorRect, MTLViewport, MTLVisibilityResultMode, MTLWinding,
};

use super::super::blend::Blend;
use super::super::raster::{self, ColorOutput, Compare, Triangle};
use super::super::resources::Writes;
use super::super::shader::msl::{self, TextureKind, Translated};
use super::super::surface::{Rect, Surface};
use super::super::texture::{Tic, Tsc};
use super::super::{GpuMemory, Unmodeled};
use super::{
    ARENA_LIMIT, Arena, Content, Draw, Encoder, Geometry, Gpu, MetalTexture, NOT_COUNTED,
    NativeDraw, NativeIndices, NativeVertices, Pipeline, PipelineKey, Program2, Renderer, Sampled,
    Sampler, Stage, State, UPLOAD_LIMIT, VISIBILITY_DRAWS, VertexProgram, bind, buffer,
    build_pipeline, bytes_of, bytes_of_u32, compare_number, composite_kind, format, query_words,
    stage_constants, stencil_words,
};

/// Why a draw is not recorded.
enum Refusal {
    /// Metal cannot do it: the software renderer draws.
    Software(String),
    /// Metal cannot shade its vertices: the CPU does.
    CpuVertices(String),
    Unmodeled(Unmodeled),
}

impl From<Unmodeled> for Refusal {
    fn from(error: Unmodeled) -> Self {
        Self::Unmodeled(error)
    }
}

/// A native draw's vertex program and its constant buffers
/// ([`stage_constants`]).
struct VertexStage<'a> {
    native: &'a NativeDraw<'a>,
    translated: Arc<msl::TranslatedVertex>,
    constants: [Option<Cow<'a, [u8]>>; 18],
    sizes: [u32; 18],
}

struct Attachment<'a> {
    surface: Surface,
    color: &'a ColorOutput,
    blend: Option<Blend>,
    pixel_format: MTLPixelFormat,
}

/// What a texture slot samples, with its headers.
struct Slot {
    sampled: Sampled,
    tic: Tic,
    tsc: Tsc,
    kind: TextureKind,
}

type GpuTexture = (Retained<MetalTexture>, Retained<Sampler>);

/// What [`Renderer::gather`] finds for a draw.
struct Inputs<'a> {
    translated: Arc<Translated>,
    vertex: Option<VertexStage<'a>>,
    triangles: &'a [Triangle],
    triangle_words: Vec<u32>,
    constants: [Option<Cow<'a, [u8]>>; 18],
    sizes: [u32; 18],
    attachments: Vec<Attachment<'a>>,
    targets: Vec<(Surface, Content)>,
    /// The targets' indices in [`State::residents`].
    residents: Vec<usize>,
    slots: Vec<Option<Slot>>,
    /// Slots that name no texture, and why.
    unbound: Vec<(usize, String)>,
    vertex_slots: Vec<Slot>,
    queries: Vec<u32>,
    vertex_queries: Vec<u32>,
    global_table: Vec<u32>,
    vertex_table: Vec<u32>,
}

/// What the fragment function is given besides the draw's own values.
struct FragmentInputs<'a> {
    constants: [Option<Cow<'a, [u8]>>; 18],
    sizes: [u32; 18],
    slot_words: Vec<f32>,
    textures: Vec<GpuTexture>,
    /// The distinct samplers, if the slots share them
    /// (`Translated::shared_samplers`).
    shared: Vec<Retained<Sampler>>,
    /// Slots that name no texture, and why.
    unbound: Vec<(usize, String)>,
}

impl Renderer {
    /// A draw on Metal; `Ok(false)` if Metal cannot do it (nothing was
    /// changed then).
    pub fn draw(
        &self,
        memory: &dyn GpuMemory,
        writes: &Writes,
        draw: &Draw<'_>,
    ) -> Result<bool, Unmodeled> {
        let recorded = self
            .gather(memory, writes, draw)
            .and_then(|inputs| self.encode(writes, draw, inputs));
        match recorded {
            Ok(()) => Ok(true),
            Err(Refusal::Software(reason)) => self.fall_back(reason),
            Err(Refusal::CpuVertices(reason)) => {
                self.note_cpu_vertices(&reason);
                Ok(false)
            }
            Err(Refusal::Unmodeled(error)) => Err(error),
        }
    }

    fn gather<'a>(
        &self,
        memory: &dyn GpuMemory,
        writes: &Writes,
        draw: &Draw<'a>,
    ) -> Result<Inputs<'a>, Refusal> {
        let translated = self.pixel_program(draw)?;
        if draw.depth.is_some() && !Self::gpu().fetch {
            return Err(Refusal::Software(
                "depth test without framebuffer fetch".into(),
            ));
        }
        let vertex = self.vertex_stage(draw)?;
        let triangles = match draw.geometry {
            Geometry::Triangles(triangles) => triangles,
            Geometry::Native(_) => &[],
        };
        let triangle_words = triangle_words(triangles)?;
        let (constants, sizes) =
            stage_constants(&translated.indirect, &translated.constants, draw.constants)
                .map_err(Refusal::Software)?;
        let handles = texture_handles(draw, &translated)?;
        let attachments = attachments(draw)?;
        check_early_tests(draw, vertex.is_some())?;
        check_stencil(draw)?;
        let targets: Vec<(Surface, Content)> = attachments
            .iter()
            .map(|a| (a.surface, Content::Color(a.color.format)))
            .chain(
                draw.depth
                    .map(|(surface, depth)| (surface, Content::Depth(depth.format))),
            )
            .collect();
        let samples = draw.multisample.samples;
        let target_surfaces: Vec<Surface> = targets.iter().map(|&(surface, _)| surface).collect();
        // Before the targets' residents are taken: resolving a texture may
        // drop residents (see [`Renderer::composite`]).
        let (slots, unbound) = self.fragment_slots(
            memory,
            writes,
            draw,
            &translated,
            &handles,
            &target_surfaces,
        )?;
        let vertex_slots = match &vertex {
            Some(stage) => self.vertex_slots(memory, writes, draw, stage, &target_surfaces)?,
            None => Vec::new(),
        };
        let queries = query_words(
            draw.textures,
            draw.constants,
            draw.texture_buffer_index,
            &translated.queries,
        );
        let vertex_queries = match &vertex {
            Some(stage) => vertex_queries(draw, stage)?,
            None => Vec::new(),
        };
        if translated.atomics && !samples.is_single() {
            return Err(Refusal::Software(
                "atomic update of global memory with several samples".into(),
            ));
        }
        let [global_table, vertex_table] = self.global_tables(
            memory,
            writes,
            [
                (draw.constants, &translated.globals, translated.stores),
                match &vertex {
                    Some(stage) => (
                        stage.native.constants,
                        &stage.translated.globals,
                        stage.translated.stores,
                    ),
                    None => (&[], &[], false),
                },
            ],
        )?;
        let residents = self.residents(memory, writes, &targets, samples.log2, false)?;
        Ok(Inputs {
            translated,
            vertex,
            triangles,
            triangle_words,
            constants,
            sizes,
            attachments,
            targets,
            residents,
            slots,
            unbound,
            vertex_slots,
            queries,
            vertex_queries,
            global_table,
            vertex_table,
        })
    }

    fn encode(&self, writes: &Writes, draw: &Draw<'_>, inputs: Inputs<'_>) -> Result<(), Refusal> {
        let Inputs {
            translated,
            vertex,
            triangles,
            triangle_words,
            constants,
            sizes,
            attachments,
            targets,
            residents,
            slots,
            unbound,
            vertex_slots,
            queries,
            vertex_queries,
            global_table,
            vertex_table,
        } = inputs;
        let samples = draw.multisample.samples;
        let mut state = self.state.lock().unwrap();
        let state = &mut *state;
        let gpu = Self::gpu();
        // Draw data is held until the GPU has done the work using it: a
        // frame of more than this waits for the GPU here.
        if state.arena.chunks_in_use() > ARENA_LIMIT {
            state.wait();
        }
        // Uploads live as long as the caches hold what they were made of,
        // which is looked at when a frame ends: within a frame that
        // uploads more than this, here too.
        if state.texture_bytes > UPLOAD_LIMIT {
            state.wait();
            state.trim_textures();
        }
        // Samples passing the draw counted by Metal (its visibility
        // results) rather than by the fragment function, whose atomic
        // adds to one word contend: unless the tests are mandated first
        // (the function counts fragments passing them whatever it does
        // with them after) or a fragment failing the stencil test without
        // a color target is kept for its stencil update (Metal would
        // count it).
        let host_counted = draw.count_passed
            && !draw.depth.is_some_and(|(_, depth)| depth.early)
            && !(attachments.is_empty()
                && draw.depth.is_some_and(|(_, depth)| depth.stencil.is_some()))
            && state.feedback()?.counted.len() + samples.count() <= VISIBILITY_DRAWS;
        let key = PipelineKey::new(
            draw,
            &translated,
            vertex.as_ref(),
            &attachments,
            draw.count_passed && !host_counted,
        );
        let pipeline = state.draw_pipeline(gpu, draw, &translated, vertex.as_ref(), key)?;
        let mut textures = Vec::with_capacity(slots.len());
        for (index, slot) in slots.iter().enumerate() {
            textures.push(match slot {
                Some(slot) => {
                    state.gpu_texture(gpu, &slot.sampled, &slot.tic, &slot.tsc, slot.kind)?
                }
                None => state.placeholder(gpu, translated.kinds[index])?,
            });
        }
        let mut vertex_textures = Vec::with_capacity(vertex_slots.len());
        for slot in &vertex_slots {
            vertex_textures.push(state.gpu_texture(
                gpu,
                &slot.sampled,
                &slot.tic,
                &slot.tsc,
                slot.kind,
            )?);
        }
        let mut slot_words = slot_words(&translated, &slots);
        // A program of more slots than a function has samplers is given
        // the distinct samplers of its slots, and after the words above
        // each slot's index among them (`Translated::shared_samplers`).
        let shared = if translated.shared_samplers() {
            let (shared, indices) = distinct_samplers(&textures)?;
            slot_words.extend(indices);
            shared
        } else {
            Vec::new()
        };
        // Then the answers to its texture queries.
        slot_words.extend(queries.iter().map(|&word| f32::from_bits(word)));
        let srgb: Vec<bool> = attachments
            .iter()
            .map(|a| a.color.srgb)
            .chain(draw.depth.map(|_| false))
            .collect();

        let encoder = state.encoder(&residents, &srgb)?;
        encoder.setRenderPipelineState(&pipeline);
        // Multisampled targets are held as one layer per sample at the
        // size in pixels.
        let first = samples.pixels(&targets[0].0);
        let size = [first.x1 as f32, first.y1 as f32];
        encoder.setViewport(viewport(size, [0.0, 0.0]));
        set_rasterizer(&encoder, vertex.as_ref());
        let pixels = || targets.iter().map(|(surface, _)| samples.pixels(surface));
        let scissor = draw.bounds.intersect(&Rect {
            x0: 0,
            y0: 0,
            x1: pixels().map(|p| p.x1).min().unwrap_or(0),
            y1: pixels().map(|p| p.y1).min().unwrap_or(0),
        });
        if scissor.is_empty() {
            return Ok(());
        }
        encoder.setScissorRect(scissor_rect(scissor));
        let [r, g, b, a] = draw.blend_constant;
        encoder.setBlendColorRed_green_blue_alpha(r, g, b, a);

        match &vertex {
            Some(stage) => bind_vertex_stage(
                &mut state.arena,
                &encoder,
                draw,
                stage,
                &vertex_table,
                &vertex_queries,
            )?,
            None => bind_planes(
                &mut state.arena,
                &encoder,
                draw,
                &translated,
                triangles,
                &triangle_words,
                size,
            )?,
        }
        for (i, (texture, sampler)) in vertex_textures.iter().enumerate() {
            // SAFETY: Metal retains both; one index per slot of the
            // function.
            unsafe {
                encoder.setVertexTexture_atIndex(Some(texture), i);
                encoder.setVertexSamplerState_atIndex(Some(sampler), i);
            }
        }
        let inputs = FragmentInputs {
            constants,
            sizes,
            slot_words,
            textures,
            shared,
            unbound,
        };
        state.bind_fragment_stage(gpu, &encoder, draw, &translated, inputs)?;
        state.bind_globals(&encoder, &global_table, &vertex_table)?;
        state.issue(
            &encoder,
            draw,
            vertex.as_ref(),
            triangles.len(),
            size,
            host_counted,
        )?;

        // A depth buffer the draw does not write stays clean.
        for (&index, (_, content)) in residents.iter().zip(&targets) {
            if matches!(content, Content::Depth(_)) && draw.depth.is_some_and(|d| !d.1.writes()) {
                continue;
            }
            let newly = state.rendered(index, scissor, writes);
            self.dirtied(newly);
        }
        state.draws += 1;
        Ok(())
    }

    /// The pixel program's translation. One with indirect branches is
    /// valid only for the constant buffer 1 it was made for, where BRX
    /// jump tables live.
    fn pixel_program(&self, draw: &Draw<'_>) -> Result<Arc<Translated>, Refusal> {
        let buffer_1 = jump_tables(draw.constants);
        let mut state = self.state.lock().unwrap();
        let key = Arc::as_ptr(draw.program) as usize;
        let entry = state.programs.entry(key).or_insert_with(|| Program2 {
            program: Arc::clone(draw.program),
            translated: msl::translate(draw.program, buffer_1).map(Arc::new),
        });
        if let Ok(t) = &entry.translated
            && t.constant_buffer_1
                .as_deref()
                .is_some_and(|table| table != buffer_1)
        {
            entry.translated = msl::translate(draw.program, buffer_1).map(Arc::new);
        }
        entry
            .translated
            .clone()
            .map_err(|reason| Refusal::Software(format!("pixel program: {reason}")))
    }

    /// A native draw's vertex program, translated once per content of its
    /// constant buffer 1 (as the pixel program).
    fn vertex_stage<'a>(&self, draw: &Draw<'a>) -> Result<Option<VertexStage<'a>>, Refusal> {
        let native = match draw.geometry {
            Geometry::Triangles(_) => return Ok(None),
            Geometry::Native(native) => native,
        };
        let buffer_1 = jump_tables(native.constants);
        let translated = {
            let mut state = self.state.lock().unwrap();
            let key = Arc::as_ptr(native.program) as usize;
            let entry = state
                .vertex_programs
                .entry(key)
                .or_insert_with(|| VertexProgram {
                    program: Arc::clone(native.program),
                    translated: msl::translate_vertex(native.program, buffer_1).map(Arc::new),
                });
            if let Ok(t) = &entry.translated
                && t.constant_buffer_1
                    .as_deref()
                    .is_some_and(|table| table != buffer_1)
            {
                entry.translated = msl::translate_vertex(native.program, buffer_1).map(Arc::new);
            }
            entry.translated.clone()
        }
        .map_err(|reason| Refusal::CpuVertices(format!("vertex program: {reason}")))?;
        // A read of an inactive attribute is the CPU stage's refusal when
        // it executes.
        if translated.inputs.iter().any(|&word| {
            (0x20..0xA0).contains(&word) && native.inactive & (1 << ((word - 0x20) / 4)) != 0
        }) {
            return Err(Refusal::CpuVertices(
                "vertex program reads an inactive attribute".into(),
            ));
        }
        let (constants, sizes) = stage_constants(
            &translated.indirect,
            &translated.constants,
            native.constants,
        )
        .map_err(|reason| Refusal::CpuVertices(format!("vertex stage: {reason}")))?;
        Ok(Some(VertexStage {
            native,
            translated,
            constants,
            sizes,
        }))
    }

    /// What the pixel program's texture slots sample, and the slots whose
    /// handle names no texture. Such a slot is bound to a placeholder and
    /// marked: the program records an executed sample of it, which `flush`
    /// refuses as the interpreter does (see `shader::msl` `texture.rs`).
    /// netConnect's uber-shader names slots its draws leave unset (TIC
    /// index 0xfffff) on branches they do not take. A texture with levels
    /// held as render targets is sampled from them ([`super::Composite`]);
    /// any other is decoded from memory.
    #[allow(clippy::type_complexity)]
    fn fragment_slots(
        &self,
        memory: &dyn GpuMemory,
        writes: &Writes,
        draw: &Draw<'_>,
        translated: &Translated,
        handles: &[u32],
        targets: &[Surface],
    ) -> Result<(Vec<Option<Slot>>, Vec<(usize, String)>), Refusal> {
        let mut slots = Vec::with_capacity(handles.len());
        let mut unbound = Vec::new();
        for (index, &handle) in handles.iter().enumerate() {
            let kind = translated.kinds[index];
            let (sampled, tic, tsc) =
                match self.sampled(memory, writes, draw.textures, handle, kind, targets)? {
                    Ok(sampled) => sampled,
                    Err(refusal) => {
                        unbound.push((index, refusal));
                        slots.push(None);
                        continue;
                    }
                };
            format::check_texture(&tic, &tsc, kind).map_err(Refusal::Software)?;
            if matches!(sampled, Sampled::Composite(_)) && kind != composite_kind(&tic) {
                return Err(Refusal::Software(format!(
                    "rendered texture in a {kind:?} slot"
                )));
            }
            if translated.compare[index] {
                // The translated comparison has one filter for both
                // magnification and minification (`msl` `compare_sample`).
                if !tsc.compare {
                    return Err(Refusal::Software(
                        "depth comparison without a compare sampler".into(),
                    ));
                }
                if tsc.mag_linear != (tsc.min_filter != 1) {
                    return Err(Refusal::Software(
                        "depth comparison with two filters".into(),
                    ));
                }
            }
            slots.push(Some(Slot {
                sampled,
                tic,
                tsc,
                kind,
            }));
        }
        Ok((slots, unbound))
    }

    /// What a vertex program's texture slots sample. It has no fault
    /// words: a slot naming no texture leaves the vertices to the CPU,
    /// which refuses the sample when it executes.
    fn vertex_slots(
        &self,
        memory: &dyn GpuMemory,
        writes: &Writes,
        draw: &Draw<'_>,
        stage: &VertexStage<'_>,
        targets: &[Surface],
    ) -> Result<Vec<Slot>, Refusal> {
        let refuse = |reason: &str| Refusal::CpuVertices(format!("vertex texture: {reason}"));
        let translated = &stage.translated;
        let mut slots = Vec::with_capacity(translated.textures.len());
        for (&offset, &kind) in translated.textures.iter().zip(&translated.kinds) {
            let handle = stage
                .native
                .constants
                .get(draw.texture_buffer_index as usize)
                .and_then(|(data, _)| handle_at(data, offset))
                .ok_or_else(|| refuse("a slot names no texture"))?;
            let (sampled, tic, tsc) = self
                .sampled(memory, writes, draw.textures, handle, kind, targets)?
                .map_err(|_| refuse("a slot names no texture"))?;
            format::check_texture(&tic, &tsc, kind).map_err(|reason| refuse(&reason))?;
            if matches!(sampled, Sampled::Composite(_)) && kind != TextureKind::Flat {
                return Err(refuse(&format!("rendered texture in a {kind:?} slot")));
            }
            slots.push(Slot {
                sampled,
                tic,
                tsc,
                kind,
            });
        }
        Ok(slots)
    }
}

impl PipelineKey {
    fn new(
        draw: &Draw<'_>,
        translated: &Translated,
        vertex: Option<&VertexStage<'_>>,
        attachments: &[Attachment<'_>],
        count_passed: bool,
    ) -> Self {
        let samples = draw.multisample.samples;
        Self {
            program: Arc::as_ptr(draw.program) as usize,
            jump_tables: translated.constant_buffer_1.clone(),
            attachments: attachments
                .iter()
                .map(|attachment| {
                    let color = attachment.color;
                    let format = if color.srgb {
                        format::srgb(attachment.pixel_format)
                    } else {
                        attachment.pixel_format
                    };
                    let mask = color
                        .write
                        .iter()
                        .enumerate()
                        .fold(0u8, |m, (i, &w)| m | (u8::from(w) << i));
                    (format.0, attachment.blend, mask, color.output)
                })
                .collect(),
            alpha_test: draw.alpha_test.is_some(),
            depth: draw.depth.map(|(_, depth)| msl::DepthStage {
                format: depth.format,
                write: depth.write,
                stencil: depth.stencil.is_some(),
                early: depth.early,
            }),
            multisample: (!samples.is_single()).then_some(msl::MultisampleStage {
                samples: samples.count() as u32,
                alpha_to_coverage: draw.multisample.alpha_to_coverage,
                alpha_to_one: draw.multisample.alpha_to_one,
                center_depth: draw.multisample.center_depth,
            }),
            native: vertex.map(|stage| {
                let native = stage.native;
                (
                    Arc::as_ptr(native.program) as usize,
                    stage.translated.constant_buffer_1.clone(),
                    native.fetches.clone(),
                    native.clip_words.clone(),
                    native.point.map(|(size, sprite)| (size.to_bits(), sprite)),
                )
            }),
            count_passed,
        }
    }
}

impl State {
    /// The pipeline of `key`, built once while kept.
    fn draw_pipeline(
        &mut self,
        gpu: &Gpu,
        draw: &Draw<'_>,
        translated: &Translated,
        vertex: Option<&VertexStage<'_>>,
        key: PipelineKey,
    ) -> Result<Retained<Pipeline>, Refusal> {
        if let Some(pipeline) = self.pipelines.get(&key) {
            return Ok(pipeline.clone());
        }
        let layered = key.multisample.is_some();
        let outputs: Vec<usize> = key.attachments.iter().map(|a| a.3).collect();
        let native_vertex = vertex
            .map(|stage| {
                let varyings: Vec<_> = translated
                    .ipa_words
                    .iter()
                    .map(|&word| (word, draw.program.header().ps_interpolation(word as usize)))
                    .collect();
                msl::NativeVertex::new(
                    &stage.translated,
                    &stage.native.fetches,
                    &varyings,
                    &stage.native.clip_words,
                    layered,
                    stage.native.point,
                    false,
                )
                .map_err(|reason| Refusal::CpuVertices(format!("vertex fetch: {reason}")))
            })
            .transpose()?;
        let source = translated.source(
            draw.program,
            &outputs,
            key.alpha_test,
            key.depth,
            key.multisample,
            native_vertex.as_ref(),
            key.count_passed,
        );
        let library = self.library(gpu, source).map_err(|error| {
            if native_vertex.is_some() {
                Refusal::CpuVertices(error.0.lines().next().unwrap_or_default().to_string())
            } else {
                Refusal::Unmodeled(error)
            }
        })?;
        // With the stencil test the function stores the whole word
        // (unchanged where nothing changed it).
        let depth = key.depth.map(|stage| {
            (
                format::depth_pixel_format(stage.format),
                stage.write || stage.stencil,
            )
        });
        let vertex_function = match (&native_vertex, layered) {
            (Some(_), _) => "vertex_native",
            (None, true) => "vertex_layered",
            (None, false) => "vertex_main",
        };
        let pipeline = build_pipeline(
            gpu,
            &library,
            vertex_function,
            "fragment_main",
            &key.attachments,
            depth,
            layered,
        )?;
        self.pipelines.insert(key, pipeline.clone(), 1);
        Ok(pipeline)
    }

    /// Binds what the fragment function reads whatever the geometry, but
    /// for global memory ([`State::bind_globals`]).
    fn bind_fragment_stage(
        &mut self,
        gpu: &Gpu,
        encoder: &Encoder,
        draw: &Draw<'_>,
        translated: &Translated,
        inputs: FragmentInputs<'_>,
    ) -> Result<(), Unmodeled> {
        // SAFETY: buffers and textures outlive the command buffer (Metal
        // retains them, and copies bytes), indices are within the
        // function's bindings.
        unsafe {
            let arena = &mut self.arena;
            bind(
                arena,
                encoder,
                Stage::Fragment,
                bytes_of(&inputs.slot_words),
                1,
            )?;
            for (slot, data) in inputs.constants.iter().enumerate() {
                if let Some(data) = data {
                    bind(arena, encoder, Stage::Fragment, data, 2 + slot)?;
                }
            }
            if !translated.indirect.is_empty() {
                bind(
                    arena,
                    encoder,
                    Stage::Fragment,
                    bytes_of_u32(&inputs.sizes),
                    20,
                )?;
            }
            if let Some((compare, reference)) = draw.alpha_test {
                let words = [compare_number(compare), reference.to_bits()];
                bind(arena, encoder, Stage::Fragment, bytes_of_u32(&words), 22)?;
            }
            if let Some((_, depth)) = draw.depth {
                let words = [
                    compare_number(depth.compare),
                    depth.clamp.0.to_bits(),
                    depth.clamp.1.to_bits(),
                ];
                bind(arena, encoder, Stage::Fragment, bytes_of_u32(&words), 23)?;
            }
            if let Some(stencil) = draw.depth.and_then(|(_, depth)| depth.stencil) {
                let mut words = Vec::with_capacity(14);
                for face in [stencil.front, stencil.back] {
                    words.extend(stencil_words(&face));
                }
                bind(arena, encoder, Stage::Fragment, bytes_of_u32(&words), 25)?;
            }
            if translated.traps || draw.count_passed {
                let feedback = self.feedback()?;
                feedback.trapped |= translated.traps;
                encoder.setFragmentBuffer_offset_atIndex(
                    Some(&feedback.buffer),
                    8 * feedback.slot,
                    msl::TRAP_BUFFER,
                );
            }
            for (i, (texture, sampler)) in inputs.textures.iter().enumerate() {
                encoder.setFragmentTexture_atIndex(Some(texture), i);
                if inputs.shared.is_empty() {
                    encoder.setFragmentSamplerState_atIndex(Some(sampler), i);
                }
            }
            // Every sampler of the array is one Metal knows.
            if let Some(last) = inputs.shared.last() {
                for i in 0..msl::SAMPLERS {
                    let sampler = inputs.shared.get(i).unwrap_or(last);
                    encoder.setFragmentSamplerState_atIndex(Some(sampler), i);
                }
            }
            // Texture fault words: word 2i marks slot i unbound.
            let mut fault_words = vec![0u32; 2 * translated.textures.len()];
            for &(slot, _) in &inputs.unbound {
                fault_words[2 * slot] = 1;
            }
            if !inputs.unbound.is_empty() {
                let faults = buffer(gpu, bytes_of_u32(&fault_words))?;
                encoder.setFragmentBuffer_offset_atIndex(Some(&faults), 0, 21);
                self.faults.push((faults, inputs.unbound));
            } else if !fault_words.is_empty() {
                bind(
                    &mut self.arena,
                    encoder,
                    Stage::Fragment,
                    bytes_of_u32(&fault_words),
                    21,
                )?;
            }
        }
        Ok(())
    }

    /// Binds the global memory buffer to the stages that address it, and
    /// the fragment function's table (the vertex function's is among its
    /// words, [`bind_vertex_stage`]).
    fn bind_globals(
        &mut self,
        encoder: &Encoder,
        fragment_table: &[u32],
        vertex_table: &[u32],
    ) -> Result<(), Unmodeled> {
        if fragment_table.is_empty() && vertex_table.is_empty() {
            return Ok(());
        }
        let globals = self.globals.as_mut().expect("made for the tables");
        globals.bound = true;
        // SAFETY: Metal retains the buffer and copies bytes; indices are
        // within the functions' bindings.
        unsafe {
            if !fragment_table.is_empty() {
                encoder.setFragmentBuffer_offset_atIndex(
                    Some(&globals.buffer),
                    0,
                    msl::GLOBAL_BUFFER,
                );
                bind(
                    &mut self.arena,
                    encoder,
                    Stage::Fragment,
                    bytes_of_u32(fragment_table),
                    msl::GLOBAL_BUFFER + 1,
                )?;
            }
            if !vertex_table.is_empty() {
                encoder.setVertexBuffer_offset_atIndex(
                    Some(&globals.buffer),
                    0,
                    msl::VERTEX_GLOBAL_BUFFER,
                );
            }
        }
        Ok(())
    }

    /// One draw per sample of multisampled targets, each into its layer
    /// (see `Translated::source`). An edge of the guest's viewport may run
    /// between the samples of a pixel: each layer of a native draw has the
    /// scissor of its sample.
    fn issue(
        &mut self,
        encoder: &Encoder,
        draw: &Draw<'_>,
        vertex: Option<&VertexStage<'_>>,
        triangles: usize,
        size: [f32; 2],
        host_counted: bool,
    ) -> Result<(), Unmodeled> {
        let samples = draw.multisample.samples;
        let native = match vertex {
            Some(stage) => Some((stage.native, native_indices(&mut self.arena, stage.native)?)),
            None => None,
        };
        for layer in 0..samples.count() as u32 {
            if !samples.is_single()
                && let Some(viewport) = vertex.and_then(|stage| stage.native.viewport)
            {
                let position = samples.positions[layer as usize];
                let scissor = draw
                    .bounds
                    .intersect(&raster::rectangle_pixels(viewport, position));
                if scissor.is_empty() {
                    continue;
                }
                encoder.setScissorRect(scissor_rect(scissor));
            }
            if host_counted {
                let feedback = self.feedback()?;
                let call = feedback.counted.len();
                feedback.counted.push(feedback.slot);
                encoder.setVisibilityResultMode_offset(MTLVisibilityResultMode::Counting, 8 * call);
            } else {
                encoder
                    .setVisibilityResultMode_offset(MTLVisibilityResultMode::Disabled, NOT_COUNTED);
            }
            // SAFETY: Metal retains the buffers and copies bytes; the
            // index buffer holds the indices drawn, and binding indices
            // are within the function's.
            unsafe {
                if let Some((native, ((indices, offset), count, index_type))) = &native {
                    // Metal samples each pixel at its center: shifted so
                    // that it lands on the layer's sample.
                    let shift = if samples.is_single() {
                        [0.0, 0.0]
                    } else {
                        samples.offset(layer as usize).map(|o| 0.5 - f64::from(o))
                    };
                    encoder.setViewport(viewport(size, shift));
                    let mut view = [0u32; 11];
                    for (word, value) in view.iter_mut().zip(native.view) {
                        *word = value.to_bits();
                    }
                    view[9] = layer;
                    view[10] = u32::from(native.viewport.is_some());
                    bind(
                        &mut self.arena,
                        encoder,
                        Stage::Vertex,
                        bytes_of_u32(&view),
                        1,
                    )?;
                    encoder
                        .drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount(
                            if native.point.is_some() {
                                MTLPrimitiveType::Point
                            } else {
                                MTLPrimitiveType::Triangle
                            },
                            *count,
                            *index_type,
                            indices,
                            *offset,
                            native.instances as usize,
                        );
                } else {
                    if !samples.is_single() {
                        bind(
                            &mut self.arena,
                            encoder,
                            Stage::Vertex,
                            bytes_of_u32(&[layer]),
                            1,
                        )?;
                    }
                    encoder.drawPrimitives_vertexStart_vertexCount(
                        MTLPrimitiveType::Triangle,
                        0,
                        triangles * 6,
                    );
                }
            }
        }
        Ok(())
    }
}

/// Constant buffer 1, where BRX jump tables live.
fn jump_tables(constants: &[(Vec<u8>, usize)]) -> &[u8] {
    constants
        .get(1)
        .map_or(&[][..], |(data, size)| &data[..data.len().min(*size)])
}

fn handle_at(data: &[u8], offset: u32) -> Option<u32> {
    data.get(offset as usize..offset as usize + 4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
}

/// Per triangle: the exact coverage test and the depth plane (see
/// `Translated::source`).
fn triangle_words(triangles: &[Triangle]) -> Result<Vec<u32>, Refusal> {
    let mut words = Vec::with_capacity(triangles.len() * msl::TRIANGLE_WORDS);
    for triangle in triangles {
        let (vertices, outside) = triangle.edges();
        for coordinate in vertices.into_iter().flatten() {
            let coordinate = i32::try_from(coordinate)
                .map_err(|_| Refusal::Software("vertex beyond 2^23 pixels".into()))?;
            words.push(coordinate as u32);
        }
        words.push(
            outside
                .iter()
                .enumerate()
                .fold(0, |bits, (edge, &o)| bits | (u32::from(o) << edge))
                | u32::from(!triangle.front_facing) << 3,
        );
        let depth = triangle.depth;
        words.extend([depth.dx, depth.dy, depth.base].map(f32::to_bits));
    }
    Ok(words)
}

/// The texture handles the pixel program samples through.
fn texture_handles(draw: &Draw<'_>, translated: &Translated) -> Result<Vec<u32>, Refusal> {
    let mut handles = Vec::with_capacity(translated.textures.len());
    for &offset in &translated.textures {
        let Some((data, _)) = draw.constants.get(draw.texture_buffer_index as usize) else {
            return Err(Refusal::Software("texture handle buffer unbound".into()));
        };
        handles.push(handle_at(data, offset).ok_or_else(|| {
            Refusal::Software("texture handle outside the constant buffer".into())
        })?);
    }
    Ok(handles)
}

fn attachments<'a>(draw: &Draw<'a>) -> Result<Vec<Attachment<'a>>, Refusal> {
    let mut attachments = Vec::with_capacity(draw.colors.len());
    for color in draw.colors {
        let pixel_format = format::pixel_format(color.format)
            .ok_or_else(|| Refusal::Software(format!("color format {:?}", color.format)))?;
        if let Some(blend) = &color.blend {
            format::check_blend(blend).map_err(Refusal::Software)?;
        }
        attachments.push(Attachment {
            surface: draw.surfaces[color.window],
            color,
            blend: if color.format.alpha_unused() {
                color.blend.map(format::opaque_blend)
            } else {
                color.blend
            },
            pixel_format,
        });
    }
    if attachments.len() == 8 && draw.depth.is_some() {
        return Err(Refusal::Software(
            "depth test with eight color targets".into(),
        ));
    }
    if attachments.is_empty() && draw.depth.is_none() {
        return Err(Refusal::Software(
            "draw without color or depth targets".into(),
        ));
    }
    Ok(attachments)
}

/// Tests mandated to come first (`raster::DepthOutput::early`) the
/// fragment function cannot make as the software renderer does: the
/// stencil test, the samples of a pixel of the plane path, or a fragment
/// dropped after its depth was written into blended targets (the function
/// holds such a fragment, writing the colors the targets hold,
/// `Translated::source`, which blending would change) \[assumption:
/// reading a target in the fragment function and writing what was read
/// stores the same bits, for the formats targets have here\].
fn check_early_tests(draw: &Draw<'_>, native: bool) -> Result<(), Refusal> {
    let Some((_, depth)) = draw.depth.filter(|(_, depth)| depth.early) else {
        return Ok(());
    };
    if depth.stencil.is_some() {
        return Err(Refusal::Software(
            "mandated early tests with the stencil test".into(),
        ));
    }
    if !draw.multisample.samples.is_single() && !native {
        return Err(Refusal::Software(
            "mandated early tests of several samples".into(),
        ));
    }
    let drops = draw.alpha_test.is_some()
        || draw.multisample.alpha_to_coverage
        || draw.program.mnemonics().any(|mnemonic| mnemonic == "KIL");
    if drops && depth.write && draw.colors.iter().any(|color| color.blend.is_some()) {
        return Err(Refusal::Software(
            "mandated early tests of fragments dropped afterwards into blended targets".into(),
        ));
    }
    Ok(())
}

/// A fragment failing the stencil or depth test is discarded with its
/// colors; its stencil update survives only without them.
fn check_stencil(draw: &Draw<'_>) -> Result<(), Refusal> {
    if !draw.colors.is_empty()
        && let Some((_, depth)) = draw.depth
        && let Some(stencil) = depth.stencil
    {
        let depth_can_fail = depth.compare != Compare::Always;
        if stencil.front.writes_on_failure(depth_can_fail)
            || stencil.back.writes_on_failure(depth_can_fail)
        {
            return Err(Refusal::Software(
                "stencil update of failing fragments with color".into(),
            ));
        }
    }
    Ok(())
}

/// The answers to the vertex program's texture queries. One that asks
/// about a handle naming no texture runs on the CPU, which refuses the
/// query when it executes.
fn vertex_queries(draw: &Draw<'_>, stage: &VertexStage<'_>) -> Result<Vec<u32>, Refusal> {
    let queries = query_words(
        draw.textures,
        stage.native.constants,
        draw.texture_buffer_index,
        &stage.translated.queries,
    );
    if queries.chunks(5).any(|answer| answer[4] == 0) {
        return Err(Refusal::CpuVertices(
            "vertex texture query: a slot names no texture".into(),
        ));
    }
    Ok(queries)
}

/// The LOD bias of each slot and a spare one; then, for depth
/// comparisons, each slot's function, filter (bit 3 linear), mip filter
/// (bits 5:4) and clamp of the reference (bit 6) as the bits of a float,
/// each slot's least level of detail, and each slot's greatest.
fn slot_words(translated: &Translated, slots: &[Option<Slot>]) -> Vec<f32> {
    let of = |value: &dyn Fn(&Tic, &Tsc) -> f32| -> Vec<f32> {
        slots
            .iter()
            .map(|slot| {
                slot.as_ref()
                    .map_or(0.0, |slot| value(&slot.tic, &slot.tsc))
            })
            .collect()
    };
    let biases = slots
        .iter()
        .zip(&translated.implicit_lod)
        .map(|(slot, &implicit)| match slot {
            Some(slot) if implicit => slot.tsc.lod_bias,
            _ => 0.0,
        });
    biases
        .chain([0.0])
        .chain(of(&|tic, tsc| {
            f32::from_bits(
                tsc.compare_func
                    | u32::from(tsc.mag_linear) << 3
                    | (tsc.mip_filter & 3) << 4
                    | u32::from(tic.clamps_reference()) << 6,
            )
        }))
        .chain(of(&|tic, tsc| tic.lod_range(tsc).0))
        .chain(of(&|tic, tsc| tic.lod_range(tsc).1))
        .collect()
}

/// The distinct samplers of `textures`, and each one's index among them as
/// the bits of a float.
fn distinct_samplers(
    textures: &[GpuTexture],
) -> Result<(Vec<Retained<Sampler>>, Vec<f32>), Refusal> {
    let mut distinct: Vec<Retained<Sampler>> = Vec::new();
    let mut indices = Vec::with_capacity(textures.len());
    for (_, sampler) in textures {
        let known = distinct
            .iter()
            .position(|s| Retained::as_ptr(s) == Retained::as_ptr(sampler));
        let index = known.unwrap_or_else(|| {
            distinct.push(sampler.clone());
            distinct.len() - 1
        });
        indices.push(f32::from_bits(index as u32));
    }
    if distinct.len() > msl::SAMPLERS {
        return Err(Refusal::Software(format!(
            "{} distinct samplers",
            distinct.len()
        )));
    }
    Ok((distinct, indices))
}

fn viewport([width, height]: [f32; 2], [x, y]: [f64; 2]) -> MTLViewport {
    MTLViewport {
        originX: x,
        originY: y,
        width: f64::from(width),
        height: f64::from(height),
        znear: 0.0,
        zfar: 1.0,
    }
}

fn scissor_rect(rect: Rect) -> MTLScissorRect {
    MTLScissorRect {
        x: rect.x0 as usize,
        y: rect.y0 as usize,
        width: (rect.x1 - rect.x0) as usize,
        height: (rect.y1 - rect.y0) as usize,
    }
}

/// Per-draw rasterizer state (the pass's draws share the encoder).
fn set_rasterizer(encoder: &Encoder, vertex: Option<&VertexStage<'_>>) {
    let Some(VertexStage { native, .. }) = vertex else {
        encoder.setCullMode(MTLCullMode::None);
        encoder.setDepthClipMode(MTLDepthClipMode::Clip);
        return;
    };
    encoder.setCullMode(match native.cull {
        1 => MTLCullMode::Front,
        2 => MTLCullMode::Back,
        _ => MTLCullMode::None,
    });
    encoder.setFrontFacingWinding(if native.front_clockwise {
        MTLWinding::Clockwise
    } else {
        MTLWinding::CounterClockwise
    });
    encoder.setDepthClipMode(if native.depth_clip {
        MTLDepthClipMode::Clip
    } else {
        MTLDepthClipMode::Clamp
    });
}

/// Plane geometry: each triangle's pixel bounding box as two triangles, in
/// normalized device coordinates of a viewport of `width` by `height`
/// covering the first target, and its interpolation planes; the fragment
/// function keeps the pixels the triangle covers. The box's edges lie on
/// pixel edges, so how Metal rounds them does not matter, and Metal's fill
/// rule gives each pixel of the box to one half.
fn plane_geometry(
    triangles: &[Triangle],
    ipa_words: &[u32],
    [width, height]: [f32; 2],
) -> (Vec<f32>, Vec<f32>) {
    let mut positions = Vec::with_capacity(triangles.len() * 24);
    let mut planes = Vec::with_capacity(triangles.len() * ipa_words.len().max(1) * 3);
    for triangle in triangles {
        let b = triangle.bounds();
        let x = |x: u32| x as f32 / width * 2.0 - 1.0;
        let y = |y: u32| 1.0 - y as f32 / height * 2.0;
        let (x0, y0, x1, y1) = (x(b.x0), y(b.y0), x(b.x1), y(b.y1));
        for [x, y] in [[x0, y0], [x1, y0], [x0, y1], [x1, y0], [x1, y1], [x0, y1]] {
            positions.extend_from_slice(&[x, y, 0.0, 1.0]);
        }
        if ipa_words.is_empty() {
            planes.extend_from_slice(&[0.0; 3]);
        }
        for &word in ipa_words {
            let plane = triangle.planes[word as usize];
            planes.extend_from_slice(&[plane.dx, plane.dy, plane.base]);
        }
    }
    (positions, planes)
}

/// Binds what the functions of a draw of set-up triangles read of them.
fn bind_planes(
    arena: &mut Arena,
    encoder: &Encoder,
    draw: &Draw<'_>,
    translated: &Translated,
    triangles: &[Triangle],
    triangle_words: &[u32],
    size: [f32; 2],
) -> Result<(), Unmodeled> {
    let (positions, planes) = plane_geometry(triangles, &translated.ipa_words, size);
    let samples = draw.multisample.samples;
    // SAFETY: indices are within the functions' bindings.
    unsafe {
        bind(arena, encoder, Stage::Vertex, bytes_of(&positions), 0)?;
        bind(arena, encoder, Stage::Fragment, bytes_of(&planes), 0)?;
        bind(
            arena,
            encoder,
            Stage::Fragment,
            bytes_of_u32(triangle_words),
            24,
        )?;
        if !samples.is_single() {
            let sample_words: Vec<u32> = (0..samples.count())
                .map(|s| {
                    let [x, y] = samples.positions[s];
                    u32::from(x) | u32::from(y) << 8
                })
                .collect();
            bind(
                arena,
                encoder,
                Stage::Fragment,
                bytes_of_u32(&sample_words),
                26,
            )?;
        }
    }
    Ok(())
}

/// Binds the buffers of a native draw's vertex function, and the polygon
/// offset its fragment function applies.
fn bind_vertex_stage(
    arena: &mut Arena,
    encoder: &Encoder,
    draw: &Draw<'_>,
    stage: &VertexStage<'_>,
    global_table: &[u32],
    queries: &[u32],
) -> Result<(), Unmodeled> {
    let native = stage.native;
    let bases;
    let elements = match &native.vertices {
        NativeVertices::Listed(elements) => &elements[..],
        NativeVertices::Indexed {
            base_vertex,
            id_base,
        } => {
            bases = [*base_vertex, *id_base];
            &bases[..]
        }
    };
    let mut words = vec![0; msl::INDEXED_WORD + 1];
    words[0] = native.instance;
    words[1] = native.fetch_instance;
    for (slot, stream) in native.streams.iter().enumerate() {
        words[2 + 4 * slot..][..4].copy_from_slice(&[
            stream.first,
            stream.stride,
            stream.divisor,
            stream.offset,
        ]);
    }
    words[msl::INDEXED_WORD] = u32::from(matches!(native.vertices, NativeVertices::Indexed { .. }));
    words.extend_from_slice(global_table);
    words.extend_from_slice(queries);
    // SAFETY: indices are within the functions' bindings.
    unsafe {
        bind(arena, encoder, Stage::Vertex, bytes_of_u32(elements), 0)?;
        for (slot, data) in stage.constants.iter().enumerate() {
            if let Some(data) = data {
                bind(arena, encoder, Stage::Vertex, data, 2 + slot)?;
            }
        }
        bind(
            arena,
            encoder,
            Stage::Vertex,
            bytes_of_u32(&stage.sizes),
            20,
        )?;
        bind(arena, encoder, Stage::Vertex, bytes_of_u32(&words), 29)?;
        if !native.streams.is_empty() {
            bind(
                arena,
                encoder,
                Stage::Vertex,
                &native.stream_bytes,
                msl::STREAM_BUFFER,
            )?;
        }
        if draw.depth.is_some() {
            bind(
                arena,
                encoder,
                Stage::Fragment,
                bytes_of(&native.depth_bias),
                27,
            )?;
        }
    }
    Ok(())
}

/// A native draw's indices in the arena (buffer and offset), how many, and
/// their type.
#[allow(clippy::type_complexity)]
fn native_indices(
    arena: &mut Arena,
    native: &NativeDraw<'_>,
) -> Result<((Retained<super::MetalBuffer>, usize), usize, MTLIndexType), Unmodeled> {
    Ok(match &native.indices {
        NativeIndices::Positions(positions) => (
            arena.alloc(bytes_of_u32(positions))?,
            positions.len(),
            MTLIndexType::UInt32,
        ),
        NativeIndices::Buffer { bytes, wide: true } => {
            (arena.alloc(bytes)?, bytes.len() / 4, MTLIndexType::UInt32)
        }
        NativeIndices::Buffer { bytes, wide: false } => {
            (arena.alloc(bytes)?, bytes.len() / 2, MTLIndexType::UInt16)
        }
    })
}
