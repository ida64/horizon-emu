//! Video decoder (NVDEC 2.0, host1x class 0xF0): its THI registers, its
//! methods, the firmware nvservices boots it with, and H.264 decoding by
//! the host's decoder.
//!
//! # Firmware
//!
//! nvservices 23.5.0 boots the engine when a client first opens it
//! (`0x835e0`, the same host falcon interface as the VIC's,
//! [`HostFalcon`](super::falcon_host::HostFalcon)): it waits for DMACTL
//! bits 1-2 (memory scrubbing) to clear, points DMATRFBASE at its pinned
//! copy of the embedded `nvhost_nvdec020_ns.fw` (looked up at `0x83820`;
//! table entry `0x199180`: 0x20000 bytes at `0x142000`), transfers the
//! image's data segment (0x400 bytes) to DMEM 0 and the first 256 bytes of
//! its code segment to IMEM 0, unmasks interrupts, starts CPUCTL and waits
//! for IDLESTATE to read 0. The image has the falcon "bin header" Linux's
//! `drivers/gpu/host1x`-era `falcon.c` parses (magic 0x10DE, version 1,
//! OS header at 0x100, OS data at 0x200: code 0..0x300, data 0x1F600..
//! 0x1FA00). Only that firmware is known: the start is refused unless IMEM
//! and DMEM hold exactly what it puts there ([`IMEM_SHA256`],
//! [`DMEM_SHA256`]). No Falcon instruction is executed; the decoder it
//! would run is the model below.
//!
//! # Methods
//!
//! Method offsets and the codec numbers are NVIDIA's public
//! `open-gpu-doc` `classes/video/clc5b0.h` (`NVC5B0_VIDEO_DECODER`, a
//! later NVDEC whose method layout is taken to be NVDEC 2.0's
//! \[assumption\]). They arrive as on the VIC: THI word 0x10 (method offset
//! in words) and 0x11 (data), and THI word 0 increments a syncpoint (Linux
//! `hw_host1x04_uclass.h`). Buffer addresses are IOVA >> 8 in the NVDEC's
//! SMMU address space.
//!
//! The browser (openWeb, playing the parental controls video) sends per
//! picture: SET_APPLICATION_ID 3 (H.264), SET_CONTROL_PARAMS 0x53 (H.264,
//! GPTIMER_ON, ERR_CONCEAL_ON), the picture setup (0x404), bitstream
//! (0x408), slice offsets, co-located data, history, histogram and status
//! buffers, the MB history buffer (0x500), SET_PICTURE_INDEX counting
//! pictures, SET_DISPLAY_BUF_* naming the previous picture, and the 17
//! picture surfaces (0x430 luma, 0x474 chroma), then EXECUTE 0x100.
//!
//! # Decoding
//!
//! EXECUTE decodes one H.264 picture (module `h264` has the picture setup
//! and how the stream is rebuilt from it) with VideoToolbox (`videotoolbox`)
//! and writes it where NVDEC writes it: NV12 at the luma and chroma
//! surfaces of `CurrPicIdx` (plus the frame offsets of the picture setup),
//! block linear with blocks `2 << gob_height` GOBs high and rows of the
//! setup's pitches — what the VIC is then told it reads (the browser's
//! slot: format 68 `T_Y8___V8U8_N420`, block kind 1, block height 2 GOBs,
//! for `gob_height` 0). Rows a block row pads are left as they were.
//!
//! The host decoder keeps its own reference pictures: the surfaces of the
//! DPB entries are not read, the pictures are fed to it in decoding order
//! from the stream's first picture on, and the stream since that picture is
//! kept so the decoder can be brought back to the same point (after a
//! snapshot is restored, or when the rebuilt sequence parameter set
//! changes). `max_num_ref_frames` is not in the picture setup: it is the
//! largest number of reference frames a picture's DPB has held since the
//! first picture. The decoder drops a reference only when that number is
//! reached, so until a DPB shows one more than assumed it holds the same
//! pictures as the stream's own decoder; when one does, the sequence is
//! rebuilt with the new number and the stream decoded again up to the
//! current picture, before which the two decoders' DPBs could not have
//! differed in a way a decoded picture depends on.
//!
//! The status record (SET_NVDEC_STATUS_OFFSET, `nvdec_status_s` of
//! `nvdec_drv.h`; the browser's TVMR reads words 0-3 as decoded MBs,
//! concealed MBs, cycles and error flags, openWeb `0x53BB30`) gets every
//! macroblock decoded, none concealed, no error and no slice header error.
//! The cycle count (word 2) is left as it is: no NVDEC cycles are spent,
//! and the time the host takes is no measure of them. The browser scales
//! its NVDEC clock request by it (`VideoDFS_PID_NVDEC`).
//!
//! Anything else refuses: other codecs, control bits, a picture setup
//! `h264::PictureInfo::check` refuses, NAL units other than slices, end
//! of stream and filler data, slices naming different picture parameter
//! sets, a predicted picture whose references are not one stream's,
//! sequence or picture parameter sets changing within a stream, a picture
//! the decoder fails on.
//!
//! VP9 in particular: NVDEC hands the driver the frame's symbol counts
//! (`VP9_SET_CTX_COUNTER_BUF_OFFSET`, `nvdec_vp9EntropyCounts_t` in
//! `nvdec_drv.h`), from which the driver adapts the probabilities of the
//! next frame \[inference from those names\]; a decoder that only returns
//! pictures cannot give them.
//!
//! # Streams
//!
//! NVDEC knows no streams: a picture is decoded from the surfaces its
//! EXECUTE names, so any number of decoders take turns on the engine,
//! through one channel even (FFmpeg's nvtegra backend, averne's
//! `nvtegra_decode.c`, and `nvtegra_h264.c`, which names every surface
//! again with each picture). The host's decoder does know them, so each
//! stream has its own, and the stream a picture belongs to is the one that
//! decoded its references: the DPB entries of the picture setup marked as
//! used for reference (`state`; those that are not, or are `not_existing`,
//! name no picture) give surfaces of the SET_PICTURE_LUMA_OFFSET table, and
//! the pictures last decoded to them must all be one stream's. Otherwise
//! the picture is refused: no host decoder has its references.
//! (Field pairs, two pictures in one surface, do not come this far:
//! `h264::PictureInfo::check` refuses field coding.)
//!
//! An IDR picture starts a stream, and so does an intra picture that names
//! no reference: a picture once unused for reference stays so (ITU-T H.264
//! §8.2.5), so nothing after it can reference anything before it either.
//!
//! A surface is known by its address: a decoder is taken to keep its
//! surfaces mapped where they are while it uses them \[assumption\]. It
//! holds a stream's picture until a picture of another stream is written
//! over any of it or, looked at when a stream starts, it is no longer
//! mapped (its decoder was closed). A stream none of whose pictures is left
//! can have no further one and is dropped. So a decoder's stream before its
//! latest IDR picture goes once its surfaces have been decoded over. It
//! gives up its host decoder at once: a stream that starts with the same
//! co-located data buffer (SET_COLOC_DATA_OFFSET, which keeps the motion of
//! a decoder's reference pictures, so each decoder has its own) takes the
//! place of the one before. Were two decoders to share the buffer, theirs
//! would be rebuilt more often, nothing else.

mod h264;
pub(crate) mod videotoolbox;

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{Notes, falcon_host::Engine, host1x::Syncpoints, mc::DeviceMemory};
use crate::{
    maxwell::texture::layout::{BlockLinear, BlockLinearSurface},
    snapshot::{Snapshot, SnapshotError, decode, encode},
};
use h264::PictureInfo;

/// Host1x class of the NVDEC (Linux `include/linux/host1x.h`
/// `HOST1X_CLASS_NVDEC`).
pub const CLASS: u32 = 0xF0;

/// SHA-256 of the 64 KiB IMEM once nvservices 23.5.0 has loaded
/// `nvhost_nvdec020_ns.fw` (its first 256 code bytes at 0, zero after).
pub const IMEM_SHA256: &str = "7684223bc3a0a63c02c9e98c87ee1ad0f782a503e71095660576404c8b56aef9";
/// SHA-256 of the 64 KiB DMEM then (the 0x400-byte data segment at 0,
/// zero after).
pub const DMEM_SHA256: &str = "de2f256064a0af797747c2b97505dc0b9f3df0de4f489eac731c23ae9ca9cc31";

/// THI registers, word offsets (as the VIC's, libdrm `vic.h`).
const THI_INCR_SYNCPT: u32 = 0x00;
const THI_METHOD_OFFSET: u32 = 0x10;
const THI_METHOD_DATA: u32 = 0x11;

/// Conditions of a THI syncpoint increment (Linux `hw_host1x04_uclass.h`):
/// immediate, operation done, read done, register write safe. EXECUTE
/// finishes within the method that starts it, so each holds at once.
const INCREMENT_CONDITIONS: u32 = 4;

/// Method word indices (byte offset / 4), `clc5b0.h` names.
mod method {
    pub const SET_APPLICATION_ID: usize = 0x200 / 4;
    pub const SET_WATCHDOG_TIMER: usize = 0x204 / 4;
    pub const EXECUTE: usize = 0x300 / 4;
    /// `SET_CONTROL_PARAMS` 0x400 to `SET_EXTERNAL_MVBUFFER_OFFSET` 0x4BC:
    /// the codec, the picture setup, bitstream and output buffers.
    pub const SETUP: std::ops::RangeInclusive<usize> = 0x400 / 4..=0x4BC / 4;
    pub const SET_CONTROL_PARAMS: usize = 0x400 / 4;
    pub const SET_DRV_PIC_SETUP_OFFSET: usize = 0x404 / 4;
    pub const SET_IN_BUF_BASE_OFFSET: usize = 0x408 / 4;
    pub const SET_COLOC_DATA_OFFSET: usize = 0x414 / 4;
    pub const SET_NVDEC_STATUS_OFFSET: usize = 0x424 / 4;
    /// `SET_PICTURE_LUMA_OFFSET0..16`.
    pub const SET_PICTURE_LUMA_OFFSET: usize = 0x430 / 4;
    /// `SET_PICTURE_CHROMA_OFFSET0..16`.
    pub const SET_PICTURE_CHROMA_OFFSET: usize = 0x474 / 4;
    pub const PICTURES: u32 = 17;
    pub const H264_SET_MBHIST_BUF_OFFSET: usize = 0x500 / 4;
    /// `VP9_SET_PROB_TAB_BUF_OFFSET` 0x5C0 to
    /// `VP9_SET_FILTER_BUFFER_OFFSET` 0x5DC.
    pub const VP9: std::ops::RangeInclusive<usize> = 0x5C0 / 4..=0x5DC / 4;
    pub const COUNT: usize = 0x600 / 4;
}

/// `SET_APPLICATION_ID` and `SET_CONTROL_PARAMS` `CODEC_TYPE` of H.264.
const CODEC_H264: u32 = 3;
/// `SET_CONTROL_PARAMS` bits besides the codec type: GPTIMER_ON (4),
/// ERR_CONCEAL_ON (6) and EC_INTRA_FRAME_USING_PSLC (14, set by the
/// browser on some pictures), which change nothing for a picture that
/// decodes without error.
const CONTROL_KNOWN: u32 = 0xF | 1 << 4 | 1 << 6 | 1 << 14;

/// Words of `nvdec_status_s` written: `mbs_correctly_decoded`,
/// `mbs_in_error`, `error_status` and `slice_header_error_code` (after the
/// nine words of the HEVC/VP9 union).
const STATUS_DECODED: u64 = 0;
const STATUS_IN_ERROR: u64 = 4;
const STATUS_ERROR: u64 = 0xC;
const STATUS_SLICE_HEADER_ERROR: u64 = 0x34;

/// The NVDEC engine behind the THI.
pub struct Nvdec {
    memory: DeviceMemory,
    syncpoints: Arc<Syncpoints>,
    notes: Arc<Notes>,
    state: Mutex<State>,
}

#[derive(Serialize, Deserialize)]
struct State {
    offset: u32,
    #[serde(with = "crate::snapshot::array")]
    methods: [u32; method::COUNT],
    /// Whether the firmware was started.
    started: bool,
    /// The streams some surface holds a picture of, in no order.
    streams: Vec<Stream>,
}

/// An H.264 stream since the picture that started it.
#[derive(Default, Serialize, Deserialize)]
struct Stream {
    /// SET_COLOC_DATA_OFFSET of the picture that started it.
    coloc: u32,
    /// The surfaces that hold its pictures: address and bytes of the luma
    /// plane.
    surfaces: BTreeMap<u64, u64>,
    /// `max_num_ref_frames` of the rebuilt sequence parameter set.
    references: u32,
    sps: Vec<u8>,
    /// Picture parameter sets by ID.
    pps: BTreeMap<u32, Vec<u8>>,
    /// The pictures decoded (slice NAL units with 4-byte lengths), the one
    /// that started it first.
    history: Vec<Vec<u8>>,
    /// The host decoder, at the end of `history`; none until a picture
    /// needs it. Not saved: it is rebuilt from the history.
    #[serde(skip)]
    decoder: Option<Decoder>,
}

/// A decompression session and the parameter sets it was made for.
struct Decoder {
    sps: Vec<u8>,
    pps: BTreeMap<u32, Vec<u8>>,
    session: videotoolbox::Session,
}

/// A plane of the picture being decoded, in memory.
struct Plane {
    what: &'static str,
    address: u64,
    layout: BlockLinearSurface,
    /// Its rows, which the layout pads to whole blocks.
    rows: u32,
}

impl Nvdec {
    /// `memory` is memory as the NVDEC's SMMU client reaches it.
    pub fn new(memory: DeviceMemory, syncpoints: Arc<Syncpoints>, notes: Arc<Notes>) -> Self {
        Self {
            memory,
            syncpoints,
            notes,
            state: Mutex::new(State {
                offset: 0,
                methods: [0; method::COUNT],
                started: false,
                streams: Vec::new(),
            }),
        }
    }

    fn method(&self, value: u32) -> Option<()> {
        let mut state = self.state.lock().unwrap();
        if !state.started {
            return self.refuse(format!(
                "method {:#x} = {value:#x} before the firmware was started",
                state.offset * 4
            ));
        }
        let index = state.offset as usize;
        if index == method::EXECUTE {
            let methods = state.methods;
            return match self.execute(&mut state.streams, &methods) {
                Ok(()) => Some(()),
                Err(reason) => {
                    drop(state);
                    self.refuse(format!("EXECUTE {value:#x}: {reason}; {}", dump(&methods)))
                }
            };
        }
        let accepted = matches!(
            index,
            method::SET_APPLICATION_ID | method::SET_WATCHDOG_TIMER
        ) || method::SETUP.contains(&index)
            || index == method::H264_SET_MBHIST_BUF_OFFSET
            || method::VP9.contains(&index);
        if !accepted {
            return self.refuse(format!("method {:#x} = {value:#x}", index * 4));
        }
        state.methods[index] = value;
        Some(())
    }

    fn read(&self, address: u64, buffer: &mut [u8], what: &str) -> Result<(), String> {
        self.memory
            .read(address, buffer)
            .ok_or_else(|| format!("{what} at {address:#x} is not mapped"))
    }

    fn write(&self, address: u64, data: &[u8], what: &str) -> Result<(), String> {
        self.memory
            .write(address, data)
            .ok_or_else(|| format!("{what} at {address:#x} is not mapped"))
    }

    /// Decodes the picture the methods describe.
    fn execute(
        &self,
        streams: &mut Vec<Stream>,
        methods: &[u32; method::COUNT],
    ) -> Result<(), String> {
        let application = methods[method::SET_APPLICATION_ID];
        let control = methods[method::SET_CONTROL_PARAMS];
        if application != CODEC_H264 || control & 0xF != CODEC_H264 {
            return Err(format!(
                "codec {application} (control {control:#x}): only H.264 is modeled"
            ));
        }
        if control & !CONTROL_KNOWN != 0 {
            return Err(format!("control parameters {control:#x}"));
        }
        let address = |index: usize| u64::from(methods[index]) << 8;
        let mut setup = [0; h264::PICTURE_INFO_SIZE];
        self.read(
            address(method::SET_DRV_PIC_SETUP_OFFSET),
            &mut setup,
            "picture setup",
        )?;
        let info = PictureInfo::parse(&setup);
        info.check()?;
        let mut bitstream = vec![0; info.stream_len as usize];
        self.read(
            address(method::SET_IN_BUF_BASE_OFFSET),
            &mut bitstream,
            "bitstream",
        )?;
        let slices = h264::slices(&bitstream)?;
        let planes = planes(methods, &info)?;
        let idr = slices[0][0] & 0x1F == h264::IDR_SLICE;
        let referenced = if idr {
            None
        } else {
            referenced(streams, methods, &info)?
        };
        // Out of the list until the picture is done: a stream that misses
        // one has no decoder to go on with.
        let mut stream = match referenced {
            Some(at) => streams.swap_remove(at),
            None if idr || slices.iter().all(|slice| h264::is_intra(slice)) => {
                self.start_stream(streams, methods[method::SET_COLOC_DATA_OFFSET])
            }
            None => return Err("a predicted picture names no reference picture".into()),
        };
        let sample = stream.add(&info, &slices)?;
        for other in streams.iter_mut() {
            for plane in &planes {
                other.overwritten(plane.address, plane.layout.size(1));
            }
        }
        streams.retain(|other| !other.surfaces.is_empty());
        let frame = stream.decode(&sample)?;
        stream.history.push(sample);
        self.store(&info, &planes, &frame)?;
        let [luma, _] = planes;
        stream.surfaces.insert(luma.address, luma.layout.size(1));
        streams.push(stream);
        let status = address(method::SET_NVDEC_STATUS_OFFSET);
        if status != 0 {
            let macroblocks = info.width_mbs * info.height_mbs;
            for (offset, value) in [
                (STATUS_DECODED, macroblocks),
                (STATUS_IN_ERROR, 0),
                (STATUS_ERROR, 0),
                (STATUS_SLICE_HEADER_ERROR, 0),
            ] {
                self.write(status + offset, &value.to_le_bytes(), "status record")?;
            }
        }
        Ok(())
    }

    /// A stream for a picture that starts one, its decoder's co-located
    /// data buffer at `coloc`. The decoder's stream before gives up its
    /// host decoder, and every other one the surfaces no longer mapped.
    fn start_stream(&self, streams: &mut [Stream], coloc: u32) -> Stream {
        for other in streams {
            if other.coloc == coloc {
                other.decoder = None;
            }
            let mapped =
                |&address: &u64, _: &mut u64| self.memory.read(address, &mut [0]).is_some();
            other.surfaces.retain(mapped);
        }
        Stream {
            coloc,
            ..Stream::default()
        }
    }

    /// Writes `frame`, the picture of `info`, to its planes.
    fn store(
        &self,
        info: &PictureInfo,
        planes: &[Plane; 2],
        frame: &videotoolbox::Frame,
    ) -> Result<(), String> {
        let (width, height) = (16 * info.width_mbs, 16 * info.height_mbs);
        if (frame.width, frame.height) != (width, height) {
            return Err(format!(
                "decoded {}x{} for a {width}x{height} picture",
                frame.width, frame.height
            ));
        }
        for (plane, bytes) in planes.iter().zip([&frame.luma, &frame.chroma]) {
            let mut image = vec![0; plane.layout.size(1) as usize];
            self.read(plane.address, &mut image, plane.what)?;
            swizzle(&plane.layout, bytes, width, plane.rows, &mut image);
            self.write(plane.address, &image, plane.what)?;
        }
        Ok(())
    }

    fn refuse(&self, reason: String) -> Option<()> {
        self.notes.add(format!("NVDEC: {reason}"));
        None
    }
}

/// Address of picture surface `index` in the table of methods at `table`,
/// `offset` (256-byte units) into the surface.
fn picture_address(
    methods: &[u32; method::COUNT],
    table: usize,
    index: u32,
    offset: u32,
) -> Result<u64, String> {
    if index >= method::PICTURES {
        return Err(format!("picture index {index}"));
    }
    Ok((u64::from(methods[table + index as usize]) + u64::from(offset)) << 8)
}

/// The luma and chroma planes of the picture `info` describes.
fn planes(methods: &[u32; method::COUNT], info: &PictureInfo) -> Result<[Plane; 2], String> {
    let (width, height) = (16 * info.width_mbs, 16 * info.height_mbs);
    let block = BlockLinear {
        block_height_log2: info.gob_height + 1,
        block_depth_log2: 0,
    };
    let plane = |what, table, offset, pitch: u32, rows| {
        if pitch < width || pitch % 64 != 0 {
            return Err(format!("{what} pitch {pitch} for {width} bytes a row"));
        }
        Ok(Plane {
            what,
            address: picture_address(methods, table, info.curr_pic_idx, offset)?,
            layout: BlockLinearSurface::new(pitch, rows, block),
            rows,
        })
    };
    Ok([
        plane(
            "luma surface",
            method::SET_PICTURE_LUMA_OFFSET,
            info.luma_frame_offset,
            info.pitch_luma,
            height,
        )?,
        plane(
            "chroma surface",
            method::SET_PICTURE_CHROMA_OFFSET,
            info.chroma_frame_offset,
            info.pitch_chroma,
            height / 2,
        )?,
    ])
}

/// Which of `streams` decoded the references of `info`'s picture; none if
/// it names none.
fn referenced(
    streams: &[Stream],
    methods: &[u32; method::COUNT],
    info: &PictureInfo,
) -> Result<Option<usize>, String> {
    let mut found = None;
    for index in info.reference_surfaces() {
        let address = picture_address(
            methods,
            method::SET_PICTURE_LUMA_OFFSET,
            index,
            info.luma_frame_offset,
        )?;
        let Some(at) = (streams.iter()).position(|s| s.surfaces.contains_key(&address)) else {
            return Err(format!(
                "reference surface {index} at {address:#x} is not a picture of an H.264 stream"
            ));
        };
        if *found.get_or_insert(at) != at {
            return Err("the reference pictures are of two H.264 streams".into());
        }
    }
    Ok(found)
}

impl Stream {
    /// Takes in the picture of `info` and `slices`: the parameter sets it
    /// needs and its sample for the decoder.
    fn add(&mut self, info: &PictureInfo, slices: &[&[u8]]) -> Result<Vec<u8>, String> {
        let ids: Vec<Option<u32>> = (slices.iter())
            .map(|slice| h264::slice_header(slice).map(|(_, id)| id))
            .collect();
        let Some(id) = ids[0].filter(|_| ids.iter().all(|other| *other == ids[0])) else {
            return Err(format!("slices name picture parameter sets {ids:?}"));
        };
        let references = self.references.max(info.reference_frames()).max(1);
        let sps = h264::sequence_parameter_set(info, references);
        if !self.sps.is_empty()
            && sps != self.sps
            && h264::sequence_parameter_set(info, self.references) != self.sps
        {
            return Err("the sequence changed without an IDR picture".into());
        }
        let pps = h264::picture_parameter_set(info, id);
        if self.pps.get(&id).is_some_and(|known| *known != pps) {
            return Err(format!(
                "picture parameter set {id} changed without an IDR picture"
            ));
        }
        self.references = references;
        self.sps = sps;
        self.pps.insert(id, pps);
        let mut sample = Vec::with_capacity(slices.iter().map(|slice| 4 + slice.len()).sum());
        for slice in slices {
            sample.extend_from_slice(&(slice.len() as u32).to_be_bytes());
            sample.extend_from_slice(slice);
        }
        Ok(sample)
    }

    /// Decodes `sample`, the stream's next picture, first bringing the
    /// decoder to the end of the stream's history if it is not there.
    fn decode(&mut self, sample: &[u8]) -> Result<videotoolbox::Frame, String> {
        let current = self
            .decoder
            .as_ref()
            .is_some_and(|d| d.sps == self.sps && d.pps == self.pps);
        if !current {
            let pps: Vec<&[u8]> = self.pps.values().map(Vec::as_slice).collect();
            let mut session = videotoolbox::Session::new(&self.sps, &pps)?;
            for earlier in &self.history {
                session.decode(earlier)?;
            }
            self.decoder = Some(Decoder {
                sps: self.sps.clone(),
                pps: self.pps.clone(),
                session,
            });
        }
        self.decoder.as_mut().unwrap().session.decode(sample)
    }

    /// Another stream's picture is written to `size` bytes at `address`:
    /// the surfaces it touches hold this stream's pictures no longer.
    fn overwritten(&mut self, address: u64, size: u64) {
        self.surfaces
            .retain(|&at, &mut bytes| at + bytes <= address || address + size <= at);
    }
}

/// Writes the `rows` rows of `width` bytes of the pitch-linear `source`
/// into `image`, the bytes of block-linear `surface`. A GOB keeps 16-byte
/// runs of a row together (`gob_offset`), so the copy is by such runs.
fn swizzle(surface: &BlockLinearSurface, source: &[u8], width: u32, rows: u32, image: &mut [u8]) {
    for y in 0..rows {
        let row = &source[(y * width) as usize..((y + 1) * width) as usize];
        for (x, run) in (0..width).step_by(16).zip(row.as_chunks::<16>().0) {
            let at = surface.offset(x, y, 0) as usize;
            image[at..at + 16].copy_from_slice(run);
        }
    }
}

impl Engine for Nvdec {
    const NAME: &'static str = "NVDEC";
    const CLASS: u32 = CLASS;

    fn thi_write(&self, offset: u32, value: u32) -> Option<()> {
        match offset {
            THI_INCR_SYNCPT => {
                let (index, condition) = ((value & 0xFF) as usize, value >> 8);
                if condition >= INCREMENT_CONDITIONS {
                    return self.refuse(format!("syncpoint increment {value:#x}"));
                }
                if self.syncpoints.get(index).is_none() {
                    return self.refuse(format!("increment of syncpoint {index}"));
                }
                self.syncpoints.add(index, 1);
                Some(())
            }
            THI_METHOD_OFFSET => {
                self.state.lock().unwrap().offset = value;
                Some(())
            }
            THI_METHOD_DATA => self.method(value),
            _ => self.refuse(format!("THI word {offset:#x} = {value:#x}")),
        }
    }

    fn method_offset(&self) -> u32 {
        self.state.lock().unwrap().offset
    }

    fn start(&self, imem: &[u8], dmem: &[u8]) -> Result<(), String> {
        let digest = |bytes: &[u8]| {
            Sha256::digest(bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        };
        let (code, data) = (digest(imem), digest(dmem));
        if code != IMEM_SHA256 || data != DMEM_SHA256 {
            return Err(format!(
                "unknown firmware (IMEM SHA-256 {code}, DMEM SHA-256 {data}); only \
                 nvservices 23.5.0's nvhost_nvdec020_ns.fw is modeled"
            ));
        }
        self.state.lock().unwrap().started = true;
        Ok(())
    }
}

/// Saves the THI method offset, the methods set, whether the firmware
/// runs, and the H.264 streams, each since its first picture, from which
/// its host decoder is rebuilt when its next picture comes. Saved by its
/// host, the [`HostFalcon`](super::falcon_host::HostFalcon).
impl Snapshot for Nvdec {
    fn save(&self) -> Result<Vec<u8>, SnapshotError> {
        encode(&*self.state.lock().unwrap())
    }

    fn restore(&self, state: &[u8]) -> Result<(), SnapshotError> {
        *self.state.lock().unwrap() = decode("NVDEC", state)?;
        Ok(())
    }
}

/// The non-zero methods, for a refusal note.
fn dump(methods: &[u32; method::COUNT]) -> String {
    let set: Vec<String> = (methods.iter().enumerate())
        .filter(|(_, value)| **value != 0)
        .map(|(i, value)| format!("{:03x}={value:x}", i * 4))
        .collect();
    format!("methods {}", set.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        boot::DramSize,
        bus::MmioDevice,
        memory::GuestRam,
        soc::{
            mc::{Mc, SMMU_NVDEC_ASID},
            nvenc::{
                h264 as sent,
                videotoolbox::{Encoder, Format, Rate},
            },
        },
    };

    fn nvdec() -> (Nvdec, Arc<Notes>) {
        let ram = Arc::new(GuestRam::new(0x8000_0000, 0x1000).unwrap());
        let mc = Arc::new(Mc::new(DramSize::Gb4));
        let notes: Arc<Notes> = Arc::default();
        let memory = DeviceMemory::new(&mc, &ram, crate::soc::mc::SMMU_NVDEC_ASID);
        let syncpoints = Arc::new(Syncpoints::default());
        (Nvdec::new(memory, syncpoints, Arc::clone(&notes)), notes)
    }

    #[test]
    fn only_the_known_firmware_starts_it_and_methods_wait_for_it() {
        let (nvdec, _) = nvdec();
        nvdec.thi_write(THI_METHOD_OFFSET, 0x200 / 4).unwrap();
        assert_eq!(nvdec.thi_write(THI_METHOD_DATA, 3), None);
        let zero = [0u8; 0x10000];
        assert!(
            nvdec
                .start(&zero, &zero)
                .unwrap_err()
                .contains("unknown firmware")
        );
        nvdec.state.lock().unwrap().started = true;
        nvdec.thi_write(THI_METHOD_DATA, 3).unwrap();
        assert_eq!(nvdec.method_offset(), 0x200 / 4);
        nvdec.thi_write(THI_METHOD_OFFSET, 0x240 / 4).unwrap();
        assert_eq!(nvdec.thi_write(THI_METHOD_DATA, 1), None);
    }

    #[test]
    fn swizzled_runs_land_in_gob_order() {
        // 128 bytes wide (two GOBs), 16 rows, blocks 2 GOBs high: GOB 0
        // holds x 0..64 of rows 0..8, GOB 1 rows 8..16, GOB 2 x 64..128.
        let block = BlockLinear {
            block_height_log2: 1,
            block_depth_log2: 0,
        };
        let surface = BlockLinearSurface::new(128, 16, block);
        let source: Vec<u8> = (0..128 * 16).map(|i| (i / 16) as u8).collect();
        let mut image = vec![0xEE; surface.size(1) as usize];
        swizzle(&surface, &source, 128, 16, &mut image);
        // Row 1, x 0..16 follows row 0's x 0..16 in the GOB, and row 0's
        // x 16..32 comes after both (`gob_offset`).
        assert_eq!(image[0], 0);
        assert_eq!(image[16], 8);
        assert_eq!(image[32], 1);
        // Row 8 starts GOB 1 (512 bytes in), x 64 starts GOB 2.
        assert_eq!(image[512], 64);
        assert_eq!(image[1024], 4);
        assert!(!image.contains(&0xEE));
    }

    #[test]
    fn a_stream_grows_its_references_and_keeps_its_sequence() {
        let mut setup = [0; h264::PICTURE_INFO_SIZE];
        for (at, value) in [
            (0x60, 1u32),
            (0x64, 0x50),
            (0x68, 0x2d),
            (0x8c, 0x500),
            (0x90, 0x500),
            (0xb0, 0x1216),
        ] {
            setup[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        setup[0x1C0..0x2A0].fill(16);
        let info = PictureInfo::parse(&setup);
        let p_slice = &[0x21, 0x9a, 0x08][..];
        let mut stream = Stream::default();
        let idr = stream.add(&info, &[&[0x25, 0x88, 0x80]]).unwrap();
        assert_eq!(idr, [0, 0, 0, 3, 0x25, 0x88, 0x80]);
        assert_eq!(stream.references, 1);
        stream.history.push(idr);
        // A DPB of two reference frames raises max_num_ref_frames.
        for entry in [0xC0, 0xD0] {
            setup[entry..entry + 4].copy_from_slice(&0x3000u32.to_le_bytes());
        }
        stream.add(&PictureInfo::parse(&setup), &[p_slice]).unwrap();
        assert_eq!(stream.references, 2);
        // A different sequence without an IDR picture is refused.
        setup[0x64] = 0x28;
        assert!(stream.add(&PictureInfo::parse(&setup), &[p_slice]).is_err());
    }

    const RAM_BASE: u64 = 0x8000_0000;
    /// Device addresses 0 to 0x80_0000 map here (two 4 MiB SMMU sections).
    const WINDOW: u64 = RAM_BASE + 0x40_0000;
    const SETUP: u64 = 0x1000;
    const BITSTREAM: u64 = 0x2000;
    /// Room for a picture surface: luma, then chroma.
    const SURFACE_SIZE: u64 = 0x2_0000;

    /// NVDEC behind an SMMU, its firmware started.
    struct Bench {
        ram: Arc<GuestRam>,
        mc: Arc<Mc>,
        notes: Arc<Notes>,
        nvdec: Nvdec,
    }

    /// What tells one of the guest's decoders from another: its surfaces,
    /// [`SURFACE_SIZE`] apart, and its co-located data buffer.
    #[derive(Clone, Copy)]
    struct Client {
        surfaces: u64,
        coloc: u32,
    }

    const ONE: Client = Client {
        surfaces: 0x10_0000,
        coloc: 0x800,
    };
    /// Its surface 0 is surface 8 of [`ONE`]'s table.
    const OTHER: Client = Client {
        surfaces: 0x20_0000,
        coloc: 0x900,
    };

    fn surface(client: Client, index: u32) -> u64 {
        client.surfaces + u64::from(index) * SURFACE_SIZE
    }

    /// A video the host encoded, and what its own decode shows.
    struct Video {
        width: u32,
        height: u32,
        sps: sent::Sps,
        pps: sent::Pps,
        /// Each picture's slices, and the picture decoded without a break.
        pictures: Vec<(Vec<Vec<u8>>, videotoolbox::Frame)>,
    }

    /// A gradient with a square moving across it, both `seed`'s own: IDR
    /// pictures at `idr`, P pictures of the one before otherwise. `rewrite`
    /// gives the slices their final form.
    fn video(
        (width, height): (u32, u32),
        seed: u32,
        count: u32,
        idr: &[u32],
        rewrite: impl Fn(u32, Vec<u8>, &sent::Sps, &sent::Pps) -> Vec<u8>,
    ) -> Video {
        let mut encoder = Encoder::new(Format {
            width,
            height,
            cabac: true,
        })
        .unwrap();
        encoder
            .set_rate(Rate {
                bit_rate: 2_000_000,
                frame_rate: Some(30.0),
            })
            .unwrap();
        let mut decoder = None;
        let mut sets = None;
        let mut pictures = Vec::new();
        for index in 0..count {
            let luma: Vec<u8> = (0..width * height)
                .map(|i| {
                    let (x, y) = (i % width, i / width);
                    let inside = x.wrapping_sub(8 * index + 60 * seed) < 48 && y / 64 == seed % 2;
                    if inside {
                        235 - 90 * seed as u8
                    } else {
                        ((x + y) / 4 + 70 * seed) as u8
                    }
                })
                .collect();
            let chroma: Vec<u8> = (0..width * height / 2)
                .map(|i| ((i % width / 4) + 50 * seed) as u8 + 40 * (i % 2) as u8)
                .collect();
            let encoded = encoder
                .encode(&luma, &chroma, idr.contains(&index))
                .unwrap();
            let (sps, pps) = *sets.get_or_insert_with(|| {
                (
                    sent::parse_sps(&sent::rbsp(&encoded.sps[1..])).unwrap(),
                    sent::parse_pps(&sent::rbsp(&encoded.pps[1..])).unwrap(),
                )
            });
            let slices: Vec<Vec<u8>> = (encoded.nal_units.into_iter())
                .filter(|unit| matches!(unit[0] & 0x1F, 1 | 5))
                .map(|unit| rewrite(index, unit, &sps, &pps))
                .collect();
            let sample: Vec<u8> = (slices.iter())
                .flat_map(|slice| [&(slice.len() as u32).to_be_bytes()[..], slice].concat())
                .collect();
            let frame = decoder
                .get_or_insert_with(|| {
                    videotoolbox::Session::new(&encoded.sps, &[&encoded.pps]).unwrap()
                })
                .decode(&sample)
                .unwrap();
            pictures.push((slices, frame));
        }
        let (sps, pps) = sets.unwrap();
        Video {
            width,
            height,
            sps,
            pps,
            pictures,
        }
    }

    /// A [`video`] as the host encoded it, its first picture the IDR one.
    fn plain_video(size: (u32, u32), seed: u32, count: u32) -> Video {
        video(size, seed, count, &[0], |_, slice, _, _| slice)
    }

    /// A DPB entry's first word: surface `index`, both fields used for
    /// reference.
    fn reference(index: u32) -> u32 {
        index | 3 << 12
    }

    impl Bench {
        fn new() -> Self {
            let ram = Arc::new(GuestRam::new(RAM_BASE, 0xC0_0000).unwrap());
            let mc = Arc::new(Mc::new(DramSize::Gb4));
            mc.write(0, 0x1c, 4, 1).unwrap();
            mc.write(0, 0x20, 4, 0xe008_0000).unwrap();
            mc.write(0, SMMU_NVDEC_ASID, 4, 0x8000_0001).unwrap();
            for (at, section) in [(0, 0xc008_0400u32), (4, 0xc008_0800)] {
                ram.write(RAM_BASE + at, &section.to_le_bytes()).unwrap();
            }
            let notes: Arc<Notes> = Arc::default();
            let memory = DeviceMemory::new(&mc, &ram, SMMU_NVDEC_ASID);
            let nvdec = Nvdec::new(memory, Arc::default(), Arc::clone(&notes));
            nvdec.state.lock().unwrap().started = true;
            Bench {
                ram,
                mc,
                notes,
                nvdec,
            }
        }

        /// Unmaps the device addresses of section `index`.
        fn unmap(&self, index: u64) {
            self.ram.write(RAM_BASE + 4 * index, &[0; 4]).unwrap();
            // MC_SMMU_TLB_FLUSH, all of it.
            self.mc.write(0, 0x30, 4, 0).unwrap();
        }

        /// Submits picture `number` of `video` as `client` does, to its
        /// surface `index`, with the DPB entries `dpb`.
        fn submit(
            &self,
            client: Client,
            video: &Video,
            number: usize,
            index: u32,
            dpb: &[u32],
        ) -> Option<()> {
            let mut bitstream = Vec::new();
            for slice in &video.pictures[number].0 {
                bitstream.extend([0, 0, 1]);
                bitstream.extend(slice);
            }
            bitstream.extend([0, 0, 1, 0x0b, 0, 0, 0, 0, 0, 0, 1, 0x0b, 0, 0, 0, 0]);
            self.ram.write(WINDOW + BITSTREAM, &bitstream).unwrap();
            let (sps, pps) = (&video.sps, &video.pps);
            let mut setup = [0; h264::PICTURE_INFO_SIZE];
            let mut word = |at: usize, value: u32| {
                setup[at..at + 4].copy_from_slice(&value.to_le_bytes());
            };
            word(0x48, bitstream.len() as u32);
            word(0x4c, video.pictures[number].0.len() as u32);
            word(0x58, sps.log2_max_poc_lsb.saturating_sub(4));
            word(0x60, sps.frame_mbs_only.into());
            word(0x64, video.width / 16);
            word(0x68, video.height / 16);
            word(0x70, pps.cabac.into());
            word(0x74, pps.bottom_field_pic_order_present.into());
            word(0x78, pps.num_ref_idx_default[0] - 1);
            word(0x7c, pps.num_ref_idx_default[1] - 1);
            word(0x80, pps.deblocking_filter_control_present.into());
            word(0x84, pps.redundant_pic_cnt_present.into());
            word(0x88, pps.transform_8x8_mode.into());
            word(0x8c, video.width);
            word(0x90, video.width);
            let signed = |value: i32, bits: u32| value as u32 & ((1 << bits) - 1);
            // Direct 8x8 inference, a reference picture, 4:2:0.
            word(
                0xb0,
                1 << 1
                    | u32::from(pps.weighted_pred) << 2
                    | u32::from(pps.constrained_intra_pred) << 3
                    | 1 << 4
                    | (sps.log2_max_frame_num - 4) << 8
                    | 1 << 12
                    | sps.poc_type << 14
                    | signed(pps.pic_init_qp - 26, 6) << 16
                    | signed(pps.chroma_qp_index_offset[0], 5) << 22
                    | signed(pps.chroma_qp_index_offset[1], 5) << 27,
            );
            word(0xb4, pps.weighted_bipred_idc | index << 2);
            for (entry, value) in dpb.iter().enumerate() {
                word(0xc0 + 16 * entry, *value);
            }
            setup[0x1c0..0x2a0].fill(16);
            self.ram.write(WINDOW + SETUP, &setup).unwrap();
            let mut methods = vec![
                (0x200, CODEC_H264),
                (0x400, 0x53),
                (0x404, (SETUP >> 8) as u32),
                (0x408, (BITSTREAM >> 8) as u32),
                (0x414, client.coloc),
            ];
            for index in 0..method::PICTURES {
                let luma = surface(client, index);
                let chroma = luma + u64::from(video.width * video.height);
                methods.push((0x430 + 4 * index, (luma >> 8) as u32));
                methods.push((0x474 + 4 * index, (chroma >> 8) as u32));
            }
            methods.push((0x300, 0x100));
            for (method, value) in methods {
                self.nvdec.thi_write(THI_METHOD_OFFSET, method / 4).unwrap();
                self.nvdec.thi_write(THI_METHOD_DATA, value)?;
            }
            Some(())
        }

        /// [`submit`](Self::submit), and the surface then holds what the
        /// video's own decode shows.
        fn decode(&self, client: Client, video: &Video, number: usize, index: u32, dpb: &[u32]) {
            let done = self.submit(client, video, number, index, dpb);
            assert_eq!(self.notes.take(), Vec::<String>::new(), "picture {number}");
            assert_eq!(done, Some(()));
            let (_, frame) = &video.pictures[number];
            let luma = surface(client, index);
            for (address, rows, plane) in [
                (luma, video.height, &frame.luma),
                (
                    luma + u64::from(video.width * video.height),
                    video.height / 2,
                    &frame.chroma,
                ),
            ] {
                let block = BlockLinear {
                    block_height_log2: 1,
                    block_depth_log2: 0,
                };
                let layout = BlockLinearSurface::new(video.width, rows, block);
                let mut image = vec![0; layout.size(1) as usize];
                self.ram.read(WINDOW + address, &mut image).unwrap();
                let wrong = (0..video.width * rows)
                    .filter(|i| {
                        let at = layout.offset(i % video.width, i / video.width, 0);
                        image[at as usize] != plane[*i as usize]
                    })
                    .count();
                assert_eq!(wrong, 0, "samples of picture {number} differ");
            }
        }

        /// Decodes picture `number` to the client's four surfaces in turn,
        /// from the picture before unless it is an IDR picture.
        fn play(&self, client: Client, video: &Video, number: usize) {
            let index = number as u32 % 4;
            let before = [reference((index + 3) % 4)];
            let idr = video.pictures[number].0[0][0] & 0x1F == h264::IDR_SLICE;
            let dpb = if idr { &[][..] } else { &before };
            self.decode(client, video, number, index, dpb);
        }
    }

    /// Two decoders taking turns: each picture is the one its own video's
    /// uninterrupted decode shows, whatever the other decoded in between.
    fn interleave(size: (u32, u32), other_size: (u32, u32)) {
        let bench = Bench::new();
        let (one, other) = (plain_video(size, 0, 12), plain_video(other_size, 1, 10));
        bench.play(ONE, &one, 0);
        bench.play(ONE, &one, 1);
        for number in 0..10 {
            bench.play(OTHER, &other, number);
            bench.play(ONE, &one, number + 2);
        }
    }

    #[test]
    fn interleaved_videos_of_one_size_decode_from_their_own_references() {
        interleave((320, 192), (320, 192));
    }

    #[test]
    fn interleaved_videos_of_two_sizes_decode_from_their_own_references() {
        interleave((320, 192), (256, 128));
    }

    #[test]
    fn interleaved_videos_go_on_after_a_snapshot() {
        let (one, other) = (plain_video((320, 192), 0, 6), plain_video((320, 192), 1, 6));
        let mut bench = Bench::new();
        for number in 0..6 {
            bench.play(ONE, &one, number);
            bench.play(OTHER, &other, number);
            let saved = bench.nvdec.save().unwrap();
            bench = Bench::new();
            bench.nvdec.restore(&saved).unwrap();
        }
    }

    /// Two decoders on one set of surfaces: one starts in a surface the
    /// other has given back, and the other goes on from those it holds,
    /// whether or not their co-located data buffers tell them apart.
    #[test]
    fn a_surface_passed_to_another_decoder_ends_neither_stream() {
        let (one, other) = (plain_video((320, 192), 0, 6), plain_video((320, 192), 1, 3));
        for coloc in [OTHER.coloc, ONE.coloc] {
            let bench = Bench::new();
            let sharing = Client { coloc, ..ONE };
            bench.decode(ONE, &one, 0, 0, &[]);
            bench.decode(ONE, &one, 1, 1, &[reference(0)]);
            bench.decode(ONE, &one, 2, 2, &[reference(1)]);
            bench.decode(sharing, &other, 0, 0, &[]);
            bench.decode(ONE, &one, 3, 3, &[reference(2)]);
            bench.decode(sharing, &other, 1, 1, &[reference(0)]);
            bench.decode(ONE, &one, 4, 4, &[reference(3)]);
            bench.decode(sharing, &other, 2, 2, &[reference(1)]);
            bench.decode(ONE, &one, 5, 0, &[reference(4)]);
        }
    }

    #[test]
    fn a_picture_whose_references_no_stream_holds_is_refused() {
        let video = plain_video((320, 192), 0, 3);
        let bench = Bench::new();
        bench.play(OTHER, &video, 0);
        bench.play(ONE, &video, 0);
        bench.play(ONE, &video, 1);
        for (dpb, reason) in [
            // A surface nothing was decoded to, alone or with a good one.
            (&[reference(3)][..], "not a picture of an H.264 stream"),
            (
                &[reference(1), reference(3)],
                "not a picture of an H.264 stream",
            ),
            // Surface 8 is the other decoder's.
            (&[reference(1), reference(8)], "of two H.264 streams"),
            (&[reference(17)], "picture index 17"),
            (&[], "names no reference"),
        ] {
            assert_eq!(bench.submit(ONE, &video, 2, 2, dpb), None, "{dpb:x?}");
            let notes = bench.notes.take();
            assert!(notes[0].contains(reason), "{notes:?}");
        }
        // An entry not used for reference and one of a frame that does not
        // exist name no picture.
        let dpb = [3, reference(1), reference(3) | 1 << 15];
        bench.decode(ONE, &video, 2, 2, &dpb);
    }

    /// A picture that names no reference needs nothing decoded before it,
    /// IDR picture or not, and the pictures after it start from it.
    #[test]
    fn an_intra_picture_without_references_starts_a_stream() {
        let video = video((320, 192), 0, 7, &[0, 3], |index, slice, sps, pps| {
            let driver = sent::Driver {
                sps: *sps,
                pps: *pps,
                pps_id: 0,
                idr: index == 0,
                reference: true,
                frame_num: index,
                poc_lsb: 2 * index,
                delta_poc_bottom: 0,
                idr_pic_id: 0,
            };
            sent::rewrite(&slice, sps, pps, &driver).unwrap().nal_unit
        });
        assert_eq!(video.pictures[3].0[0][0] & 0x1F, 1);
        let bench = Bench::new();
        bench.decode(ONE, &video, 3, 3, &[]);
        for number in 4..7 {
            bench.play(ONE, &video, number);
        }
    }

    /// The streams kept, and how many of them have a host decoder.
    fn kept(bench: &Bench) -> (usize, usize) {
        let state = bench.nvdec.state.lock().unwrap();
        let decoders = state.streams.iter().filter(|s| s.decoder.is_some());
        (state.streams.len(), decoders.count())
    }

    /// One video with several IDR pictures has one host decoder at a time,
    /// and what came before an IDR picture is dropped once the four
    /// surfaces have been round.
    #[test]
    fn a_new_idr_picture_replaces_the_stream_before_it() {
        let video = video((320, 192), 0, 15, &[0, 5, 10], |_, slice, _, _| slice);
        let bench = Bench::new();
        for number in 0..15 {
            bench.play(ONE, &video, number);
            let before = number >= 5 && number % 5 < 3;
            assert_eq!(kept(&bench), (1 + usize::from(before), 1), "{number}");
        }
    }

    /// A stream whose decoder was closed is dropped once its surfaces are
    /// decoded over, by pictures of another size at other addresses too,
    /// or are found unmapped; one that only pauses is kept.
    #[test]
    fn the_stream_of_a_closed_decoder_is_dropped() {
        let (one, other) = (plain_video((320, 192), 0, 8), plain_video((256, 128), 1, 4));
        let bench = Bench::new();
        for number in 0..4 {
            bench.play(ONE, &one, number);
        }
        let reopened = Client {
            surfaces: ONE.surfaces + 0x8000,
            coloc: 0xa00,
        };
        for number in 0..4 {
            assert_eq!(kept(&bench).0, 1 + usize::from(number > 0));
            bench.play(reopened, &other, number);
        }
        assert_eq!(kept(&bench), (1, 1));

        let far = Client {
            surfaces: 0x40_0000,
            coloc: 0xb00,
        };
        bench.play(far, &one, 0);
        bench.play(far, &one, 1);
        bench.play(OTHER, &other, 0);
        assert_eq!(kept(&bench), (3, 3));
        bench.play(far, &one, 2);
        bench.unmap(1);
        bench.play(OTHER, &other, 0);
        assert_eq!(kept(&bench), (2, 2));
    }
}
