//! Fixed-index quantized trajectory chunk codec (`VMDTRJ01`) matching ARCHITECTURE.md Section 5.2.
//!
//! Designed specifically for HTTP `Range` scrubbing over Cloudflare Worker -> Backblaze B2:
//!   1. `Range: bytes=0-63` fetches the 64-byte chunk header.
//!   2. `Range: bytes=64-<64 + 32*frame_count - 1>` fetches the fixed-stride frame index table.
//!   3. `Range: bytes=<byte_offset>-<byte_offset + byte_length - 1>` fetches ANY single frame
//!      independently and decodes its box matrix `H` (9 x f32), periodic image flags, and
//!      `.xtc`-inspired fixed-precision quantized coordinates (default `0.001 nm`).
//!
//! Chunk Header (64 bytes, little-endian):
//!   0..8    magic         [u8; 8] = b"VMDTRJ01"
//!   8..12   version       u32 = 1
//!   12..16  flags         u32 (bit 0 = HAS_IMAGE_FLAGS, bit 1 = DELTA_ZIGZAG_VARINT)
//!   16..20  n_atoms       u32
//!   20..24  frame_count   u32
//!   24..28  precision_nm  f32 (default 0.001 nm)
//!   28..32  index_stride  u32 = 32
//!   32..40  index_offset  u64 = 64
//!   40..48  start_step    u64
//!   48..56  end_step      u64
//!   56..64  chunk_bytes   u64
//!
//! Frame Index Entry (32 bytes each, fixed stride):
//!   0..8    step          u64
//!   8..16   time_ps       f64
//!   16..24  byte_offset   u64
//!   24..28  byte_length   u32
//!   28..32  frame_crc32   u32
//!
//! Frame Record (at `byte_offset`, `byte_length` bytes):
//!   0..8    step          u64
//!   8..16   time_ps       f64
//!   16..52  box_h_9       [f32; 9]  (column-major H = [a.xyz, b.xyz, c.xyz] in nm)
//!   52..64  min_q         [i32; 3]  (quantization origin on grid)
//!   64..68  coord_len     u32       (byte length of delta-ZigZag-varint quantized coords)
//!   68..72  img_len       u32       (byte length of delta-ZigZag-varint periodic image flags)
//!   72..    coord_stream  [u8; coord_len]
//!   ..      img_stream    [u8; img_len]

use serde::{Deserialize, Serialize};

use crate::sha256::crc32_ieee;

pub const VMDTRJ_MAGIC: &[u8; 8] = b"VMDTRJ01";
pub const VMDTRJ_VERSION: u32 = 1;
pub const VMDTRJ_HEADER_BYTES: usize = 64;
pub const VMDTRJ_INDEX_STRIDE: usize = 32;
pub const VMDTRJ_FRAME_HEADER_BYTES: usize = 72;
pub const VMDTRJ_FLAG_HAS_IMAGE_FLAGS: u32 = 1 << 0;
pub const VMDTRJ_FLAG_DELTA_ZIGZAG_VARINT: u32 = 1 << 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryChunkHeader {
    pub version: u32,
    pub flags: u32,
    pub n_atoms: u32,
    pub frame_count: u32,
    pub precision_nm: f32,
    pub index_stride: u32,
    pub index_offset: u64,
    pub start_step: u64,
    pub end_step: u64,
    pub chunk_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryFrameIndexEntry {
    pub step: u64,
    pub time_ps: f64,
    pub byte_offset: u64,
    pub byte_length: u32,
    pub frame_crc32: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryFrameInput<'a> {
    pub step: u64,
    pub time_ps: f64,
    /// Full 3x3 column-major box matrix H = [ax, ay, az, bx, by, bz, cx, cy, cz] in nm
    pub box_h_9: [f32; 9],
    /// Interleaved [x0, y0, z0, ...] wrapped positions in nm
    pub positions_nm: &'a [f32],
    /// Interleaved [nx0, ny0, nz0, ...] periodic image flags
    pub image_flags: &'a [i32],
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedTrajectoryFrame {
    pub step: u64,
    pub time_ps: f64,
    pub box_h_9: [f32; 9],
    pub positions_nm: Vec<f32>,
    pub image_flags: Vec<i32>,
}

impl DecodedTrajectoryFrame {
    /// Computes unwrapped Cartesian coordinates `r_unwrapped = r_wrapped + H * img` using column-major `box_h_9`.
    pub fn unwrapped_positions_nm(&self) -> Vec<f64> {
        let n = self.positions_nm.len() / 3;
        let h = &self.box_h_9;
        let mut out = Vec::with_capacity(n * 3);
        for i in 0..n {
            let x = self.positions_nm[i * 3] as f64;
            let y = self.positions_nm[i * 3 + 1] as f64;
            let z = self.positions_nm[i * 3 + 2] as f64;
            let ix = self.image_flags[i * 3] as f64;
            let iy = self.image_flags[i * 3 + 1] as f64;
            let iz = self.image_flags[i * 3 + 2] as f64;
            // Column vectors: a = h[0..3], b = h[3..6], c = h[6..9]
            let ux = x + ix * (h[0] as f64) + iy * (h[3] as f64) + iz * (h[6] as f64);
            let uy = y + ix * (h[1] as f64) + iy * (h[4] as f64) + iz * (h[7] as f64);
            let uz = z + ix * (h[2] as f64) + iy * (h[5] as f64) + iz * (h[8] as f64);
            out.push(ux);
            out.push(uy);
            out.push(uz);
        }
        out
    }
}

#[inline]
fn zigzag_encode(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
fn zigzag_decode(u: u64) -> i64 {
    ((u >> 1) as i64) ^ (-((u & 1) as i64))
}

fn write_uleb128(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn read_uleb128(data: &[u8], off: &mut usize) -> Result<u64, String> {
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    loop {
        if *off >= data.len() {
            return Err("Unexpected EOF decoding varint in VMDTRJ01 frame".to_string());
        }
        let byte = data[*off];
        *off += 1;
        if shift >= 64 {
            return Err("Varint overflow in VMDTRJ01 frame".to_string());
        }
        result |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

fn encode_single_frame_record(
    frame: &TrajectoryFrameInput<'_>,
    n_atoms: usize,
    precision_nm: f32,
) -> Result<(Vec<u8>, u32), String> {
    if !(precision_nm > 0.0 && precision_nm.is_finite()) {
        return Err(format!("Invalid trajectory precision_nm={precision_nm}"));
    }
    if frame.positions_nm.len() != n_atoms * 3 {
        return Err(format!(
            "Frame positions length mismatch: got {}, expected {}",
            frame.positions_nm.len(),
            n_atoms * 3
        ));
    }
    if frame.image_flags.len() != n_atoms * 3 {
        return Err(format!(
            "Frame image_flags length mismatch: got {}, expected {}",
            frame.image_flags.len(),
            n_atoms * 3
        ));
    }

    let inv_prec = 1.0_f64 / (precision_nm as f64);
    let mut q_coords = Vec::with_capacity(n_atoms * 3);
    let mut min_q = [i32::MAX; 3];

    for i in 0..n_atoms {
        for c in 0..3 {
            let val = frame.positions_nm[i * 3 + c];
            if !val.is_finite() {
                return Err(format!("Non-finite coordinate at atom {i} axis {c}"));
            }
            let q64 = ((val as f64) * inv_prec).round();
            if q64 < (i32::MIN as f64) || q64 > (i32::MAX as f64) {
                return Err(format!(
                    "Quantized coordinate overflow at atom {i} axis {c}: {q64}"
                ));
            }
            let q = q64 as i32;
            if q < min_q[c] {
                min_q[c] = q;
            }
            q_coords.push(q);
        }
    }
    if n_atoms == 0 {
        min_q = [0, 0, 0];
    }

    // Delta + ZigZag + ULEB128 quantized coordinates
    let mut coord_stream = Vec::with_capacity(n_atoms * 6);
    let mut prev_q = [min_q[0] as i64, min_q[1] as i64, min_q[2] as i64];
    for i in 0..n_atoms {
        for c in 0..3 {
            let cur = q_coords[i * 3 + c] as i64;
            let delta = cur - prev_q[c];
            write_uleb128(&mut coord_stream, zigzag_encode(delta));
            prev_q[c] = cur;
        }
    }

    // Delta + ZigZag + ULEB128 periodic image flags
    let mut img_stream = Vec::with_capacity(n_atoms * 3);
    let mut prev_img = [0i64; 3];
    for i in 0..n_atoms {
        for c in 0..3 {
            let cur = frame.image_flags[i * 3 + c] as i64;
            let delta = cur - prev_img[c];
            write_uleb128(&mut img_stream, zigzag_encode(delta));
            prev_img[c] = cur;
        }
    }

    let mut rec = Vec::with_capacity(VMDTRJ_FRAME_HEADER_BYTES + coord_stream.len() + img_stream.len());
    rec.extend_from_slice(&frame.step.to_le_bytes());
    rec.extend_from_slice(&frame.time_ps.to_bits().to_le_bytes());
    for &h in &frame.box_h_9 {
        rec.extend_from_slice(&h.to_bits().to_le_bytes());
    }
    for &mq in &min_q {
        rec.extend_from_slice(&mq.to_le_bytes());
    }
    rec.extend_from_slice(&(coord_stream.len() as u32).to_le_bytes());
    rec.extend_from_slice(&(img_stream.len() as u32).to_le_bytes());
    debug_assert_eq!(rec.len(), VMDTRJ_FRAME_HEADER_BYTES);

    rec.extend_from_slice(&coord_stream);
    rec.extend_from_slice(&img_stream);

    let crc = crc32_ieee(&rec);
    Ok((rec, crc))
}

/// Encodes a fixed-index `VMDTRJ01` quantized trajectory chunk.
pub fn encode_trajectory_chunk(
    n_atoms: u32,
    precision_nm: f32,
    frames: &[TrajectoryFrameInput<'_>],
) -> Result<(Vec<u8>, TrajectoryChunkHeader, Vec<TrajectoryFrameIndexEntry>), String> {
    if n_atoms == 0 {
        return Err("Trajectory chunk requires n_atoms > 0".to_string());
    }
    if frames.is_empty() {
        return Err("Trajectory chunk requires at least 1 frame".to_string());
    }
    if !(precision_nm > 0.0 && precision_nm.is_finite()) {
        return Err(format!("Invalid precision_nm={precision_nm}"));
    }

    let frame_count = frames.len() as u32;
    let index_offset = VMDTRJ_HEADER_BYTES as u64;
    let index_bytes = frames.len() * VMDTRJ_INDEX_STRIDE;

    let mut encoded_frames = Vec::with_capacity(frames.len());
    let mut index_entries = Vec::with_capacity(frames.len());
    let mut cursor = (VMDTRJ_HEADER_BYTES + index_bytes) as u64;

    for f in frames {
        let (rec, crc) = encode_single_frame_record(f, n_atoms as usize, precision_nm)?;
        let len_u32 = u32::try_from(rec.len())
            .map_err(|_| "Encoded trajectory frame exceeds u32 length".to_string())?;
        index_entries.push(TrajectoryFrameIndexEntry {
            step: f.step,
            time_ps: f.time_ps,
            byte_offset: cursor,
            byte_length: len_u32,
            frame_crc32: crc,
        });
        cursor += len_u32 as u64;
        encoded_frames.push(rec);
    }

    let flags = VMDTRJ_FLAG_HAS_IMAGE_FLAGS | VMDTRJ_FLAG_DELTA_ZIGZAG_VARINT;
    let start_step = frames.first().map(|f| f.step).unwrap_or(0);
    let end_step = frames.last().map(|f| f.step).unwrap_or(0);
    let chunk_bytes = cursor;

    let header = TrajectoryChunkHeader {
        version: VMDTRJ_VERSION,
        flags,
        n_atoms,
        frame_count,
        precision_nm,
        index_stride: VMDTRJ_INDEX_STRIDE as u32,
        index_offset,
        start_step,
        end_step,
        chunk_bytes,
    };

    let mut out = Vec::with_capacity(chunk_bytes as usize);
    out.extend_from_slice(VMDTRJ_MAGIC);
    out.extend_from_slice(&header.version.to_le_bytes());
    out.extend_from_slice(&header.flags.to_le_bytes());
    out.extend_from_slice(&header.n_atoms.to_le_bytes());
    out.extend_from_slice(&header.frame_count.to_le_bytes());
    out.extend_from_slice(&header.precision_nm.to_bits().to_le_bytes());
    out.extend_from_slice(&header.index_stride.to_le_bytes());
    out.extend_from_slice(&header.index_offset.to_le_bytes());
    out.extend_from_slice(&header.start_step.to_le_bytes());
    out.extend_from_slice(&header.end_step.to_le_bytes());
    out.extend_from_slice(&header.chunk_bytes.to_le_bytes());
    debug_assert_eq!(out.len(), VMDTRJ_HEADER_BYTES);

    for e in &index_entries {
        out.extend_from_slice(&e.step.to_le_bytes());
        out.extend_from_slice(&e.time_ps.to_bits().to_le_bytes());
        out.extend_from_slice(&e.byte_offset.to_le_bytes());
        out.extend_from_slice(&e.byte_length.to_le_bytes());
        out.extend_from_slice(&e.frame_crc32.to_le_bytes());
    }
    debug_assert_eq!(out.len(), VMDTRJ_HEADER_BYTES + index_bytes);

    for rec in encoded_frames {
        out.extend_from_slice(&rec);
    }
    debug_assert_eq!(out.len() as u64, chunk_bytes);

    Ok((out, header, index_entries))
}

/// Parses the 64-byte `VMDTRJ01` chunk header (supports `Range: bytes=0-63`).
pub fn parse_trajectory_header(bytes: &[u8]) -> Result<TrajectoryChunkHeader, String> {
    if bytes.len() < VMDTRJ_HEADER_BYTES {
        return Err(format!(
            "Truncated VMDTRJ01 header: got {} bytes, need {}",
            bytes.len(),
            VMDTRJ_HEADER_BYTES
        ));
    }
    if &bytes[0..8] != VMDTRJ_MAGIC {
        return Err("Invalid VMDTRJ01 magic bytes".to_string());
    }
    let u32_at = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    let u64_at = |o: usize| {
        u64::from_le_bytes([
            bytes[o],
            bytes[o + 1],
            bytes[o + 2],
            bytes[o + 3],
            bytes[o + 4],
            bytes[o + 5],
            bytes[o + 6],
            bytes[o + 7],
        ])
    };

    let version = u32_at(8);
    if version != VMDTRJ_VERSION {
        return Err(format!(
            "Unsupported VMDTRJ01 version {version} (expected {VMDTRJ_VERSION})"
        ));
    }
    let flags = u32_at(12);
    let n_atoms = u32_at(16);
    let frame_count = u32_at(20);
    let precision_nm = f32::from_bits(u32_at(24));
    let index_stride = u32_at(28);
    let index_offset = u64_at(32);
    let start_step = u64_at(40);
    let end_step = u64_at(48);
    let chunk_bytes = u64_at(56);

    if index_stride as usize != VMDTRJ_INDEX_STRIDE {
        return Err(format!(
            "Unexpected VMDTRJ01 index_stride {index_stride} (expected {VMDTRJ_INDEX_STRIDE})"
        ));
    }
    if !(precision_nm > 0.0 && precision_nm.is_finite()) {
        return Err(format!("Invalid VMDTRJ01 precision_nm={precision_nm}"));
    }

    Ok(TrajectoryChunkHeader {
        version,
        flags,
        n_atoms,
        frame_count,
        precision_nm,
        index_stride,
        index_offset,
        start_step,
        end_step,
        chunk_bytes,
    })
}

/// Parses the fixed-stride frame index table (supports `Range: bytes=index_offset-(index_offset + 32*frame_count - 1)`).
pub fn parse_trajectory_index(
    index_bytes: &[u8],
    frame_count: u32,
) -> Result<Vec<TrajectoryFrameIndexEntry>, String> {
    let needed = (frame_count as usize) * VMDTRJ_INDEX_STRIDE;
    if index_bytes.len() < needed {
        return Err(format!(
            "Truncated VMDTRJ01 index: got {} bytes, need {} for {} frames",
            index_bytes.len(),
            needed,
            frame_count
        ));
    }
    let mut entries = Vec::with_capacity(frame_count as usize);
    for idx in 0..(frame_count as usize) {
        let base = idx * VMDTRJ_INDEX_STRIDE;
        let step = u64::from_le_bytes(index_bytes[base..base + 8].try_into().unwrap());
        let time_ps = f64::from_bits(u64::from_le_bytes(
            index_bytes[base + 8..base + 16].try_into().unwrap(),
        ));
        let byte_offset = u64::from_le_bytes(index_bytes[base + 16..base + 24].try_into().unwrap());
        let byte_length = u32::from_le_bytes(index_bytes[base + 24..base + 28].try_into().unwrap());
        let frame_crc32 = u32::from_le_bytes(index_bytes[base + 28..base + 32].try_into().unwrap());
        entries.push(TrajectoryFrameIndexEntry {
            step,
            time_ps,
            byte_offset,
            byte_length,
            frame_crc32,
        });
    }
    Ok(entries)
}

/// Decodes a single standalone `VMDTRJ01` frame record (e.g. fetched via HTTP `Range` request).
pub fn decode_trajectory_frame(
    frame_bytes: &[u8],
    n_atoms: u32,
    precision_nm: f32,
    expected_crc32: Option<u32>,
) -> Result<DecodedTrajectoryFrame, String> {
    if frame_bytes.len() < VMDTRJ_FRAME_HEADER_BYTES {
        return Err(format!(
            "Truncated VMDTRJ01 frame record: got {} bytes, minimum is {}",
            frame_bytes.len(),
            VMDTRJ_FRAME_HEADER_BYTES
        ));
    }
    if let Some(exp) = expected_crc32 {
        let actual = crc32_ieee(frame_bytes);
        if actual != exp {
            return Err(format!(
                "VMDTRJ01 frame CRC32 mismatch: expected 0x{exp:08x}, computed 0x{actual:08x}"
            ));
        }
    }

    let step = u64::from_le_bytes(frame_bytes[0..8].try_into().unwrap());
    let time_ps = f64::from_bits(u64::from_le_bytes(
        frame_bytes[8..16].try_into().unwrap(),
    ));
    let mut box_h_9 = [0.0f32; 9];
    for c in 0..9 {
        let o = 16 + c * 4;
        box_h_9[c] = f32::from_bits(u32::from_le_bytes(
            frame_bytes[o..o + 4].try_into().unwrap(),
        ));
    }
    let mut min_q = [0i32; 3];
    for c in 0..3 {
        let o = 52 + c * 4;
        min_q[c] = i32::from_le_bytes(frame_bytes[o..o + 4].try_into().unwrap());
    }
    let coord_len = u32::from_le_bytes(frame_bytes[64..68].try_into().unwrap()) as usize;
    let img_len = u32::from_le_bytes(frame_bytes[68..72].try_into().unwrap()) as usize;
    let total_needed = VMDTRJ_FRAME_HEADER_BYTES + coord_len + img_len;
    if frame_bytes.len() != total_needed {
        return Err(format!(
            "VMDTRJ01 frame length mismatch: got {}, expected {}",
            frame_bytes.len(),
            total_needed
        ));
    }

    let n = n_atoms as usize;
    let coord_slice = &frame_bytes[VMDTRJ_FRAME_HEADER_BYTES..VMDTRJ_FRAME_HEADER_BYTES + coord_len];
    let img_slice = &frame_bytes[VMDTRJ_FRAME_HEADER_BYTES + coord_len..total_needed];

    let mut positions_nm = Vec::with_capacity(n * 3);
    let mut c_off = 0usize;
    let mut prev_q = [min_q[0] as i64, min_q[1] as i64, min_q[2] as i64];
    let prec_f64 = precision_nm as f64;
    for _ in 0..n {
        for c in 0..3 {
            let delta = zigzag_decode(read_uleb128(coord_slice, &mut c_off)?);
            let cur = prev_q[c] + delta;
            prev_q[c] = cur;
            positions_nm.push(((cur as f64) * prec_f64) as f32);
        }
    }
    if c_off != coord_slice.len() {
        return Err("Trailing bytes in VMDTRJ01 coordinate stream".to_string());
    }

    let mut image_flags = Vec::with_capacity(n * 3);
    let mut i_off = 0usize;
    let mut prev_img = [0i64; 3];
    for _ in 0..n {
        for c in 0..3 {
            let delta = zigzag_decode(read_uleb128(img_slice, &mut i_off)?);
            let cur = prev_img[c] + delta;
            prev_img[c] = cur;
            image_flags.push(cur as i32);
        }
    }
    if i_off != img_slice.len() {
        return Err("Trailing bytes in VMDTRJ01 image-flag stream".to_string());
    }

    Ok(DecodedTrajectoryFrame {
        step,
        time_ps,
        box_h_9,
        positions_nm,
        image_flags,
    })
}
