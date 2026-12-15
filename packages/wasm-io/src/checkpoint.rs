//! Little-endian versioned binary checkpoint codec (`VMDCHK01`) matching ARCHITECTURE.md Section 5.1.
//!
//! Fixed 256-byte header layout (little-endian):
//!   0..8     magic            [u8; 8] = b"VMDCHK01"
//!   8..12    version          u32 = 1
//!   12..16   flags            u32 (SimUniforms.flags + checkpoint flags)
//!   16..20   n_atoms          u32
//!   20..24   virial_hist_len  u32
//!   24..32   step             u64
//!   32..40   rebuild_count    u64
//!   40..48   prng_seed        u64 (lo in low 32 bits, hi in high 32 bits)
//!   48..56   prng_step        u64
//!   56..92   h_col_hi         [u32; 9]  (f32 IEEE-754 bits: col0.xyz, col1.xyz, col2.xyz)
//!   92..128  h_col_lo         [u32; 9]
//!   128..164 href_col_hi      [u32; 9]  (box_ref at last neighbor-list rebuild)
//!   164..200 href_col_lo      [u32; 9]
//!   200..216 thermo_baro      [u32; 4]  (f32 bits: vel_scale, iso_box_scale, inv_box_scale, reserved)
//!   216..224 payload_bytes    u64
//!   224..256 sha256           [u8; 32]  (SHA-256 over header[0..224] || payload)
//!
//! Payload layout (little-endian, zero adapter-specific state):
//!   - pos_hi_xyz:       3 * N u32 (f32 bits)
//!   - pos_lo_xyz:       3 * N u32 (f32 bits)
//!   - vel_hi_xyz:       3 * N u32 (f32 bits)
//!   - vel_lo_xyz:       3 * N u32 (f32 bits)
//!   - img_xyz:          3 * N i32
//!   - r_ref_hi_xyz:     3 * N u32 (f32 bits)
//!   - r_ref_lo_xyz:     3 * N u32 (f32 bits)
//!   - pr_vh_bits:       12 u32    (Parrinello-Rahman box velocity vh0/vh1/vh2 hi/lo f32 bits)
//!   - hinv_bits:        13 u32    (H^-1 [i00,i01,i02,i11,i12,i22] hi/lo + ws_r2_bound f32 bits)
//!   - virial_hist_len:  u32       (matches header virial_hist_len)
//!   - virial_history:   virial_hist_len * 64 bytes ({ step: u64, pressure_bar: f64, virial: [f64; 6] })

use serde::{Deserialize, Serialize};

use crate::sha256::{ct_eq_32, sha256_hex, Sha256};

pub const VMDCHK_MAGIC: &[u8; 8] = b"VMDCHK01";
pub const VMDCHK_VERSION: u32 = 1;
pub const VMDCHK_HEADER_BYTES: usize = 256;
pub const VMDCHK_MAX_VIRIAL_HIST: usize = 1024;
const TRAILER_FIXED_BYTES: usize = (12 + 13 + 1) * 4; // 104 bytes
const VIRIAL_ENTRY_BYTES: usize = 8 + 8 + 6 * 8; // 64 bytes

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VirialHistoryEntry {
    pub step: u64,
    pub pressure_bar: f64,
    pub virial_kj_mol: [f64; 6],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointHeader {
    pub version: u32,
    pub flags: u32,
    pub n_atoms: u32,
    pub step: u64,
    pub rebuild_count: u64,
    pub prng_seed: u64,
    pub prng_step: u64,
    /// Exact IEEE-754 f32 bit patterns for H columns [a.xyz, b.xyz, c.xyz] (hi)
    pub h_col_hi_bits: [u32; 9],
    /// Exact IEEE-754 f32 bit patterns for H columns [a.xyz, b.xyz, c.xyz] (lo)
    pub h_col_lo_bits: [u32; 9],
    /// Exact IEEE-754 f32 bit patterns for H_ref columns [a.xyz, b.xyz, c.xyz] (hi)
    pub href_col_hi_bits: [u32; 9],
    /// Exact IEEE-754 f32 bit patterns for H_ref columns [a.xyz, b.xyz, c.xyz] (lo)
    pub href_col_lo_bits: [u32; 9],
    /// Exact IEEE-754 f32 bit patterns for sim_state.thermo_baro
    pub thermo_baro_bits: [u32; 4],
}

#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointState {
    pub header: CheckpointHeader,
    pub pos_hi_u32: Vec<u32>,
    pub pos_lo_u32: Vec<u32>,
    pub vel_hi_u32: Vec<u32>,
    pub vel_lo_u32: Vec<u32>,
    pub img_i32: Vec<i32>,
    pub r_ref_hi_u32: Vec<u32>,
    pub r_ref_lo_u32: Vec<u32>,
    pub pr_vh_bits: [u32; 12],
    pub hinv_bits: [u32; 13],
    pub virial_history: Vec<VirialHistoryEntry>,
    pub sha256: [u8; 32],
}

impl CheckpointState {
    pub fn sha256_hex(&self) -> String {
        sha256_hex(&self.sha256)
    }
}

fn push_u32_le(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_i32_le(buf: &mut Vec<u8>, v: i32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64_le(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f64_le(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn read_u32_le(bytes: &[u8], off: &mut usize) -> Result<u32, String> {
    if *off + 4 > bytes.len() {
        return Err(format!("Unexpected EOF reading u32 at offset {}", *off));
    }
    let v = u32::from_le_bytes([
        bytes[*off],
        bytes[*off + 1],
        bytes[*off + 2],
        bytes[*off + 3],
    ]);
    *off += 4;
    Ok(v)
}

fn read_i32_le(bytes: &[u8], off: &mut usize) -> Result<i32, String> {
    read_u32_le(bytes, off).map(|u| u as i32)
}

fn read_u64_le(bytes: &[u8], off: &mut usize) -> Result<u64, String> {
    if *off + 8 > bytes.len() {
        return Err(format!("Unexpected EOF reading u64 at offset {}", *off));
    }
    let v = u64::from_le_bytes([
        bytes[*off],
        bytes[*off + 1],
        bytes[*off + 2],
        bytes[*off + 3],
        bytes[*off + 4],
        bytes[*off + 5],
        bytes[*off + 6],
        bytes[*off + 7],
    ]);
    *off += 8;
    Ok(v)
}

fn read_f64_le(bytes: &[u8], off: &mut usize) -> Result<f64, String> {
    read_u64_le(bytes, off).map(f64::from_bits)
}

/// Encodes a deterministic little-endian `VMDCHK01` binary checkpoint with embedded SHA-256 digest.
#[allow(clippy::too_many_arguments)]
pub fn encode_checkpoint(
    header: &CheckpointHeader,
    pos_hi_u32: &[u32],
    pos_lo_u32: &[u32],
    vel_hi_u32: &[u32],
    vel_lo_u32: &[u32],
    img_i32: &[i32],
    r_ref_hi_u32: &[u32],
    r_ref_lo_u32: &[u32],
    pr_vh_bits: &[u32; 12],
    hinv_bits: &[u32; 13],
    virial_history: &[VirialHistoryEntry],
) -> Result<(Vec<u8>, [u8; 32]), String> {
    if header.version != VMDCHK_VERSION {
        return Err(format!(
            "Unsupported checkpoint version {} (expected {})",
            header.version, VMDCHK_VERSION
        ));
    }
    let n = header.n_atoms as usize;
    if n == 0 || n > 10_000_000 {
        return Err(format!("Invalid n_atoms={} in checkpoint header", n));
    }
    let expected_vec_len = n * 3;
    for (name, len) in [
        ("pos_hi_u32", pos_hi_u32.len()),
        ("pos_lo_u32", pos_lo_u32.len()),
        ("vel_hi_u32", vel_hi_u32.len()),
        ("vel_lo_u32", vel_lo_u32.len()),
        ("img_i32", img_i32.len()),
        ("r_ref_hi_u32", r_ref_hi_u32.len()),
        ("r_ref_lo_u32", r_ref_lo_u32.len()),
    ] {
        if len != expected_vec_len {
            return Err(format!(
                "Checkpoint array `{name}` length mismatch: got {len}, expected {expected_vec_len}"
            ));
        }
    }
    if virial_history.len() > VMDCHK_MAX_VIRIAL_HIST {
        return Err(format!(
            "Virial history length {} exceeds max {}",
            virial_history.len(),
            VMDCHK_MAX_VIRIAL_HIST
        ));
    }

    let atom_payload_bytes = n
        .checked_mul(84)
        .ok_or_else(|| "Checkpoint atom payload size overflow".to_string())?;
    let hist_bytes = virial_history.len() * VIRIAL_ENTRY_BYTES;
    let payload_bytes = atom_payload_bytes + TRAILER_FIXED_BYTES + hist_bytes;
    let total_bytes = VMDCHK_HEADER_BYTES + payload_bytes;

    let mut out = Vec::with_capacity(total_bytes);

    // Fixed 256-byte header (first 224 bytes before sha256)
    out.extend_from_slice(VMDCHK_MAGIC);
    push_u32_le(&mut out, VMDCHK_VERSION);
    push_u32_le(&mut out, header.flags);
    push_u32_le(&mut out, header.n_atoms);
    push_u32_le(&mut out, virial_history.len() as u32);
    push_u64_le(&mut out, header.step);
    push_u64_le(&mut out, header.rebuild_count);
    push_u64_le(&mut out, header.prng_seed);
    push_u64_le(&mut out, header.prng_step);
    for &w in &header.h_col_hi_bits {
        push_u32_le(&mut out, w);
    }
    for &w in &header.h_col_lo_bits {
        push_u32_le(&mut out, w);
    }
    for &w in &header.href_col_hi_bits {
        push_u32_le(&mut out, w);
    }
    for &w in &header.href_col_lo_bits {
        push_u32_le(&mut out, w);
    }
    for &w in &header.thermo_baro_bits {
        push_u32_le(&mut out, w);
    }
    push_u64_le(&mut out, payload_bytes as u64);
    debug_assert_eq!(out.len(), 224);

    // Reserve 32 bytes for SHA-256 digest
    out.extend_from_slice(&[0u8; 32]);
    debug_assert_eq!(out.len(), VMDCHK_HEADER_BYTES);

    // Payload arrays (strict little-endian IEEE-754 bit patterns & i32 images)
    for &w in pos_hi_u32 {
        push_u32_le(&mut out, w);
    }
    for &w in pos_lo_u32 {
        push_u32_le(&mut out, w);
    }
    for &w in vel_hi_u32 {
        push_u32_le(&mut out, w);
    }
    for &w in vel_lo_u32 {
        push_u32_le(&mut out, w);
    }
    for &v in img_i32 {
        push_i32_le(&mut out, v);
    }
    for &w in r_ref_hi_u32 {
        push_u32_le(&mut out, w);
    }
    for &w in r_ref_lo_u32 {
        push_u32_le(&mut out, w);
    }
    for &w in pr_vh_bits {
        push_u32_le(&mut out, w);
    }
    for &w in hinv_bits {
        push_u32_le(&mut out, w);
    }
    push_u32_le(&mut out, virial_history.len() as u32);
    for entry in virial_history {
        push_u64_le(&mut out, entry.step);
        push_f64_le(&mut out, entry.pressure_bar);
        for &w in &entry.virial_kj_mol {
            push_f64_le(&mut out, w);
        }
    }
    debug_assert_eq!(out.len(), total_bytes);

    // Compute SHA-256 over header[0..224] || payload[256..]
    let mut hasher = Sha256::new();
    hasher.update(&out[0..224]);
    hasher.update(&out[VMDCHK_HEADER_BYTES..]);
    let digest = hasher.finalize();
    out[224..256].copy_from_slice(&digest);

    Ok((out, digest))
}

/// Decodes and strictly SHA-256 verifies a `VMDCHK01` binary checkpoint prior to GPU upload.
pub fn decode_checkpoint(bytes: &[u8]) -> Result<CheckpointState, String> {
    if bytes.len() < VMDCHK_HEADER_BYTES {
        return Err(format!(
            "Truncated VMDCHK01 checkpoint: got {} bytes, minimum header is {} bytes",
            bytes.len(),
            VMDCHK_HEADER_BYTES
        ));
    }
    if &bytes[0..8] != VMDCHK_MAGIC {
        return Err("Invalid VMDCHK01 magic bytes".to_string());
    }

    let mut off = 8usize;
    let version = read_u32_le(bytes, &mut off)?;
    if version != VMDCHK_VERSION {
        return Err(format!(
            "Unsupported VMDCHK01 version {version} (expected {VMDCHK_VERSION})"
        ));
    }
    let flags = read_u32_le(bytes, &mut off)?;
    let n_atoms = read_u32_le(bytes, &mut off)?;
    let hdr_hist_len = read_u32_le(bytes, &mut off)? as usize;
    let step = read_u64_le(bytes, &mut off)?;
    let rebuild_count = read_u64_le(bytes, &mut off)?;
    let prng_seed = read_u64_le(bytes, &mut off)?;
    let prng_step = read_u64_le(bytes, &mut off)?;

    let mut h_col_hi_bits = [0u32; 9];
    let mut h_col_lo_bits = [0u32; 9];
    let mut href_col_hi_bits = [0u32; 9];
    let mut href_col_lo_bits = [0u32; 9];
    let mut thermo_baro_bits = [0u32; 4];

    for slot in &mut h_col_hi_bits {
        *slot = read_u32_le(bytes, &mut off)?;
    }
    for slot in &mut h_col_lo_bits {
        *slot = read_u32_le(bytes, &mut off)?;
    }
    for slot in &mut href_col_hi_bits {
        *slot = read_u32_le(bytes, &mut off)?;
    }
    for slot in &mut href_col_lo_bits {
        *slot = read_u32_le(bytes, &mut off)?;
    }
    for slot in &mut thermo_baro_bits {
        *slot = read_u32_le(bytes, &mut off)?;
    }
    let payload_bytes = read_u64_le(bytes, &mut off)? as usize;
    debug_assert_eq!(off, 224);

    let mut stored_sha = [0u8; 32];
    stored_sha.copy_from_slice(&bytes[224..256]);
    off = VMDCHK_HEADER_BYTES;

    let remaining = bytes.len() - VMDCHK_HEADER_BYTES;
    if remaining != payload_bytes {
        return Err(format!(
            "VMDCHK01 payload size mismatch: header declares {payload_bytes} B, buffer has {remaining} B"
        ));
    }

    // Verify SHA-256 BEFORE unpacking any arrays or allowing GPU upload!
    let mut hasher = Sha256::new();
    hasher.update(&bytes[0..224]);
    hasher.update(&bytes[VMDCHK_HEADER_BYTES..]);
    let computed_sha = hasher.finalize();
    if !ct_eq_32(&stored_sha, &computed_sha) {
        return Err(format!(
            "VMDCHK01 SHA-256 integrity verification FAILED (header={}, computed={})",
            sha256_hex(&stored_sha),
            sha256_hex(&computed_sha)
        ));
    }

    let n = n_atoms as usize;
    if n == 0 || n > 10_000_000 {
        return Err(format!("Invalid n_atoms={n} in VMDCHK01 checkpoint"));
    }
    if hdr_hist_len > VMDCHK_MAX_VIRIAL_HIST {
        return Err(format!("Invalid virial history length {hdr_hist_len}"));
    }

    let expected_payload = n
        .checked_mul(84)
        .and_then(|v| v.checked_add(TRAILER_FIXED_BYTES))
        .and_then(|v| v.checked_add(hdr_hist_len * VIRIAL_ENTRY_BYTES))
        .ok_or_else(|| "Checkpoint size calculation overflow".to_string())?;
    if payload_bytes != expected_payload {
        return Err(format!(
            "VMDCHK01 payload layout mismatch: got {payload_bytes} B, expected {expected_payload} B for n_atoms={n}, hist={hdr_hist_len}"
        ));
    }

    let vec_len = n * 3;
    let read_u32_vec = |off_ref: &mut usize| -> Result<Vec<u32>, String> {
        let mut v = Vec::with_capacity(vec_len);
        for _ in 0..vec_len {
            v.push(read_u32_le(bytes, off_ref)?);
        }
        Ok(v)
    };

    let pos_hi_u32 = read_u32_vec(&mut off)?;
    let pos_lo_u32 = read_u32_vec(&mut off)?;
    let vel_hi_u32 = read_u32_vec(&mut off)?;
    let vel_lo_u32 = read_u32_vec(&mut off)?;
    let mut img_i32 = Vec::with_capacity(vec_len);
    for _ in 0..vec_len {
        img_i32.push(read_i32_le(bytes, &mut off)?);
    }
    let r_ref_hi_u32 = read_u32_vec(&mut off)?;
    let r_ref_lo_u32 = read_u32_vec(&mut off)?;

    let mut pr_vh_bits = [0u32; 12];
    for slot in &mut pr_vh_bits {
        *slot = read_u32_le(bytes, &mut off)?;
    }
    let mut hinv_bits = [0u32; 13];
    for slot in &mut hinv_bits {
        *slot = read_u32_le(bytes, &mut off)?;
    }
    let trailer_hist_len = read_u32_le(bytes, &mut off)? as usize;
    if trailer_hist_len != hdr_hist_len {
        return Err(format!(
            "VMDCHK01 virial history count mismatch: header={hdr_hist_len}, trailer={trailer_hist_len}"
        ));
    }
    let mut virial_history = Vec::with_capacity(trailer_hist_len);
    for _ in 0..trailer_hist_len {
        let h_step = read_u64_le(bytes, &mut off)?;
        let pressure_bar = read_f64_le(bytes, &mut off)?;
        let mut vir = [0.0f64; 6];
        for slot in &mut vir {
            *slot = read_f64_le(bytes, &mut off)?;
        }
        virial_history.push(VirialHistoryEntry {
            step: h_step,
            pressure_bar,
            virial_kj_mol: vir,
        });
    }
    debug_assert_eq!(off, bytes.len());

    Ok(CheckpointState {
        header: CheckpointHeader {
            version,
            flags,
            n_atoms,
            step,
            rebuild_count,
            prng_seed,
            prng_step,
            h_col_hi_bits,
            h_col_lo_bits,
            href_col_hi_bits,
            href_col_lo_bits,
            thermo_baro_bits,
        },
        pos_hi_u32,
        pos_lo_u32,
        vel_hi_u32,
        vel_lo_u32,
        img_i32,
        r_ref_hi_u32,
        r_ref_lo_u32,
        pr_vh_bits,
        hinv_bits,
        virial_history,
        sha256: computed_sha,
    })
}
