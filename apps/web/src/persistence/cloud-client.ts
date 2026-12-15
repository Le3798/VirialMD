/**
 * Same-origin `/api/*` Cloud Sync & Backblaze B2/S3 Browser Client (ARCHITECTURE.md Section 5.4).
 *
 * - Authenticates via same-origin `HttpOnly; SameSite=Lax` cookies (`credentials: 'include'`).
 * - Single-part uploads (<= 100 MiB) use `aws4fetch` presigned `PUT` (`UNSIGNED-PAYLOAD`) directly to B2/S3.
 * - Large uploads (> 100 MiB, or explicit multipart) use Worker-orchestrated multipart
 *   (`create` -> direct browser `PUT` per >= 5 MiB part reading CORS-exposed `ETag` -> `complete` / `abort`).
 * - Downloads and `Range`-based trajectory scrubbing stream zero-buffered through the Worker.
 */

import {
  decodeTrajectoryFrameVmdTrj01,
  parseTrajectoryHeaderVmdTrj01,
  parseTrajectoryIndexVmdTrj01,
  type DecodedTrajectoryFrameData,
  type TrajectoryChunkHeaderJson,
  type TrajectoryFrameIndexEntryJson,
} from '@virialmd/wasm-io';

export const CHECKPOINT_MEDIA_TYPE = 'application/vnd.virialmd.checkpoint';
export const TRAJECTORY_MEDIA_TYPE = 'application/vnd.virialmd.trajectory';
export const MIN_MULTIPART_PART_BYTES = 5 * 1024 * 1024; // 5 MiB (Backblaze B2 S3 minimum)
export const MULTIPART_AUTO_THRESHOLD_BYTES = 100 * 1024 * 1024; // 100 MiB

export class CloudApiError extends Error {
  readonly status: number;
  readonly body: unknown;

  constructor(status: number, message: string, body: unknown) {
    super(message);
    this.name = 'CloudApiError';
    this.status = status;
    this.body = body;
  }
}

export interface AuthUser {
  id: string;
  email: string;
}

export interface CloudSimulation {
  id: string;
  user_id: string;
  name: string;
  engine_version: string;
  config_json: string;
  input_bundle_key: string | null;
  session_token: string | null;
  session_locked_at: number | null;
  latest_step: number;
  latest_checkpoint_key: string | null;
  status: string;
  created_at: number;
  updated_at: number;
}

export interface CloudCheckpointMeta {
  id: number;
  sim_id: string;
  step: number;
  b2_key: string;
  sha256: string;
  byte_length: number;
  created_at: number;
}

export interface CloudTrajectoryChunkMeta {
  id: number;
  sim_id: string;
  chunk_index: number;
  start_step: number;
  end_step: number;
  frame_count: number;
  b2_key: string;
  byte_length: number;
  created_at: number;
}

export interface CloudMetricSampleInput {
  step: number;
  time_ps: number;
  e_tot: number;
  e_pot: number;
  e_kin: number;
  temp_k: number;
  press_bar: number;
}

export class VirialCloudClient {
  readonly basePath: string;

  constructor(basePath = '/api') {
    this.basePath = basePath.replace(/\/+$/, '');
  }

  private async jsonFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers = new Headers(init.headers);
    if (init.body !== undefined && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }
    const res = await fetch(`${this.basePath}${path}`, {
      ...init,
      credentials: 'include',
      headers,
    });
    const text = await res.text();
    let parsed: unknown = null;
    try {
      parsed = text ? JSON.parse(text) : null;
    } catch {
      parsed = text;
    }
    if (!res.ok) {
      const msg =
        typeof parsed === 'object' && parsed !== null && 'message' in parsed
          ? String((parsed as { message: unknown }).message)
          : `HTTP ${res.status} on ${path}`;
      throw new CloudApiError(res.status, msg, parsed);
    }
    return parsed as T;
  }

  // --- Auth ---

  async register(email: string, password: string): Promise<{ user: AuthUser }> {
    return this.jsonFetch('/auth/register', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    });
  }

  async login(email: string, password: string): Promise<{ user: AuthUser }> {
    return this.jsonFetch('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    });
  }

  async logout(): Promise<{ ok: boolean }> {
    return this.jsonFetch('/auth/logout', { method: 'POST', body: '{}' });
  }

  async me(): Promise<{ user: AuthUser }> {
    return this.jsonFetch('/auth/me', { method: 'GET' });
  }

  // --- Simulations & Locking ---

  async createSimulation(params: {
    name: string;
    engineVersion?: string;
    configJson: string;
  }): Promise<{ simulation: CloudSimulation; session_token: string }> {
    return this.jsonFetch('/simulations', {
      method: 'POST',
      body: JSON.stringify({
        name: params.name,
        engine_version: params.engineVersion ?? '0.1.0',
        config_json: params.configJson,
      }),
    });
  }

  async listSimulations(): Promise<{ simulations: CloudSimulation[] }> {
    return this.jsonFetch('/simulations', { method: 'GET' });
  }

  async getSimulation(simId: string): Promise<{ simulation: CloudSimulation }> {
    return this.jsonFetch(`/simulations/${encodeURIComponent(simId)}`, { method: 'GET' });
  }

  async acquireLock(simId: string): Promise<{
    sim_id: string;
    session_token: string;
    latest_step: number;
    latest_checkpoint_key: string | null;
    locked_at: number;
  }> {
    return this.jsonFetch(`/simulations/${encodeURIComponent(simId)}/lock`, {
      method: 'POST',
      body: '{}',
    });
  }

  // --- Two-Phase Immutable Checkpointing ---

  async presignCheckpoint(params: {
    simId: string;
    sessionToken: string;
    step: number;
    byteLength: number;
    sha256: string;
    contentType?: string;
  }): Promise<{ url: string; b2_key: string; content_type: string }> {
    return this.jsonFetch(`/simulations/${encodeURIComponent(params.simId)}/checkpoints/presign`, {
      method: 'POST',
      body: JSON.stringify({
        session_token: params.sessionToken,
        step: params.step,
        byte_length: params.byteLength,
        sha256: params.sha256,
        content_type: params.contentType ?? CHECKPOINT_MEDIA_TYPE,
      }),
    });
  }

  async commitCheckpoint(params: {
    simId: string;
    sessionToken: string;
    step: number;
    b2Key: string;
    sha256: string;
    byteLength: number;
  }): Promise<{ ok: boolean; latest_step: number; b2_key: string }> {
    return this.jsonFetch(`/simulations/${encodeURIComponent(params.simId)}/checkpoints/commit`, {
      method: 'POST',
      body: JSON.stringify({
        session_token: params.sessionToken,
        step: params.step,
        b2_key: params.b2Key,
        sha256: params.sha256,
        byte_length: params.byteLength,
      }),
    });
  }

  /**
   * Executes full two-phase checkpoint upload:
   *   1. `/checkpoints/presign` (verifies lock + step > latest_step, mints `aws4fetch` UNSIGNED-PAYLOAD PUT URL)
   *   2. Direct browser-to-S3/B2 `PUT`
   *   3. `/checkpoints/commit` (atomic D1 conditional update; `409 Conflict` + orphan cleanup if lock stolen)
   */
  async uploadCheckpoint(params: {
    simId: string;
    sessionToken: string;
    step: number;
    sha256: string;
    bytes: Uint8Array;
  }): Promise<{ b2Key: string; etag: string | null; latestStep: number }> {
    const presigned = await this.presignCheckpoint({
      simId: params.simId,
      sessionToken: params.sessionToken,
      step: params.step,
      byteLength: params.bytes.byteLength,
      sha256: params.sha256,
    });

    const bodyCopy = new Uint8Array(params.bytes.byteLength);
    bodyCopy.set(params.bytes);
    const putRes = await fetch(presigned.url, {
      method: 'PUT',
      headers: {
        'Content-Type': presigned.content_type,
      },
      body: bodyCopy,
    });
    if (!putRes.ok) {
      throw new CloudApiError(putRes.status, `Direct S3/B2 PUT failed (${putRes.status})`, await putRes.text());
    }
    const etag = putRes.headers.get('ETag');

    const committed = await this.commitCheckpoint({
      simId: params.simId,
      sessionToken: params.sessionToken,
      step: params.step,
      b2Key: presigned.b2_key,
      sha256: params.sha256,
      byteLength: params.bytes.byteLength,
    });
    return { b2Key: committed.b2_key, etag, latestStep: committed.latest_step };
  }

  /** Streams a checkpoint through the Worker (`GET /api/simulations/:id/checkpoints/:step`). */
  async downloadCheckpoint(
    simId: string,
    step: number | 'latest' = 'latest',
  ): Promise<{ bytes: Uint8Array; sha256Header: string | null; etag: string | null }> {
    const res = await fetch(
      `${this.basePath}/simulations/${encodeURIComponent(simId)}/checkpoints/${step}`,
      {
        method: 'GET',
        credentials: 'include',
      },
    );
    if (!res.ok) {
      throw new CloudApiError(res.status, `Checkpoint download failed (${res.status})`, await res.text());
    }
    const ab = await res.arrayBuffer();
    return {
      bytes: new Uint8Array(ab),
      sha256Header: res.headers.get('X-VirialMD-Sha256'),
      etag: res.headers.get('ETag'),
    };
  }

  // --- Worker-Orchestrated Multipart Upload (5 MiB Min Part Size, ETag CORS Exposure) ---

  async multipartCreate(params: {
    simId: string;
    kind: 'checkpoint' | 'trajectory';
    sessionToken?: string;
    step?: number;
    chunkIndex?: number;
    contentType?: string;
  }): Promise<{ upload_id: string; b2_key: string; min_part_size_bytes: number; content_type: string }> {
    return this.jsonFetch(`/simulations/${encodeURIComponent(params.simId)}/multipart/create`, {
      method: 'POST',
      body: JSON.stringify({
        kind: params.kind,
        session_token: params.sessionToken,
        step: params.step,
        chunk_index: params.chunkIndex,
        content_type:
          params.contentType ??
          (params.kind === 'checkpoint' ? CHECKPOINT_MEDIA_TYPE : TRAJECTORY_MEDIA_TYPE),
      }),
    });
  }

  async multipartPresignPart(params: {
    simId: string;
    b2Key: string;
    uploadId: string;
    partNumber: number;
    partSizeBytes: number;
    isFinalPart: boolean;
  }): Promise<{ url: string; part_number: number }> {
    return this.jsonFetch(`/simulations/${encodeURIComponent(params.simId)}/multipart/presign-part`, {
      method: 'POST',
      body: JSON.stringify({
        b2_key: params.b2Key,
        upload_id: params.uploadId,
        part_number: params.partNumber,
        part_size_bytes: params.partSizeBytes,
        is_final_part: params.isFinalPart,
      }),
    });
  }

  async multipartComplete(params: {
    simId: string;
    b2Key: string;
    uploadId: string;
    kind: 'checkpoint' | 'trajectory';
    parts: Array<{ part_number: number; etag: string }>;
    byteLength: number;
    sessionToken?: string;
    step?: number;
    sha256?: string;
    chunkIndex?: number;
    startStep?: number;
    endStep?: number;
    frameCount?: number;
  }): Promise<{ ok: boolean; b2_key: string; etag: string; chunk_id?: number; latest_step?: number }> {
    return this.jsonFetch(`/simulations/${encodeURIComponent(params.simId)}/multipart/complete`, {
      method: 'POST',
      body: JSON.stringify({
        b2_key: params.b2Key,
        upload_id: params.uploadId,
        kind: params.kind,
        parts: params.parts,
        byte_length: params.byteLength,
        session_token: params.sessionToken,
        step: params.step,
        sha256: params.sha256,
        chunk_index: params.chunkIndex,
        start_step: params.startStep,
        end_step: params.endStep,
        frame_count: params.frameCount,
      }),
    });
  }

  async multipartAbort(params: {
    simId: string;
    b2Key: string;
    uploadId: string;
  }): Promise<{ ok: boolean; aborted: boolean }> {
    return this.jsonFetch(`/simulations/${encodeURIComponent(params.simId)}/multipart/abort`, {
      method: 'POST',
      body: JSON.stringify({
        b2_key: params.b2Key,
        upload_id: params.uploadId,
      }),
    });
  }

  /**
   * Executes a complete Worker-orchestrated multipart upload directly from the browser to S3/B2,
   * verifying CORS-exposed `ETag` on every part and aborting cleanly on failure.
   */
  async uploadMultipartTrajectoryChunk(params: {
    simId: string;
    chunkIndex: number;
    startStep: number;
    endStep: number;
    frameCount: number;
    bytes: Uint8Array;
    partSizeBytes?: number;
  }): Promise<{
    chunkId: number;
    b2Key: string;
    etag: string;
    partCount: number;
    partEtags: string[];
  }> {
    const partSize = Math.max(MIN_MULTIPART_PART_BYTES, params.partSizeBytes ?? MIN_MULTIPART_PART_BYTES);
    const created = await this.multipartCreate({
      simId: params.simId,
      kind: 'trajectory',
      chunkIndex: params.chunkIndex,
      contentType: TRAJECTORY_MEDIA_TYPE,
    });

    const parts: Array<{ part_number: number; etag: string }> = [];
    const total = params.bytes.byteLength;
    const totalParts = Math.max(1, Math.ceil(total / partSize));

    try {
      for (let p = 0; p < totalParts; p++) {
        const start = p * partSize;
        const end = Math.min(total, start + partSize);
        const slice = params.bytes.subarray(start, end);
        const isFinal = p === totalParts - 1;
        const partNumber = p + 1;

        const signed = await this.multipartPresignPart({
          simId: params.simId,
          b2Key: created.b2_key,
          uploadId: created.upload_id,
          partNumber,
          partSizeBytes: slice.byteLength,
          isFinalPart: isFinal,
        });

        const partCopy = new Uint8Array(slice.byteLength);
        partCopy.set(slice);
        const putRes = await fetch(signed.url, {
          method: 'PUT',
          body: partCopy,
        });
        if (!putRes.ok) {
          throw new CloudApiError(
            putRes.status,
            `Multipart UploadPart #${partNumber} failed (${putRes.status})`,
            await putRes.text(),
          );
        }
        const etag = putRes.headers.get('ETag');
        if (!etag) {
          throw new Error(
            `Multipart UploadPart #${partNumber} missing ETag response header (verify S3/B2 CORS exposeHeaders: ["ETag"]).`,
          );
        }
        parts.push({ part_number: partNumber, etag });
      }

      const done = await this.multipartComplete({
        simId: params.simId,
        b2Key: created.b2_key,
        uploadId: created.upload_id,
        kind: 'trajectory',
        parts,
        byteLength: total,
        chunkIndex: params.chunkIndex,
        startStep: params.startStep,
        endStep: params.endStep,
        frameCount: params.frameCount,
      });
      return {
        chunkId: done.chunk_id ?? 0,
        b2Key: done.b2_key,
        etag: done.etag,
        partCount: parts.length,
        partEtags: parts.map((x) => x.etag),
      };
    } catch (err) {
      try {
        await this.multipartAbort({
          simId: params.simId,
          b2Key: created.b2_key,
          uploadId: created.upload_id,
        });
      } catch {
        // Best-effort abort cleanup
      }
      throw err;
    }
  }

  // --- Trajectory Single-Part Upload, Keyset Listing & Range Scrubbing ---

  async uploadTrajectoryChunkSinglePart(params: {
    simId: string;
    chunkIndex: number;
    startStep: number;
    endStep: number;
    frameCount: number;
    bytes: Uint8Array;
  }): Promise<{ chunkId: number; b2Key: string }> {
    const presigned = await this.jsonFetch<{ url: string; b2_key: string; content_type: string }>(
      `/simulations/${encodeURIComponent(params.simId)}/trajectories/presign`,
      {
        method: 'POST',
        body: JSON.stringify({
          chunk_index: params.chunkIndex,
          byte_length: params.bytes.byteLength,
          content_type: TRAJECTORY_MEDIA_TYPE,
        }),
      },
    );
    const bodyCopy = new Uint8Array(params.bytes.byteLength);
    bodyCopy.set(params.bytes);
    const putRes = await fetch(presigned.url, {
      method: 'PUT',
      headers: { 'Content-Type': presigned.content_type },
      body: bodyCopy,
    });
    if (!putRes.ok) {
      throw new CloudApiError(putRes.status, `Trajectory PUT failed (${putRes.status})`, await putRes.text());
    }
    const committed = await this.jsonFetch<{ ok: boolean; chunk_id: number; b2_key: string }>(
      `/simulations/${encodeURIComponent(params.simId)}/trajectories/commit`,
      {
        method: 'POST',
        body: JSON.stringify({
          chunk_index: params.chunkIndex,
          start_step: params.startStep,
          end_step: params.endStep,
          frame_count: params.frameCount,
          b2_key: presigned.b2_key,
          byte_length: params.bytes.byteLength,
        }),
      },
    );
    return { chunkId: committed.chunk_id, b2Key: committed.b2_key };
  }

  async listTrajectoryChunks(
    simId: string,
    afterId = 0,
    limit = 50,
  ): Promise<{ chunks: CloudTrajectoryChunkMeta[]; next_after_id: number | null }> {
    return this.jsonFetch(
      `/simulations/${encodeURIComponent(simId)}/trajectories?after_id=${afterId}&limit=${limit}`,
      { method: 'GET' },
    );
  }

  async headTrajectoryChunk(
    simId: string,
    chunkId: number,
  ): Promise<{
    status: number;
    contentLength: number;
    acceptRanges: string | null;
    contentType: string | null;
    etag: string | null;
  }> {
    const res = await fetch(
      `${this.basePath}/simulations/${encodeURIComponent(simId)}/trajectories/${chunkId}/stream`,
      { method: 'HEAD', credentials: 'include' },
    );
    if (!res.ok) {
      throw new CloudApiError(res.status, `Trajectory HEAD failed (${res.status})`, null);
    }
    return {
      status: res.status,
      contentLength: Number(res.headers.get('Content-Length') ?? '0'),
      acceptRanges: res.headers.get('Accept-Ranges'),
      contentType: res.headers.get('Content-Type'),
      etag: res.headers.get('ETag'),
    };
  }

  async fetchTrajectoryRange(
    simId: string,
    chunkId: number,
    startByte: number,
    endByteInclusive: number,
  ): Promise<{
    status: number;
    contentRange: string | null;
    acceptRanges: string | null;
    contentLength: number;
    etag: string | null;
    bytes: Uint8Array;
  }> {
    const res = await fetch(
      `${this.basePath}/simulations/${encodeURIComponent(simId)}/trajectories/${chunkId}/stream`,
      {
        method: 'GET',
        credentials: 'include',
        headers: {
          Range: `bytes=${startByte}-${endByteInclusive}`,
        },
      },
    );
    if (res.status !== 206 && res.status !== 200) {
      throw new CloudApiError(res.status, `Trajectory Range GET failed (${res.status})`, await res.text());
    }
    const ab = await res.arrayBuffer();
    return {
      status: res.status,
      contentRange: res.headers.get('Content-Range'),
      acceptRanges: res.headers.get('Accept-Ranges'),
      contentLength: Number(res.headers.get('Content-Length') ?? String(ab.byteLength)),
      etag: res.headers.get('ETag'),
      bytes: new Uint8Array(ab),
    };
  }

  /**
   * Scrubs a single frame from a remote `VMDTRJ01` trajectory chunk using minimal HTTP `Range`
   * requests through the Worker:
   *   1. `Range: bytes=0-63` -> parses chunk header
   *   2. `Range: bytes=64-<indexEnd>` -> parses fixed-stride frame index table
   *   3. `Range: bytes=<offset>-<offset+len-1>` -> decodes ONLY the target frame via WASM
   */
  async scrubTrajectoryFrameViaRange(
    simId: string,
    chunkId: number,
    frameIdx: number,
  ): Promise<{
    header: TrajectoryChunkHeaderJson;
    index: TrajectoryFrameIndexEntryJson[];
    frame: DecodedTrajectoryFrameData;
    rangeResponses: Array<{ status: number; contentRange: string | null; byteLength: number }>;
  }> {
    const rHdr = await this.fetchTrajectoryRange(simId, chunkId, 0, 63);
    const header = parseTrajectoryHeaderVmdTrj01(rHdr.bytes);
    const idxStart = header.index_offset;
    const idxEnd = idxStart + header.frame_count * header.index_stride - 1;
    const rIdx = await this.fetchTrajectoryRange(simId, chunkId, idxStart, idxEnd);
    const index = parseTrajectoryIndexVmdTrj01(rIdx.bytes, header.frame_count);

    const entry = index[frameIdx];
    if (!entry) {
      throw new Error(`Frame index ${frameIdx} out of range (frame_count=${header.frame_count})`);
    }
    const rFrame = await this.fetchTrajectoryRange(
      simId,
      chunkId,
      entry.byte_offset,
      entry.byte_offset + entry.byte_length - 1,
    );
    const frame = decodeTrajectoryFrameVmdTrj01(
      rFrame.bytes,
      header.n_atoms,
      header.precision_nm,
      entry.frame_crc32,
    );
    return {
      header,
      index,
      frame,
      rangeResponses: [
        { status: rHdr.status, contentRange: rHdr.contentRange, byteLength: rHdr.bytes.byteLength },
        { status: rIdx.status, contentRange: rIdx.contentRange, byteLength: rIdx.bytes.byteLength },
        { status: rFrame.status, contentRange: rFrame.contentRange, byteLength: rFrame.bytes.byteLength },
      ],
    };
  }

  // --- Metrics (Batched Write < 100 Params & Keyset Read) ---

  async uploadMetrics(simId: string, samples: readonly CloudMetricSampleInput[]): Promise<{ inserted: number }> {
    return this.jsonFetch(`/simulations/${encodeURIComponent(simId)}/metrics`, {
      method: 'POST',
      body: JSON.stringify({ samples }),
    });
  }

  async listMetrics(
    simId: string,
    afterId = 0,
    limit = 200,
  ): Promise<{
    samples: Array<CloudMetricSampleInput & { id: number }>;
    next_after_id: number | null;
  }> {
    return this.jsonFetch(
      `/simulations/${encodeURIComponent(simId)}/metrics?after_id=${afterId}&limit=${limit}`,
      { method: 'GET' },
    );
  }
}
