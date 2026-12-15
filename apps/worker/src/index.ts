/**
 * VirialMD Optional Self-Hostable Cloudflare Worker (`/api/*`)
 * Strictly implements ARCHITECTURE.md Section 5.4:
 *   - Same-origin `/api/*` API with Pure Web Crypto auth & CSRF `Origin` checks
 *   - Strict `user_id` ownership verification on every resource endpoint
 *   - D1 row (< 64 KiB; `config_json` <= 32 KiB), statement (< 100 bound params), and keyset pagination caps
 *   - Explicit lock takeover (`POST /api/simulations/:id/lock`)
 *   - Two-phase immutable checkpoint `/presign` + `/commit` (`409 Conflict` + orphan B2 DELETE)
 *   - Worker-orchestrated multipart (`create`, `presign-part`, `complete`, `abort`; 5 MiB min part size)
 *   - Zero-buffering `GET`/`HEAD` streaming with `Range` support for checkpoints & trajectories
 */

import {
  buildDeterministicInterpretation,
  detectRawCoordinatesInPayload,
  isAiMockModeEnabled,
  type AiSummaryPayload,
} from './ai-interpret.ts';
import {
  authenticateRequest,
  buildClearSessionCookie,
  buildSessionCookie,
  hashPassword,
  randomHex,
  signJwt,
  verifyCsrfOrigin,
  verifyPassword,
} from './auth.ts';
import type { Env } from './env.ts';
import {
  abortMultipartUpload,
  completeMultipartUpload,
  createMultipartUpload,
  deleteObjectBestEffort,
  MIN_MULTIPART_PART_BYTES,
  presignPutObject,
  presignUploadPart,
  streamObjectGetOrHead,
} from './s3.ts';

const MAX_CONFIG_JSON_BYTES = 32 * 1024; // 32 KiB (keeps D1 rows well below 64 KiB target)
const MAX_KEYSET_LIMIT = 500;
const MAX_METRIC_BATCH_ROWS = 500;
const CHECKPOINT_MEDIA_TYPE = 'application/vnd.virialmd.checkpoint';
const TRAJECTORY_MEDIA_TYPE = 'application/vnd.virialmd.trajectory';

const utf8Encoder = new TextEncoder();

function jsonResponse(body: unknown, status = 200, extraHeaders?: Record<string, string>): Response {
  const headers = new Headers({
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  if (extraHeaders) {
    for (const [k, v] of Object.entries(extraHeaders)) {
      headers.set(k, v);
    }
  }
  return new Response(JSON.stringify(body), { status, headers });
}

function errorResponse(status: number, error: string, message: string): Response {
  return jsonResponse({ error, message }, status);
}

async function readJsonBody<T>(request: Request, maxBytes = 128 * 1024): Promise<T | null> {
  const text = await request.text();
  if (utf8Encoder.encode(text).byteLength > maxBytes) {
    return null;
  }
  if (!text.trim()) {
    return {} as T;
  }
  try {
    return JSON.parse(text) as T;
  } catch {
    return null;
  }
}

function isValidEmail(email: string): boolean {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email) && email.length <= 254;
}

function isValidSha256Hex(sha: string): boolean {
  return /^[0-9a-fA-F]{64}$/.test(sha);
}

interface SimulationRow {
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

async function getOwnedSimulation(env: Env, simId: string, userId: string): Promise<SimulationRow | null> {
  const row = await env.DB.prepare('SELECT * FROM simulations WHERE id = ? AND user_id = ?')
    .bind(simId, userId)
    .first<SimulationRow>();
  return row ?? null;
}

function parseKeysetParams(url: URL): { afterId: number; limit: number } {
  const rawAfter = Number(url.searchParams.get('after_id') ?? '0');
  const rawLimit = Number(url.searchParams.get('limit') ?? '50');
  const afterId = Number.isInteger(rawAfter) && rawAfter >= 0 ? rawAfter : 0;
  const limit = Number.isInteger(rawLimit)
    ? Math.max(1, Math.min(MAX_KEYSET_LIMIT, rawLimit))
    : 50;
  return { afterId, limit };
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const pathname = url.pathname;
    const method = request.method.toUpperCase();

    if (pathname === '/api/health' && method === 'GET') {
      return jsonResponse({ ok: true, service: 'virialmd-worker', version: '0.1.0' });
    }

    if (!pathname.startsWith('/api/')) {
      return errorResponse(404, 'not_found', 'Not found');
    }

    // Strict CSRF Origin validation on all state-changing requests
    if (!verifyCsrfOrigin(request, env)) {
      return errorResponse(403, 'csrf_origin_rejected', 'Missing or untrusted Origin header');
    }

    try {
      // =====================================================================
      // 1. Authentication Endpoints (`/api/auth/*`)
      // =====================================================================
      if (pathname === '/api/auth/register' && method === 'POST') {
        const body = await readJsonBody<{ email?: string; password?: string }>(request);
        if (!body) return errorResponse(400, 'invalid_json', 'Malformed JSON body');
        const email = (body.email ?? '').trim().toLowerCase();
        const password = body.password ?? '';
        if (!isValidEmail(email)) {
          return errorResponse(400, 'invalid_email', 'Valid email address is required');
        }
        if (typeof password !== 'string' || password.length < 8 || password.length > 256) {
          return errorResponse(400, 'invalid_password', 'Password must be 8-256 characters');
        }

        const existing = await env.DB.prepare('SELECT id FROM users WHERE email = ?')
          .bind(email)
          .first<{ id: string }>();
        if (existing) {
          return errorResponse(409, 'email_exists', 'Account already exists');
        }

        const userId = `usr_${randomHex(16)}`;
        const { hashHex, saltHex } = await hashPassword(password);
        const now = Date.now();
        await env.DB.prepare(
          'INSERT INTO users (id, email, password_hash, password_salt, created_at) VALUES (?, ?, ?, ?, ?)',
        )
          .bind(userId, email, hashHex, saltHex, now)
          .run();

        const jwt = await signJwt({ sub: userId, email }, env.JWT_SECRET);
        return jsonResponse(
          { user: { id: userId, email } },
          201,
          { 'Set-Cookie': buildSessionCookie(request, jwt) },
        );
      }

      if (pathname === '/api/auth/login' && method === 'POST') {
        const body = await readJsonBody<{ email?: string; password?: string }>(request);
        if (!body) return errorResponse(400, 'invalid_json', 'Malformed JSON body');
        const email = (body.email ?? '').trim().toLowerCase();
        const password = body.password ?? '';
        const user = await env.DB.prepare(
          'SELECT id, email, password_hash, password_salt FROM users WHERE email = ?',
        )
          .bind(email)
          .first<{ id: string; email: string; password_hash: string; password_salt: string }>();

        if (!user || !(await verifyPassword(password, user.password_hash, user.password_salt))) {
          return errorResponse(401, 'invalid_credentials', 'Invalid email or password');
        }

        const jwt = await signJwt({ sub: user.id, email: user.email }, env.JWT_SECRET);
        return jsonResponse(
          { user: { id: user.id, email: user.email } },
          200,
          { 'Set-Cookie': buildSessionCookie(request, jwt) },
        );
      }

      if (pathname === '/api/auth/logout' && method === 'POST') {
        return jsonResponse(
          { ok: true },
          200,
          { 'Set-Cookie': buildClearSessionCookie(request) },
        );
      }

      // =====================================================================
      // 4. Summary-Level AI Proxy (`/api/ai/interpret`)
      //    - Strictly rejects raw atomic coordinates / velocities (400).
      //    - In explicit `AI_MOCK_MODE=1` / `true`, returns deterministic structured
      //      interpretations & clickable frame/residue deep-link chips.
      //    - When forwarding to live `AI_API_URL`/`AI_API_KEY`, strictly requires
      //      an authenticated session cookie so API keys are never exposed publicly.
      // =====================================================================
      if (pathname === '/api/ai/interpret' && method === 'POST') {
        const body = await readJsonBody<{ summary?: AiSummaryPayload }>(request, 64 * 1024);
        if (!body || !body.summary || typeof body.summary !== 'object' || Array.isArray(body.summary)) {
          return errorResponse(400, 'invalid_summary', 'Computed summary statistics object is required');
        }
        const rawErr = detectRawCoordinatesInPayload(body.summary);
        if (rawErr) {
          return errorResponse(
            400,
            'raw_coordinates_rejected',
            `AI interpretation accepts computed summary statistics only; never submit raw coordinates or velocities (${rawErr}).`,
          );
        }

        const mockRequested = isAiMockModeEnabled(env.AI_MOCK_MODE);
        if (mockRequested || !env.AI_API_URL || !env.AI_API_KEY) {
          return jsonResponse(buildDeterministicInterpretation(body.summary));
        }

        // Live upstream LLM proxy requires authenticated session
        const aiClaims = await authenticateRequest(request, env);
        if (!aiClaims) {
          return errorResponse(401, 'unauthorized', 'Authentication required for live AI proxy');
        }

        const upstream = await fetch(env.AI_API_URL, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${env.AI_API_KEY}`,
          },
          body: JSON.stringify({
            system:
              'You are VirialMD AI Copilot, a computational biophysics assistant. Interpret ONLY the provided summary statistics, convergence diagnostics, and anomaly timestamps. Return concise structured physics commentary and deep-link frame/residue recommendations.',
            summary: body.summary,
          }),
        });
        return new Response(upstream.body, {
          status: upstream.status,
          headers: { 'Content-Type': upstream.headers.get('Content-Type') ?? 'application/json' },
        });
      }

      // All remaining endpoints require a valid authenticated session cookie
      const claims = await authenticateRequest(request, env);
      if (!claims) {
        return errorResponse(401, 'unauthorized', 'Authentication required');
      }
      const userId = claims.sub;

      if (pathname === '/api/auth/me' && method === 'GET') {
        return jsonResponse({ user: { id: claims.sub, email: claims.email } });
      }

      // =====================================================================
      // 2. Simulations Collection (`/api/simulations`)
      // =====================================================================
      if (pathname === '/api/simulations' && method === 'GET') {
        const rows = await env.DB.prepare(
          'SELECT * FROM simulations WHERE user_id = ? ORDER BY updated_at DESC LIMIT 100',
        )
          .bind(userId)
          .all<SimulationRow>();
        return jsonResponse({ simulations: rows.results });
      }

      if (pathname === '/api/simulations' && method === 'POST') {
        const body = await readJsonBody<{
          name?: string;
          engine_version?: string;
          config_json?: string;
        }>(request);
        if (!body) return errorResponse(400, 'invalid_json', 'Malformed JSON body');
        const name = (body.name ?? '').trim();
        const engineVersion = (body.engine_version ?? '0.1.0').trim();
        const configJson = body.config_json ?? '{}';
        if (!name || name.length > 200) {
          return errorResponse(400, 'invalid_name', 'Simulation name is required (1-200 chars)');
        }
        if (utf8Encoder.encode(configJson).byteLength > MAX_CONFIG_JSON_BYTES) {
          return errorResponse(
            413,
            'config_too_large',
            `config_json exceeds D1 row safety cap (${MAX_CONFIG_JSON_BYTES} bytes)`,
          );
        }

        const simId = `sim_${randomHex(16)}`;
        const sessionToken = randomHex(32);
        const now = Date.now();

        await env.DB.prepare(
          `INSERT INTO simulations
            (id, user_id, name, engine_version, config_json, session_token, session_locked_at, latest_step, status, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, -1, 'running', ?, ?)`,
        )
          .bind(simId, userId, name, engineVersion, configJson, sessionToken, now, now, now)
          .run();

        const created = await getOwnedSimulation(env, simId, userId);
        return jsonResponse({ simulation: created, session_token: sessionToken }, 201);
      }

      // =====================================================================
      // 3. Simulation-Scoped Endpoints (`/api/simulations/:id/...`)
      // =====================================================================
      const simMatch = pathname.match(/^\/api\/simulations\/([^/]+)(\/.*)?$/);
      if (simMatch) {
        const simId = decodeURIComponent(simMatch[1]!);
        const subPath = simMatch[2] ?? '';

        // Strict user_id ownership check on EVERY simulation endpoint!
        const sim = await getOwnedSimulation(env, simId, userId);
        if (!sim) {
          return errorResponse(404, 'not_found', 'Simulation not found');
        }

        if (subPath === '' && method === 'GET') {
          return jsonResponse({ simulation: sim });
        }

        // Explicit lock takeover: mints a fresh CSPRNG session_token, revoking prior owner
        if (subPath === '/lock' && method === 'POST') {
          const newToken = randomHex(32);
          const now = Date.now();
          await env.DB.prepare(
            'UPDATE simulations SET session_token = ?, session_locked_at = ?, updated_at = ? WHERE id = ? AND user_id = ?',
          )
            .bind(newToken, now, now, simId, userId)
            .run();
          return jsonResponse({
            sim_id: simId,
            session_token: newToken,
            latest_step: sim.latest_step,
            latest_checkpoint_key: sim.latest_checkpoint_key,
            locked_at: now,
          });
        }

        // --- Two-Phase Immutable Checkpoints: Phase 1 (`/checkpoints/presign`) ---
        if (subPath === '/checkpoints/presign' && method === 'POST') {
          const body = await readJsonBody<{
            session_token?: string;
            step?: number;
            byte_length?: number;
            sha256?: string;
            content_type?: string;
          }>(request);
          if (!body) return errorResponse(400, 'invalid_json', 'Malformed JSON body');
          const sessionToken = body.session_token ?? '';
          const step = body.step;
          const byteLength = body.byte_length;
          const sha256 = (body.sha256 ?? '').toLowerCase();
          const contentType = body.content_type || CHECKPOINT_MEDIA_TYPE;

          if (typeof step !== 'number' || !Number.isInteger(step) || step < 0) {
            return errorResponse(400, 'invalid_step', 'step must be a non-negative integer');
          }
          if (typeof byteLength !== 'number' || !Number.isInteger(byteLength) || byteLength <= 0) {
            return errorResponse(400, 'invalid_byte_length', 'byte_length must be positive');
          }
          if (!isValidSha256Hex(sha256)) {
            return errorResponse(400, 'invalid_sha256', 'sha256 must be a 64-character hex digest');
          }
          if (!sim.session_token || sim.session_token !== sessionToken || step <= sim.latest_step) {
            return errorResponse(
              409,
              'conflict',
              `Stale session_token or step ${step} <= latest_step ${sim.latest_step}`,
            );
          }

          const nonce = randomHex(12);
          const b2Key = `checkpoints/${simId}/step_${step}_${nonce}.chk`;
          const urlSigned = await presignPutObject(env, b2Key);
          return jsonResponse({
            url: urlSigned,
            b2_key: b2Key,
            content_type: contentType,
          });
        }

        // --- Two-Phase Immutable Checkpoints: Phase 2 (`/checkpoints/commit`) ---
        if (subPath === '/checkpoints/commit' && method === 'POST') {
          const body = await readJsonBody<{
            session_token?: string;
            step?: number;
            b2_key?: string;
            sha256?: string;
            byte_length?: number;
          }>(request);
          if (!body) return errorResponse(400, 'invalid_json', 'Malformed JSON body');
          const sessionToken = body.session_token ?? '';
          const step = body.step;
          const b2Key = body.b2_key ?? '';
          const sha256 = (body.sha256 ?? '').toLowerCase();
          const byteLength = body.byte_length;

          if (typeof step !== 'number' || !Number.isInteger(step) || step < 0) {
            return errorResponse(400, 'invalid_step', 'step must be a non-negative integer');
          }
          if (!b2Key.startsWith(`checkpoints/${simId}/step_${step}_`) || !b2Key.endsWith('.chk')) {
            return errorResponse(400, 'invalid_key', 'b2_key does not match immutable simulation checkpoint prefix');
          }
          if (!isValidSha256Hex(sha256)) {
            return errorResponse(400, 'invalid_sha256', 'sha256 must be a 64-character hex digest');
          }
          if (typeof byteLength !== 'number' || !Number.isInteger(byteLength) || byteLength <= 0) {
            return errorResponse(400, 'invalid_byte_length', 'byte_length must be positive');
          }

          const now = Date.now();
          // Atomic conditional D1 update enforcing active session_token AND monotonic latest_step < step
          const upd = await env.DB.prepare(
            `UPDATE simulations
             SET latest_step = ?, latest_checkpoint_key = ?, updated_at = ?
             WHERE id = ? AND user_id = ? AND session_token = ? AND latest_step < ?`,
          )
            .bind(step, b2Key, now, simId, userId, sessionToken, step)
            .run();

          if ((upd.meta?.changes ?? 0) !== 1) {
            // Best-effort cleanup of orphaned B2 object without mutating D1!
            const orphanDeleted = await deleteObjectBestEffort(env, b2Key);
            return jsonResponse(
              {
                error: 'conflict',
                message: 'Stale session_token or superseded checkpoint step',
                orphan_deleted: orphanDeleted,
              },
              409,
            );
          }

          await env.DB.prepare(
            `INSERT INTO checkpoints (sim_id, user_id, step, b2_key, sha256, byte_length, created_at)
             VALUES (?, ?, ?, ?, ?, ?, ?)`,
          )
            .bind(simId, userId, step, b2Key, sha256, byteLength, now)
            .run();

          return jsonResponse({ ok: true, latest_step: step, b2_key: b2Key, sha256 });
        }

        // --- Zero-Buffering Checkpoint Download (`GET|HEAD /checkpoints/:step`) ---
        const chkGetMatch = subPath.match(/^\/checkpoints\/(latest|\d+)$/);
        if (chkGetMatch && (method === 'GET' || method === 'HEAD')) {
          const target = chkGetMatch[1]!;
          let row: { b2_key: string; sha256: string; step: number } | null = null;
          if (target === 'latest') {
            row = await env.DB.prepare(
              'SELECT b2_key, sha256, step FROM checkpoints WHERE sim_id = ? AND user_id = ? ORDER BY step DESC LIMIT 1',
            )
              .bind(simId, userId)
              .first<{ b2_key: string; sha256: string; step: number }>();
          } else {
            const stepNum = Number(target);
            row = await env.DB.prepare(
              'SELECT b2_key, sha256, step FROM checkpoints WHERE sim_id = ? AND user_id = ? AND step = ?',
            )
              .bind(simId, userId, stepNum)
              .first<{ b2_key: string; sha256: string; step: number }>();
          }
          if (!row) {
            return errorResponse(404, 'checkpoint_not_found', 'Checkpoint not found');
          }
          return streamObjectGetOrHead(env, row.b2_key, method, request.headers.get('Range'), {
            'X-VirialMD-Sha256': row.sha256,
            'X-VirialMD-Step': String(row.step),
          });
        }

        // --- Worker-Orchestrated Multipart Uploads (`/multipart/{create,presign-part,complete,abort}`) ---
        if (subPath === '/multipart/create' && method === 'POST') {
          const body = await readJsonBody<{
            kind?: 'checkpoint' | 'trajectory';
            session_token?: string;
            step?: number;
            chunk_index?: number;
            content_type?: string;
          }>(request);
          if (!body) return errorResponse(400, 'invalid_json', 'Malformed JSON body');
          const kind = body.kind;
          if (kind !== 'checkpoint' && kind !== 'trajectory') {
            return errorResponse(400, 'invalid_kind', 'kind must be checkpoint or trajectory');
          }

          const nonce = randomHex(12);
          let b2Key: string;
          let contentType: string;

          if (kind === 'checkpoint') {
            const step = body.step;
            const sessionToken = body.session_token ?? '';
            if (typeof step !== 'number' || !Number.isInteger(step) || step < 0) {
              return errorResponse(400, 'invalid_step', 'step must be a non-negative integer');
            }
            if (!sim.session_token || sim.session_token !== sessionToken || step <= sim.latest_step) {
              return errorResponse(409, 'conflict', 'Stale session_token or superseded step');
            }
            b2Key = `checkpoints/${simId}/step_${step}_${nonce}.chk`;
            contentType = body.content_type || CHECKPOINT_MEDIA_TYPE;
          } else {
            const chunkIdx = body.chunk_index;
            if (typeof chunkIdx !== 'number' || !Number.isInteger(chunkIdx) || chunkIdx < 0) {
              return errorResponse(400, 'invalid_chunk_index', 'chunk_index must be a non-negative integer');
            }
            b2Key = `trajectories/${simId}/chunk_${chunkIdx}_${nonce}.trj`;
            contentType = body.content_type || TRAJECTORY_MEDIA_TYPE;
          }

          const { uploadId } = await createMultipartUpload(env, b2Key, contentType);
          return jsonResponse({
            upload_id: uploadId,
            b2_key: b2Key,
            min_part_size_bytes: MIN_MULTIPART_PART_BYTES,
            content_type: contentType,
          });
        }

        if (subPath === '/multipart/presign-part' && method === 'POST') {
          const body = await readJsonBody<{
            b2_key?: string;
            upload_id?: string;
            part_number?: number;
            part_size_bytes?: number;
            is_final_part?: boolean;
          }>(request);
          if (!body) return errorResponse(400, 'invalid_json', 'Malformed JSON body');
          const b2Key = body.b2_key ?? '';
          const uploadId = body.upload_id ?? '';
          const partNumber = body.part_number;
          const partSize = body.part_size_bytes;
          const isFinal = Boolean(body.is_final_part);

          const validPrefix =
            b2Key.startsWith(`checkpoints/${simId}/`) || b2Key.startsWith(`trajectories/${simId}/`);
          if (!validPrefix || !uploadId) {
            return errorResponse(400, 'invalid_multipart_target', 'Invalid b2_key or upload_id');
          }
          if (typeof partNumber !== 'number' || !Number.isInteger(partNumber) || partNumber < 1 || partNumber > 10000) {
            return errorResponse(400, 'invalid_part_number', 'part_number must be an integer in 1..10000');
          }
          if (typeof partSize !== 'number' || !Number.isInteger(partSize) || partSize <= 0) {
            return errorResponse(400, 'invalid_part_size', 'part_size_bytes must be positive');
          }
          // Enforce Backblaze B2's 5 MiB minimum part size for all non-final parts
          if (!isFinal && partSize < MIN_MULTIPART_PART_BYTES) {
            return errorResponse(
              400,
              'part_too_small',
              `Non-final multipart part_size_bytes (${partSize}) must be >= ${MIN_MULTIPART_PART_BYTES} (5 MiB)`,
            );
          }

          const urlSigned = await presignUploadPart(env, b2Key, uploadId, partNumber);
          return jsonResponse({ url: urlSigned, part_number: partNumber });
        }

        if (subPath === '/multipart/complete' && method === 'POST') {
          const body = await readJsonBody<{
            b2_key?: string;
            upload_id?: string;
            kind?: 'checkpoint' | 'trajectory';
            parts?: Array<{ part_number: number; etag: string }>;
            byte_length?: number;
            session_token?: string;
            step?: number;
            sha256?: string;
            chunk_index?: number;
            start_step?: number;
            end_step?: number;
            frame_count?: number;
          }>(request);
          if (!body) return errorResponse(400, 'invalid_json', 'Malformed JSON body');
          const b2Key = body.b2_key ?? '';
          const uploadId = body.upload_id ?? '';
          const kind = body.kind;
          const parts = body.parts ?? [];
          const byteLength = body.byte_length ?? 0;

          const validPrefix =
            (kind === 'checkpoint' && b2Key.startsWith(`checkpoints/${simId}/`)) ||
            (kind === 'trajectory' && b2Key.startsWith(`trajectories/${simId}/`));
          if (!validPrefix || !uploadId || !Array.isArray(parts) || parts.length === 0) {
            return errorResponse(400, 'invalid_complete_request', 'Invalid multipart complete parameters');
          }

          const { etag } = await completeMultipartUpload(env, b2Key, uploadId, parts);
          const now = Date.now();

          if (kind === 'checkpoint') {
            const step = body.step ?? -1;
            const sessionToken = body.session_token ?? '';
            const sha256 = (body.sha256 ?? '').toLowerCase();
            if (!Number.isInteger(step) || step < 0 || !isValidSha256Hex(sha256)) {
              await deleteObjectBestEffort(env, b2Key);
              return errorResponse(400, 'invalid_checkpoint_meta', 'Valid step and sha256 required');
            }
            const upd = await env.DB.prepare(
              `UPDATE simulations
               SET latest_step = ?, latest_checkpoint_key = ?, updated_at = ?
               WHERE id = ? AND user_id = ? AND session_token = ? AND latest_step < ?`,
            )
              .bind(step, b2Key, now, simId, userId, sessionToken, step)
              .run();
            if ((upd.meta?.changes ?? 0) !== 1) {
              const orphanDeleted = await deleteObjectBestEffort(env, b2Key);
              return jsonResponse(
                { error: 'conflict', message: 'Stale session_token or superseded step', orphan_deleted: orphanDeleted },
                409,
              );
            }
            await env.DB.prepare(
              `INSERT INTO checkpoints (sim_id, user_id, step, b2_key, sha256, byte_length, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)`,
            )
              .bind(simId, userId, step, b2Key, sha256, byteLength, now)
              .run();
            return jsonResponse({ ok: true, b2_key: b2Key, etag, latest_step: step });
          } else {
            const chunkIdx = body.chunk_index ?? 0;
            const startStep = body.start_step ?? 0;
            const endStep = body.end_step ?? 0;
            const frameCount = body.frame_count ?? 0;
            const ins = await env.DB.prepare(
              `INSERT INTO trajectory_chunks
                (sim_id, user_id, chunk_index, start_step, end_step, frame_count, b2_key, byte_length, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
            )
              .bind(simId, userId, chunkIdx, startStep, endStep, frameCount, b2Key, byteLength, now)
              .run();
            return jsonResponse({
              ok: true,
              b2_key: b2Key,
              etag,
              chunk_id: ins.meta?.last_row_id ?? 0,
            });
          }
        }

        if (subPath === '/multipart/abort' && method === 'POST') {
          const body = await readJsonBody<{ b2_key?: string; upload_id?: string }>(request);
          if (!body) return errorResponse(400, 'invalid_json', 'Malformed JSON body');
          const b2Key = body.b2_key ?? '';
          const uploadId = body.upload_id ?? '';
          const validPrefix =
            b2Key.startsWith(`checkpoints/${simId}/`) || b2Key.startsWith(`trajectories/${simId}/`);
          if (!validPrefix || !uploadId) {
            return errorResponse(400, 'invalid_abort_request', 'Invalid b2_key or upload_id');
          }
          await abortMultipartUpload(env, b2Key, uploadId);
          return jsonResponse({ ok: true, aborted: true });
        }

        // --- Trajectory Chunk Single-Part Upload, Keyset Listing & Range Streaming ---
        if (subPath === '/trajectories/presign' && method === 'POST') {
          const body = await readJsonBody<{
            chunk_index?: number;
            byte_length?: number;
            content_type?: string;
          }>(request);
          if (!body) return errorResponse(400, 'invalid_json', 'Malformed JSON body');
          const chunkIdx = body.chunk_index;
          if (typeof chunkIdx !== 'number' || !Number.isInteger(chunkIdx) || chunkIdx < 0) {
            return errorResponse(400, 'invalid_chunk_index', 'chunk_index must be a non-negative integer');
          }
          const nonce = randomHex(12);
          const b2Key = `trajectories/${simId}/chunk_${chunkIdx}_${nonce}.trj`;
          const urlSigned = await presignPutObject(env, b2Key);
          return jsonResponse({
            url: urlSigned,
            b2_key: b2Key,
            content_type: body.content_type || TRAJECTORY_MEDIA_TYPE,
          });
        }

        if (subPath === '/trajectories/commit' && method === 'POST') {
          const body = await readJsonBody<{
            chunk_index?: number;
            start_step?: number;
            end_step?: number;
            frame_count?: number;
            b2_key?: string;
            byte_length?: number;
          }>(request);
          if (!body) return errorResponse(400, 'invalid_json', 'Malformed JSON body');
          const b2Key = body.b2_key ?? '';
          if (!b2Key.startsWith(`trajectories/${simId}/chunk_`) || !b2Key.endsWith('.trj')) {
            return errorResponse(400, 'invalid_key', 'Invalid trajectory b2_key');
          }
          const now = Date.now();
          const ins = await env.DB.prepare(
            `INSERT INTO trajectory_chunks
              (sim_id, user_id, chunk_index, start_step, end_step, frame_count, b2_key, byte_length, created_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
          )
            .bind(
              simId,
              userId,
              body.chunk_index ?? 0,
              body.start_step ?? 0,
              body.end_step ?? 0,
              body.frame_count ?? 0,
              b2Key,
              body.byte_length ?? 0,
              now,
            )
            .run();
          return jsonResponse({
            ok: true,
            chunk_id: ins.meta?.last_row_id ?? 0,
            b2_key: b2Key,
          });
        }

        if (subPath === '/trajectories' && method === 'GET') {
          const { afterId, limit } = parseKeysetParams(url);
          const rows = await env.DB.prepare(
            `SELECT id, sim_id, chunk_index, start_step, end_step, frame_count, b2_key, byte_length, created_at
             FROM trajectory_chunks
             WHERE sim_id = ? AND user_id = ? AND id > ?
             ORDER BY id ASC
             LIMIT ?`,
          )
            .bind(simId, userId, afterId, limit)
            .all<{ id: number }>();
          const list = rows.results;
          const nextAfterId = list.length === limit ? list[list.length - 1]!.id : null;
          return jsonResponse({ chunks: list, next_after_id: nextAfterId });
        }

        const trajStreamMatch = subPath.match(/^\/trajectories\/(\d+)\/stream$/);
        if (trajStreamMatch && (method === 'GET' || method === 'HEAD')) {
          const chunkId = Number(trajStreamMatch[1]!);
          const row = await env.DB.prepare(
            'SELECT b2_key FROM trajectory_chunks WHERE id = ? AND sim_id = ? AND user_id = ?',
          )
            .bind(chunkId, simId, userId)
            .first<{ b2_key: string }>();
          if (!row) {
            return errorResponse(404, 'chunk_not_found', 'Trajectory chunk not found');
          }
          return streamObjectGetOrHead(env, row.b2_key, method, request.headers.get('Range'));
        }

        // --- Metrics: Batched Writes (< 100 bound params/stmt) & Keyset Reads ---
        if (subPath === '/metrics' && method === 'POST') {
          const body = await readJsonBody<{
            samples?: Array<{
              step: number;
              time_ps: number;
              e_tot: number;
              e_pot: number;
              e_kin: number;
              temp_k: number;
              press_bar: number;
            }>;
          }>(request, 256 * 1024);
          if (!body || !Array.isArray(body.samples)) {
            return errorResponse(400, 'invalid_samples', 'samples array is required');
          }
          if (body.samples.length > MAX_METRIC_BATCH_ROWS) {
            return errorResponse(413, 'batch_too_large', `Max ${MAX_METRIC_BATCH_ROWS} samples per request`);
          }
          if (body.samples.length === 0) {
            return jsonResponse({ inserted: 0 });
          }

          // Chunked prepared statements in db.batch(): 9 bound params per statement (strictly < 100 D1 cap!)
          const stmt = env.DB.prepare(
            `INSERT INTO metric_samples (sim_id, user_id, step, time_ps, e_tot, e_pot, e_kin, temp_k, press_bar)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
          );
          const batch = body.samples.map((s) =>
            stmt.bind(simId, userId, s.step, s.time_ps, s.e_tot, s.e_pot, s.e_kin, s.temp_k, s.press_bar),
          );
          await env.DB.batch(batch);
          return jsonResponse({ inserted: body.samples.length });
        }

        if (subPath === '/metrics' && method === 'GET') {
          const { afterId, limit } = parseKeysetParams(url);
          const rows = await env.DB.prepare(
            `SELECT id, step, time_ps, e_tot, e_pot, e_kin, temp_k, press_bar
             FROM metric_samples
             WHERE sim_id = ? AND user_id = ? AND id > ?
             ORDER BY id ASC
             LIMIT ?`,
          )
            .bind(simId, userId, afterId, limit)
            .all<{ id: number }>();
          const list = rows.results;
          const nextAfterId = list.length === limit ? list[list.length - 1]!.id : null;
          return jsonResponse({ samples: list, next_after_id: nextAfterId });
        }
      }

      return errorResponse(404, 'not_found', `Unknown API route: ${method} ${pathname}`);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return errorResponse(500, 'internal_error', message);
    }
  },
};
