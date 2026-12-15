/**
 * Backblaze B2 / S3-Compatible Client powered by `aws4fetch` (ARCHITECTURE.md Section 5.4).
 *
 * - Presigned `PUT` & `UploadPart` URLs use `signQuery: true` with
 *   `X-Amz-Content-Sha256=UNSIGNED-PAYLOAD` so Backblaze B2 accepts browser-streamed payloads.
 * - Worker-orchestrated multipart (`CreateMultipartUpload`, `CompleteMultipartUpload`,
 *   `AbortMultipartUpload`) enforces Backblaze B2's 5 MiB minimum non-final part size.
 * - Downloads (`GET`/`HEAD`) forward HTTP `Range` headers and stream `b2Res.body` directly
 *   with zero in-memory buffering (`new Response(b2Res.body, ...)`), forwarding only safe
 *   range/entity headers (`Content-Range`, `Accept-Ranges`, `Content-Length`, `Content-Type`, `ETag`).
 */

import { AwsClient } from 'aws4fetch';
import type { Env } from './env.ts';

export const MIN_MULTIPART_PART_BYTES = 5 * 1024 * 1024; // 5 MiB (Backblaze B2 S3 rule)
export const PRESIGN_EXPIRES_SECONDS = 900; // 15 minutes

const SAFE_STREAM_HEADERS = [
  'Content-Range',
  'Accept-Ranges',
  'Content-Length',
  'Content-Type',
  'ETag',
] as const;

function createAwsClient(env: Env): AwsClient {
  if (!env.B2_ENDPOINT || !env.B2_BUCKET || !env.B2_ACCESS_KEY_ID || !env.B2_SECRET_ACCESS_KEY) {
    throw new Error('Backblaze B2 / S3 storage is not configured in Worker environment.');
  }
  return new AwsClient({
    accessKeyId: env.B2_ACCESS_KEY_ID,
    secretAccessKey: env.B2_SECRET_ACCESS_KEY,
    service: 's3',
    region: env.B2_REGION || 'us-west-004',
    retries: 2,
  });
}

function buildObjectUrl(env: Env, key: string, query?: Record<string, string>): URL {
  const base = env.B2_ENDPOINT.replace(/\/+$/, '');
  const encodedKey = key
    .split('/')
    .map((seg) => encodeURIComponent(seg))
    .join('/');
  const url = new URL(`${base}/${encodeURIComponent(env.B2_BUCKET)}/${encodedKey}`);
  if (query) {
    for (const [k, v] of Object.entries(query)) {
      url.searchParams.set(k, v);
    }
  }
  return url;
}

/**
 * Mints a short-lived SigV4 presigned `PUT` URL with `X-Amz-Content-Sha256=UNSIGNED-PAYLOAD`
 * for direct browser-to-B2/S3 upload.
 */
export async function presignPutObject(
  env: Env,
  key: string,
  expiresSeconds = PRESIGN_EXPIRES_SECONDS,
): Promise<string> {
  const aws = createAwsClient(env);
  const url = buildObjectUrl(env, key, {
    'X-Amz-Expires': String(expiresSeconds),
    'X-Amz-Content-Sha256': 'UNSIGNED-PAYLOAD',
  });
  const signed = await aws.sign(url.toString(), {
    method: 'PUT',
    aws: { signQuery: true },
  });
  return signed.url;
}

/**
 * Mints a short-lived SigV4 presigned `UploadPart` `PUT` URL (`X-Amz-Content-Sha256=UNSIGNED-PAYLOAD`).
 */
export async function presignUploadPart(
  env: Env,
  key: string,
  uploadId: string,
  partNumber: number,
  expiresSeconds = PRESIGN_EXPIRES_SECONDS,
): Promise<string> {
  const aws = createAwsClient(env);
  const url = buildObjectUrl(env, key, {
    partNumber: String(partNumber),
    uploadId,
    'X-Amz-Expires': String(expiresSeconds),
    'X-Amz-Content-Sha256': 'UNSIGNED-PAYLOAD',
  });
  const signed = await aws.sign(url.toString(), {
    method: 'PUT',
    aws: { signQuery: true },
  });
  return signed.url;
}

function extractXmlTag(xml: string, tag: string): string | null {
  const re = new RegExp(`<${tag}>([\\s\\S]*?)</${tag}>`);
  const m = xml.match(re);
  return m?.[1]?.trim() ?? null;
}

function escapeXml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

/** Worker-orchestrated S3 `CreateMultipartUpload`. */
export async function createMultipartUpload(
  env: Env,
  key: string,
  contentType: string,
): Promise<{ uploadId: string }> {
  const aws = createAwsClient(env);
  const url = buildObjectUrl(env, key, { uploads: '' });
  const res = await aws.fetch(url.toString(), {
    method: 'POST',
    headers: {
      'Content-Type': contentType,
    },
  });
  const text = await res.text();
  if (!res.ok) {
    throw new Error(`S3 CreateMultipartUpload failed (${res.status}): ${text}`);
  }
  const uploadId = extractXmlTag(text, 'UploadId');
  if (!uploadId) {
    throw new Error(`S3 CreateMultipartUpload missing <UploadId> in XML response: ${text}`);
  }
  return { uploadId };
}

/** Worker-orchestrated S3 `CompleteMultipartUpload`. */
export async function completeMultipartUpload(
  env: Env,
  key: string,
  uploadId: string,
  parts: ReadonlyArray<{ part_number: number; etag: string }>,
): Promise<{ etag: string }> {
  const aws = createAwsClient(env);
  const sorted = [...parts].sort((a, b) => a.part_number - b.part_number);
  const bodyXml =
    '<CompleteMultipartUpload>' +
    sorted
      .map((p) => {
        const cleanEtag = p.etag.startsWith('"') ? p.etag : `"${p.etag}"`;
        return `<Part><PartNumber>${p.part_number}</PartNumber><ETag>${escapeXml(cleanEtag)}</ETag></Part>`;
      })
      .join('') +
    '</CompleteMultipartUpload>';

  const url = buildObjectUrl(env, key, { uploadId });
  const res = await aws.fetch(url.toString(), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/xml',
    },
    body: bodyXml,
  });
  const text = await res.text();
  if (!res.ok) {
    throw new Error(`S3 CompleteMultipartUpload failed (${res.status}): ${text}`);
  }
  const etag = extractXmlTag(text, 'ETag') ?? res.headers.get('ETag') ?? '';
  return { etag: etag.replace(/&quot;/g, '"') };
}

/** Worker-orchestrated S3 `AbortMultipartUpload`. */
export async function abortMultipartUpload(env: Env, key: string, uploadId: string): Promise<void> {
  const aws = createAwsClient(env);
  const url = buildObjectUrl(env, key, { uploadId });
  const res = await aws.fetch(url.toString(), { method: 'DELETE' });
  if (!res.ok && res.status !== 404) {
    const text = await res.text();
    throw new Error(`S3 AbortMultipartUpload failed (${res.status}): ${text}`);
  }
}

/** Best-effort S3 `DELETE` used to clean up orphaned checkpoint objects on 409 Conflict. */
export async function deleteObjectBestEffort(env: Env, key: string): Promise<boolean> {
  try {
    const aws = createAwsClient(env);
    const url = buildObjectUrl(env, key);
    const res = await aws.fetch(url.toString(), { method: 'DELETE' });
    return res.ok || res.status === 404;
  } catch {
    return false;
  }
}

/**
 * Zero-buffering S3 `GET`/`HEAD` streaming proxy through the Worker.
 * - Forwards HTTP `Range` request header to B2/S3.
 * - Explicitly copies only safe range/entity response headers.
 * - Streams `b2Res.body` directly (`new Response(b2Res.body, ...)`) without buffering.
 */
export async function streamObjectGetOrHead(
  env: Env,
  key: string,
  method: 'GET' | 'HEAD',
  rangeHeader: string | null,
  extraHeaders?: Record<string, string>,
): Promise<Response> {
  const aws = createAwsClient(env);
  const url = buildObjectUrl(env, key);
  const reqHeaders = new Headers();
  if (rangeHeader) {
    reqHeaders.set('Range', rangeHeader);
  }
  const b2Res = await aws.fetch(url.toString(), {
    method,
    headers: reqHeaders,
  });

  const outHeaders = new Headers();
  for (const h of SAFE_STREAM_HEADERS) {
    const val = b2Res.headers.get(h);
    if (val !== null) {
      outHeaders.set(h, val);
    }
  }
  outHeaders.set('Cache-Control', 'private, no-store');
  if (extraHeaders) {
    for (const [k, v] of Object.entries(extraHeaders)) {
      outHeaders.set(k, v);
    }
  }

  return new Response(method === 'HEAD' ? null : b2Res.body, {
    status: b2Res.status,
    headers: outHeaders,
  });
}
