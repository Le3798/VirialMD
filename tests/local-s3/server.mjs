#!/usr/bin/env node
/**
 * Real AWS Signature Version 4 (SigV4)-verifying Local S3-Compatible Server for Phase 3.
 *
 * Used when Docker (MinIO) is unavailable on the host. Verifies real `aws4fetch` requests:
 *   - Header-signed SigV4 (`Authorization: AWS4-HMAC-SHA256 ...`) from Cloudflare Worker
 *   - Query-signed presigned URLs (`X-Amz-Algorithm=AWS4-HMAC-SHA256`, `X-Amz-Content-Sha256=UNSIGNED-PAYLOAD`)
 *     from direct browser-to-S3 `PUT` & multipart `UploadPart` uploads
 *   - CORS headers matching Backblaze B2 S3 rules (`Access-Control-Expose-Headers: ETag`)
 *   - Full multipart lifecycle (`CreateMultipartUpload`, `UploadPart`, `CompleteMultipartUpload`
 *     enforcing 5 MiB minimum non-final part size, `AbortMultipartUpload`)
 *   - `GET` / `HEAD` with HTTP `Range` (`206 Partial Content`, `Content-Range`, `Accept-Ranges`,
 *     `Content-Length`, `Content-Type`, `ETag`) and `DELETE`
 */

import http from 'node:http';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const MIN_MULTIPART_PART_BYTES = 5 * 1024 * 1024; // 5 MiB (Backblaze B2 S3 spec)

function sha256Hex(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function md5Buf(buf) {
  return crypto.createHash('md5').update(buf).digest();
}

function md5Hex(buf) {
  return crypto.createHash('md5').update(buf).digest('hex');
}

function hmacSha256(key, data) {
  return crypto.createHmac('sha256', key).update(data, 'utf8').digest();
}

function encodeRfc3986(str) {
  return encodeURIComponent(str).replace(/[!'()*]/g, (c) => '%' + c.charCodeAt(0).toString(16).toUpperCase());
}

function encodeS3CanonicalPath(pathname) {
  let decoded;
  try {
    decoded = decodeURIComponent(pathname.replace(/\+/g, ' '));
  } catch {
    decoded = pathname;
  }
  return encodeRfc3986(decoded).replace(/%2F/g, '/');
}

function buildCanonicalQueryString(searchParams, excludeKey = null) {
  const pairs = [];
  const seen = new Set();
  for (const [k, v] of searchParams.entries()) {
    if (!k || k === excludeKey) continue;
    if (seen.has(k)) continue;
    seen.add(k);
    pairs.push([encodeRfc3986(k), encodeRfc3986(v)]);
  }
  pairs.sort(([k1, v1], [k2, v2]) => (k1 < k2 ? -1 : k1 > k2 ? 1 : v1 < v2 ? -1 : v1 > v2 ? 1 : 0));
  return pairs.map(([k, v]) => `${k}=${v}`).join('&');
}

function constantTimeHexEqual(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string' || a.length !== b.length) return false;
  const ab = Buffer.from(a, 'utf8');
  const bb = Buffer.from(b, 'utf8');
  if (ab.length !== bb.length) return false;
  return crypto.timingSafeEqual(ab, bb);
}

function parseAmzDateMs(amzDate) {
  const m = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$/.exec(amzDate);
  if (!m) return null;
  return Date.UTC(
    Number(m[1]),
    Number(m[2]) - 1,
    Number(m[3]),
    Number(m[4]),
    Number(m[5]),
    Number(m[6]),
  );
}

function verifySigV4({ method, url, headers, body, accessKeyId, secretAccessKey, region }) {
  const params = url.searchParams;
  const isPresigned = params.has('X-Amz-Algorithm');

  let amzDate;
  let credStr;
  let signedHeadersList;
  let providedSig;
  let payloadHash;
  let canonicalQuery;

  if (isPresigned) {
    if (params.get('X-Amz-Algorithm') !== 'AWS4-HMAC-SHA256') {
      return { ok: false, reason: 'Unsupported X-Amz-Algorithm' };
    }
    amzDate = params.get('X-Amz-Date') ?? '';
    const credFull = params.get('X-Amz-Credential') ?? '';
    const expiresSec = Number(params.get('X-Amz-Expires') ?? '0');
    const signedHdrs = params.get('X-Amz-SignedHeaders') ?? '';
    providedSig = params.get('X-Amz-Signature') ?? '';
    const contentShaParam = params.get('X-Amz-Content-Sha256') ?? '';

    if (contentShaParam !== 'UNSIGNED-PAYLOAD') {
      return {
        ok: false,
        reason: `Presigned S3 request missing X-Amz-Content-Sha256=UNSIGNED-PAYLOAD (got "${contentShaParam}")`,
      };
    }

    const slashIdx = credFull.indexOf('/');
    if (slashIdx <= 0) return { ok: false, reason: 'Malformed X-Amz-Credential' };
    const reqAk = credFull.slice(0, slashIdx);
    credStr = credFull.slice(slashIdx + 1);
    if (reqAk !== accessKeyId) {
      return { ok: false, reason: `Unknown AccessKeyId "${reqAk}"` };
    }
    const tsMs = parseAmzDateMs(amzDate);
    if (tsMs === null || !Number.isFinite(expiresSec) || expiresSec <= 0) {
      return { ok: false, reason: 'Invalid X-Amz-Date or X-Amz-Expires' };
    }
    if (Date.now() > tsMs + expiresSec * 1000) {
      return { ok: false, reason: 'Presigned URL expired' };
    }

    signedHeadersList = signedHdrs.split(';').filter(Boolean);
    payloadHash = 'UNSIGNED-PAYLOAD';
    canonicalQuery = buildCanonicalQueryString(params, 'X-Amz-Signature');
  } else {
    const auth = headers['authorization'];
    if (typeof auth !== 'string' || !auth.startsWith('AWS4-HMAC-SHA256 ')) {
      return { ok: false, reason: 'Missing AWS4-HMAC-SHA256 Authorization header' };
    }
    const kv = {};
    for (const part of auth.slice('AWS4-HMAC-SHA256 '.length).split(',')) {
      const eq = part.indexOf('=');
      if (eq > 0) {
        kv[part.slice(0, eq).trim()] = part.slice(eq + 1).trim();
      }
    }
    const credFull = kv['Credential'] ?? '';
    const signedHdrs = kv['SignedHeaders'] ?? '';
    providedSig = kv['Signature'] ?? '';
    amzDate = String(headers['x-amz-date'] ?? '');

    const slashIdx = credFull.indexOf('/');
    if (slashIdx <= 0) return { ok: false, reason: 'Malformed Credential' };
    const reqAk = credFull.slice(0, slashIdx);
    credStr = credFull.slice(slashIdx + 1);
    if (reqAk !== accessKeyId) {
      return { ok: false, reason: `Unknown AccessKeyId "${reqAk}"` };
    }
    signedHeadersList = signedHdrs.split(';').filter(Boolean);
    const hdrSha = String(headers['x-amz-content-sha256'] ?? '');
    if (hdrSha === 'UNSIGNED-PAYLOAD') {
      payloadHash = 'UNSIGNED-PAYLOAD';
    } else if (hdrSha) {
      const actualHash = sha256Hex(body);
      if (!constantTimeHexEqual(hdrSha, actualHash)) {
        return { ok: false, reason: 'X-Amz-Content-Sha256 body hash mismatch' };
      }
      payloadHash = hdrSha;
    } else {
      payloadHash = sha256Hex(body);
    }
    canonicalQuery = buildCanonicalQueryString(params, null);
  }

  const credParts = credStr.split('/');
  if (
    credParts.length !== 4 ||
    credParts[0] !== amzDate.slice(0, 8) ||
    credParts[1] !== region ||
    credParts[2] !== 's3' ||
    credParts[3] !== 'aws4_request'
  ) {
    return { ok: false, reason: `Invalid credential scope "${credStr}"` };
  }

  const canonicalHeaders = signedHeadersList
    .map((h) => {
      const lower = h.toLowerCase();
      const rawVal = lower === 'host' ? String(headers['host'] ?? url.host) : String(headers[lower] ?? '');
      return `${lower}:${rawVal.trim().replace(/\s+/g, ' ')}`;
    })
    .join('\n');

  const canonicalPath = encodeS3CanonicalPath(url.pathname);
  const canonicalRequest = [
    method.toUpperCase(),
    canonicalPath,
    canonicalQuery,
    canonicalHeaders + '\n',
    signedHeadersList.join(';'),
    payloadHash,
  ].join('\n');

  const stringToSign = [
    'AWS4-HMAC-SHA256',
    amzDate,
    credStr,
    sha256Hex(Buffer.from(canonicalRequest, 'utf8')),
  ].join('\n');

  const kDate = hmacSha256(`AWS4${secretAccessKey}`, credParts[0]);
  const kRegion = hmacSha256(kDate, region);
  const kService = hmacSha256(kRegion, 's3');
  const kSigning = hmacSha256(kService, 'aws4_request');
  const expectedSig = hmacSha256(kSigning, stringToSign).toString('hex');

  if (!constantTimeHexEqual(providedSig, expectedSig)) {
    return { ok: false, reason: 'SignatureDoesNotMatch' };
  }
  return { ok: true, isPresigned };
}

function s3XmlError(code, message) {
  return `<?xml version="1.0" encoding="UTF-8"?><Error><Code>${code}</Code><Message>${message}</Message></Error>`;
}

function readRequestBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

function parseByteRange(rangeHeader, totalLen) {
  const m = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader.trim());
  if (!m) return null;
  const startStr = m[1];
  const endStr = m[2];
  if (startStr === '' && endStr === '') return null;
  let start;
  let end;
  if (startStr === '') {
    const suffix = Number(endStr);
    if (!Number.isFinite(suffix) || suffix <= 0) return null;
    start = Math.max(0, totalLen - suffix);
    end = totalLen - 1;
  } else {
    start = Number(startStr);
    end = endStr === '' ? totalLen - 1 : Math.min(totalLen - 1, Number(endStr));
  }
  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || start > end || start >= totalLen) {
    return null;
  }
  return { start, end };
}

export function createLocalS3Server(options = {}) {
  const accessKeyId = options.accessKeyId ?? process.env.S3_ACCESS_KEY_ID ?? 'virialmd-local-ak';
  const secretAccessKey = options.secretAccessKey ?? process.env.S3_SECRET_ACCESS_KEY ?? 'virialmd-local-sk-0123456789abcdef';
  const region = options.region ?? process.env.S3_REGION ?? 'us-west-004';
  const bucketName = options.bucket ?? process.env.S3_BUCKET ?? 'virialmd-local';
  const allowedOrigin = options.allowedOrigin ?? process.env.S3_ALLOWED_ORIGIN ?? 'http://127.0.0.1:4173';

  /** @type {Map<string, { bytes: Buffer, contentType: string, etag: string }>} */
  const objects = new Map();
  /** @type {Map<string, { key: string, contentType: string, parts: Map<number, { bytes: Buffer, etag: string, md5: Buffer }> }>} */
  const multiparts = new Map();

  const stats = {
    sigv4VerifiedCount: 0,
    sigv4PresignedVerifiedCount: 0,
    sigv4RejectedCount: 0,
    putCount: 0,
    getCount: 0,
    headCount: 0,
    range206Count: 0,
    deleteCount: 0,
    deletedKeys: [],
    multipartCreates: 0,
    multipartParts: 0,
    multipartCompletes: 0,
    multipartAborts: 0,
  };

  function applyCors(req, res) {
    const reqOrigin = req.headers.origin;
    if (reqOrigin) {
      res.setHeader('Access-Control-Allow-Origin', reqOrigin);
      res.setHeader('Vary', 'Origin');
    } else if (allowedOrigin) {
      res.setHeader('Access-Control-Allow-Origin', allowedOrigin);
    }
    res.setHeader('Access-Control-Allow-Methods', 'PUT, HEAD, GET, POST, DELETE, OPTIONS');
    res.setHeader(
      'Access-Control-Allow-Headers',
      'content-type, content-md5, x-amz-content-sha256, x-amz-date, authorization, range',
    );
    // Critical Backblaze B2 CORS rule: expose ETag so browser multipart UploadPart can read it!
    res.setHeader('Access-Control-Expose-Headers', 'ETag, Content-Range, Accept-Ranges, Content-Length, Content-Type');
    res.setHeader('Access-Control-Max-Age', '3600');
  }

  const server = http.createServer(async (req, res) => {
    applyCors(req, res);
    const method = (req.method ?? 'GET').toUpperCase();
    const host = req.headers.host ?? '127.0.0.1';
    const url = new URL(req.url ?? '/', `http://${host}`);

    if (method === 'OPTIONS') {
      res.statusCode = 204;
      res.end();
      return;
    }

    // Local test health & stats inspection endpoint (not an S3 bucket path)
    if (url.pathname === '/__health' && method === 'GET') {
      res.statusCode = 200;
      res.setHeader('Content-Type', 'application/json');
      res.end(
        JSON.stringify({
          ok: true,
          bucket: bucketName,
          objectCount: objects.size,
          objectKeys: Array.from(objects.keys()),
          activeMultiparts: multiparts.size,
          stats,
        }),
      );
      return;
    }

    const body = await readRequestBody(req);

    // Strictly verify AWS Signature Version 4 on every S3 request!
    const authCheck = verifySigV4({
      method,
      url,
      headers: req.headers,
      body,
      accessKeyId,
      secretAccessKey,
      region,
    });
    if (!authCheck.ok) {
      stats.sigv4RejectedCount++;
      res.statusCode = 403;
      res.setHeader('Content-Type', 'application/xml');
      res.end(s3XmlError('SignatureDoesNotMatch', authCheck.reason));
      return;
    }
    stats.sigv4VerifiedCount++;
    if (authCheck.isPresigned) {
      stats.sigv4PresignedVerifiedCount++;
    }

    // Parse `/<bucket>/<key>`
    const partsPath = url.pathname.replace(/^\/+/, '').split('/');
    const reqBucket = decodeURIComponent(partsPath[0] ?? '');
    const key = partsPath.slice(1).map((s) => decodeURIComponent(s)).join('/');
    if (reqBucket !== bucketName || !key) {
      res.statusCode = 404;
      res.setHeader('Content-Type', 'application/xml');
      res.end(s3XmlError('NoSuchBucket', `Bucket "${reqBucket}" or key "${key}" not found`));
      return;
    }

    const params = url.searchParams;

    // 1. CreateMultipartUpload (`POST /<bucket>/<key>?uploads`)
    if (method === 'POST' && params.has('uploads')) {
      const uploadId = `mpu_${crypto.randomBytes(16).toString('hex')}`;
      const contentType = String(req.headers['content-type'] ?? 'application/octet-stream');
      multiparts.set(uploadId, { key, contentType, parts: new Map() });
      stats.multipartCreates++;
      res.statusCode = 200;
      res.setHeader('Content-Type', 'application/xml');
      res.end(
        `<?xml version="1.0" encoding="UTF-8"?>` +
          `<InitiateMultipartUploadResult><Bucket>${bucketName}</Bucket><Key>${key}</Key><UploadId>${uploadId}</UploadId></InitiateMultipartUploadResult>`,
      );
      return;
    }

    // 2. UploadPart (`PUT /<bucket>/<key>?partNumber=N&uploadId=ID`)
    if (method === 'PUT' && params.has('uploadId') && params.has('partNumber')) {
      const uploadId = params.get('uploadId');
      const partNum = Number(params.get('partNumber'));
      const session = multiparts.get(uploadId);
      if (!session || session.key !== key) {
        res.statusCode = 404;
        res.setHeader('Content-Type', 'application/xml');
        res.end(s3XmlError('NoSuchUpload', 'Multipart upload not found'));
        return;
      }
      if (!Number.isInteger(partNum) || partNum < 1 || partNum > 10000) {
        res.statusCode = 400;
        res.setHeader('Content-Type', 'application/xml');
        res.end(s3XmlError('InvalidArgument', 'Invalid partNumber'));
        return;
      }
      const md5 = md5Buf(body);
      const etag = `"${md5.toString('hex')}"`;
      session.parts.set(partNum, { bytes: body, etag, md5 });
      stats.multipartParts++;
      res.statusCode = 200;
      res.setHeader('ETag', etag);
      res.end();
      return;
    }

    // 3. CompleteMultipartUpload (`POST /<bucket>/<key>?uploadId=ID`)
    if (method === 'POST' && params.has('uploadId')) {
      const uploadId = params.get('uploadId');
      const session = multiparts.get(uploadId);
      if (!session || session.key !== key) {
        res.statusCode = 404;
        res.setHeader('Content-Type', 'application/xml');
        res.end(s3XmlError('NoSuchUpload', 'Multipart upload not found'));
        return;
      }
      const xml = body.toString('utf8');
      const partRegex = /<Part>\s*<PartNumber>(\d+)<\/PartNumber>\s*<ETag>([^<]+)<\/ETag>\s*<\/Part>/g;
      const reqParts = [];
      let m;
      while ((m = partRegex.exec(xml)) !== null) {
        reqParts.push({
          partNumber: Number(m[1]),
          etag: m[2].replace(/&quot;/g, '"').trim(),
        });
      }
      if (reqParts.length === 0) {
        res.statusCode = 400;
        res.setHeader('Content-Type', 'application/xml');
        res.end(s3XmlError('MalformedXML', 'No parts in CompleteMultipartUpload XML'));
        return;
      }

      const buffers = [];
      const md5s = [];
      for (let i = 0; i < reqParts.length; i++) {
        const rp = reqParts[i];
        const stored = session.parts.get(rp.partNumber);
        if (!stored) {
          res.statusCode = 400;
          res.setHeader('Content-Type', 'application/xml');
          res.end(s3XmlError('InvalidPart', `Missing part ${rp.partNumber}`));
          return;
        }
        const normReq = rp.etag.replace(/^"|"$/g, '');
        const normStored = stored.etag.replace(/^"|"$/g, '');
        if (normReq !== normStored) {
          res.statusCode = 400;
          res.setHeader('Content-Type', 'application/xml');
          res.end(s3XmlError('InvalidPart', `ETag mismatch on part ${rp.partNumber}`));
          return;
        }
        const isFinal = i === reqParts.length - 1;
        if (!isFinal && stored.bytes.length < MIN_MULTIPART_PART_BYTES) {
          res.statusCode = 400;
          res.setHeader('Content-Type', 'application/xml');
          res.end(
            s3XmlError(
              'EntityTooSmall',
              `Part ${rp.partNumber} size ${stored.bytes.length} < 5 MiB minimum for non-final parts`,
            ),
          );
          return;
        }
        buffers.push(stored.bytes);
        md5s.push(stored.md5);
      }

      const combined = Buffer.concat(buffers);
      const compositeEtag = `"${md5Hex(Buffer.concat(md5s))}-${reqParts.length}"`;
      objects.set(key, {
        bytes: combined,
        contentType: session.contentType,
        etag: compositeEtag,
      });
      multiparts.delete(uploadId);
      stats.multipartCompletes++;
      res.statusCode = 200;
      res.setHeader('Content-Type', 'application/xml');
      res.setHeader('ETag', compositeEtag);
      res.end(
        `<?xml version="1.0" encoding="UTF-8"?>` +
          `<CompleteMultipartUploadResult><Bucket>${bucketName}</Bucket><Key>${key}</Key><ETag>${compositeEtag}</ETag></CompleteMultipartUploadResult>`,
      );
      return;
    }

    // 4. AbortMultipartUpload (`DELETE /<bucket>/<key>?uploadId=ID`)
    if (method === 'DELETE' && params.has('uploadId')) {
      const uploadId = params.get('uploadId');
      multiparts.delete(uploadId);
      stats.multipartAborts++;
      res.statusCode = 204;
      res.end();
      return;
    }

    // 5. Single-part PutObject (`PUT /<bucket>/<key>`)
    if (method === 'PUT') {
      const contentType = String(req.headers['content-type'] ?? 'application/octet-stream');
      const etag = `"${md5Hex(body)}"`;
      objects.set(key, { bytes: body, contentType, etag });
      stats.putCount++;
      res.statusCode = 200;
      res.setHeader('ETag', etag);
      res.end();
      return;
    }

    // 6. DeleteObject (`DELETE /<bucket>/<key>`)
    if (method === 'DELETE') {
      const existed = objects.delete(key);
      stats.deleteCount++;
      if (existed) {
        stats.deletedKeys.push(key);
      }
      res.statusCode = 204;
      res.end();
      return;
    }

    // 7. GetObject / HeadObject (`GET|HEAD /<bucket>/<key>`) with full HTTP `Range` support
    if (method === 'GET' || method === 'HEAD') {
      const obj = objects.get(key);
      if (!obj) {
        res.statusCode = 404;
        res.setHeader('Content-Type', 'application/xml');
        res.end(method === 'HEAD' ? undefined : s3XmlError('NoSuchKey', `Key "${key}" does not exist`));
        return;
      }

      if (method === 'HEAD') stats.headCount++;
      else stats.getCount++;

      res.setHeader('Accept-Ranges', 'bytes');
      res.setHeader('Content-Type', obj.contentType);
      res.setHeader('ETag', obj.etag);

      const rangeHeader = req.headers['range'];
      if (typeof rangeHeader === 'string' && rangeHeader.trim()) {
        const parsed = parseByteRange(rangeHeader, obj.bytes.length);
        if (!parsed) {
          res.statusCode = 416;
          res.setHeader('Content-Range', `bytes */${obj.bytes.length}`);
          res.end();
          return;
        }
        const slice = obj.bytes.subarray(parsed.start, parsed.end + 1);
        stats.range206Count++;
        res.statusCode = 206;
        res.setHeader('Content-Range', `bytes ${parsed.start}-${parsed.end}/${obj.bytes.length}`);
        res.setHeader('Content-Length', String(slice.length));
        res.end(method === 'HEAD' ? undefined : slice);
        return;
      }

      res.statusCode = 200;
      res.setHeader('Content-Length', String(obj.bytes.length));
      res.end(method === 'HEAD' ? undefined : obj.bytes);
      return;
    }

    res.statusCode = 405;
    res.end();
  });

  return { server, objects, multiparts, stats };
}

// Standalone CLI execution
if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const port = Number(process.env.S3_PORT ?? '9009');
  const host = process.env.S3_HOST ?? '127.0.0.1';
  const { server } = createLocalS3Server();
  server.listen(port, host, () => {
    console.log(`[LocalS3] SigV4-verifying S3 server listening on http://${host}:${port}`);
  });
}
