/**
 * Pure Web Crypto (`SubtleCrypto`) Authentication, Session Cookies & CSRF Protection
 * matching ARCHITECTURE.md Section 5.4 and SECURITY.md:
 *   - PBKDF2-SHA256 strictly pinned to 100_000 iterations (CF Workers Web Crypto cap)
 *   - 16-byte CSPRNG per-user salts + constant-time byte comparison
 *   - HMAC-SHA256 signed JWTs (`sub`, `iat`, `exp`) in `HttpOnly; SameSite=Lax; Path=/` cookies
 *     (`Secure` enforced on HTTPS, relaxed strictly on local `http://localhost` / `http://127.0.0.1`)
 *   - Origin-header CSRF enforcement on state-changing requests
 */

import type { Env } from './env.ts';

export const PBKDF2_ITERATIONS = 100_000;
export const SALT_BYTES = 16;
export const DERIVED_KEY_BYTES = 32;
export const SESSION_COOKIE_NAME = 'virialmd_session';
export const SESSION_TTL_SECONDS = 7 * 24 * 60 * 60; // 7 days

const encoder = new TextEncoder();
const decoder = new TextDecoder();

export function randomHex(byteLen: number): string {
  const bytes = new Uint8Array(byteLen);
  crypto.getRandomValues(bytes);
  return bytesToHex(bytes);
}

export function bytesToHex(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i]!.toString(16).padStart(2, '0');
  }
  return out;
}

export function hexToBytes(hex: string): Uint8Array | null {
  if (hex.length % 2 !== 0 || !/^[0-9a-fA-F]*$/.test(hex)) {
    return null;
  }
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

/** Constant-time equality over fixed-length byte arrays (never short-circuits). */
export function constantTimeEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    diff |= a[i]! ^ b[i]!;
  }
  return diff === 0;
}

function base64UrlEncode(bytes: Uint8Array): string {
  let bin = '';
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]!);
  }
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

function base64UrlDecode(str: string): Uint8Array | null {
  if (!/^[A-Za-z0-9_-]+$/.test(str)) return null;
  const padLen = (4 - (str.length % 4)) % 4;
  const b64 = str.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat(padLen);
  try {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  } catch {
    return null;
  }
}

async function derivePbkdf2Sha256(password: string, salt: Uint8Array): Promise<Uint8Array> {
  const keyMaterial = await crypto.subtle.importKey(
    'raw',
    encoder.encode(password),
    { name: 'PBKDF2' },
    false,
    ['deriveBits'],
  );
  const saltCopy = new Uint8Array(salt.byteLength);
  saltCopy.set(salt);
  const bits = await crypto.subtle.deriveBits(
    {
      name: 'PBKDF2',
      hash: 'SHA-256',
      salt: saltCopy,
      iterations: PBKDF2_ITERATIONS,
    },
    keyMaterial,
    DERIVED_KEY_BYTES * 8,
  );
  return new Uint8Array(bits);
}

export async function hashPassword(password: string): Promise<{ hashHex: string; saltHex: string }> {
  const salt = new Uint8Array(SALT_BYTES);
  crypto.getRandomValues(salt);
  const derived = await derivePbkdf2Sha256(password, salt);
  return {
    hashHex: bytesToHex(derived),
    saltHex: bytesToHex(salt),
  };
}

export async function verifyPassword(
  password: string,
  storedHashHex: string,
  storedSaltHex: string,
): Promise<boolean> {
  const salt = hexToBytes(storedSaltHex);
  const storedHash = hexToBytes(storedHashHex);
  if (!salt || !storedHash || salt.length !== SALT_BYTES || storedHash.length !== DERIVED_KEY_BYTES) {
    return false;
  }
  const derived = await derivePbkdf2Sha256(password, salt);
  return constantTimeEqual(derived, storedHash);
}

async function importHmacKey(secret: string): Promise<CryptoKey> {
  if (!secret || secret.length < 16) {
    throw new Error('JWT_SECRET must be configured with at least 16 characters.');
  }
  return crypto.subtle.importKey(
    'raw',
    encoder.encode(secret),
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign'],
  );
}

export interface JwtClaims {
  sub: string;
  email: string;
  iat: number;
  exp: number;
}

export async function signJwt(
  claims: { sub: string; email: string },
  secret: string,
  ttlSeconds = SESSION_TTL_SECONDS,
): Promise<string> {
  const now = Math.floor(Date.now() / 1000);
  const payload: JwtClaims = {
    sub: claims.sub,
    email: claims.email,
    iat: now,
    exp: now + ttlSeconds,
  };
  const headerB64 = base64UrlEncode(encoder.encode(JSON.stringify({ alg: 'HS256', typ: 'JWT' })));
  const payloadB64 = base64UrlEncode(encoder.encode(JSON.stringify(payload)));
  const signingInput = `${headerB64}.${payloadB64}`;
  const key = await importHmacKey(secret);
  const sigBuf = await crypto.subtle.sign('HMAC', key, encoder.encode(signingInput));
  const sigB64 = base64UrlEncode(new Uint8Array(sigBuf));
  return `${signingInput}.${sigB64}`;
}

export async function verifyJwt(token: string, secret: string): Promise<JwtClaims | null> {
  const parts = token.split('.');
  if (parts.length !== 3) return null;
  const [headerB64, payloadB64, sigB64] = parts as [string, string, string];

  const headerBytes = base64UrlDecode(headerB64);
  const payloadBytes = base64UrlDecode(payloadB64);
  const sigBytes = base64UrlDecode(sigB64);
  if (!headerBytes || !payloadBytes || !sigBytes || sigBytes.length !== 32) {
    return null;
  }

  let header: { alg?: unknown; typ?: unknown };
  try {
    header = JSON.parse(decoder.decode(headerBytes)) as { alg?: unknown; typ?: unknown };
  } catch {
    return null;
  }
  if (header.alg !== 'HS256') return null;

  const key = await importHmacKey(secret);
  const expectedSigBuf = await crypto.subtle.sign(
    'HMAC',
    key,
    encoder.encode(`${headerB64}.${payloadB64}`),
  );
  if (!constantTimeEqual(sigBytes, new Uint8Array(expectedSigBuf))) {
    return null;
  }

  let claims: Partial<JwtClaims>;
  try {
    claims = JSON.parse(decoder.decode(payloadBytes)) as Partial<JwtClaims>;
  } catch {
    return null;
  }
  const now = Math.floor(Date.now() / 1000);
  if (
    typeof claims.sub !== 'string' ||
    !claims.sub ||
    typeof claims.email !== 'string' ||
    typeof claims.iat !== 'number' ||
    typeof claims.exp !== 'number' ||
    claims.exp <= now
  ) {
    return null;
  }
  return claims as JwtClaims;
}

export function extractCookie(request: Request, name: string): string | null {
  const cookieHeader = request.headers.get('Cookie');
  if (!cookieHeader) return null;
  const pairs = cookieHeader.split(';');
  for (const raw of pairs) {
    const idx = raw.indexOf('=');
    if (idx < 0) continue;
    const k = raw.slice(0, idx).trim();
    if (k === name) {
      return raw.slice(idx + 1).trim();
    }
  }
  return null;
}

function isLocalHttpUrl(url: URL): boolean {
  return (
    url.protocol === 'http:' &&
    (url.hostname === 'localhost' || url.hostname === '127.0.0.1' || url.hostname === '[::1]')
  );
}

export function buildSessionCookie(request: Request, token: string, maxAgeSeconds = SESSION_TTL_SECONDS): string {
  const url = new URL(request.url);
  const secure = !isLocalHttpUrl(url);
  const attrs = [
    `${SESSION_COOKIE_NAME}=${token}`,
    'HttpOnly',
    'SameSite=Lax',
    'Path=/',
    `Max-Age=${maxAgeSeconds}`,
  ];
  if (secure) {
    attrs.push('Secure');
  }
  return attrs.join('; ');
}

export function buildClearSessionCookie(request: Request): string {
  return buildSessionCookie(request, '', 0);
}

export async function authenticateRequest(request: Request, env: Env): Promise<JwtClaims | null> {
  const token = extractCookie(request, SESSION_COOKIE_NAME);
  if (!token) return null;
  return verifyJwt(token, env.JWT_SECRET);
}

/**
 * Lightweight CSRF Origin validation for state-changing requests (`POST`, `PUT`, `DELETE`, `PATCH`).
 * Rejects missing or untrusted `Origin` headers with `false` (caller responds 403 Forbidden).
 */
export function verifyCsrfOrigin(request: Request, env: Env): boolean {
  const method = request.method.toUpperCase();
  if (method === 'GET' || method === 'HEAD' || method === 'OPTIONS') {
    return true;
  }
  const originHeader = request.headers.get('Origin');
  if (!originHeader) {
    return false;
  }
  let parsedOrigin: string;
  try {
    parsedOrigin = new URL(originHeader).origin;
  } catch {
    return false;
  }

  const allowed = new Set<string>([new URL(request.url).origin]);
  if (env.ALLOWED_ORIGIN) {
    for (const part of env.ALLOWED_ORIGIN.split(',')) {
      const trimmed = part.trim();
      if (!trimmed) continue;
      try {
        allowed.add(new URL(trimmed).origin);
      } catch {
        // Ignore malformed configured origin entry
      }
    }
  }
  return allowed.has(parsedOrigin);
}
