# Security Policy

## Scope

This policy covers VirialMD's browser runtime (`apps/web`, `packages/*`) and optional self-hostable cloud sync backend (`apps/worker`), including:

- **Authentication & Session Hygiene:** Pure Web Crypto `PBKDF2-SHA256` (`100_000` iterations, 16-byte CSPRNG per-user salt, constant-time verification) and `HMAC-SHA256` signed JWTs stored in `HttpOnly; Secure; SameSite=Lax; Path=/` cookies on a same-origin `/api/*` deployment.
- **CSRF & Authorization:** Strict `Origin` header validation on state-changing (`POST`, `PUT`, `DELETE`) requests and strict `user_id` ownership checks on every D1 query and object endpoint.
- **Backblaze B2 Presigning & Secret Isolation:** Short-lived presigned `PUT` URLs (`X-Amz-Content-Sha256=UNSIGNED-PAYLOAD`) scoped to immutable object keys (`checkpoints/{sim_id}/step_{step}_{nonce}.chk`), Worker-proxied streaming downloads keeping B2 credentials private on the server, and AI API keys isolated strictly in Worker environment secrets.
- **Checkpoint & Input Integrity:** SHA-256 verification of every `VMDCHK01` binary checkpoint prior to GPU buffer upload, plus strict bounds checks in parsers and WGSL GPU diagnostic watchdogs.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities. Report vulnerabilities privately via GitHub Security Advisories for this repository, including:

1. Affected component (`apps/worker`, `packages/wgsl-physics`, `packages/wasm-io`, etc.)
2. Minimal reproduction steps or proof-of-concept
3. Potential impact assessment

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
