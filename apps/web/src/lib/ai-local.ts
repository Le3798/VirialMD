/**
 * Summary-Level AI Copilot Client (`apps/web`).
 *
 * - Strictly submits ONLY computed summary statistics (never raw atomic coordinates).
 * - In default Local-First zero-cloud mode (`useCloudProxy = false`), runs the identical
 *   deterministic summary interpreter locally with ZERO network calls (`/api/*` untouched!).
 * - When `useCloudProxy = true` (opt-in Worker deployment or `AI_MOCK_MODE=1` test), posts
 *   strictly the sanitized summary to same-origin `POST /api/ai/interpret`.
 */

import {
  buildDeterministicInterpretation,
  detectRawCoordinatesInPayload,
  type AiDeepLinkChip,
  type AiInterpretationResponse,
  type AiSummaryPayload,
} from '../../../worker/src/ai-interpret.ts';

export type { AiDeepLinkChip, AiInterpretationResponse, AiSummaryPayload };

export async function requestAiInterpretation(
  summary: AiSummaryPayload,
  useCloudProxy: boolean,
): Promise<AiInterpretationResponse> {
  // Defense-in-depth client-side guard: never transmit raw coordinates
  const rawErr = detectRawCoordinatesInPayload(summary);
  if (rawErr) {
    throw new Error(`Refusing to submit raw coordinates to AI interpreter: ${rawErr}`);
  }

  if (!useCloudProxy) {
    return buildDeterministicInterpretation(summary);
  }

  const res = await fetch('/api/ai/interpret', {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ summary }),
  });
  const text = await res.text();
  let parsed: unknown = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    parsed = { message: text };
  }
  if (!res.ok) {
    const msg =
      typeof parsed === 'object' && parsed !== null && 'message' in parsed
        ? String((parsed as { message: unknown }).message)
        : `HTTP ${res.status}`;
    throw new Error(`AI proxy error (${res.status}): ${msg}`);
  }
  return parsed as AiInterpretationResponse;
}
