export interface Env {
  DB: D1Database;
  JWT_SECRET: string;
  B2_ENDPOINT: string;
  B2_REGION: string;
  B2_BUCKET: string;
  B2_ACCESS_KEY_ID: string;
  B2_SECRET_ACCESS_KEY: string;
  /** Optional comma-separated list of trusted same-origin frontend origins (e.g. Vite dev proxy origin). */
  ALLOWED_ORIGIN?: string;
  /** Optional external LLM endpoint for Phase 4 AI summary interpretation. */
  AI_API_URL?: string;
  AI_API_KEY?: string;
  /** Set to "true" for deterministic mock/stub AI interpretation in tests. */
  AI_MOCK_MODE?: string;
}
