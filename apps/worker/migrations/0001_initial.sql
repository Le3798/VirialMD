-- VirialMD D1 Initial Schema (ARCHITECTURE.md Section 5.4)
-- Respects all Cloudflare D1 limits:
--   - All binary checkpoints & trajectory chunks live in Backblaze B2 (rows stay < 64 KiB, well under 2 MB cap)
--   - Keyset pagination indexes on (sim_id, id) for trajectories & metrics
--   - latest_step initialized to -1 so step 0 commits cleanly via `WHERE latest_step < ?`

CREATE TABLE IF NOT EXISTS users (
  id            TEXT PRIMARY KEY,
  email         TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  password_salt TEXT NOT NULL,
  created_at    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS simulations (
  id                    TEXT PRIMARY KEY,
  user_id               TEXT NOT NULL REFERENCES users(id),
  name                  TEXT NOT NULL,
  engine_version        TEXT NOT NULL,
  config_json           TEXT NOT NULL,
  input_bundle_key      TEXT,
  session_token         TEXT,
  session_locked_at     INTEGER,
  latest_step           INTEGER NOT NULL DEFAULT -1,
  latest_checkpoint_key TEXT,
  status                TEXT NOT NULL DEFAULT 'idle',
  created_at            INTEGER NOT NULL,
  updated_at            INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_simulations_user ON simulations(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS checkpoints (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  sim_id      TEXT NOT NULL REFERENCES simulations(id),
  user_id     TEXT NOT NULL,
  step        INTEGER NOT NULL,
  b2_key      TEXT NOT NULL UNIQUE,
  sha256      TEXT NOT NULL,
  byte_length INTEGER NOT NULL,
  created_at  INTEGER NOT NULL,
  UNIQUE(sim_id, step)
);
CREATE INDEX IF NOT EXISTS idx_checkpoints_sim_id ON checkpoints(sim_id, id);

CREATE TABLE IF NOT EXISTS trajectory_chunks (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  sim_id      TEXT NOT NULL REFERENCES simulations(id),
  user_id     TEXT NOT NULL,
  chunk_index INTEGER NOT NULL,
  start_step  INTEGER NOT NULL,
  end_step    INTEGER NOT NULL,
  frame_count INTEGER NOT NULL,
  b2_key      TEXT NOT NULL UNIQUE,
  byte_length INTEGER NOT NULL,
  created_at  INTEGER NOT NULL,
  UNIQUE(sim_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_traj_sim_id ON trajectory_chunks(sim_id, id);

CREATE TABLE IF NOT EXISTS metric_samples (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  sim_id    TEXT NOT NULL REFERENCES simulations(id),
  user_id   TEXT NOT NULL,
  step      INTEGER NOT NULL,
  time_ps   REAL NOT NULL,
  e_tot     REAL NOT NULL,
  e_pot     REAL NOT NULL,
  e_kin     REAL NOT NULL,
  temp_k    REAL NOT NULL,
  press_bar REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_metrics_sim_id ON metric_samples(sim_id, id);
