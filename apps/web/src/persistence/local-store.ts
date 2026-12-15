/**
 * Local-First Persistence Store (`virialmd_local_v1`) matching ARCHITECTURE.md Section 5.3.
 *
 * Works 100% offline/locally with ZERO Cloudflare, Backblaze B2, or AI environment variables.
 * - IndexedDB stores `sessions`, `checkpoints`, `trajectory_chunks`, and `metrics`.
 * - Binary payloads strictly larger than `opfsThresholdBytes` (default 32 MiB) spill
 *   transparently to the Origin Private File System (OPFS), while IndexedDB holds the
 *   metadata and `opfs_path` pointer.
 */

export const LOCAL_DB_NAME = 'virialmd_local_v1';
export const LOCAL_DB_VERSION = 1;
export const DEFAULT_OPFS_THRESHOLD_BYTES = 32 * 1024 * 1024; // 32 MiB

export type SyncMode = 'local' | 'cloud';

export interface LocalSessionRecord {
  id: string;
  name: string;
  source: string;
  config_json: string;
  latest_step: number;
  sync_mode: SyncMode;
  cloud_sim_id?: string;
  updated_at: number;
}

export interface LocalCheckpointRecord {
  key: string; // "${session_id}:${step}"
  session_id: string;
  step: number;
  sha256: string;
  byte_length: number;
  blob?: ArrayBuffer;
  opfs_path?: string;
  created_at: number;
}

export interface LocalTrajectoryChunkRecord {
  key: string; // "${session_id}:${chunk_idx}"
  session_id: string;
  chunk_idx: number;
  start_step: number;
  end_step: number;
  frame_count: number;
  byte_length: number;
  blob?: ArrayBuffer;
  opfs_path?: string;
  created_at: number;
}

export interface LocalMetricRecord {
  key: string; // "${session_id}:${step}"
  session_id: string;
  step: number;
  time_ps: number;
  e_tot: number;
  e_pot: number;
  e_kin: number;
  temp_k: number;
  press_bar: number;
}

function idbReq<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('IndexedDB request failed'));
  });
}

function idbTxDone(tx: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed'));
    tx.onabort = () => reject(tx.error ?? new Error('IndexedDB transaction aborted'));
  });
}

function sanitizeOpfsSegment(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9._-]/g, '_');
}

async function isOpfsSupported(): Promise<boolean> {
  return (
    typeof navigator !== 'undefined' &&
    Boolean(navigator.storage) &&
    typeof navigator.storage.getDirectory === 'function'
  );
}

async function writeOpfsFile(relPath: string, bytes: Uint8Array): Promise<void> {
  const root = await navigator.storage.getDirectory();
  const segments = relPath.split('/').filter(Boolean);
  if (segments.length === 0) {
    throw new Error(`Invalid OPFS relative path: ${relPath}`);
  }
  let dir = root;
  for (let i = 0; i < segments.length - 1; i++) {
    dir = await dir.getDirectoryHandle(segments[i]!, { create: true });
  }
  const fileHandle = await dir.getFileHandle(segments[segments.length - 1]!, { create: true });
  const writable = await fileHandle.createWritable();
  // Create a clean ArrayBuffer copy to satisfy strict BufferSource typing
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  await writable.write(copy);
  await writable.close();
}

async function readOpfsFile(relPath: string): Promise<Uint8Array> {
  const root = await navigator.storage.getDirectory();
  const segments = relPath.split('/').filter(Boolean);
  let dir = root;
  for (let i = 0; i < segments.length - 1; i++) {
    dir = await dir.getDirectoryHandle(segments[i]!, { create: false });
  }
  const fileHandle = await dir.getFileHandle(segments[segments.length - 1]!, { create: false });
  const file = await fileHandle.getFile();
  const ab = await file.arrayBuffer();
  return new Uint8Array(ab);
}

async function removeOpfsTree(dirName: string): Promise<void> {
  if (!(await isOpfsSupported())) return;
  try {
    const root = await navigator.storage.getDirectory();
    await root.removeEntry(dirName, { recursive: true });
  } catch {
    // Ignore NotFoundError when OPFS directory was never created
  }
}

export interface LocalStoreOptions {
  dbName?: string;
  /** Threshold in bytes above which binary payloads spill to OPFS (default: 32 MiB). */
  opfsThresholdBytes?: number;
}

export class VirialLocalStore {
  readonly dbName: string;
  readonly opfsThresholdBytes: number;
  private dbPromise: Promise<IDBDatabase> | null = null;

  constructor(options: LocalStoreOptions = {}) {
    this.dbName = options.dbName ?? LOCAL_DB_NAME;
    this.opfsThresholdBytes = options.opfsThresholdBytes ?? DEFAULT_OPFS_THRESHOLD_BYTES;
  }

  private open(): Promise<IDBDatabase> {
    if (this.dbPromise) return this.dbPromise;
    this.dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open(this.dbName, LOCAL_DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains('sessions')) {
          const s = db.createObjectStore('sessions', { keyPath: 'id' });
          s.createIndex('by_updated_at', 'updated_at');
        }
        if (!db.objectStoreNames.contains('checkpoints')) {
          const c = db.createObjectStore('checkpoints', { keyPath: 'key' });
          c.createIndex('by_session', 'session_id');
        }
        if (!db.objectStoreNames.contains('trajectory_chunks')) {
          const t = db.createObjectStore('trajectory_chunks', { keyPath: 'key' });
          t.createIndex('by_session', 'session_id');
        }
        if (!db.objectStoreNames.contains('metrics')) {
          const m = db.createObjectStore('metrics', { keyPath: 'key' });
          m.createIndex('by_session', 'session_id');
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error(`Failed to open IndexedDB ${this.dbName}`));
    });
    return this.dbPromise;
  }

  async close(): Promise<void> {
    if (!this.dbPromise) return;
    const db = await this.dbPromise;
    db.close();
    this.dbPromise = null;
  }

  async saveSession(session: LocalSessionRecord): Promise<void> {
    const db = await this.open();
    const tx = db.transaction('sessions', 'readwrite');
    tx.objectStore('sessions').put(session);
    await idbTxDone(tx);
  }

  async getSession(id: string): Promise<LocalSessionRecord | null> {
    const db = await this.open();
    const tx = db.transaction('sessions', 'readonly');
    const res = await idbReq<LocalSessionRecord | undefined>(tx.objectStore('sessions').get(id));
    return res ?? null;
  }

  async listSessions(): Promise<LocalSessionRecord[]> {
    const db = await this.open();
    const tx = db.transaction('sessions', 'readonly');
    const all = await idbReq<LocalSessionRecord[]>(tx.objectStore('sessions').getAll());
    return all.sort((a, b) => b.updated_at - a.updated_at);
  }

  /**
   * Persists a `VMDCHK01` binary checkpoint locally.
   * Payloads strictly larger than `opfsThresholdBytes` (default 32 MiB) spill automatically to OPFS.
   */
  async saveCheckpoint(params: {
    sessionId: string;
    step: number;
    sha256: string;
    bytes: Uint8Array;
  }): Promise<{ record: LocalCheckpointRecord; storedInOpfs: boolean }> {
    const key = `${params.sessionId}:${params.step}`;
    const byteLength = params.bytes.byteLength;
    const useOpfs = byteLength > this.opfsThresholdBytes && (await isOpfsSupported());

    let blob: ArrayBuffer | undefined;
    let opfsPath: string | undefined;
    if (useOpfs) {
      opfsPath = `${this.dbName}/checkpoints/${sanitizeOpfsSegment(key)}.chk`;
      await writeOpfsFile(opfsPath, params.bytes);
    } else {
      const copy = new Uint8Array(byteLength);
      copy.set(params.bytes);
      blob = copy.buffer;
    }

    const record: LocalCheckpointRecord = {
      key,
      session_id: params.sessionId,
      step: params.step,
      sha256: params.sha256,
      byte_length: byteLength,
      blob,
      opfs_path: opfsPath,
      created_at: Date.now(),
    };

    const db = await this.open();
    const tx = db.transaction(['checkpoints', 'sessions'], 'readwrite');
    tx.objectStore('checkpoints').put(record);
    const sessStore = tx.objectStore('sessions');
    const existing = await idbReq<LocalSessionRecord | undefined>(sessStore.get(params.sessionId));
    if (existing) {
      existing.latest_step = Math.max(existing.latest_step, params.step);
      existing.updated_at = Date.now();
      sessStore.put(existing);
    }
    await idbTxDone(tx);
    return { record, storedInOpfs: useOpfs };
  }

  async loadCheckpoint(
    sessionId: string,
    step?: number,
  ): Promise<{ record: LocalCheckpointRecord; bytes: Uint8Array } | null> {
    const db = await this.open();
    const tx = db.transaction('checkpoints', 'readonly');
    const store = tx.objectStore('checkpoints');
    let record: LocalCheckpointRecord | undefined;

    if (step !== undefined) {
      record = await idbReq<LocalCheckpointRecord | undefined>(store.get(`${sessionId}:${step}`));
    } else {
      const idx = store.index('by_session');
      const all = await idbReq<LocalCheckpointRecord[]>(idx.getAll(sessionId));
      all.sort((a, b) => b.step - a.step);
      record = all[0];
    }
    if (!record) return null;

    if (record.opfs_path) {
      const bytes = await readOpfsFile(record.opfs_path);
      return { record, bytes };
    }
    if (!record.blob) {
      throw new Error(`Corrupt local checkpoint record ${record.key}: neither blob nor opfs_path present.`);
    }
    return { record, bytes: new Uint8Array(record.blob.slice(0)) };
  }

  async listCheckpoints(sessionId: string): Promise<LocalCheckpointRecord[]> {
    const db = await this.open();
    const tx = db.transaction('checkpoints', 'readonly');
    const all = await idbReq<LocalCheckpointRecord[]>(
      tx.objectStore('checkpoints').index('by_session').getAll(sessionId),
    );
    return all.sort((a, b) => a.step - b.step);
  }

  /**
   * Persists a `VMDTRJ01` trajectory chunk locally (with > 32 MiB automatic OPFS spillover).
   */
  async saveTrajectoryChunk(params: {
    sessionId: string;
    chunkIdx: number;
    startStep: number;
    endStep: number;
    frameCount: number;
    bytes: Uint8Array;
  }): Promise<{ record: LocalTrajectoryChunkRecord; storedInOpfs: boolean }> {
    const key = `${params.sessionId}:${params.chunkIdx}`;
    const byteLength = params.bytes.byteLength;
    const useOpfs = byteLength > this.opfsThresholdBytes && (await isOpfsSupported());

    let blob: ArrayBuffer | undefined;
    let opfsPath: string | undefined;
    if (useOpfs) {
      opfsPath = `${this.dbName}/trajectories/${sanitizeOpfsSegment(key)}.trj`;
      await writeOpfsFile(opfsPath, params.bytes);
    } else {
      const copy = new Uint8Array(byteLength);
      copy.set(params.bytes);
      blob = copy.buffer;
    }

    const record: LocalTrajectoryChunkRecord = {
      key,
      session_id: params.sessionId,
      chunk_idx: params.chunkIdx,
      start_step: params.startStep,
      end_step: params.endStep,
      frame_count: params.frameCount,
      byte_length: byteLength,
      blob,
      opfs_path: opfsPath,
      created_at: Date.now(),
    };

    const db = await this.open();
    const tx = db.transaction('trajectory_chunks', 'readwrite');
    tx.objectStore('trajectory_chunks').put(record);
    await idbTxDone(tx);
    return { record, storedInOpfs: useOpfs };
  }

  async loadTrajectoryChunk(
    sessionId: string,
    chunkIdx: number,
  ): Promise<{ record: LocalTrajectoryChunkRecord; bytes: Uint8Array } | null> {
    const db = await this.open();
    const tx = db.transaction('trajectory_chunks', 'readonly');
    const record = await idbReq<LocalTrajectoryChunkRecord | undefined>(
      tx.objectStore('trajectory_chunks').get(`${sessionId}:${chunkIdx}`),
    );
    if (!record) return null;

    if (record.opfs_path) {
      const bytes = await readOpfsFile(record.opfs_path);
      return { record, bytes };
    }
    if (!record.blob) {
      throw new Error(`Corrupt local trajectory record ${record.key}`);
    }
    return { record, bytes: new Uint8Array(record.blob.slice(0)) };
  }

  async saveMetrics(samples: readonly LocalMetricRecord[]): Promise<void> {
    if (samples.length === 0) return;
    const db = await this.open();
    const tx = db.transaction('metrics', 'readwrite');
    const store = tx.objectStore('metrics');
    for (const s of samples) {
      store.put(s);
    }
    await idbTxDone(tx);
  }

  async listMetrics(sessionId: string): Promise<LocalMetricRecord[]> {
    const db = await this.open();
    const tx = db.transaction('metrics', 'readonly');
    const all = await idbReq<LocalMetricRecord[]>(
      tx.objectStore('metrics').index('by_session').getAll(sessionId),
    );
    return all.sort((a, b) => a.step - b.step);
  }

  /** Completely wipes IndexedDB `virialmd_local_v1` and any spilled OPFS files (e.g., clean cloud resume test). */
  async wipeAll(): Promise<void> {
    await this.close();
    await removeOpfsTree(this.dbName);
    await new Promise<void>((resolve, reject) => {
      const req = indexedDB.deleteDatabase(this.dbName);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error ?? new Error(`Failed to delete IndexedDB ${this.dbName}`));
      req.onblocked = () => resolve();
    });
  }
}
