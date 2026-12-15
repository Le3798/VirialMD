import { expect, test } from '@playwright/test';

const FORCE_FALLBACK = process.env.VIRIALMD_FORCE_FALLBACK === '1';
const CI_SWIFTSHADER = Boolean(process.env.CI) && FORCE_FALLBACK;
const WORKER_URL = process.env.VIRIALMD_WORKER_URL ?? 'http://127.0.0.1:8787';
const S3_URL = process.env.VIRIALMD_S3_URL ?? 'http://127.0.0.1:9009';
const HARNESS_PORT = process.env.VIRIALMD_HARNESS_PORT ?? '4173';
const HARNESS_ORIGIN = `http://127.0.0.1:${HARNESS_PORT}`;

function relL2Error(actual: readonly number[], ref: readonly number[]): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < ref.length; i++) {
    const d = actual[i]! - ref[i]!;
    num += d * d;
    den += ref[i]! * ref[i]!;
  }
  return Math.sqrt(num / den);
}

function relL2ErrorMic(
  actual: readonly number[],
  ref: readonly number[],
  boxL: [number, number, number],
): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < ref.length; i++) {
    const L = boxL[i % 3]!;
    let d = actual[i]! - ref[i]!;
    if (d > 0.5 * L) d -= L;
    if (d < -0.5 * L) d += L;
    num += d * d;
    den += ref[i]! * ref[i]!;
  }
  return Math.sqrt(num / den);
}

async function fetchS3Health(): Promise<{
  ok: boolean;
  bucket: string;
  objectCount: number;
  objectKeys: string[];
  activeMultiparts: number;
  stats: {
    sigv4VerifiedCount: number;
    sigv4PresignedVerifiedCount: number;
    sigv4RejectedCount: number;
    putCount: number;
    getCount: number;
    headCount: number;
    range206Count: number;
    deleteCount: number;
    deletedKeys: string[];
    multipartCreates: number;
    multipartParts: number;
    multipartCompletes: number;
    multipartAborts: number;
  };
}> {
  const res = await fetch(`${S3_URL}/__health`);
  if (!res.ok) throw new Error(`S3 health failed (${res.status})`);
  return (await res.json()) as ReturnType<typeof fetchS3Health> extends Promise<infer T> ? T : never;
}

test.describe.serial('Phase 3: Local-First Persistence, Cloud Sync, Checkpointing & Cross-Adapter Resume', () => {
  test.beforeEach(async ({ page }) => {
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        console.error('[Browser console.error]', msg.text());
      }
    });
    await page.goto('/tests/e2e/harness/index.html');
    await page.waitForFunction(() => Boolean(window.__virialmd));
  });

  test('Gate 1: Zero-Cloud Local-First Mode (IndexedDB virialmd_local_v1 + >32 MiB OPFS Spillover + SHA-256 Tamper Rejection)', async ({
    page,
  }) => {
    // Hard-block all cloud `/api/*` and S3 URLs to prove 100% zero-cloud local execution!
    let cloudRequestsAttempted = 0;
    await page.route('**/api/**', (route) => {
      cloudRequestsAttempted++;
      return route.abort();
    });
    await page.route(`${S3_URL}/**`, (route) => {
      cloudRequestsAttempted++;
      return route.abort();
    });

    const g1Mid = CI_SWIFTSHADER ? 15 : 50;
    const g1Extra = CI_SWIFTSHADER ? 20 : 200;
    const res = await page.evaluate(
      async ({ fallback, mid, extra }) => {
        const store = window.__virialmd.createLocalStore();
        await store.wipeAll();

        // 1A. Run uninterrupted reference 0 -> mid + extra steps on local GPU
        await window.__virialmd.init(fallback);
        await window.__virialmd.loadOracleArgon();
        const refRun = await window.__virialmd.runSteps(mid + extra, 0);
        const refPos = new Uint32Array(refRun.state.posRawU32);
        const refVel = new Uint32Array(refRun.state.velImgRawU32);
        const refETot = refRun.state.telemetry.eTotKjMol;
        const refRebuilds = refRun.state.telemetry.rebuildCount;
        window.__virialmd.destroy();

        // 1B. Run 0 -> mid (mid-interval), save VMDCHK01 + session + metrics + VMDTRJ01 to IndexedDB
        const diag = await window.__virialmd.init(fallback);
        await window.__virialmd.loadOracleArgon();
        await window.__virialmd.runSteps(mid, 0);
      const chk = await window.__virialmd.captureCheckpointVmdChk01();
      const trajFrame = await window.__virialmd.captureTrajectoryFrame();
      const trajChunk = await window.__virialmd.encodeTrajectoryChunk(1372, [trajFrame], 0.001);

      const sessionId = 'local-argon-001';
      await store.saveSession({
        id: sessionId,
        name: 'Local Argon NVE',
        source: 'preset:argon',
        config_json: JSON.stringify({ nAtoms: 1372, dtPs: 0.001 }),
        latest_step: -1,
        sync_mode: 'local',
        updated_at: Date.now(),
      });
      const savedChk = await store.saveCheckpoint({
        sessionId,
        step: chk.raw.step,
        sha256: chk.sha256Hex,
        bytes: chk.bytes,
      });
      await store.saveTrajectoryChunk({
        sessionId,
        chunkIdx: 0,
        startStep: trajChunk.header.start_step,
        endStep: trajChunk.header.end_step,
        frameCount: trajChunk.header.frame_count,
        bytes: trajChunk.bytes,
      });
      await store.saveMetrics([
        {
          key: `${sessionId}:${chk.raw.step}`,
          session_id: sessionId,
          step: chk.raw.step,
          time_ps: chk.telemetry.timePs,
          e_tot: chk.telemetry.eTotKjMol,
          e_pot: chk.telemetry.ePotKjMol,
          e_kin: chk.telemetry.eKinKjMol,
          temp_k: chk.telemetry.temperatureK,
          press_bar: chk.telemetry.pressureBar,
        },
      ]);
      window.__virialmd.destroy();

      // 1C. Reload from IndexedDB `virialmd_local_v1`, test SHA-256 tamper rejection, then resume 50 -> 250
      const loadedSession = await store.getSession(sessionId);
      const loadedChk = await store.loadCheckpoint(sessionId);
      const loadedTraj = await store.loadTrajectoryChunk(sessionId, 0);
      const loadedMetrics = await store.listMetrics(sessionId);
      if (!loadedChk || !loadedTraj || !loadedSession) {
        throw new Error('Failed to read persisted Local-First records from IndexedDB');
      }

      // Flip 1 bit in checkpoint payload -> MUST reject with SHA-256 error BEFORE GPU upload
      const tampered = loadedChk.bytes.slice();
      tampered[300] = tampered[300]! ^ 0x01;
      let tamperRejected = false;
      let tamperErrMsg = '';
      try {
        await window.__virialmd.decodeCheckpointOnly(tampered);
      } catch (err) {
        tamperRejected = true;
        tamperErrMsg = err instanceof Error ? err.message : String(err);
      }

      // Restore valid checkpoint onto fresh GPU worker and continue mid -> mid + extra
      await window.__virialmd.init(fallback);
      await window.__virialmd.loadOracleArgon();
      await window.__virialmd.restoreCheckpointVmdChk01(loadedChk.bytes);
      const resumedRun = await window.__virialmd.runSteps(extra, 0);
      window.__virialmd.destroy();

      let posBitDiffs = 0;
      for (let i = 0; i < refPos.length; i++) {
        if (refPos[i] !== resumedRun.state.posRawU32[i]) posBitDiffs++;
      }
      let velBitDiffs = 0;
      for (let i = 0; i < refVel.length; i++) {
        if (refVel[i] !== resumedRun.state.velImgRawU32[i]) velBitDiffs++;
      }

      // 1D. Real > 32 MiB OPFS spillover test (33 MiB payload against default 32 MiB threshold!)
      const bigSize = 33 * 1024 * 1024;
      const bigBytes = new Uint8Array(bigSize);
      // Deterministic sparse non-zero pattern across entire 33 MiB buffer
      for (let off = 0; off < bigSize; off += 4096) {
        bigBytes[off] = (off * 31) & 0xff;
        bigBytes[off + 1] = ((off >>> 12) * 17) & 0xff;
      }
      bigBytes[bigSize - 1] = 0xa5;
      const bigSha = await window.__virialmd.sha256Hex(bigBytes);
      const opfsSaved = await store.saveCheckpoint({
        sessionId: 'local-opfs-spill-test',
        step: 999,
        sha256: bigSha,
        bytes: bigBytes,
      });
      const opfsLoaded = await store.loadCheckpoint('local-opfs-spill-test', 999);
      const opfsLoadedSha = opfsLoaded ? await window.__virialmd.sha256Hex(opfsLoaded.bytes) : '';

      await store.wipeAll();

      return {
        adapter: `${diag.adapter.vendor}/${diag.adapter.architecture}`,
        dbName: store.dbName,
        defaultOpfsThresholdBytes: store.opfsThresholdBytes,
        syncMode: loadedSession.sync_mode,
        sessionLatestStep: loadedSession.latest_step,
        checkpointBytes: chk.bytes.byteLength,
        checkpointMagic: new TextDecoder().decode(chk.bytes.subarray(0, 8)),
        smallStoredInOpfs: savedChk.storedInOpfs,
        trajChunkBytes: loadedTraj.bytes.byteLength,
        metricsCount: loadedMetrics.length,
        tamperRejected,
        tamperErrMsg,
        posBitDiffs,
        velBitDiffs,
        refRebuilds,
        resumedRebuilds: resumedRun.state.telemetry.rebuildCount,
        refETot,
        resumedETot: resumedRun.state.telemetry.eTotKjMol,
        opfsStoredInOpfs: opfsSaved.storedInOpfs,
        opfsPath: opfsSaved.record.opfs_path ?? null,
        opfsIdbBlobOmitted: opfsSaved.record.blob === undefined,
        opfsByteLen: opfsLoaded?.bytes.byteLength ?? 0,
        opfsShaMatch: opfsLoadedSha === bigSha,
      };
    }, { fallback: FORCE_FALLBACK, mid: g1Mid, extra: g1Extra });

    console.log('\n[Phase 3 Gate 1 — Zero-Cloud Local-First IndexedDB + OPFS]', {
      ...res,
      cloudRequestsAttempted,
    });

    expect(cloudRequestsAttempted).toBe(0);
    expect(res.dbName).toBe('virialmd_local_v1');
    expect(res.defaultOpfsThresholdBytes).toBe(32 * 1024 * 1024);
    expect(res.syncMode).toBe('local');
    expect(res.sessionLatestStep).toBe(g1Mid);
    expect(res.checkpointMagic).toBe('VMDCHK01');
    expect(res.smallStoredInOpfs).toBe(false);
    expect(res.trajChunkBytes).toBeGreaterThan(64);
    expect(res.metricsCount).toBe(1);
    expect(res.tamperRejected).toBe(true);
    expect(res.tamperErrMsg).toContain('SHA-256');
    expect(res.posBitDiffs).toBe(0);
    expect(res.velBitDiffs).toBe(0);
    expect(res.resumedRebuilds).toBe(res.refRebuilds);
    expect(res.resumedETot).toBe(res.refETot);
    expect(res.opfsStoredInOpfs).toBe(true);
    expect(res.opfsPath).toBeTruthy();
    expect(res.opfsIdbBlobOmitted).toBe(true);
    expect(res.opfsByteLen).toBe(33 * 1024 * 1024);
    expect(res.opfsShaMatch).toBe(true);
  });

  test('Gate 2: Worker Web Crypto Auth, CSRF Origin, User Ownership, latest_step=-1, Lock Takeover & 409 Conflict (Before & After /lock) + Orphan S3 Cleanup', async ({
    page,
    browser,
  }) => {
    // 2A. Verify CSRF Origin rejection directly against Worker (missing Origin AND untrusted Origin -> 403)
    const csrfMissingRes = await fetch(`${WORKER_URL}/api/auth/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email: 'csrf1@virialmd.test', password: 'password123' }),
    });
    expect(csrfMissingRes.status).toBe(403);

    const csrfBadOriginRes = await fetch(`${WORKER_URL}/api/auth/register`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Origin: 'https://evil-attacker.example',
      },
      body: JSON.stringify({ email: 'csrf2@virialmd.test', password: 'password123' }),
    });
    expect(csrfBadOriginRes.status).toBe(403);

    // 2B. Run full auth + simulation + step-0 commit + 409 before/after lock takeover + metrics/keyset in browser
    const aliceResult = await page.evaluate(async () => {
      const api = window.__virialmd.createCloudClient('/api');
      const email = `alice_${Date.now()}@virialmd.test`;
      const password = 'SuperSecurePassword!2026';

      // Register & verify HttpOnly cookie works on /auth/me (and is invisible to document.cookie!)
      const reg = await api.register(email, password);
      const cookieVisibleInJs = document.cookie.includes('virialmd_session');
      const me1 = await api.me();

      // Logout -> verify /auth/me returns 401 -> wrong password returns 401 -> right password logs back in
      await api.logout();
      let meAfterLogoutStatus = 0;
      try {
        await api.me();
      } catch (err) {
        if (window.__virialmd.isCloudApiError(err)) meAfterLogoutStatus = err.status;
      }
      let wrongPwStatus = 0;
      try {
        await api.login(email, 'wrong-password-123');
      } catch (err) {
        if (window.__virialmd.isCloudApiError(err)) wrongPwStatus = err.status;
      }
      const loginOk = await api.login(email, password);

      // Create simulation -> verify latest_step === -1 so step 0 commits cleanly!
      const created = await api.createSimulation({
        name: 'Lock Conflict & Step-0 Test',
        configJson: JSON.stringify({ ensemble: 'NVE', dtPs: 0.001 }),
      });
      const simId = created.simulation.id;
      const tokenA = created.session_token;
      const initialLatestStep = created.simulation.latest_step;

      // Commit step 0 (proves latest_step = -1 allows step 0!)
      const step0Bytes = new Uint8Array(512).fill(0x11);
      const step0Sha = await window.__virialmd.sha256Hex(step0Bytes);
      const step0Upload = await api.uploadCheckpoint({
        simId,
        sessionToken: tokenA,
        step: 0,
        sha256: step0Sha,
        bytes: step0Bytes,
      });

      // 409 BEFORE /lock #1: duplicate step 0 with valid tokenA -> 409 Conflict
      let dupStep0Status = 0;
      try {
        await api.presignCheckpoint({
          simId,
          sessionToken: tokenA,
          step: 0,
          byteLength: step0Bytes.byteLength,
          sha256: step0Sha,
        });
      } catch (err) {
        if (window.__virialmd.isCloudApiError(err)) dupStep0Status = err.status;
      }

      // 409 BEFORE /lock #2: bogus/stale token on step 5 presign & commit -> 409 Conflict without mutating D1
      let bogusPresignStatus = 0;
      try {
        await api.presignCheckpoint({
          simId,
          sessionToken: 'stale-bogus-token-before-lock',
          step: 5,
          byteLength: 512,
          sha256: step0Sha,
        });
      } catch (err) {
        if (window.__virialmd.isCloudApiError(err)) bogusPresignStatus = err.status;
      }
      let bogusCommitStatus = 0;
      try {
        await api.commitCheckpoint({
          simId,
          sessionToken: 'stale-bogus-token-before-lock',
          step: 5,
          b2Key: `checkpoints/${simId}/step_5_fake.chk`,
          sha256: step0Sha,
          byteLength: 512,
        });
      } catch (err) {
        if (window.__virialmd.isCloudApiError(err)) bogusCommitStatus = err.status;
      }

      // MID-FLIGHT RACE & LOCK TAKEOVER:
      // Machine A presigns & uploads step 10 to S3 using tokenA
      const step10Bytes = new Uint8Array(768).fill(0x22);
      const step10Sha = await window.__virialmd.sha256Hex(step10Bytes);
      const presignedA = await api.presignCheckpoint({
        simId,
        sessionToken: tokenA,
        step: 10,
        byteLength: step10Bytes.byteLength,
        sha256: step10Sha,
      });
      const putA = await fetch(presignedA.url, {
        method: 'PUT',
        headers: { 'Content-Type': presignedA.content_type },
        body: step10Bytes,
      });
      if (!putA.ok) throw new Error(`Put A failed (${putA.status})`);

      // Machine B explicitly calls POST /api/simulations/:id/lock -> revokes tokenA!
      const lockB = await api.acquireLock(simId);
      const tokenB = lockB.session_token;

      // Machine B uploads & commits step 20 cleanly
      const step20Bytes = new Uint8Array(1024).fill(0x33);
      const step20Sha = await window.__virialmd.sha256Hex(step20Bytes);
      const commitB = await api.uploadCheckpoint({
        simId,
        sessionToken: tokenB,
        step: 20,
        sha256: step20Sha,
        bytes: step20Bytes,
      });

      // Now Machine A tries to commit its in-flight step 10 with revoked tokenA -> MUST return 409 + orphan delete!
      let staleCommitAfterLockStatus = 0;
      let staleCommitAfterLockBody: unknown = null;
      try {
        await api.commitCheckpoint({
          simId,
          sessionToken: tokenA,
          step: 10,
          b2Key: presignedA.b2_key,
          sha256: step10Sha,
          byteLength: step10Bytes.byteLength,
        });
      } catch (err) {
        if (window.__virialmd.isCloudApiError(err)) {
          staleCommitAfterLockStatus = err.status;
          staleCommitAfterLockBody = err.body;
        }
      }

      // Machine A also tries to presign step 30 with revoked tokenA -> MUST return 409!
      let stalePresignAfterLockStatus = 0;
      try {
        await api.presignCheckpoint({
          simId,
          sessionToken: tokenA,
          step: 30,
          byteLength: 512,
          sha256: step20Sha,
        });
      } catch (err) {
        if (window.__virialmd.isCloudApiError(err)) stalePresignAfterLockStatus = err.status;
      }

      // Verify D1 state was NOT mutated and latest checkpoint is still Machine B's step 20!
      const simAfter = await api.getSimulation(simId);
      const dlLatest = await api.downloadCheckpoint(simId, 'latest');
      const dlLatestSha = await window.__virialmd.sha256Hex(dlLatest.bytes);

      // Verify batched metrics write (> 120 rows => tests < 100 bound params/stmt chunking) & keyset pagination
      const samples = Array.from({ length: 125 }, (_, i) => ({
        step: i * 10,
        time_ps: i * 0.01,
        e_tot: -5500 + i * 0.01,
        e_pot: -6200 + i * 0.01,
        e_kin: 700,
        temp_k: 94.4,
        press_bar: 1.0,
      }));
      const metricIns = await api.uploadMetrics(simId, samples);
      const collectedSteps: number[] = [];
      let afterId = 0;
      let pages = 0;
      while (true) {
        const pg = await api.listMetrics(simId, afterId, 40);
        pages++;
        for (const s of pg.samples) collectedSteps.push(s.step);
        if (pg.next_after_id === null) break;
        afterId = pg.next_after_id;
      }

      return {
        userId: reg.user.id,
        meEmail: me1.user.email,
        loginEmail: loginOk.user.email,
        cookieVisibleInJs,
        meAfterLogoutStatus,
        wrongPwStatus,
        simId,
        initialLatestStep,
        step0LatestStep: step0Upload.latestStep,
        dupStep0Status,
        bogusPresignStatus,
        bogusCommitStatus,
        tokenAChanged: tokenA !== tokenB,
        orphanKey: presignedA.b2_key,
        step20Key: commitB.b2Key,
        staleCommitAfterLockStatus,
        staleCommitAfterLockBody,
        stalePresignAfterLockStatus,
        finalLatestStep: simAfter.simulation.latest_step,
        finalLatestKey: simAfter.simulation.latest_checkpoint_key,
        dlLatestShaMatchesStep20: dlLatestSha === step20Sha,
        metricInserted: metricIns.inserted,
        metricKeysetCount: collectedSteps.length,
        metricKeysetPages: pages,
        metricKeysetFirst: collectedSteps[0],
        metricKeysetLast: collectedSteps[collectedSteps.length - 1],
      };
    });

    // 2C. Strict user_id ownership isolation: second independent user (Bob) in fresh browser context -> 404!
    const bobCtx = await browser.newContext();
    const bobPage = await bobCtx.newPage();
    await bobPage.goto('/tests/e2e/harness/index.html');
    await bobPage.waitForFunction(() => Boolean(window.__virialmd));
    const bobChecks = await bobPage.evaluate(async (aliceSimId) => {
      const api = window.__virialmd.createCloudClient('/api');
      await api.register(`bob_${Date.now()}@virialmd.test`, 'AnotherStrongPass!2026');
      const tryStatus = async (fn: () => Promise<unknown>) => {
        try {
          await fn();
          return 200;
        } catch (err) {
          return window.__virialmd.isCloudApiError(err) ? err.status : -1;
        }
      };
      return {
        getSim: await tryStatus(() => api.getSimulation(aliceSimId)),
        lockSim: await tryStatus(() => api.acquireLock(aliceSimId)),
        downloadChk: await tryStatus(() => api.downloadCheckpoint(aliceSimId, 'latest')),
        listTraj: await tryStatus(() => api.listTrajectoryChunks(aliceSimId)),
        listMetrics: await tryStatus(() => api.listMetrics(aliceSimId)),
      };
    }, aliceResult.simId);
    await bobCtx.close();

    // 2D. Verify S3 server actually deleted Machine A's orphaned object & preserved Machine B's step 20
    const s3Health = await fetchS3Health();

    console.log('\n[Phase 3 Gate 2 — Worker Auth, CSRF, User Ownership, Lock Takeover & 409 Conflict]', {
      csrfMissingStatus: csrfMissingRes.status,
      csrfBadOriginStatus: csrfBadOriginRes.status,
      cookieVisibleInJs: aliceResult.cookieVisibleInJs,
      initialLatestStep: aliceResult.initialLatestStep,
      step0LatestStep: aliceResult.step0LatestStep,
      dupStep0Status: aliceResult.dupStep0Status,
      bogusPresignStatus: aliceResult.bogusPresignStatus,
      bogusCommitStatus: aliceResult.bogusCommitStatus,
      staleCommitAfterLockStatus: aliceResult.staleCommitAfterLockStatus,
      stalePresignAfterLockStatus: aliceResult.stalePresignAfterLockStatus,
      finalLatestStep: aliceResult.finalLatestStep,
      orphanDeletedOnS3: s3Health.stats.deletedKeys.includes(aliceResult.orphanKey),
      step20PresentOnS3: s3Health.objectKeys.includes(aliceResult.step20Key),
      bobOwnershipStatuses: bobChecks,
      metricKeysetPages: aliceResult.metricKeysetPages,
      sigv4VerifiedCount: s3Health.stats.sigv4VerifiedCount,
      sigv4RejectedCount: s3Health.stats.sigv4RejectedCount,
    });

    expect(aliceResult.cookieVisibleInJs).toBe(false);
    expect(aliceResult.meAfterLogoutStatus).toBe(401);
    expect(aliceResult.wrongPwStatus).toBe(401);
    expect(aliceResult.meEmail).toBe(aliceResult.loginEmail);
    expect(aliceResult.initialLatestStep).toBe(-1);
    expect(aliceResult.step0LatestStep).toBe(0);
    expect(aliceResult.dupStep0Status).toBe(409);
    expect(aliceResult.bogusPresignStatus).toBe(409);
    expect(aliceResult.bogusCommitStatus).toBe(409);
    expect(aliceResult.tokenAChanged).toBe(true);
    expect(aliceResult.staleCommitAfterLockStatus).toBe(409);
    expect(aliceResult.stalePresignAfterLockStatus).toBe(409);
    expect(aliceResult.finalLatestStep).toBe(20);
    expect(aliceResult.finalLatestKey).toBe(aliceResult.step20Key);
    expect(aliceResult.dlLatestShaMatchesStep20).toBe(true);
    expect(s3Health.stats.deletedKeys).toContain(aliceResult.orphanKey);
    expect(s3Health.objectKeys).not.toContain(aliceResult.orphanKey);
    expect(s3Health.objectKeys).toContain(aliceResult.step20Key);
    expect(bobChecks).toEqual({
      getSim: 404,
      lockSim: 404,
      downloadChk: 404,
      listTraj: 404,
      listMetrics: 404,
    });
    expect(aliceResult.metricInserted).toBe(125);
    expect(aliceResult.metricKeysetCount).toBe(125);
    expect(aliceResult.metricKeysetPages).toBe(4);
    expect(aliceResult.metricKeysetFirst).toBe(0);
    expect(aliceResult.metricKeysetLast).toBe(1240);
  });

  test('Gate 3: Mid-Interval Cloud Same-Adapter Bitwise-Identical Resume at T + 1000 on RTX 3050 (Full Local Wipe + S3 Reload)', async ({
    page,
    context,
  }) => {
    if (CI_SWIFTSHADER) test.setTimeout(300_000);
    const email = `resume_${Date.now()}@virialmd.test`;
    const password = 'ResumeBitwisePassword!2026';
    const T_PAUSE = CI_SWIFTSHADER ? 20 : 250; // Intentionally mid-interval between neighbor rebuilds!
    const RESUME_STEPS = CI_SWIFTSHADER ? 20 : 1000;

    // 3A. Run uninterrupted reference (0 -> 1250) AND pause-and-upload at T=250 on RTX 3050
    const phaseA = await page.evaluate(
      async ({ fallback, emailAddr, pw, tPause, extraSteps }) => {
        // 1. Uninterrupted reference run (0 -> T + 1000)
        const diag = await window.__virialmd.init(fallback);
        await window.__virialmd.loadOracleArgon();
        const refRun = await window.__virialmd.runSteps(tPause + extraSteps, 0);
        const refPos = Array.from(refRun.state.posRawU32);
        const refVel = Array.from(refRun.state.velImgRawU32);
        const refTel = refRun.state.telemetry;
        window.__virialmd.destroy();

        // 2. Interrupted run: 0 -> T_PAUSE (mid-interval), capture VMDCHK01, upload to Worker + S3
        await window.__virialmd.init(fallback);
        await window.__virialmd.loadOracleArgon();
        const midRun = await window.__virialmd.runSteps(tPause, 0);
        const chk = await window.__virialmd.captureCheckpointVmdChk01();
        window.__virialmd.destroy();

        // Prove we paused genuinely mid-interval (pos(T) != r_ref!)
        let maxRefDiff = 0;
        const posF32 = new Float32Array(chk.raw.posHiU32.buffer, chk.raw.posHiU32.byteOffset, chk.raw.posHiU32.length);
        const refF32 = new Float32Array(
          chk.raw.rRefHiU32.buffer,
          chk.raw.rRefHiU32.byteOffset,
          chk.raw.rRefHiU32.length,
        );
        const L = midRun.state.telemetry.boxLengthsNm[0];
        for (let i = 0; i < posF32.length; i++) {
          let d = Math.abs(posF32[i]! - refF32[i]!);
          if (d > 0.5 * L) d = L - d;
          if (d > maxRefDiff) maxRefDiff = d;
        }

        const api = window.__virialmd.createCloudClient('/api');
        await api.register(emailAddr, pw);
        const sim = await api.createSimulation({
          name: 'Argon 1372 Mid-Interval Cloud Resume',
          configJson: JSON.stringify({ system: 'argon_1372', tPause, extraSteps }),
        });
        const uploaded = await api.uploadCheckpoint({
          simId: sim.simulation.id,
          sessionToken: sim.session_token,
          step: chk.raw.step,
          sha256: chk.sha256Hex,
          bytes: chk.bytes,
        });

        // Also seed local IndexedDB to make sure our wipe removes real local data!
        const localStore = window.__virialmd.createLocalStore();
        await localStore.saveCheckpoint({
          sessionId: 'stale-local-cache',
          step: chk.raw.step,
          sha256: chk.sha256Hex,
          bytes: chk.bytes,
        });

        return {
          adapter: diag.adapter,
          simId: sim.simulation.id,
          uploadedKey: uploaded.b2Key,
          checkpointBytes: chk.bytes.byteLength,
          checkpointSha256: chk.sha256Hex,
          midStep: chk.raw.step,
          midRebuilds: chk.raw.rebuildCount,
          maxRefDiffNm: maxRefDiff,
          refPos,
          refVel,
          refTel,
        };
      },
      { fallback: FORCE_FALLBACK, emailAddr: email, pw: password, tPause: T_PAUSE, extraSteps: RESUME_STEPS },
    );

    // 3B. Completely wipe ALL local browser state (IndexedDB, OPFS, storage, cookies) & reload fresh page!
    await page.evaluate(async () => {
      const store = window.__virialmd.createLocalStore();
      await store.wipeAll();
      localStorage.clear();
      sessionStorage.clear();
    });
    await context.clearCookies();
    await page.goto('/tests/e2e/harness/index.html');
    await page.waitForFunction(() => Boolean(window.__virialmd));

    // 3C. Log back in, explicitly call POST /lock, download checkpoint through Worker from S3,
    //     verify SHA-256, reconstruct neighbor list from (r_ref, box_ref) + recompute F(T), run 1000 steps!
    const phaseB = await page.evaluate(
      async ({ fallback, emailAddr, pw, simId, expectedSha, extraSteps }) => {
        // Verify local IndexedDB is 100% empty before cloud reload!
        const localStore = window.__virialmd.createLocalStore();
        const localSessionsBefore = await localStore.listSessions();

        const api = window.__virialmd.createCloudClient('/api');
        await api.login(emailAddr, pw);
        const lock = await api.acquireLock(simId);
        const dl = await api.downloadCheckpoint(simId, 'latest');

        await window.__virialmd.init(fallback);
        await window.__virialmd.loadOracleArgon();
        const restored = await window.__virialmd.restoreCheckpointVmdChk01(dl.bytes);
        const run = await window.__virialmd.runSteps(extraSteps, 0);
        window.__virialmd.destroy();

        return {
          localSessionsBefore: localSessionsBefore.length,
          lockLatestStep: lock.latest_step,
          shaHeaderMatches: dl.sha256Header === expectedSha,
          decodedShaMatches: restored.sha256Hex === expectedSha,
          restoredStep: restored.telemetry.step,
          restoredRebuilds: restored.telemetry.rebuildCount,
          resumedPos: Array.from(run.state.posRawU32),
          resumedVel: Array.from(run.state.velImgRawU32),
          resumedTel: run.state.telemetry,
        };
      },
      {
        fallback: FORCE_FALLBACK,
        emailAddr: email,
        pw: password,
        simId: phaseA.simId,
        expectedSha: phaseA.checkpointSha256,
        extraSteps: RESUME_STEPS,
      },
    );

    let posBitDiffs = 0;
    for (let i = 0; i < phaseA.refPos.length; i++) {
      if (phaseA.refPos[i] !== phaseB.resumedPos[i]) posBitDiffs++;
    }
    let velBitDiffs = 0;
    for (let i = 0; i < phaseA.refVel.length; i++) {
      if (phaseA.refVel[i] !== phaseB.resumedVel[i]) velBitDiffs++;
    }

    console.log('\n[Phase 3 Gate 3 — Mid-Interval Cloud Bitwise Resume (T=250 -> T+1000=1250)]', {
      adapter: `${phaseA.adapter.vendor}/${phaseA.adapter.architecture} (fallback=${phaseA.adapter.isFallbackAdapter})`,
      midStep: phaseA.midStep,
      midRebuilds: phaseA.midRebuilds,
      maxPosMinusRRefNm: Number(phaseA.maxRefDiffNm.toFixed(5)),
      checkpointBytes: phaseA.checkpointBytes,
      localSessionsAfterWipe: phaseB.localSessionsBefore,
      shaVerified: phaseB.shaHeaderMatches && phaseB.decodedShaMatches,
      posWords: phaseA.refPos.length,
      velWords: phaseA.refVel.length,
      posBitDiffs,
      velBitDiffs,
      rebuildsRef: phaseA.refTel.rebuildCount,
      rebuildsResumed: phaseB.resumedTel.rebuildCount,
      ePotRef: phaseA.refTel.ePotKjMol,
      ePotResumed: phaseB.resumedTel.ePotKjMol,
      eKinRef: phaseA.refTel.eKinKjMol,
      eKinResumed: phaseB.resumedTel.eKinKjMol,
      eTotRef: phaseA.refTel.eTotKjMol,
      eTotResumed: phaseB.resumedTel.eTotKjMol,
      watchdog: phaseB.resumedTel.watchdog,
    });

    expect(phaseA.midRebuilds).toBeGreaterThanOrEqual(CI_SWIFTSHADER ? 1 : 2);
    expect(phaseA.maxRefDiffNm).toBeGreaterThan(0.005); // Proves strictly mid-interval (pos != r_ref)!
    expect(phaseB.localSessionsBefore).toBe(0);
    expect(phaseB.lockLatestStep).toBe(T_PAUSE);
    expect(phaseB.shaHeaderMatches).toBe(true);
    expect(phaseB.decodedShaMatches).toBe(true);
    expect(phaseB.restoredStep).toBe(T_PAUSE);
    expect(phaseB.restoredRebuilds).toBe(phaseA.midRebuilds);
    expect(phaseB.resumedTel.step).toBe(T_PAUSE + RESUME_STEPS);
    expect(posBitDiffs).toBe(0);
    expect(velBitDiffs).toBe(0);
    expect(phaseB.resumedTel.rebuildCount).toBe(phaseA.refTel.rebuildCount);
    expect(phaseB.resumedTel.ePotKjMol).toBe(phaseA.refTel.ePotKjMol);
    expect(phaseB.resumedTel.eKinKjMol).toBe(phaseA.refTel.eKinKjMol);
    expect(phaseB.resumedTel.eTotKjMol).toBe(phaseA.refTel.eTotKjMol);
    expect(phaseB.resumedTel.watchdog.cellOverflow).toBe(0);
    expect(phaseB.resumedTel.watchdog.nlistOverflow).toBe(0);
    expect(phaseB.resumedTel.watchdog.nanInfDetected).toBe(0);

    // 3D. Bonus rigor: Stochastic NVT/NPT (V-rescale + Anisotropic Parrinello-Rahman + Philox PRNG)
    //     mid-interval bitwise resume (T=100 -> T+200=300) proving H != H_ref, pr_vh, and Philox counters match 0-bit-diff!
    const nptPause = CI_SWIFTSHADER ? 8 : 100;
    const nptExtra = CI_SWIFTSHADER ? 10 : 200;
    const nptCheck = await page.evaluate(async ({ fallback, pauseSteps, extraSteps }) => {
      const nptOpts = {
        thermostat: 'v_rescale' as const,
        barostat: 'parrinello_rahman' as const,
        prAnisotropic: true,
        targetTempK: 94.4,
        tauTPs: 0.5,
        targetPressBar: 1.0,
        tauPPs: 2.0,
        compressibilityBarInv: 4.5e-5,
        prngSeed: [0x33330001, 0x33330002] as [number, number],
      };

      // Uninterrupted stochastic PR NPT run
      await window.__virialmd.init(fallback);
      await window.__virialmd.loadOracleArgon(nptOpts);
      const refRun = await window.__virialmd.runSteps(pauseSteps + extraSteps, 0);
      const refPos = new Uint32Array(refRun.state.posRawU32);
      const refVel = new Uint32Array(refRun.state.velImgRawU32);
      const refBoxH = refRun.state.telemetry.boxHNm;
      const refRebuilds = refRun.state.telemetry.rebuildCount;
      window.__virialmd.destroy();

      // Pause mid-interval with non-zero PR box velocity and H != H_ref, encode VMDCHK01, restore, run extraSteps
      await window.__virialmd.init(fallback);
      await window.__virialmd.loadOracleArgon(nptOpts);
      await window.__virialmd.runSteps(pauseSteps, 0);
      const chk = await window.__virialmd.captureCheckpointVmdChk01();
      window.__virialmd.destroy();

      await window.__virialmd.init(fallback);
      await window.__virialmd.loadOracleArgon(nptOpts);
      await window.__virialmd.restoreCheckpointVmdChk01(chk.bytes);
      const resRun = await window.__virialmd.runSteps(extraSteps, 0);
      window.__virialmd.destroy();

      let posBitDiffs = 0;
      for (let i = 0; i < refPos.length; i++) {
        if (refPos[i] !== resRun.state.posRawU32[i]) posBitDiffs++;
      }
      let velBitDiffs = 0;
      for (let i = 0; i < refVel.length; i++) {
        if (refVel[i] !== resRun.state.velImgRawU32[i]) velBitDiffs++;
      }
      let boxMoved = false;
      for (let k = 0; k < 9; k++) {
        if (chk.raw.hColHiBits[k] !== chk.raw.hrefColHiBits[k]) boxMoved = true;
      }
      const boxExactMatch = refBoxH.every((v, idx) => v === resRun.state.telemetry.boxHNm[idx]);
      return {
        posBitDiffs,
        velBitDiffs,
        boxMoved,
        boxExactMatch,
        refRebuilds,
        resRebuilds: resRun.state.telemetry.rebuildCount,
        virialHistoryLen: chk.raw.virialHistory.length,
      };
    }, { fallback: FORCE_FALLBACK, pauseSteps: nptPause, extraSteps: nptExtra });

    console.log('[Phase 3 Gate 3D — Stochastic V-rescale + Aniso PR NPT Mid-Interval Bitwise Resume]', nptCheck);
    expect(nptCheck.boxMoved).toBe(true);
    expect(nptCheck.posBitDiffs).toBe(0);
    expect(nptCheck.velBitDiffs).toBe(0);
    expect(nptCheck.boxExactMatch).toBe(true);
    expect(nptCheck.resRebuilds).toBe(nptCheck.refRebuilds);
    expect(nptCheck.virialHistoryLen).toBeGreaterThan(0);
  });

  test('Gate 4: Real Cross-Adapter Resume Verification (NVIDIA RTX 3050 Hardware -> SwiftShader Fallback Adapter, < 1e-6 Single-Step Parity)', async ({
    page,
  }) => {
    const email = `xadapter_${Date.now()}@virialmd.test`;
    const password = 'CrossAdapterPassword!2026';

    const xSteps = CI_SWIFTSHADER ? 10 : 250;
    const res = await page.evaluate(
      async ({ emailAddr, pw, steps }) => {
        const api = window.__virialmd.createCloudClient('/api');
        await api.register(emailAddr, pw);
        const sim = await api.createSimulation({
          name: 'Cross-Adapter RTX3050 -> SwiftShader Resume',
          configJson: JSON.stringify({ system: 'argon_1372' }),
        });

        // 1. Run steps on primary adapter, capture VMDCHK01 & upload to S3,
        //    then take 1 reference step (T -> T+1).
        const hwDiag = await window.__virialmd.init(false);
        await window.__virialmd.loadOracleArgon();
        await window.__virialmd.runSteps(steps, 0);
        const hwStateT = await window.__virialmd.readbackState();
        const hwChk = await window.__virialmd.captureCheckpointVmdChk01();
        await api.uploadCheckpoint({
          simId: sim.simulation.id,
          sessionToken: sim.session_token,
          step: hwChk.raw.step,
          sha256: hwChk.sha256Hex,
          bytes: hwChk.bytes,
        });
        const hwStep1 = await window.__virialmd.runSteps(1, 0, 1);
        window.__virialmd.destroy();

        // 2. Acquire fallback software adapter (Google SwiftShader), download exact checkpoint via Worker,
        //    verify SHA-256 + bitwise round-trip deserialization, restore, and run 1 step (T -> T+1)!
        const swDiag = await window.__virialmd.init(true);
        await window.__virialmd.loadOracleArgon();
        const dl = await api.downloadCheckpoint(sim.simulation.id, steps);
        const swRestored = await window.__virialmd.restoreCheckpointVmdChk01(dl.bytes);
        const swStep1 = await window.__virialmd.runSteps(1, 0, 1);
        window.__virialmd.destroy();

        // Check bitwise round-trip serialization independence (decoded pos/vel/ref == encoded)
        let roundTripBitDiffs = 0;
        for (let i = 0; i < hwChk.raw.posHiU32.length; i++) {
          if (hwChk.raw.posHiU32[i] !== swRestored.raw.posHiU32[i]) roundTripBitDiffs++;
          if (hwChk.raw.posLoU32[i] !== swRestored.raw.posLoU32[i]) roundTripBitDiffs++;
          if (hwChk.raw.velHiU32[i] !== swRestored.raw.velHiU32[i]) roundTripBitDiffs++;
          if (hwChk.raw.velLoU32[i] !== swRestored.raw.velLoU32[i]) roundTripBitDiffs++;
          if (hwChk.raw.rRefHiU32[i] !== swRestored.raw.rRefHiU32[i]) roundTripBitDiffs++;
          if (hwChk.raw.rRefLoU32[i] !== swRestored.raw.rRefLoU32[i]) roundTripBitDiffs++;
          if (hwChk.raw.imgI32[i] !== swRestored.raw.imgI32[i]) roundTripBitDiffs++;
        }

        return {
          hwAdapter: hwDiag.adapter,
          swAdapter: swDiag.adapter,
          shaVerified: swRestored.sha256Hex === hwChk.sha256Hex && dl.sha256Header === hwChk.sha256Hex,
          roundTripBitDiffs,
          boxLengthsNm: hwStateT.telemetry.boxLengthsNm,
          hwFT: Array.from(hwStateT.forcesKjMolNm),
          swFT: Array.from(swRestored.state.forcesKjMolNm),
          hwEPotT: hwStateT.telemetry.ePotKjMol,
          swEPotT: swRestored.telemetry.ePotKjMol,
          hwETotT: hwStateT.telemetry.eTotKjMol,
          swETotT: swRestored.telemetry.eTotKjMol,
          hwX1: Array.from(hwStep1.state.positionsNm),
          swX1: Array.from(swStep1.state.positionsNm),
          hwV1: Array.from(hwStep1.state.velocitiesNmPs),
          swV1: Array.from(swStep1.state.velocitiesNmPs),
          hwF1: Array.from(hwStep1.state.forcesKjMolNm),
          swF1: Array.from(swStep1.state.forcesKjMolNm),
          hwEPot1: hwStep1.state.telemetry.ePotKjMol,
          swEPot1: swStep1.state.telemetry.ePotKjMol,
          hwETot1: hwStep1.state.telemetry.eTotKjMol,
          swETot1: swStep1.state.telemetry.eTotKjMol,
          swWatchdog: swStep1.state.telemetry.watchdog,
        };
      },
      { emailAddr: email, pw: password, steps: xSteps },
    );

    const fTErr = relL2Error(res.swFT, res.hwFT);
    const ePotTErr = Math.abs(res.swEPotT - res.hwEPotT) / Math.abs(res.hwEPotT);
    const eTotTErr = Math.abs(res.swETotT - res.hwETotT) / Math.abs(res.hwETotT);
    const x1Err = relL2ErrorMic(res.swX1, res.hwX1, res.boxLengthsNm);
    const v1Err = relL2Error(res.swV1, res.hwV1);
    const f1Err = relL2Error(res.swF1, res.hwF1);
    const ePot1Err = Math.abs(res.swEPot1 - res.hwEPot1) / Math.abs(res.hwEPot1);
    const eTot1Err = Math.abs(res.swETot1 - res.hwETot1) / Math.abs(res.hwETot1);

    console.log('\n[Phase 3 Gate 4 — Real Cross-Adapter Resume (RTX 3050 -> SwiftShader)]', {
      sourceAdapter: `${res.hwAdapter.vendor}/${res.hwAdapter.architecture} (fallback=${res.hwAdapter.isFallbackAdapter})`,
      targetAdapter: `${res.swAdapter.vendor}/${res.swAdapter.architecture} (fallback=${res.swAdapter.isFallbackAdapter})`,
      shaVerified: res.shaVerified,
      roundTripBitDiffs: res.roundTripBitDiffs,
      stepT_forceRelL2: fTErr.toExponential(3),
      stepT_ePotRelErr: ePotTErr.toExponential(3),
      stepT_eTotRelErr: eTotTErr.toExponential(3),
      stepT1_posRelL2: x1Err.toExponential(3),
      stepT1_velRelL2: v1Err.toExponential(3),
      stepT1_forceRelL2: f1Err.toExponential(3),
      stepT1_ePotRelErr: ePot1Err.toExponential(3),
      stepT1_eTotRelErr: eTot1Err.toExponential(3),
      swWatchdog: res.swWatchdog,
    });

    if (!FORCE_FALLBACK) {
      expect(res.hwAdapter.isFallbackAdapter).toBe(false);
      expect(res.swAdapter.vendor).not.toBe(res.hwAdapter.vendor);
    }
    expect(res.swAdapter.isFallbackAdapter).toBe(true);
    expect(res.shaVerified).toBe(true);
    expect(res.roundTripBitDiffs).toBe(0);
    expect(fTErr).toBeLessThan(1e-6);
    expect(ePotTErr).toBeLessThan(1e-6);
    expect(eTotTErr).toBeLessThan(1e-6);
    expect(x1Err).toBeLessThan(1e-6);
    expect(v1Err).toBeLessThan(1e-6);
    expect(f1Err).toBeLessThan(1e-6);
    expect(ePot1Err).toBeLessThan(1e-6);
    expect(eTot1Err).toBeLessThan(1e-6);
    expect(res.swWatchdog.cellOverflow).toBe(0);
    expect(res.swWatchdog.nlistOverflow).toBe(0);
    expect(res.swWatchdog.nanInfDetected).toBe(0);
  });

  test('Gate 5: Worker-Orchestrated Multipart Upload (5 MiB Min Part, ETag CORS, Abort) & Zero-Buffering Range GET/HEAD Trajectory Scrubbing (VMDTRJ01) + SigV4 Tamper Rejection', async ({
    page,
  }) => {
    const email = `traj_${Date.now()}@virialmd.test`;
    const password = 'TrajMultipartPassword!2026';

    const res = await page.evaluate(
      async ({ fallback, emailAddr, pw }) => {
        const api = window.__virialmd.createCloudClient('/api');
        await api.register(emailAddr, pw);
        const sim = await api.createSimulation({
          name: 'Multipart & Range Trajectory Scrubbing',
          configJson: JSON.stringify({ system: 'argon_1372' }),
        });
        const simId = sim.simulation.id;

        // Capture 4 real simulation frames (steps 0, 20, 40, 60) from GPU
        await window.__virialmd.init(fallback);
        await window.__virialmd.loadOracleArgon();
        const realFrames = [];
        realFrames.push(await window.__virialmd.captureTrajectoryFrame());
        for (let k = 1; k <= 3; k++) {
          await window.__virialmd.runSteps(20, 0);
          realFrames.push(await window.__virialmd.captureTrajectoryFrame());
        }
        window.__virialmd.destroy();

        // Build a valid VMDTRJ01 chunk strictly > 5 MiB (Part 1 = 5 MiB, Part 2 = remainder)
        // by encoding real GPU Argon 1372 frames with slightly varied triclinic H & image flags
        // (~7.4 KiB/frame x 760 frames => ~5.6 MiB valid VMDTRJ01 chunk!)
        const nAtoms = 1372;
        const baseFrame = realFrames[3]!;
        const targetFrames = 760;
        const frames = [];
        for (let f = 0; f < targetFrames; f++) {
          const src = realFrames[f % realFrames.length]!;
          const pos = new Float32Array(src.positionsNm);
          const img = new Int32Array(src.imageFlags);
          // Inject distinct per-frame displacement & non-zero image flags on atom 0 for exact scrub verification
          pos[0] = (pos[0]! + 0.003 * (f % 100)) % 4.0;
          img[0] = (f % 7) - 3;
          img[1] = (f % 5) - 2;
          img[2] = 1;
          const boxH9 = new Float32Array([
            4.046 + 0.0001 * f, 0, 0,
            0.12, 4.046, 0,
            -0.08, 0.05, 4.046,
          ]);
          frames.push({
            step: f * 10,
            timePs: f * 0.01,
            boxH9,
            positionsNm: pos,
            imageFlags: img,
          });
        }
        const encoded = await window.__virialmd.encodeTrajectoryChunk(nAtoms, frames, 0.001);
        const totalBytes = encoded.bytes.byteLength;
        if (totalBytes <= 5 * 1024 * 1024) {
          throw new Error(`Expected > 5 MiB VMDTRJ01 chunk for 2-part multipart test, got ${totalBytes} B`);
        }

        // 5A. Verify 5 MiB minimum non-final part size enforcement -> 400 Bad Request
        const abortTest = await api.multipartCreate({
          simId,
          kind: 'trajectory',
          chunkIndex: 99,
        });
        let smallPartRejectedStatus = 0;
        try {
          await api.multipartPresignPart({
            simId,
            b2Key: abortTest.b2_key,
            uploadId: abortTest.upload_id,
            partNumber: 1,
            partSizeBytes: 1024,
            isFinalPart: false,
          });
        } catch (err) {
          if (window.__virialmd.isCloudApiError(err)) smallPartRejectedStatus = err.status;
        }
        // Verify AbortMultipartUpload cleanup
        const aborted = await api.multipartAbort({
          simId,
          b2Key: abortTest.b2_key,
          uploadId: abortTest.upload_id,
        });

        // 5B. Real 2-part browser-to-S3 multipart upload (Part 1 = 5 MiB, Part 2 = remainder)
        //     verifying CORS-exposed `ETag` on every UploadPart response!
        const mp = await api.uploadMultipartTrajectoryChunk({
          simId,
          chunkIndex: 0,
          startStep: encoded.header.start_step,
          endStep: encoded.header.end_step,
          frameCount: encoded.header.frame_count,
          bytes: encoded.bytes,
        });

        // 5C. Keyset list + HEAD + HTTP Range 206 single-frame scrubbing via zero-buffering Worker proxy!
        const listed = await api.listTrajectoryChunks(simId, 0, 10);
        const head = await api.headTrajectoryChunk(simId, mp.chunkId);
        const midIdx = 412;
        const lastIdx = targetFrames - 1;
        const scrubMid = await api.scrubTrajectoryFrameViaRange(simId, mp.chunkId, midIdx);
        const scrubLast = await api.scrubTrajectoryFrameViaRange(simId, mp.chunkId, lastIdx);

        // Compare decoded Range-scrubbed mid frame against original frame
        const origMid = frames[midIdx]!;
        let maxQuantErrNm = 0;
        let imgMismatches = 0;
        for (let i = 0; i < nAtoms * 3; i++) {
          const d = Math.abs(scrubMid.frame.positionsNm[i]! - origMid.positionsNm[i]!);
          if (d > maxQuantErrNm) maxQuantErrNm = d;
          if (scrubMid.frame.imageFlags[i] !== origMid.imageFlags[i]) imgMismatches++;
        }
        let maxBoxDiff = 0;
        for (let k = 0; k < 9; k++) {
          const d = Math.abs(scrubMid.frame.boxH9[k]! - origMid.boxH9[k]!);
          if (d > maxBoxDiff) maxBoxDiff = d;
        }

        // Verify triclinic unwrapping on atom 0: r_unwrapped = r_wrapped + H * img
        const h = scrubMid.frame.boxH9;
        const expUx =
          scrubMid.frame.positionsNm[0]! +
          scrubMid.frame.imageFlags[0]! * h[0]! +
          scrubMid.frame.imageFlags[1]! * h[3]! +
          scrubMid.frame.imageFlags[2]! * h[6]!;
        const unwrapErr0 = Math.abs(scrubMid.frame.unwrappedPositionsNm[0]! - expUx);

        // 5D. Tampered presigned URL signature -> local S3 server MUST reject with 403 SignatureDoesNotMatch!
        const presignedForTamper = await api.presignCheckpoint({
          simId,
          sessionToken: sim.session_token,
          step: 500,
          byteLength: 16,
          sha256: '0'.repeat(64),
        });
        const badUrl = new URL(presignedForTamper.url);
        const sig = badUrl.searchParams.get('X-Amz-Signature') ?? '';
        const flippedSig = (sig[0] === 'a' ? 'b' : 'a') + sig.slice(1);
        badUrl.searchParams.set('X-Amz-Signature', flippedSig);
        const tamperRes = await fetch(badUrl.toString(), {
          method: 'PUT',
          body: new Uint8Array(16),
        });

        const rangeBytesFetched = scrubMid.rangeResponses.reduce((a, r) => a + r.byteLength, 0);

        return {
          totalChunkBytes: totalBytes,
          frameCount: targetFrames,
          smallPartRejectedStatus,
          abortedOk: aborted.aborted,
          partCount: mp.partCount,
          partEtags: mp.partEtags,
          completeEtag: mp.etag,
          listedCount: listed.chunks.length,
          head,
          midRangeResponses: scrubMid.rangeResponses,
          lastRangeStatuses: scrubLast.rangeResponses.map((r) => r.status),
          midStep: scrubMid.frame.step,
          lastStep: scrubLast.frame.step,
          maxQuantErrNm,
          imgMismatches,
          maxBoxDiff,
          unwrapErr0,
          rangeBytesFetched,
          rangeSavingsFraction: rangeBytesFetched / totalBytes,
          tamperedSigStatus: tamperRes.status,
          baseFrameStep: baseFrame.step,
        };
      },
      { fallback: FORCE_FALLBACK, emailAddr: email, pw: password },
    );

    const s3Health = await fetchS3Health();

    console.log('\n[Phase 3 Gate 5 — Multipart Upload, CORS ETag, Zero-Buffering Range Scrubbing & SigV4]', {
      totalChunkMiB: Number((res.totalChunkBytes / (1024 * 1024)).toFixed(2)),
      frameCount: res.frameCount,
      smallPartRejectedStatus: res.smallPartRejectedStatus,
      abortedOk: res.abortedOk,
      partCount: res.partCount,
      partEtags: res.partEtags,
      completeEtag: res.completeEtag,
      head: res.head,
      midRangeResponses: res.midRangeResponses,
      rangeBytesFetched: res.rangeBytesFetched,
      rangeTransferredPct: `${(res.rangeSavingsFraction * 100).toFixed(2)}%`,
      maxQuantErrNm: res.maxQuantErrNm.toExponential(3),
      imgMismatches: res.imgMismatches,
      maxBoxDiff: res.maxBoxDiff,
      unwrapErr0: res.unwrapErr0,
      tamperedSigStatus: res.tamperedSigStatus,
      s3Stats: {
        sigv4Verified: s3Health.stats.sigv4VerifiedCount,
        sigv4PresignedVerified: s3Health.stats.sigv4PresignedVerifiedCount,
        sigv4Rejected: s3Health.stats.sigv4RejectedCount,
        multipartCreates: s3Health.stats.multipartCreates,
        multipartParts: s3Health.stats.multipartParts,
        multipartCompletes: s3Health.stats.multipartCompletes,
        multipartAborts: s3Health.stats.multipartAborts,
        range206Count: s3Health.stats.range206Count,
        headCount: s3Health.stats.headCount,
        activeMultiparts: s3Health.activeMultiparts,
      },
    });

    expect(res.smallPartRejectedStatus).toBe(400);
    expect(res.abortedOk).toBe(true);
    expect(res.partCount).toBe(2);
    expect(res.partEtags.length).toBe(2);
    expect(res.partEtags[0]!.length).toBeGreaterThan(8);
    expect(res.partEtags[1]!.length).toBeGreaterThan(8);
    expect(res.completeEtag).toContain('-2');
    expect(res.listedCount).toBe(1);
    expect(res.head.status).toBe(200);
    expect(res.head.acceptRanges).toBe('bytes');
    expect(res.head.contentLength).toBe(res.totalChunkBytes);
    expect(res.head.contentType).toBe('application/vnd.virialmd.trajectory');
    expect(res.head.etag).toBeTruthy();
    for (const rr of res.midRangeResponses) {
      expect(rr.status).toBe(206);
      expect(rr.contentRange).toMatch(/^bytes \d+-\d+\/\d+$/);
    }
    expect(res.lastRangeStatuses).toEqual([206, 206, 206]);
    expect(res.midStep).toBe(4120);
    expect(res.lastStep).toBe((res.frameCount - 1) * 10);
    expect(res.maxQuantErrNm).toBeLessThanOrEqual(0.000505);
    expect(res.imgMismatches).toBe(0);
    expect(res.maxBoxDiff).toBeLessThan(1e-6);
    expect(res.unwrapErr0).toBeLessThan(1e-12);
    expect(res.rangeSavingsFraction).toBeLessThan(0.02); // Scrubbing 1 frame fetches < 2% of the >5 MiB chunk!
    expect(res.tamperedSigStatus).toBe(403);
    expect(s3Health.stats.sigv4PresignedVerifiedCount).toBeGreaterThanOrEqual(5);
    expect(s3Health.stats.sigv4RejectedCount).toBeGreaterThanOrEqual(1);
    expect(s3Health.stats.multipartCompletes).toBeGreaterThanOrEqual(1);
    expect(s3Health.stats.multipartAborts).toBeGreaterThanOrEqual(1);
    expect(s3Health.stats.range206Count).toBeGreaterThanOrEqual(6);
    expect(s3Health.activeMultiparts).toBe(0);
    expect(HARNESS_ORIGIN).toContain('127.0.0.1');
  });
});
