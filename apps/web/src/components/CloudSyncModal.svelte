<script lang="ts">
  import { VirialCloudClient, type AuthUser, type CloudSimulation } from '../persistence/index.ts';

  interface Props {
    open: boolean;
    syncMode: 'local' | 'cloud';
    localCheckpointsCount: number;
    cloudUser: AuthUser | null;
    activeCloudSim: CloudSimulation | null;
    sessionToken: string | null;
    onClose: () => void;
    onSaveLocalCheckpoint: () => Promise<void>;
    onCloudConnected: (user: AuthUser) => void;
    onCloudDisconnected: () => void;
    onTakeOverSession: (simId: string) => Promise<void>;
    onSyncNow: () => Promise<void>;
  }

  let {
    open,
    syncMode,
    localCheckpointsCount,
    cloudUser,
    activeCloudSim,
    sessionToken,
    onClose,
    onSaveLocalCheckpoint,
    onCloudConnected,
    onCloudDisconnected,
    onTakeOverSession,
    onSyncNow,
  }: Props = $props();

  const cloud = new VirialCloudClient('/api');
  let email = $state('');
  let password = $state('');
  let busy = $state(false);
  let statusMsg = $state('');
  let errMsg = $state('');
  let remoteSims = $state<CloudSimulation[]>([]);
  let takeoverTargetId = $state<string | null>(null);

  async function refreshSims() {
    try {
      const res = await cloud.listSimulations();
      remoteSims = res.simulations;
    } catch {
      remoteSims = [];
    }
  }

  async function handleAuth(mode: 'login' | 'register') {
    busy = true;
    errMsg = '';
    statusMsg = '';
    try {
      const res = mode === 'login' ? await cloud.login(email, password) : await cloud.register(email, password);
      onCloudConnected(res.user);
      statusMsg = `Signed in as ${res.user.email}`;
      await refreshSims();
    } catch (e) {
      errMsg = e instanceof Error ? e.message : String(e);
    } finally {
      busy = false;
    }
  }

  async function handleLogout() {
    busy = true;
    try {
      await cloud.logout();
      onCloudDisconnected();
      remoteSims = [];
      statusMsg = 'Switched back to Local Only mode.';
    } catch (e) {
      errMsg = e instanceof Error ? e.message : String(e);
    } finally {
      busy = false;
    }
  }

  async function confirmTakeOver() {
    if (!takeoverTargetId) return;
    busy = true;
    errMsg = '';
    try {
      await onTakeOverSession(takeoverTargetId);
      statusMsg = 'Session lock acquired cleanly. Prior machine token revoked.';
      takeoverTargetId = null;
      await refreshSims();
    } catch (e) {
      errMsg = e instanceof Error ? e.message : String(e);
    } finally {
      busy = false;
    }
  }
</script>

{#if open}
  <div
    class="modal-backdrop"
    role="dialog"
    aria-label="Local & Cloud Sync"
    data-testid="cloud-sync-modal"
    onclick={(e) => e.target === e.currentTarget && onClose()}
    onkeydown={(e) => e.key === 'Escape' && onClose()}
    tabindex="-1"
  >
    <div class="modal-card">
      <div class="modal-head">
        <div>
          <h3>Persistence &amp; Cloud Sync</h3>
          <p>
            VirialMD runs <strong>100% locally</strong> by default (IndexedDB + OPFS). Optional same-origin
            Cloudflare Worker + B2 sync enables cross-machine resume.
          </p>
        </div>
        <button type="button" onclick={onClose}>Close</button>
      </div>

      <div class="section">
        <div class="sec-row">
          <div>
            <div class="sec-title">Local-First Persistence (virialmd_local_v1)</div>
            <div class="sec-sub tabular">
              Mode: {syncMode === 'local' ? 'Local Only (0 cloud requests)' : 'Cloud Sync Active'} • Local checkpoints saved: {localCheckpointsCount}
            </div>
          </div>
          <button
            type="button"
            class="primary"
            data-testid="btn-save-local-chk"
            disabled={busy}
            onclick={async () => {
              busy = true;
              try {
                await onSaveLocalCheckpoint();
                statusMsg = 'Saved SHA-256 verified VMDCHK01 checkpoint to IndexedDB.';
              } catch (e) {
                errMsg = e instanceof Error ? e.message : String(e);
              } finally {
                busy = false;
              }
            }}
          >
            Save Local Checkpoint
          </button>
        </div>
      </div>

      <div class="section">
        <div class="sec-title">Optional Self-Hosted Cloud Backend (/api/*)</div>
        {#if !cloudUser}
          <div class="auth-form">
            <input type="email" placeholder="researcher@lab.org" bind:value={email} />
            <input type="password" placeholder="Password (min 8 chars)" bind:value={password} />
            <div class="auth-btns">
              <button type="button" class="primary" disabled={busy} onclick={() => handleAuth('login')}>
                Sign In
              </button>
              <button type="button" disabled={busy} onclick={() => handleAuth('register')}>
                Create Account
              </button>
            </div>
          </div>
        {:else}
          <div class="sec-row">
            <div class="sec-sub tabular">
              Signed in: <strong>{cloudUser.email}</strong>
              {#if activeCloudSim}
                • Sim {activeCloudSim.id.slice(0, 12)} (latest step {activeCloudSim.latest_step})
              {/if}
            </div>
            <div class="auth-btns">
              <button type="button" class="primary" disabled={busy} onclick={onSyncNow}>
                Sync Checkpoint
              </button>
              <button type="button" disabled={busy} onclick={refreshSims}>Refresh</button>
              <button type="button" disabled={busy} onclick={handleLogout}>Sign Out</button>
            </div>
          </div>

          {#if remoteSims.length > 0}
            <div class="sim-list">
              {#each remoteSims as sim}
                <div class="sim-row">
                  <div>
                    <div class="sim-name">{sim.name}</div>
                    <div class="sim-meta tabular">
                      step {sim.latest_step} • {sim.session_token && sim.session_token === sessionToken ? 'Locked by this tab' : 'Locked elsewhere'}
                    </div>
                  </div>
                  <button
                    type="button"
                    data-testid={`btn-takeover-${sim.id}`}
                    onclick={() => (takeoverTargetId = sim.id)}
                  >
                    Take Over Session
                  </button>
                </div>
              {/each}
            </div>
          {/if}
        {/if}

        {#if takeoverTargetId}
          <div class="takeover-box" data-testid="takeover-session-confirm">
            <div class="sec-title">Confirm Take Over Session</div>
            <p class="sec-sub">
              Acquiring a fresh CSPRNG <code>session_token</code> will revoke any prior machine's write lock
              (stale commits receive <code>409 Conflict</code>) and resume from the latest SHA-256 verified checkpoint.
            </p>
            <div class="auth-btns">
              <button type="button" class="danger" disabled={busy} onclick={confirmTakeOver}>
                Confirm Lock Takeover
              </button>
              <button type="button" onclick={() => (takeoverTargetId = null)}>Cancel</button>
            </div>
          </div>
        {/if}
      </div>

      {#if statusMsg}
        <div class="msg-ok">{statusMsg}</div>
      {/if}
      {#if errMsg}
        <div class="msg-err">{errMsg}</div>
      {/if}
    </div>
  </div>
{/if}

<style>
  .modal-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(6, 9, 15, 0.72);
    backdrop-filter: blur(4px);
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 70;
  }

  .modal-card {
    width: min(560px, 92vw);
    background: var(--bg-panel);
    border: 1px solid var(--border-strong);
    border-radius: 9px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  .modal-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
  }

  .modal-head h3 {
    margin: 0;
    font-size: 14px;
  }

  .modal-head p {
    margin: 3px 0 0;
    color: var(--text-secondary);
    font-size: 11.5px;
    line-height: 1.4;
  }

  .section {
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 7px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .sec-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }

  .sec-title {
    font-weight: 600;
    font-size: 12px;
  }

  .sec-sub {
    color: var(--text-secondary);
    font-size: 11px;
    margin-top: 2px;
  }

  .auth-form {
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  .auth-btns {
    display: flex;
    gap: 6px;
  }

  .sim-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-top: 4px;
  }

  .sim-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 8px;
    background: var(--bg-panel-elev);
    border-radius: 5px;
  }

  .sim-name {
    font-weight: 600;
    font-size: 12px;
  }

  .sim-meta {
    font-size: 10.5px;
    color: var(--text-muted);
  }

  .takeover-box {
    background: rgba(213, 94, 0, 0.1);
    border: 1px solid rgba(213, 94, 0, 0.5);
    border-radius: 6px;
    padding: 9px 10px;
  }

  .msg-ok {
    color: #8ce5c9;
    font-size: 11.5px;
  }

  .msg-err {
    color: #ff9c75;
    font-size: 11.5px;
  }
</style>
