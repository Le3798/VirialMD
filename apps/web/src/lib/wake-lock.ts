/**
 * Main-Thread Screen Wake Lock Manager (`navigator.wakeLock`).
 * Automatically acquires Wake Lock while simulation is active and re-acquires on
 * `document.visibilitychange` when returning to a visible tab.
 */

export class WakeLockController {
  private sentinel: WakeLockSentinel | null = null;
  private shouldHold = false;
  private onStateChange: (active: boolean, supported: boolean) => void;
  private boundVisHandler: () => void;

  constructor(onStateChange: (active: boolean, supported: boolean) => void) {
    this.onStateChange = onStateChange;
    this.boundVisHandler = () => {
      if (document.visibilityState === 'visible' && this.shouldHold && !this.sentinel) {
        void this.acquire();
      }
    };
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.boundVisHandler);
    }
  }

  get isSupported(): boolean {
    return typeof navigator !== 'undefined' && 'wakeLock' in navigator && Boolean(navigator.wakeLock);
  }

  async setDesired(active: boolean): Promise<void> {
    this.shouldHold = active;
    if (active) {
      await this.acquire();
    } else {
      await this.release();
    }
  }

  private async acquire(): Promise<void> {
    if (!this.isSupported || this.sentinel) {
      this.onStateChange(Boolean(this.sentinel), this.isSupported);
      return;
    }
    try {
      const sentinel = await navigator.wakeLock.request('screen');
      this.sentinel = sentinel;
      sentinel.addEventListener('release', () => {
        if (this.sentinel === sentinel) {
          this.sentinel = null;
        }
        this.onStateChange(false, this.isSupported);
      });
      this.onStateChange(true, this.isSupported);
    } catch {
      // Browser may decline Wake Lock when hidden or in headless mode
      this.sentinel = null;
      this.onStateChange(false, this.isSupported);
    }
  }

  private async release(): Promise<void> {
    if (!this.sentinel) {
      this.onStateChange(false, this.isSupported);
      return;
    }
    const s = this.sentinel;
    this.sentinel = null;
    try {
      await s.release();
    } catch {
      // ignore
    }
    this.onStateChange(false, this.isSupported);
  }

  destroy(): void {
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.boundVisHandler);
    }
    void this.release();
  }
}
