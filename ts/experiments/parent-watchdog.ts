/**
 * Self-terminating watchdog for diagnostic / stat-suite child processes.
 *
 * When a parent test runner spawns a long-running tsx script (e.g.,
 * `diag-db-report.ts`), the child inherits the parent's pgid but is
 * not auto-killed if the parent receives SIGKILL.  On macOS the child
 * gets re-parented to launchd and survives indefinitely.
 *
 * `watchParent()` polls `process.ppid` every `intervalMs` and exits
 * the child if its parent has died.  Two heuristics:
 *   1. PPID became 1 (launchd) → original parent definitely dead.
 *   2. PPID differs from the value at startup → original parent dead
 *      (the new PPID could be a re-parenting target).
 *
 * Both checks are required because, on macOS, an orphaned child is
 * re-parented to launchd (PPID == 1), but the re-parenting can take
 * a moment, and other re-parenting targets are conceivable.
 *
 * Call at the top of any long-running diagnostic script:
 *
 *     import { watchParent } from './parent-watchdog';
 *     watchParent();
 *
 * `.unref()` is applied to the interval so the watchdog does not
 * itself keep the child's event loop alive.
 */
export function watchParent(intervalMs: number = 5000): void {
    const startupPpid = process.ppid;
    // If the child was started without a real parent (e.g., run directly
    // by the user from a TTY where ppid is the shell), watchdog isn't
    // useful — just no-op.
    if (startupPpid <= 1) return;
    const handle = setInterval(() => {
        const currentPpid = process.ppid;
        if (currentPpid === 1 || currentPpid !== startupPpid) {
            // eslint-disable-next-line no-console
            console.error(
                `[watchParent] parent PID ${startupPpid} died (PPID now ${currentPpid}); exiting child to avoid orphaning.`,
            );
            process.exit(1);
        }
    }, intervalMs);
    handle.unref();
}
