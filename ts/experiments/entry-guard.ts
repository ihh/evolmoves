/**
 * ESM-safe "is this module the process entry script" check.
 *
 * The CJS idiom `require.main === module` is unavailable under tsx (the project is
 * `type: module`, so `require` is not defined in ESM scope) and would throw at import time.
 * This compares the entry path (`process.argv[1]`) to the caller's module URL instead, and
 * returns `false` (a safe no-op) whenever the module is IMPORTED rather than run directly —
 * e.g. by another experiment script or a jest test.  The caller passes its own
 * `import.meta.url` (this helper never touches `import.meta`, so it stays trivially importable).
 */
import { fileURLToPath } from 'url';

export function isEntryModule(metaUrl: string): boolean {
    try {
        return !!process.argv[1] && process.argv[1] === fileURLToPath(metaUrl);
    } catch {
        return false;
    }
}
