/**
 * #159: CLI ↔ run-manifest drift guard.
 *
 * `evolmoves launch` replays `manifest.options` through the SAME `executeMcmcRun`
 * handler the `mcmc` command uses, and the manifest stores commander's parsed
 * option object verbatim — so by construction every CLI flag is reachable via the
 * manifest.  These tests pin that invariant and the #159 read-validation:
 *   - the manifest round-trips EVERY registered `mcmc` option key;
 *   - `readManifest` REJECTS an unknown key (a renamed/removed option or a
 *     hand-authored typo), instead of commander silently applying the default.
 *
 * Importing the CLI module is safe: `program.parse` is guarded by JEST_WORKER_ID.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { program, writeManifest, readManifest, validMcmcOptionKeys } from '../cli/evolmoves';

const tmp = (tag: string): string =>
    path.join(os.tmpdir(), `evolmoves-manifest-${tag}-${process.pid}-${process.hrtime.bigint()}.json`);
const INPUTS = { inputAbsPath: '/abs/in.sto', modelAbsPath: '/abs/model.json' };
const OUTPUTS = { outputAbsPath: null, traceAbsPath: null };

describe('#159 CLI ↔ manifest drift guard', () => {
    it('the mcmc command registers a substantial option set, incl. the param-sampling flags', () => {
        const keys = validMcmcOptionKeys();
        expect(keys.size).toBeGreaterThan(20);
        // A few load-bearing flags that MUST stay reachable via a manifest.
        for (const k of ['gtr', 'sampleIndel', 'gtrNormalize', 'targetEss', 'bandWidth', 'iterations']) {
            expect(keys.has(k)).toBe(true);
        }
    });

    it('a manifest round-trips EVERY registered mcmc option key (no drop, no false reject)', () => {
        const cmd = program.commands.find((c) => c.name() === 'mcmc')!;
        const keys = cmd.options.map((o) => o.attributeName());
        // Synthetic opts with every option present (JSON-safe sentinel values).
        const opts: Record<string, unknown> = {};
        for (const k of keys) opts[k] = `val:${k}`;
        const p = tmp('roundtrip');
        writeManifest(p, opts, INPUTS, OUTPUTS);
        const m = readManifest(p);                 // must NOT throw — all keys valid
        for (const k of keys) expect(m.options[k]).toBe(`val:${k}`);
        fs.unlinkSync(p);
    });

    it('readManifest REJECTS an unknown option key (hand-authored typo / stale flag)', () => {
        const p = tmp('typo');
        // `gtrNormalise` (British spelling) is NOT a registered key — the real flag
        // is `gtrNormalize`.  Without validation this would silently no-op.
        writeManifest(p, { gtrNormalise: true }, INPUTS, OUTPUTS);
        expect(() => readManifest(p)).toThrow(/not registered|unknown/i);
        fs.unlinkSync(p);
    });

    it('readManifest accepts a manifest carrying only known keys', () => {
        const p = tmp('ok');
        writeManifest(p, { gtr: true, gtrNormalize: true, sampleIndel: true }, INPUTS, OUTPUTS);
        const m = readManifest(p);
        expect(m.options.gtrNormalize).toBe(true);
        fs.unlinkSync(p);
    });
});
