/**
 * Config-flag WIRING tests for the §3.4 config-page polish:
 *   1. the Trees/clock panel's Strict-clock radio must actually emit `--strict-clock`
 *      (`strictClock: true`) into the built manifest options — the toggle is only useful if the
 *      selection reaches the CLI/manifest;
 *   2. value-taking plugin flags (`--branch-omega <taxa>`, `--trait-ctmc <states>`, deme-data files)
 *      must surface with a HUMAN label, not the raw flag, via `humanizeOptionLabel` + `OPTION_LABELS`.
 *
 * These exercise the exact pure functions the panels call (`buildManifestOptions` is the emit path
 * from `App.tsx`'s `buildRunManifest`; `humanizeOptionLabel` is the label the `OptionField` renders),
 * so a regression in either the descriptor or the label map fails here rather than only in the browser.
 */
import { describe, test, expect } from 'vitest';
import { buildManifestOptions, type BuilderConfig } from '../../../ts/evolbrew/manifest-builder';
import { allPlugins } from '../../../ts/plugin-registry-index';
import { humanizeOptionLabel, OPTION_LABELS, SPEC_BY_KEY } from '../panels/model-helpers';

const PLUGINS = allPlugins();

describe('Strict-clock toggle emit wiring', () => {
    test('selecting strict-clock emits --strict-clock (strictClock: true) + implies time-tree', () => {
        const cfg: BuilderConfig = {
            // The Trees panel selects the strict clock ALONGSIDE a dated tree prior (a clock needs one).
            activePlugins: ['constant-coalescent', 'strict-clock'],
            optionValues: {},
        };
        const opts = buildManifestOptions(cfg, PLUGINS);
        expect(opts.strictClock).toBe(true);
        expect(opts.timeTree).toBe(true);
    });

    test('NOT selecting strict-clock leaves --strict-clock absent (UCLN default)', () => {
        const cfg: BuilderConfig = {
            activePlugins: ['constant-coalescent'],
            optionValues: {},
        };
        const opts = buildManifestOptions(cfg, PLUGINS);
        // The boolean flag defaults to off; it must never be true unless the radio selected it.
        expect(opts.strictClock).not.toBe(true);
    });

    test('the strict-clock descriptor exists and binds the --strict-clock flag', () => {
        const d = PLUGINS.find((p) => p.name === 'strict-clock');
        expect(d).toBeDefined();
        expect(d!.cliFlag).toBe('--strict-clock');
        expect(SPEC_BY_KEY.get('strictClock')?.cliFlag).toBe('--strict-clock');
    });
});

describe('Value-flag plugin input labels', () => {
    test.each([
        ['branchOmega', 'Foreground taxa (comma-separated)'],
        ['traitCtmc', 'Trait states (comma-separated, e.g. us,uk,china)'],
        ['mascoDemeData', 'Per-leaf types (TSV: leaf<TAB>deme/host/variant)'],
        ['bdmmDemeData', 'Per-leaf types (TSV: leaf<TAB>deme/host/variant)'],
    ])('%s surfaces its human label, not the raw flag', (key, label) => {
        const spec = SPEC_BY_KEY.get(key);
        expect(spec).toBeDefined();
        // The label the OptionField renders comes from humanizeOptionLabel, which prefers OPTION_LABELS.
        expect(humanizeOptionLabel(spec!)).toBe(label);
        expect(OPTION_LABELS[key]).toBe(label);
        // And it must NOT fall through to the raw CLI flag.
        expect(humanizeOptionLabel(spec!)).not.toContain('--');
    });
});
