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
import {
    humanizeOptionLabel, OPTION_LABELS, SPEC_BY_KEY,
    SAMPLER_PRESETS, applySamplerPreset, activeSamplerPresetName, classWeightValue,
    CLASS_EFFORT_STRIP, activeGlobalPolicies, type OptValues,
} from '../panels/model-helpers';
import { visibleGlobalPolicies } from '../../../ts/moves/move-registry';

const PLUGINS = allPlugins();

/** A tiny optValues bag + setOpt closure, the same store the panels write through. */
function makeStore(init: OptValues = {}): { optValues: OptValues; setOpt: (k: string, v: string | boolean | undefined) => void } {
    const optValues: OptValues = { ...init };
    return { optValues, setOpt: (k, v) => { if (v === undefined) delete optValues[k]; else optValues[k] = v; } };
}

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

describe('Sampler intent redesign — class×move weights (increment 2)', () => {
    const base: BuilderConfig = { activePlugins: ['constant-coalescent'], optionValues: {} };

    test('LOAD-BEARING: the default config emits NO class-weight keys ⇒ byte-identical to before the redesign', () => {
        const opts = buildManifestOptions(base, PLUGINS);
        // The four `--class-weight-*` options carry no default, so an untouched config never seeds them.
        for (const lever of CLASS_EFFORT_STRIP) {
            expect(SPEC_BY_KEY.get(lever.key)?.default).toBeUndefined();   // no default ⇒ not seeded
            expect(opts[lever.key]).toBeUndefined();                       // ⇒ absent from the manifest
        }
    });

    test('the "Balanced" preset clears every lever ⇒ byte-identical manifest to the untouched default', () => {
        const balanced = SAMPLER_PRESETS.find((p) => p.name === 'balanced')!;
        const { optValues, setOpt } = makeStore({ classWeightTopology: '3' });   // start hand-tuned
        applySamplerPreset(balanced, setOpt);
        // Balanced writes `undefined` to every lever ⇒ the store has none of them.
        for (const lever of CLASS_EFFORT_STRIP) expect(optValues[lever.key]).toBeUndefined();
        const optsBalanced = buildManifestOptions({ ...base, optionValues: optValues }, PLUGINS);
        const optsDefault = buildManifestOptions(base, PLUGINS);
        expect(optsBalanced).toEqual(optsDefault);
    });

    test('preset → concrete C_class: "Hard topology" resolves to classWeightTopology=3 in the manifest', () => {
        const hard = SAMPLER_PRESETS.find((p) => p.name === 'hard-topology')!;
        const { optValues, setOpt } = makeStore();
        applySamplerPreset(hard, setOpt);
        expect(optValues.classWeightTopology).toBe('3');
        expect(activeSamplerPresetName(optValues)).toBe('hard-topology');
        const opts = buildManifestOptions({ ...base, optionValues: optValues }, PLUGINS);
        expect(opts.classWeightTopology).toBe(3);                 // number (coerced) in the manifest
        expect(opts.classWeightAlignment).toBeUndefined();        // omitted class ⇒ absent ⇒ C_class = 1
    });

    test('"Fixed tree — sample alignment" resolves all its levers; classWeightValue reads them back', () => {
        const fixed = SAMPLER_PRESETS.find((p) => p.name === 'fixed-tree-align')!;
        const { optValues, setOpt } = makeStore();
        applySamplerPreset(fixed, setOpt);
        expect(classWeightValue(optValues, 'classWeightAlignment')).toBe(3);
        expect(classWeightValue(optValues, 'classWeightTopology')).toBe(0.25);
        expect(classWeightValue(optValues, 'classWeightBranchLength')).toBe(0.5);
        expect(classWeightValue(optValues, 'classWeightParam')).toBe(1);   // omitted ⇒ 1
        expect(activeSamplerPresetName(optValues)).toBe('fixed-tree-align');
    });

    test('a hand-tuned lever reads as the "custom" preset', () => {
        const { optValues, setOpt } = makeStore();
        setOpt('classWeightParam', '2.5');
        expect(activeSamplerPresetName(optValues)).toBe('custom');
    });
});

describe('Sampler intent redesign — derived global-policy visibility (increments 1 + 3)', () => {
    test('an active alignment move surfaces the band-width policy but nothing regraft-specific', () => {
        const keys = visibleGlobalPolicies(['alignSubtree'], () => ({}));
        expect(keys).toContain('bandWidth');
        expect(keys).not.toContain('reattachAttach');
        expect(keys).not.toContain('preserveAlignmentsWhenSafe');
    });

    test('an active SPRA surfaces preserve-alignments + band width + attachment rule + β (likelihood default)', () => {
        const keys = visibleGlobalPolicies(['pruneGraftAlign'], () => ({}));
        expect(keys).toEqual(expect.arrayContaining(['preserveAlignmentsWhenSafe', 'bandWidth', 'reattachAttach', 'reattachAttachBeta']));
    });

    test('the β knob HIDES under uniform attachment (activeWhen: only surfaces when likelihood-weighted)', () => {
        const uniform = visibleGlobalPolicies(['pruneGraftAlign'], () => ({ reattachAttach: 'uniform' }));
        expect(uniform).toContain('reattachAttach');
        expect(uniform).not.toContain('reattachAttachBeta');
    });

    test('no active moves ⇒ no policies surfaced (obscure knobs stay hidden)', () => {
        expect(visibleGlobalPolicies([], () => ({}))).toEqual([]);
    });

    test('activeGlobalPolicies returns full descriptors in stable order (headline preserve-alignments first)', () => {
        const policies = activeGlobalPolicies(['pruneGraftAlign'], {});
        expect(policies[0].key).toBe('preserveAlignmentsWhenSafe');
        expect(policies[0].headline).toBe(true);
        expect(policies.find((p) => p.key === 'bandWidth')?.optionKey).toBe('bandWidth');
    });
});

describe('Negation-boolean encoding (--no-… flags: "Preserve alignments when DB-safe" toggle)', () => {
    const base: BuilderConfig = { activePlugins: ['constant-coalescent'], optionValues: {} };
    // The commander keys are the POSITIVE names; the flag is `--no-…` and DEFAULTS TO TRUE (feature ON).
    // NB `minimalRealignEnvelope` is NO LONGER here — it was converted to an OPT-IN positive flag
    // (`--minimal-realign-envelope`, default OFF) after an RFdist/sec A/B showed the minimal envelope
    // hurts topology mixing; see the dedicated opt-in test below.
    const NEGATION_KEYS = ['realignOnlyWhenNecessary', 'gtrNormalize', 'cmixtureNormalize'];

    test('the spec identifies these as --no-… negation flags (sanity: the fix keys off the cliFlag)', () => {
        for (const k of NEGATION_KEYS) {
            const spec = SPEC_BY_KEY.get(k);
            expect(spec).toBeDefined();
            expect(spec!.kind).toBe('boolean');
            expect(spec!.cliFlag.startsWith('--no-')).toBe(true);
            expect(spec!.default).toBeUndefined();   // no seeded default ⇒ commander's built-in --no- default (true)
        }
    });

    test('LOAD-BEARING: the DEFAULT config OMITS every negation-boolean key ⇒ launch reproduces default-ON', () => {
        // The old bug: `!!undefined` coerced each absent negation flag to `false`, so the default manifest
        // carried `realignOnlyWhenNecessary: false` etc. — which `launch` reads as "feature turned OFF"
        // (`opts.x !== false` is false), silently DISABLING a default-on feature.  Now they are omitted,
        // matching the CLI's absence-of-flag (default-on) semantics.
        const opts = buildManifestOptions(base, PLUGINS);
        for (const k of NEGATION_KEYS) {
            expect(k in opts).toBe(false);                         // omitted ⇒ absent from the manifest
            // launch consumes `opts.x !== false`; an omitted key ⇒ undefined ⇒ ENABLED (default).
            expect((opts as Record<string, unknown>)[k] !== false).toBe(true);
        }
    });

    test('toggling "preserve alignments" OFF encodes realignOnlyWhenNecessary=false ⇒ launch DISABLES it', () => {
        // The Moves panel writes `false` when the checkbox is unticked (undefined when default/ticked).
        const opts = buildManifestOptions({ ...base, optionValues: { realignOnlyWhenNecessary: false } }, PLUGINS);
        expect(opts.realignOnlyWhenNecessary).toBe(false);         // the flip IS encoded now (was reflective)
        expect(opts.realignOnlyWhenNecessary !== false).toBe(false); // launch reads it as DISABLED
    });

    test('minimalRealignEnvelope is an OPT-IN positive flag (default OFF): default emits false, opt-in emits true', () => {
        // Converted from a --no-… negation flag to `--minimal-realign-envelope` (default OFF) after the
        // RFdist/sec A/B showed the minimal envelope hurts topology mixing.  As a positive boolean it emits
        // its coerced value (false at default, like other positive booleans); launch reads it as `?? false`.
        const specMin = SPEC_BY_KEY.get('minimalRealignEnvelope');
        expect(specMin!.cliFlag).toBe('--minimal-realign-envelope');   // positive opt-in, not --no-…
        expect(specMin!.default).toBe('false');                        // default declared AT the spec
        const def = buildManifestOptions(base, PLUGINS);
        expect(def.minimalRealignEnvelope).toBe(false);               // default OFF
        const on = buildManifestOptions({ ...base, optionValues: { minimalRealignEnvelope: true } }, PLUGINS);
        expect(on.minimalRealignEnvelope).toBe(true);                 // opt-in ON encoded
    });

    test('a positive boolean at its default STILL emits false (unchanged) — only --no-… flags are omitted', () => {
        // The fix is surgical: positive booleans (default OFF, read as `if (opts.x)`) keep the old `false`
        // encoding, so nothing but the four negation flags changes in the default manifest.
        const opts = buildManifestOptions(base, PLUGINS);
        expect(opts.electricMonk).toBe(false);
        expect(opts.gpu).toBe(false);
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
