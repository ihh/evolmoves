/**
 * Every OPTION_SPEC entry's `key` MUST equal the camelCase attribute commander derives from its
 * `cliFlag` — otherwise the option is DEAD: commander stores the parsed value under its own derived
 * name, so `opts[key]` is always undefined and the flag is silently ignored.  This was the
 * `epiinfR0Mean` / `--epiinf-re-mean` bug (surfaced only late, via the manifest-drift guard).  The
 * CLI now throws at build time (`applyOptionSpecs`); this pins the invariant in the fast suite so a
 * mismatch is caught directly, without building the CLI.
 */
import { OPTION_SPECS } from '../options-spec';

/** Mirror of commander's flag → attribute-name derivation (see `commanderAttributeName` in the CLI). */
function commanderAttributeName(cliFlag: string): string | undefined {
    const longTok = cliFlag.split(/[\s,|]+/).find(t => t.startsWith('--'));
    if (longTok === undefined) return undefined;
    let name = longTok.replace(/^--/, '');
    if (name.startsWith('no-')) name = name.slice(3);
    return name.replace(/-([a-z0-9])/g, (_, c: string) => c.toUpperCase());
}

describe('OPTION_SPECS key ↔ cliFlag consistency', () => {
    it('every entry key equals the attribute commander derives from its cliFlag (no dead options)', () => {
        const bad: string[] = [];
        for (const s of OPTION_SPECS) {
            const derived = commanderAttributeName(s.cliFlag);
            if (derived !== undefined && s.key !== derived) {
                bad.push(`[${s.command}] key '${s.key}' ≠ derived '${derived}' from '${s.cliFlag}'`);
            }
        }
        expect(bad).toEqual([]);
    });

    it('the derivation self-checks on known shapes (incl. R_e-style + negation flags)', () => {
        expect(commanderAttributeName('--epiinf-re-mean <m>')).toBe('epiinfReMean');
        expect(commanderAttributeName('-i, --input <file>')).toBe('input');
        expect(commanderAttributeName('--no-gtr-normalize')).toBe('gtrNormalize');
        expect(commanderAttributeName('--seir-phydyn-r0-mean <m>')).toBe('seirPhydynR0Mean');
    });
});
