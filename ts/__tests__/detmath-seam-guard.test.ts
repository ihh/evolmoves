/**
 * Native-transcendental lint — the static determinism guard for the WASM-everywhere program
 * (doc/plans/wasm-everywhere.md).
 *
 * WHY: the ONLY cross-engine floating-point nondeterminism is the `Math.*` transcendentals — IEEE-754 does not
 * mandate correct rounding for exp/log/pow/sin/…, so each JS engine's libm differs in the last ULP, and a
 * near-boundary Metropolis accept tipping on that ULP forks the accepted chain (⇒ the bit-identical ledger
 * breaks).  The fix is to route every chain-affecting transcendental through the ONE deterministic seam
 * `Util.{exp,log,log1p,expm1,pow}` (ts/mathutil.ts → detmath → Rust-libm-via-WASM).  This lint is the static
 * enforcement; the cross-engine determinism gate is the empirical backstop.
 *
 * The repo has no eslint, so this jest source-scan IS the lint (house style of the other source-scanning
 * guards).  It has three parts:
 *   1. GUARDED modules (the migrated, bit-exact path) — ZERO raw transcendentals (must use Util.*).
 *   2. NO NEW HOLES — any chain-eligible file that is NOT guarded and NOT in the known backlog, yet contains a
 *      raw transcendental, FAILS.  New code cannot silently open a nondeterminism hole.
 *   3. WIDENING_BACKLOG — the files still awaiting migration are tracked explicitly (and reported), so the
 *      remaining work is visible and shrinks monotonically (delete a file here as it moves to Util.*).
 *
 * A deliberate exception inside a guarded module is marked with an `eslint-disable no-restricted-properties`
 * … `eslint-enable …` region (honored here though eslint is not wired) — e.g. the self-contained `RUtil`
 * software-libm namespace in mathutil.ts, which IS the deterministic substrate and is off the accept path.
 *
 * NOT flagged (deliberately): `Math.{sqrt,abs,sign,floor,ceil,round,trunc,min,max,fround}` + constants
 * `Math.{LN2,PI,E,…}` are IEEE-754 correctly-rounded / exact ⇒ already bit-identical across engines.
 */
import * as fs from 'fs';
import * as path from 'path';

const TS_ROOT = path.join(__dirname, '..');

/** Transcendentals WITH a `Util.*` deterministic counterpart — the fix is "use Util.X". */
const SEAMED = ['exp', 'log', 'log1p', 'expm1', 'pow'] as const;
/** Transcendentals with NO det-substrate counterpart yet (M3 widening) — still nondeterministic if used on a
 *  chain path; today they live only in not-yet-migrated modules (e.g. Box-Muller `cos` in geometric-gap-target). */
const UNSEAMED = ['log2', 'log10', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
    'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh', 'cbrt', 'hypot'] as const;
const ALL_TRANSCENDENTAL = [...SEAMED, ...UNSEAMED];
const TRANSCENDENTAL_RE = new RegExp(`\\bMath\\.(${ALL_TRANSCENDENTAL.join('|')})\\s*\\(`);

/** The migrated, bit-exact modules.  ZERO raw transcendentals — all route through the Util.* seam. */
const GUARDED_MODULES = ['mathutil.ts', 'tkf.ts', 'hmm.ts', 'felsenstein.ts', 'mcmc.ts', 'mcmc-runner.ts', 'envelope.ts'];

/**
 * Documented exceptions: an UN-SEAMED transcendental in a guarded module that is genuinely OFF the bit-exact
 * accept path and has no det-substrate counterpart yet.  Central registry (vs a scattered source eslint-disable)
 * so every known gap is visible in one place; each is matched by a stable code `snippet`.  When the substrate
 * gains the missing seam (M3) OR the config is brought onto the accept path, remove the entry + migrate.
 */
const GUARDED_EXCEPTIONS: { module: string; snippet: string; reason: string }[] = [
    {
        module: 'mcmc-runner.ts',
        snippet: 'Math.cos(2 * Math.PI',
        reason: 'Box-Muller standardNormal — used only by UCLN relaxed-clock rho moves, OFF the minimal accept '
            + 'path; no det-cos in the substrate yet (M3 widening). The paired Util.log is already deterministic.',
    },
];

function isAllowedException(module: string, hitText: string): boolean {
    return GUARDED_EXCEPTIONS.some(e => e.module === module && hitText.includes(e.snippet));
}

/**
 * The widening backlog: chain-eligible modules that STILL use raw `Math.*` transcendentals, pending migration
 * to the Util.* seam.  Allowlisted so the lint is green today while enforcing "no NEW holes".  **As a file
 * migrates to Util.*, DELETE its line here** — the list shrinks monotonically and the remaining work stays
 * visible.  A raw transcendental in a file that is neither guarded nor listed here is a build failure.
 */
const WIDENING_BACKLOG = new Set([
    'alignment-auxiliary.ts', 'ancestral.ts', 'cli/evolmoves.ts', 'cluster/cap2-crp.ts', 'cluster/cat-moves.ts',
    'cluster/cluster-moves.ts', 'cluster/column-crp.ts', 'cluster/column-dynfield.ts', 'cluster/covariation-model.ts',
    'cluster/dynfield-emission.ts', 'cluster/dynfield-field-moves.ts', 'cluster/dynfield-field-rate.ts',
    'cluster/dynfield-hr.ts', 'cluster/dynfield-kernel.ts', 'cluster/dynfield-moves.ts', 'cluster/dynfield-repair.ts',
    'cluster/dynfield-simulator.ts', 'cluster/dynfield-site-rate.ts', 'cluster/dynfield-split-merge.ts',
    'cluster/pair-marginal.ts', 'cluster/pinned-realign.ts', 'cluster/reassign.ts', 'felsenstein-paired.ts',
    'fsa/derivatives.ts', 'fsa/newton.ts', 'fsa/pair_fb.ts', 'fsa/pair_posteriors.ts', 'fsa/pair_selection.ts',
    'fsa/profile_nj.ts', 'fsa/profile_pair.ts', 'fsa/viterbi_linspace.ts', 'fsa/viterbi_sl.ts',
    'geometric-gap-target.ts', 'multifamily-mcmc.ts', 'multifamily-sharedtree.ts', 'phylogeo/mascot.ts',
    'phylogeo/trait-ctmc.ts', 'posterior/stepping-stone.ts', 'postproc/mcc.ts', 'priors.ts', 'replica-mcmc.ts',
    'run-analysis.ts', 'simulator.ts', 'slice.ts', 'submat.ts', 'substmodels/block-gibbs.ts',
    'substmodels/branch-omega.ts', 'substmodels/branch-site-omega.ts', 'substmodels/cmixture.ts',
    'substmodels/codon-site-omega.ts', 'substmodels/gamma.ts', 'substmodels/goldman-yang.ts',
    'substmodels/gtr-blockgibbs.ts', 'substmodels/gtr.ts', 'substmodels/holmes-rubin.ts', 'substmodels/indel-rates.ts',
    'substmodels/invariable.ts', 'substmodels/mixdom-train.ts', 'substmodels/mixdom.ts', 'substmodels/mixfrag-sim.ts',
    'substmodels/mixfrag.ts', 'substmodels/nucleotide.ts', 'substmodels/raser-persite.ts', 'substmodels/raser.ts',
    'summed-out-examples.ts', 'timetree/bdmm.ts', 'timetree/bdsir.ts', 'timetree/bdsky.ts', 'timetree/birth-death.ts',
    'timetree/calibration.ts', 'timetree/clocks.ts', 'timetree/coalescent.ts', 'timetree/fbd.ts',
    'timetree/growth-coalescent.ts', 'timetree/moves.ts', 'timetree/phydyn.ts', 'timetree/topology.ts',
    'timetree/yule.ts', 'tree-consensus.ts',
]);

/** Directories / files that are NOT chain-eligible (never signed) and so are exempt from the scan. */
function isExempt(rel: string): boolean {
    return rel.includes('__tests__/') || rel.endsWith('.test.ts') || rel.endsWith('.d.ts')
        || rel.startsWith('webgpu/')        // GPU/WGSL is f32 by definition — never a bit-exact path
        || rel.startsWith('experiments/')   // one-off benchmarks/diagnostics, not the chain
        || rel === 'detmath.ts';            // the seam's own Math.* FALLBACK (used only when wasm is absent)
}

/** Scan a source for raw transcendentals, honoring `eslint-disable no-restricted-properties` regions +
 *  single-line `eslint-disable-line/-next-line` opt-outs.  Returns one hit per offending line. */
function scanForTranscendentals(source: string): { line: number; fn: string; text: string }[] {
    const lines = source.split('\n');
    const hits: { line: number; fn: string; text: string }[] = [];
    let disabled = false, disableNext = false;
    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        if (/eslint-disable\b(?!-)/.test(line) && /no-restricted-properties/.test(line)) disabled = true;
        if (/eslint-enable\b/.test(line) && /no-restricted-properties/.test(line)) { disabled = false; continue; }
        const lineExempt = disableNext || (/eslint-disable-line/.test(line) && /no-restricted-properties/.test(line));
        disableNext = /eslint-disable-next-line/.test(line) && /no-restricted-properties/.test(line);
        if (disabled || lineExempt) continue;
        const m = line.match(TRANSCENDENTAL_RE);
        if (m) hits.push({ line: i + 1, fn: m[1], text: line.trim() });
    }
    return hits;
}

/** Recursively list every `.ts` under `dir`, as repo-relative-to-ts/ paths (posix separators). */
function walkTs(dir: string): string[] {
    const out: string[] = [];
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const abs = path.join(dir, entry.name);
        if (entry.isDirectory()) out.push(...walkTs(abs));
        else if (entry.name.endsWith('.ts')) out.push(path.relative(TS_ROOT, abs).split(path.sep).join('/'));
    }
    return out;
}

const seamHint = (fn: string): string =>
    (SEAMED as readonly string[]).includes(fn) ? `use Util.${fn}` : `no det seam yet (M3 widening) — keep off the accept path`;

describe('native-transcendental lint — chain-affecting Math.* routes through the Util.* det seam', () => {
    // 1. Guarded modules must be CLEAN (all transcendentals, not just the seamed ones).
    for (const mod of GUARDED_MODULES) {
        test(`GUARDED ${mod} has no raw Math.* transcendental`, () => {
            const hits = scanForTranscendentals(fs.readFileSync(path.join(TS_ROOT, mod), 'utf8'))
                .filter(h => !isAllowedException(mod, h.text));   // documented off-path exceptions (GUARDED_EXCEPTIONS)
            const detail = hits.map(h => `  ${mod}:${h.line}  [${seamHint(h.fn)}]  ${h.text}`).join('\n');
            expect(hits.length === 0 ? '' : `raw Math.* on the bit-exact path:\n${detail}`).toBe('');
        });
    }

    // 2. No NEW holes: any chain-eligible file that is neither guarded nor backlogged must be clean.
    test('no NEW native-transcendental holes (file not guarded and not in WIDENING_BACKLOG)', () => {
        const guarded = new Set(GUARDED_MODULES);
        const offenders: string[] = [];
        for (const rel of walkTs(TS_ROOT)) {
            if (isExempt(rel) || guarded.has(rel) || WIDENING_BACKLOG.has(rel)) continue;
            const hits = scanForTranscendentals(fs.readFileSync(path.join(TS_ROOT, rel), 'utf8'));
            if (hits.length) offenders.push(`  ${rel}:${hits[0].line}  [${seamHint(hits[0].fn)}]  ${hits[0].text}`);
        }
        expect(offenders.length === 0 ? '' :
            `new raw Math.* transcendental(s) in a non-guarded, non-backlogged file — route through Util.* (or, if\n`
            + `genuinely un-migratable now, add the file to WIDENING_BACKLOG with justification):\n${offenders.join('\n')}`,
        ).toBe('');
    });

    // 3. Backlog hygiene: every listed file still exists and still has a transcendental (else migrated → prune it).
    test('WIDENING_BACKLOG is accurate (no stale entries) + reports remaining widening work', () => {
        const stale: string[] = [];
        for (const rel of WIDENING_BACKLOG) {
            const abs = path.join(TS_ROOT, rel);
            if (!fs.existsSync(abs)) { stale.push(`${rel} (deleted)`); continue; }
            if (scanForTranscendentals(fs.readFileSync(abs, 'utf8')).length === 0) stale.push(`${rel} (migrated — remove it)`);
        }
        // eslint-disable-next-line no-console
        console.log(`[native-transcendental lint] widening backlog: ${WIDENING_BACKLOG.size} file(s) still on raw Math.*.`);
        expect(stale.length === 0 ? '' : `WIDENING_BACKLOG has stale entries (delete these lines):\n  ${stale.join('\n  ')}`).toBe('');
    });

    // 4. Guarded exceptions stay honest: each registered exception's snippet must still be present in its
    //    module (else the gap was migrated/removed and the exception is stale — masking would be a real risk).
    test('GUARDED_EXCEPTIONS are live (no stale off-path allowance)', () => {
        const stale = GUARDED_EXCEPTIONS.filter(e => {
            const abs = path.join(TS_ROOT, e.module);
            return !fs.existsSync(abs) || !fs.readFileSync(abs, 'utf8').includes(e.snippet);
        }).map(e => `${e.module}: "${e.snippet}"`);
        expect(stale.length === 0 ? '' : `stale GUARDED_EXCEPTIONS (snippet no longer present — remove):\n  ${stale.join('\n  ')}`).toBe('');
    });

    // 5. Self-tests — the scanner detects the full set, honors exemptions, and ignores deterministic ops.
    test('the scanner fires correctly (self-test)', () => {
        expect(scanForTranscendentals('const y = Math.log(x);').map(h => h.fn)).toEqual(['log']);
        expect(scanForTranscendentals('a=Math.cos(t); b=Math.hypot(p,q); c=Math.atan2(y,x);').length).toBe(1); // one/line
        expect(scanForTranscendentals('Math.exp(a)\nMath.pow(b,c)\nMath.sin(d)').length).toBe(3);               // one/offending line
        expect(scanForTranscendentals('Math.sqrt(x)+Math.max(a,b)+Math.floor(z)+Math.LN2').length).toBe(0);     // deterministic
        expect(scanForTranscendentals('Util.log(x) + Util.pow(a,b)').length).toBe(0);                            // the seam is OK
        expect(scanForTranscendentals(
            '/* eslint-disable no-restricted-properties */\nMath.pow(2, n)\n/* eslint-enable no-restricted-properties */').length).toBe(0);
        expect(seamHint('log')).toMatch(/Util\.log/);
        expect(seamHint('cos')).toMatch(/no det seam/);
    });
});
