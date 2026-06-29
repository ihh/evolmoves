/**
 * COMBINATION-MATRIX smoke harness — `doc/plans/compatibility-by-default.md` §3d.
 *
 * Runs the cross-product of feature axes, each cell a TINY chain on a tiny
 * fixture, and asserts that EVERY cell either:
 *   (a) RUNS cleanly to completion (a finite likelihood trace, no NaN), or
 *   (b) THROWS a RECOGNIZED composition error (matched against the
 *       allowlist of known guard messages below).
 *
 * A cell that throws an UNRECOGNIZED error, crashes, NaNs, or corrupts state is
 * a TEST FAILURE.  This auto-catches the combinatorial breakage this project
 * keeps hitting (Mode-2 × moves, multi-family × plugins, factor-ownership
 * conflicts, …).
 *
 * AXES (see the registries below):
 *   - mode:   { mode1 (default), mode2 (time-tree) }
 *   - plugin: { none, gtr, indelRates, mixfrag, tkfdp, mixdom }
 *   - family: { single (runMCMC), multi (runMultiFamilyMCMC, 2 families) }
 *   - exec:   { serial }
 *
 * Each cell is built FAITHFULLY by reusing the REAL factories (`buildTerm`, the
 * Mode-2 tree-state helpers, `runMultiFamilyMCMC` with a `LinkageSpec`) — NOT
 * hand-rolled approximations — so the matrix genuinely exercises the
 * compositions.  Adding a feature = adding one registry entry.
 *
 * HONESTY: if a cell reveals a GENUINE combinatorial bug, it is marked with an
 * explicit `KNOWN_BUG` annotation (the harness reports it as a finding) — it is
 * NOT papered over by widening the allowlist.  As of the initial authoring no
 * silent-corruption / NaN / crash bug was found: every cell either runs-clean
 * or throws-recognized.  Two SHARP EDGES were surfaced (clean refusals, not
 * silent mis-runs — documented inline + in the harness report):
 *
 *   1. Mode-2 + any plugin that relies on the runner auto-seeding its owned
 *      slots: `runMCMC` ADOPTS `config.resumeExtra` as-is and SKIPS the per-term
 *      `sampleInitial` walk (mcmc-runner.ts ~2447), so a Mode-2 chain (which MUST
 *      pass resumeExtra for the tree-state) leaves a plugin's slots (indel.rates,
 *      mixdom's indel.ordering, …) UNSEEDED — they then throw a clear fail-loud
 *      "slot not in state.extra" mid-chain.  The faithful production setup (which
 *      this harness performs) is to PRE-SEED the plugin slots into resumeExtra.
 *      There is no chain-start composition guard for the un-pre-seeded case; it
 *      fails at first slot-use, not at start.
 *
 *   2. Multi-family × Mode-2 is UNWIRED: `runMultiFamilyMCMC` threads only
 *      globalExtra + per-family `extra` (no per-family tree-state concept).  The
 *      UNCOUPLED path (override plugins kept per-family) happens to RUN (each
 *      family is an independent Mode-2 chain once its extra is pre-seeded).  The
 *      COUPLED path (a param plugin shared globally) REFUSES cleanly: its
 *      per-family-block round feeds back a both-modes extra (Mode-2 slots +
 *      a Mode-1 tree.branchLengths) which `validateTreeStateMode` rejects at the
 *      next block's chain start — fail-loud, before any sample.
 *
 * Underscore-omitted from the filename per CLAUDE.md convention: it runs fast
 * (< ~30 s) and belongs in the FAST suite.
 */
import { runMCMC, MCMCConfig, MCMCResult } from '../mcmc-runner';
import { runMultiFamilyMCMC } from '../multifamily-mcmc';
import { linkShared } from '../linkage';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { CollectionState, StateSlot, LogTargetTerm, emptyExtraState } from '../priors';
import { buildTerm, LogTargetTermSpec } from '../term-codec';
import {
    nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot,
} from '../tree-state';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { uclnClockTerm } from '../timetree/clocks';
import { timeTreeMovesTerm, timeTreeRateMovesTerm } from '../timetree/moves';
import { makeBranchKey, BranchKey, parseBranch, Children, GetTreeNodes, degree } from '../tree';
import { MIXDOM_D3F1_ALPHABET } from '../io/mixdom-d3f1';

// ----------------------------------------------------------------------------
// Fixtures: a tiny DNA tree+MSA, plus a tiny PROTEIN tree+MSA (mixdom requires
// the 20-AA d3f1 residue order — it OVERRIDES the substitution factor with the
// bundled d3f1 per-domain profiles, indexed by that alphabet).
// ----------------------------------------------------------------------------
const dna: Alphabet = ['A', 'C', 'G', 'T'];
const protAlphabet: Alphabet = MIXDOM_D3F1_ALPHABET.split('');

function dnaDenseParams(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.1);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.02, mu: 0.04, r: 0.5 } };
}

/** A 2-class profile-mixture (Blocky) DNA model — TKF-DP REQUIRES a class mixture. */
function dnaBlockyParams(): TKF92Params {
    const rev = (pi: number[], rho: number[][]): DenseRateMatrix => {
        const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
        Q.setNegativeDiagonal();
        return Q;
    };
    const Q0 = rev([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
    const Q1 = rev([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
    return { sub: new BlockyRateMatrix([Q0, Q1], [0.5, 0.5]), indel: { lambda: 0.02, mu: 0.04, r: 0.4 } };
}

/** Uniform-ish protein DenseRateMatrix base (mixdom OVERRIDES sub via d3f1, but
 *  needs a same-alphabet base TKF92Params for its ψ proposal / decoupled realign). */
function protDenseParams(): TKF92Params {
    const A = protAlphabet.length;
    const m = new DenseRateMatrix(createDummyAlphabetMapping(protAlphabet));
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) m.setRate(i, j, 0.02);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.02, mu: 0.04, r: 0.5 } };
}

const DNA_NEWICK = '((a:1,b:1)e:1,(c:1,d:1)f:1)g;';
function dnaHistory(rows: Record<string, string>): History {
    return parseTreeAndMSA(DNA_NEWICK, new Map(Object.entries(rows)) as never, dna).history;
}
function dnaHistoryA(): History {
    return dnaHistory({ a: 'AC-', b: 'AC-', c: '-AC', d: '-AC', e: '**-', f: '-**', g: '***' });
}
function dnaHistoryB(): History {
    return dnaHistory({ a: 'GT-', b: 'GA-', c: '-TC', d: '-TG', e: '**-', f: '-**', g: '***' });
}

/** Tiny protein fixture over the d3f1 alphabet (2 leaves; columns gap-free so the
 *  domain-segmentation Forward has well-defined presence). */
function protHistory(): History {
    return parseTreeAndMSA(
        '(A:0.4,B:0.4)R;',
        new Map([['A', 'ARNDC'], ['B', 'ARNEC'], ['R', '*****']]) as never,
        protAlphabet,
    ).history;
}
function protHistory2(): History {
    return parseTreeAndMSA(
        '(A:0.4,B:0.4)R;',
        new Map([['A', 'QEGHI'], ['B', 'QDGHI'], ['R', '*****']]) as never,
        protAlphabet,
    ).history;
}

// ----------------------------------------------------------------------------
// RECOGNIZED-ERROR allowlist.  A cell THROW is a PASS iff its message matches
// one of these regexes.  Collected from the actual guards in the codebase
// (ts/priors.ts validate*, ts/multifamily-mcmc.ts, ts/tree-state.ts, the
// CLI factor-exclusion guards — though those are CLI-level; at the runMCMC /
// runMultiFamilyMCMC level the guards below are the ones that fire).
//
// Each entry has a stable label (reported in the matrix) + a regex.
// ----------------------------------------------------------------------------
interface RecognizedError { label: string; re: RegExp; }
const RECOGNIZED_ERRORS: RecognizedError[] = [
    { label: 'multifamily:global-override', re: /global override|registers a likelihood-factor override/i },
    { label: 'multifamily:global-gibbs', re: /global Gibbs operator/i },
    { label: 'multifamily:no-global-term', re: /no prior term declares a 'global'/i },
    { label: 'multifamily:no-global-operators', re: /no global operators to sample/i },
    { label: 'ownership:likelihood-factor', re: /validateLikelihoodOverrideOwnership failed/i },
    { label: 'ownership:canonical-slot', re: /validateCanonicalSlotOwnership failed/i },
    { label: 'ownership:move-weight', re: /validateMoveWeightOverrideOwnership failed/i },
    { label: 'mode:term-op-incompatible', re: /validateTermOpModeCompatibility|incompatible with the active tree mode|changes topology|preserve the Mode-2/i },
    // FINDING (multi-family × Mode-2, coupled path): the coupled multi-family
    // runner is Mode-1-only by design (no per-family tree-state threading); when
    // forced into Mode-2 its per-family-block round feeds back a state that
    // carries BOTH the Mode-2 slots and a Mode-1 tree.branchLengths slot, which
    // `validateTreeStateMode` rejects at the NEXT block's chain start.  The throw
    // is a CLEAN refusal (fires at chain start, before any sample) — NOT a silent
    // mis-run — but it surfaces a genuinely unwired combination.  See the report.
    { label: 'mode:tree-state-invalid', re: /validateTreeStateMode|both Mode-1 \(tree\.branchLengths\) and Mode-2|both Mode-1 and Mode-2|time-tree state/i },
    // FINDING (multi-family × Mode-2): an UNWIRED combination.  The multi-family
    // runner threads only globalExtra + per-family `extra` — it has NO concept of
    // per-family tree-state (nodeTimes/clockRates/root), so a Mode-2 term landing
    // in a per-family block finds no tree-state and throws THIS fail-loud guard.
    // The throw is CORRECT (fail-loud for an unsupported combo, NOT a silent
    // mis-run) — but it fires MID-CHAIN inside a per-family block, not at chain
    // start.  See the harness report.  Recognized as a clean composition refusal.
    { label: 'mode:multifamily-requires-mode2-state', re: /requires Mode[ -]?2 \(tree\./i },
];
function matchRecognized(msg: string): RecognizedError | undefined {
    return RECOGNIZED_ERRORS.find((e) => e.re.test(msg));
}

// ----------------------------------------------------------------------------
// Axis registries.  A cell config is assembled from one entry of each axis.
// ----------------------------------------------------------------------------

/** What a plugin axis contributes to a cell. */
interface PluginSetup {
    /** The base params the chain uses (alphabet + mixture class structure differ
     *  per plugin). */
    params: TKF92Params;
    /** History factories (1 for single-family, 2 for multi-family). */
    histA: () => History;
    histB: () => History;
    /** The prior term spec, or null for the no-plugin baseline. */
    termSpec: LogTargetTermSpec | null;
    /** Extra builtin move weights this plugin needs (e.g. tkfdp's alignBranch). */
    extraMoveWeights?: Partial<Record<string, number>>;
}

const PLUGIN_AXIS: Record<string, () => PluginSetup> = {
    none: () => ({
        params: dnaDenseParams(),
        histA: dnaHistoryA, histB: dnaHistoryB,
        termSpec: null,
    }),
    gtr: () => ({
        params: dnaDenseParams(),
        histA: dnaHistoryA, histB: dnaHistoryB,
        // exchWeight>0 so the GTR block-Gibbs operators actually fire.
        termSpec: { type: 'gtrBlockGibbs', opts: { exchWeight: 1, freqWeight: 1 } },
    }),
    indelRates: () => ({
        params: dnaDenseParams(),
        histA: dnaHistoryA, histB: dnaHistoryB,
        termSpec: { type: 'indelRates', opts: { init: { lambda: 0.02, mu: 0.04, r: 0.5 } } },
    }),
    mixfrag: () => ({
        params: dnaDenseParams(),
        histA: dnaHistoryA, histB: dnaHistoryB,
        // F=2 fixed mixture, the standard mixfrag indel override.
        termSpec: { type: 'mixfrag', opts: { mixture: { exts: [0.4, 0.4], weights: [0.5, 0.5] } } },
    }),
    tkfdp: () => ({
        // TKF-DP REQUIRES a profile-mixture substitution model (getNumClasses>1).
        params: dnaBlockyParams(),
        histA: () => dnaHistory({ a: 'ACG', b: 'ACA', c: 'AGG', d: 'AGA', e: '***', f: '***', g: '***' }),
        histB: () => dnaHistory({ a: 'TCG', b: 'TCA', c: 'TGG', d: 'TGA', e: '***', f: '***', g: '***' }),
        termSpec: { type: 'columnCRPCap2', opts: { alphaZ: 1.4, reassignSubsample: 1.0, reassignWeight: 1 } },
        // alignBranch (full envelope) drives column birth/death so the repair fires.
        extraMoveWeights: { alignBranch: 1 },
    }),
    mixdom: () => ({
        // MixDom OWNS BOTH factors and needs the 20-AA d3f1 alphabet.
        params: protDenseParams(),
        histA: protHistory, histB: protHistory2,
        termSpec: { type: 'mixdom', opts: {} },
    }),
};

/** Build the Mode-2 time-tree extra-state + the coalescent×UCLN+time/rate-move
 *  terms for a given history, mirroring the CLI `--time-tree` block and the
 *  `_stat_timetree_mode2_recovery` setup.  Returns the resumeExtra slots and the
 *  Mode-2 prior terms to append. */
function buildMode2(history: History): { resumeExtra: Map<string, StateSlot>; terms: LogTargetTerm[] } {
    const tree = history.tree;
    const nodes = [...GetTreeNodes(tree)];
    let root = nodes.find((n) => degree(n, tree) === 2);
    if (root === undefined) root = nodes.filter((n) => degree(n, tree) >= 3).sort((a, b) => a - b)[0];
    if (root === undefined) throw new Error('buildMode2: tree too small (no internal node)');

    // Node times by depth-from-leaves: t_n = max_c (t_c + B(n,c)).
    const nodeTimes = new Map<number, number>();
    const visit = (n: number): number => {
        const kids = Children(n, tree, root!);
        if (kids.length === 0) { nodeTimes.set(n, 0); return 0; }
        let t = 0;
        for (const c of kids) t = Math.max(t, visit(c) + history.branchLength.get(makeBranchKey(n, c))!);
        nodeTimes.set(n, t); return t;
    };
    visit(root);

    // Per-branch clock rate ρ = B / duration.
    const clockRates = new Map<BranchKey, number>();
    const logr: number[] = [];
    for (const bk of tree) {
        const [a, b] = parseBranch(bk);
        const [p, c] = (nodeTimes.get(a)! > nodeTimes.get(b)!) ? [a, b] : [b, a];
        const dur = nodeTimes.get(p)! - nodeTimes.get(c)!;
        const rho = dur > 0 ? history.branchLength.get(bk)! / dur : 1;
        clockRates.set(bk, rho > 0 ? rho : 1e-6);
        logr.push(Math.log(clockRates.get(bk)!));
    }
    const M = logr.reduce((s, x) => s + x, 0) / logr.length;
    const sigma = Math.max(0.25, Math.sqrt(logr.reduce((s, x) => s + (x - M) * (x - M), 0) / logr.length));

    const resumeExtra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
    ]);
    // A coalescent Ne sized roughly to the genealogy.
    const Ne = Math.max(1e-3, nodeTimes.get(root)! / 2);
    const terms: LogTargetTerm[] = [
        constantCoalescentTermFixedNe(Ne),
        uclnClockTerm({ logMean: M, logSd: sigma }),
        timeTreeMovesTerm({ logScaleBound: 0.5 }),
        timeTreeRateMovesTerm({ logScaleBound: 0.5 }),
    ];
    return { resumeExtra, terms };
}

// ----------------------------------------------------------------------------
// Cell runner.
// ----------------------------------------------------------------------------
type Mode = 'mode1' | 'mode2';
type Family = 'single' | 'multi';
type Exec = 'serial';

interface CellCoord { mode: Mode; plugin: string; family: Family; exec: Exec; }
type CellOutcome =
    | { kind: 'ran'; finalLL: number }
    | { kind: 'threw'; recognized: RecognizedError; message: string }
    | { kind: 'unrecognized'; message: string };

const TINY_ITERS = 5;

/** Base (Mode-1 single-family) move weights — alignment + a couple of topo/brlen
 *  moves so the chain exercises something.  Plugins may add their own. */
function baseMoveWeights(): Partial<Record<string, number>> {
    return { alignSubtree: 1, treeScale: 1, branchSlide: 1 };
}

function assertFiniteResult(res: MCMCResult): number {
    // Every per-iteration likelihood must be finite (no NaN / no silent corruption).
    for (const ll of res.logLikelihoods) {
        if (!Number.isFinite(ll)) {
            throw new Error(`NON-FINITE likelihood in trace: ${ll}`);
        }
    }
    const finalLL = res.logLikelihoods.length > 0
        ? res.logLikelihoods[res.logLikelihoods.length - 1]
        : 0;
    if (!Number.isFinite(finalLL)) throw new Error(`NON-FINITE final likelihood: ${finalLL}`);
    return finalLL;
}

async function runCell(coord: CellCoord): Promise<CellOutcome> {
    try {
        const setup = PLUGIN_AXIS[coord.plugin]();
        const term: LogTargetTerm | null = setup.termSpec
            ? buildTerm(setup.termSpec, { base: setup.params })
            : null;

        // Assemble move weights: base + plugin extras.  In Mode-2 the topology/
        // branch-length builtins are NOT pre-disabled here (the test wants to see
        // the guard fire if a move is incompatible) — but we DO drop them from the
        // base set, because the production path (CLI) disables them and the runner's
        // mode guards apply to TERM ops, not builtins.  We keep alignSubtree (a
        // Mode-2-safe alignment move) + the time/rate-axis term moves.
        const moveWeights: Partial<Record<string, number>> =
            coord.mode === 'mode2'
                ? { alignSubtree: 1, ...(setup.extraMoveWeights ?? {}) }
                : { ...baseMoveWeights(), ...(setup.extraMoveWeights ?? {}) };

        if (coord.family === 'single') {
            const priorTerms: LogTargetTerm[] = [];
            if (term) priorTerms.push(term);
            let resumeExtra: Map<string, StateSlot> | undefined;
            const history = setup.histA();
            if (coord.mode === 'mode2') {
                const m2 = buildMode2(history);
                resumeExtra = m2.resumeExtra;
                priorTerms.push(...m2.terms);
                // FAITHFUL Mode-2 + plugin setup: the runner ADOPTS resumeExtra as-is
                // and SKIPS the per-term `sampleInitial` walk (mcmc-runner.ts ~2447),
                // so any plugin slot (indel.rates, mixdom's indel.ordering, …) must be
                // PRE-SEEDED into resumeExtra by the caller — exactly what a real
                // Mode-2 + plugin user (or a future CLI wiring) must do.  We seed the
                // plugin term's owned slots through its own sampleInitial.
                if (term && term.sampleInitial) {
                    const seedRng = (() => { let s = 12345; return () => (s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff; })();
                    const seeded = term.sampleInitial(seedRng, { history, extra: resumeExtra });
                    for (const [k, v] of seeded) if (!resumeExtra.has(k)) resumeExtra.set(k, v);
                }
            }
            const config: MCMCConfig = {
                seed: 20260629,
                numIterations: TINY_ITERS,
                params: setup.params,
                moveWeights: moveWeights as MCMCConfig['moveWeights'],
                priorTerms: priorTerms.length > 0 ? priorTerms : undefined,
                resumeExtra,
                subtreeExpansionProb: 0.5,
                bandWidth: Infinity,
                thinning: 1,
                burnIn: 0,
                logScaleBound: 0.1,
                skipSampledHistoriesStorage: true,
                strictMoves: true,  // any kernel throw fails the cell (no silent swallow)
            } as MCMCConfig;
            const res = await runMCMC(history, config);
            return { kind: 'ran', finalLL: assertFiniteResult(res) };
        }

        // ---- multi-family ----
        // Two tiny families.  PARAM plugins (gtr / indelRates) are SHARED globally
        // via a LinkageSpec on their owned slot (the coupled path).  OVERRIDE
        // plugins (mixfrag / tkfdp / mixdom) are kept PER-FAMILY (local) — a global
        // override is a known-incompatible combination (the multifamily guard fires
        // when forced global; per-family it should RUN).
        const priorTerms: LogTargetTerm[] = term ? [term] : [];
        // Mode-2 in multi-family is not a production path (the multi-family runner
        // threads no per-family tree-state); we still drive the combination to see
        // whether it composes or refuses CLEANLY.
        if (coord.mode === 'mode2') {
            // Append the Mode-2 terms (built from the shared topology) so they are
            // active in the per-family blocks.
            priorTerms.push(...buildMode2(setup.histA()).terms);
        }

        const config: MCMCConfig = {
            seed: 20260629,
            numIterations: TINY_ITERS,
            params: setup.params,
            moveWeights: moveWeights as MCMCConfig['moveWeights'],
            priorTerms: priorTerms.length > 0 ? priorTerms : undefined,
            subtreeExpansionProb: 0.5,
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 0,
            logScaleBound: 0.1,
            skipSampledHistoriesStorage: true,
            strictMoves: true,
        } as MCMCConfig;

        // Build per-family `extra`.  For Mode-2 the per-family block needs that
        // family's OWN tree-state (the runner adopts fam.extra and skips
        // sampleInitial), so we pre-seed each family's tree-state + the plugin's
        // per-family slots from THAT family's history — the faithful per-family
        // setup.  For Mode-1 the families start empty (runner seeds via
        // sampleInitial inside each block).
        //
        // Share PARAM-folding plugins globally; keep override plugins per-family.
        const isParamPlugin = coord.plugin === 'gtr' || coord.plugin === 'indelRates';
        const linkage = (term && isParamPlugin)
            ? linkShared(term.stateSchema.map((s) => s.slotName))
            : undefined;

        const buildFamilyExtra = (h: History): Map<string, StateSlot> => {
            const e = emptyExtraState();
            if (coord.mode === 'mode2') {
                for (const [k, v] of buildMode2(h).resumeExtra) e.set(k, v);
                // Pre-seed the plugin's OWN slots only for OVERRIDE (per-family)
                // plugins.  A PARAM plugin shared globally lives in globalExtra
                // (seeded by the coupled path) — putting it in per-family extra too
                // is a both-places conflict (mergedExtra throws).
                if (term && term.sampleInitial && !isParamPlugin) {
                    const seedRng = (() => { let s = 999; return () => (s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff; })();
                    for (const [k, v] of term.sampleInitial(seedRng, { history: h, extra: e })) if (!e.has(k)) e.set(k, v);
                }
            }
            return e;
        };

        const collection: CollectionState = {
            families: [
                { history: setup.histA(), extra: buildFamilyExtra(setup.histA()) },
                { history: setup.histB(), extra: buildFamilyExtra(setup.histB()) },
            ],
            globalExtra: emptyExtraState(),
        };

        const res = await runMultiFamilyMCMC(collection, config, {
            linkage,
            rounds: 2,
            globalMovesPerRound: 2,
        });
        // Every family chain must have a finite trace.
        let finalLL = 0;
        for (const fam of res.families) finalLL = assertFiniteResult(fam);
        return { kind: 'ran', finalLL };
    } catch (e) {
        const msg = (e as Error).message ?? String(e);
        const rec = matchRecognized(msg);
        if (rec) return { kind: 'threw', recognized: rec, message: msg };
        return { kind: 'unrecognized', message: msg };
    }
}

// ----------------------------------------------------------------------------
// KNOWN BUGS: cells that reveal a GENUINE combinatorial defect.  Populated only
// if a real bug is found — DO NOT add entries here to make a cell pass; this is
// the explicit "flag for review" surface.  Key = `mode|plugin|family|exec`.
// ----------------------------------------------------------------------------
const KNOWN_BUGS: Map<string, string> = new Map([
    // (none as of authoring)
]);
const coordKey = (c: CellCoord) => `${c.mode}|${c.plugin}|${c.family}|${c.exec}`;

// ----------------------------------------------------------------------------
// The matrix.
// ----------------------------------------------------------------------------
const MODES: Mode[] = ['mode1', 'mode2'];
const PLUGINS = Object.keys(PLUGIN_AXIS);
const FAMILIES: Family[] = ['single', 'multi'];
const EXECS: Exec[] = ['serial'];

describe('combination-matrix smoke harness (compatibility-by-default §3d)', () => {
    // Accumulate outcomes for a final summary table.
    const outcomes = new Map<string, CellOutcome>();

    for (const mode of MODES) {
        for (const plugin of PLUGINS) {
            for (const family of FAMILIES) {
                for (const exec of EXECS) {
                    const coord: CellCoord = { mode, plugin, family, exec };
                    const key = coordKey(coord);
                    const name = `${mode} × ${plugin} × ${family} × ${exec}`;
                    test(name, async () => {
                        const outcome = await runCell(coord);
                        outcomes.set(key, outcome);

                        if (outcome.kind === 'unrecognized') {
                            if (KNOWN_BUGS.has(key)) {
                                // Flagged elsewhere; surface but don't fail the suite here.
                                // eslint-disable-next-line no-console
                                console.error(`[KNOWN BUG ${key}] ${outcome.message}`);
                                return;
                            }
                            throw new Error(
                                `UNRECOGNIZED outcome for cell [${name}]:\n  ${outcome.message}\n` +
                                `  → either a genuine combinatorial bug (flag it) or a missing ` +
                                `guard-message in RECOGNIZED_ERRORS.`,
                            );
                        }
                        // ran or threw-recognized: both are PASS.
                        if (outcome.kind === 'ran') {
                            expect(Number.isFinite(outcome.finalLL)).toBe(true);
                        } else {
                            expect(outcome.recognized).toBeDefined();
                        }
                    }, 30000);
                }
            }
        }
    }

    afterAll(() => {
        // Emit the full matrix as a table for the report.
        const rows: string[] = [];
        rows.push('mode    | plugin     | family | exec   | outcome');
        rows.push('--------|------------|--------|--------|---------------------------');
        for (const mode of MODES) for (const plugin of PLUGINS) for (const family of FAMILIES) for (const exec of EXECS) {
            const key = coordKey({ mode, plugin, family, exec });
            const o = outcomes.get(key);
            let cell: string;
            if (!o) cell = '(not run)';
            else if (o.kind === 'ran') cell = `RAN (finalLL=${o.finalLL.toFixed(3)})`;
            else if (o.kind === 'threw') cell = `THREW:${o.recognized.label}`;
            else cell = `UNRECOGNIZED: ${o.message.split('\n')[0].slice(0, 60)}`;
            rows.push(
                `${mode.padEnd(7)} | ${plugin.padEnd(10)} | ${family.padEnd(6)} | ${exec.padEnd(6)} | ${cell}`,
            );
        }
        // eslint-disable-next-line no-console
        console.log('\n=== COMBINATION MATRIX ===\n' + rows.join('\n') + '\n');
    });
});
