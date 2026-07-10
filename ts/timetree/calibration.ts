/**
 * F3.3 node-age (MRCA) calibration density (`\secref{nodecalibration}`, `\eqref{eq:nodeagecalibration}`).
 *
 * A calibration places a prior density on the age of the MRCA of a named taxon set `S`.  It is
 * an additive `LogTargetTerm` (NOT a genealogy-prior owner) that:
 *   - scores `t_MRCA(S)` under the offset-plus-family density `\eqref{eq:nodeagecalibration}`
 *     (a hard minimum `offset` shifts a base family on `[0,∞)`);
 *   - BINDS `S` monophyletic (a calibration implies monophyly of `S`, else the MRCA age names a
 *     larger, topology-dependent node — `\secref{nodecalibration}`), enforced by the same
 *     Extension-I `attachmentPolicy.candidateFilter` support restriction as
 *     {@link monophylyConstraintTerm} plus a target-indicator backstop;
 *   - declares `providesTimeCalibration` (it is calibration-mandate source (2), `\secref{calibration}`).
 *
 * Composition with the genealogy prior is naive-multiplicative BY DEFAULT — a documented
 * approximation that double-counts the calibrated age against the tree-prior marginal (Heled &
 * Drummond 2012, `\secref{nodecalibration}`).  The Heled-Drummond calibrated-tree-prior correction
 * is now available OPT-IN: supply `treePriorMarginalLogDensity` (a callback giving the ACTIVE tree
 * prior's marginal log-density on the calibrated MRCA age) and the term SUBTRACTS it — conditioning
 * the tree prior on the calibrated age so the user's calibration density is the ONLY prior on that
 * node.  Absent (the default) ⇒ the v1 naive form, bit-identical.  Spec: the corrected density
 * `\secref{calibratedtreeprior}` (`doc/tex/phylodynamics.tex`, the conditioned-tree appendix,
 * referencing the main-body `\secref{nodecalibration}`).
 */
import { Node, mrca, isMonophyletic, GetTreeNodes } from '../tree';
import { History } from '../history';
import { ChainState, StateSlot, LogTargetTerm, AttachFilterCtx } from '../priors';
import { nodeTimesFromState, rootFromState } from '../tree-state';
import { resolveClades, graftKeepsClades } from './monophyly';
import { Real , Util } from '../mathutil';

/** A calibration distribution family (the base family `g` of `\eqref{eq:nodeagecalibration}`). */
export type CalibrationFamily =
    | { kind: 'lognormal'; logMean: Real; logSd: Real }
    | { kind: 'exponential'; mean: Real }
    | { kind: 'gamma'; shape: Real; rate: Real }
    | { kind: 'uniform'; width: Real }
    | { kind: 'normal'; mean: Real; sd: Real };

const LOG_2PI = Util.log(2 * Math.PI);

/** Lanczos log-Γ (g=7), accurate to ~1e-13 for x>0 — self-contained (mirrors goldman-yang). */
function logGamma(x: Real): Real {
    const c = [
        0.99999999999980993, 676.5203681218851, -1259.1392167224028,
        771.32342877765313, -176.61502916214059, 12.507343278686905,
        -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
    ];
    if (x < 0.5) return Util.log(Math.PI / Util.sin(Math.PI * x)) - logGamma(1 - x);
    x -= 1;
    let a = c[0];
    const t = x + 7.5;
    for (let i = 1; i < 9; i++) a += c[i] / (x + i);
    return 0.5 * LOG_2PI + (x + 0.5) * Util.log(t) - t + Util.log(a);
}

/**
 * `log p(age | offset, family)` — the offset-plus-family calibration density
 * (`\eqref{eq:nodeagecalibration}`).  For every family except `normal` a hard minimum `offset`
 * shifts the base family onto `y = age − offset ≥ 0` (below `offset` ⇒ −∞); `normal` scores the
 * age directly (the offset is absorbed into the mean — a symmetric secondary calibration).
 */
export function calibrationLogDensity(age: Real, offset: Real, family: CalibrationFamily): Real {
    if (!Number.isFinite(age)) return -Infinity;
    if (family.kind === 'normal') {
        const z = (age - family.mean) / family.sd;
        return -0.5 * LOG_2PI - Util.log(family.sd) - 0.5 * z * z;
    }
    const y = age - offset;
    switch (family.kind) {
        case 'lognormal': {
            if (!(y > 0)) return -Infinity;
            const z = (Util.log(y) - family.logMean) / family.logSd;
            return -0.5 * LOG_2PI - Util.log(y) - Util.log(family.logSd) - 0.5 * z * z;
        }
        case 'exponential':
            if (!(y >= 0)) return -Infinity;
            return -Util.log(family.mean) - y / family.mean;
        case 'gamma': {
            if (!(y > 0)) return -Infinity;
            const { shape, rate } = family;
            return shape * Util.log(rate) - logGamma(shape) + (shape - 1) * Util.log(y) - rate * y;
        }
        case 'uniform':
            if (!(y >= 0) || !(y <= family.width)) return -Infinity;
            return -Util.log(family.width);
    }
}

export interface NodeAgeCalibrationOpts {
    /** Taxon (leaf) NAMES whose MRCA age is calibrated (and forced monophyletic). */
    taxa: string[];
    /** A label for logs / the constraint. */
    name?: string;
    /** Hard minimum age (fossil bound); default 0.  Ignored by the `normal` family. */
    offset?: Real;
    /** The calibration distribution. */
    family: CalibrationFamily;
    /**
     * Heled-Drummond calibrated-tree-prior correction (`\secref{nodecalibration}`, OPT-IN):
     * `log P_tree,marg(t_m)` — the ACTIVE tree prior's marginal log-density on the calibrated
     * MRCA age.  When present, {@link nodeAgeCalibrationTerm.logProb} SUBTRACTS this from the
     * calibration density, conditioning the tree prior on the calibrated age (dividing out its
     * own marginal on `t_m`) so the calibration density is the ONLY prior on the calibrated node,
     * removing the double count (Heled & Drummond 2012).  Supplied by the constructor (the CLI /
     * runner, which knows the active tree prior — e.g.
     * {@link coalescentRootAgeMarginalProvider}).  ABSENT (default) ⇒ the naive multiplicative v1
     * form, bit-identical.  The callback reads any prior hyper-parameters (e.g. `coalescent.Ne`)
     * from `state`.
     */
    treePriorMarginalLogDensity?: (age: Real, state: ChainState) => Real;
}

/**
 * The node-age calibration term (F3.3).  See the file header.  Reads the Mode-2 node times +
 * (dated) root from `extra`; requires Mode 2.
 */
export function nodeAgeCalibrationTerm(opts: NodeAgeCalibrationOpts): LogTargetTerm {
    if (opts.taxa.length < 2) throw new Error('nodeAgeCalibrationTerm: a calibration needs ≥2 taxa (its MRCA)');
    const offset = opts.offset ?? 0;
    if (!(offset >= 0)) throw new Error(`nodeAgeCalibrationTerm: offset must be ≥ 0, got ${offset}`);
    const cladeSpec = [{ name: opts.name, taxa: opts.taxa }];
    let resolved: Set<Node> | null = null;
    const resolveS = (history: History): Set<Node> => (resolved ??= resolveClades(cladeSpec, history)[0]);

    const stateRoot = (state: ChainState): Node => {
        const r = rootFromState(state.extra);
        if (r !== undefined) return r;
        let mx = -1; for (const nd of GetTreeNodes(state.history.tree)) if (nd > mx) mx = nd; return mx;
    };

    return {
        name: `nodeAgeCalibration${opts.name ? `[${opts.name}]` : ''}`,
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,   // calibration-mandate source (2), \secref{calibration}
        operators: [],
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>(),
        logProb: (state: ChainState): Real => {
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('nodeAgeCalibration requires Mode 2 (tree.nodeTimes)');
            const S = resolveS(state.history);
            const root = stateRoot(state);
            // A calibration implies monophyly of S (else the MRCA age is ill-defined).
            if (!isMonophyletic(S, state.history.tree, root)) return -Infinity;
            const m = mrca(S, state.history.tree, root);
            const age = nodeTimes.get(m);
            if (age === undefined) throw new Error(`nodeAgeCalibration: missing age for MRCA node ${m}`);
            const calLog = calibrationLogDensity(age, offset, opts.family);
            // Naive v1 (default): the calibration density alone (multiplies the tree prior).
            if (opts.treePriorMarginalLogDensity === undefined || !Number.isFinite(calLog)) return calLog;
            // Heled-Drummond (opt-in): condition the tree prior on the calibrated age by dividing
            // out its own marginal on t_m ⇒ log p_cal(t_m) − log P_tree,marg(t_m).  A non-finite
            // marginal (tree prior assigns zero density to this age — degenerate) rejects the state.
            const marg = opts.treePriorMarginalLogDensity(age, state);
            if (!Number.isFinite(marg)) return -Infinity;
            return calLog - marg;
        },
        // Bind S monophyletic at proposal construction (same support restriction as the
        // standalone monophyly constraint, \secref{pluggableattach}).
        attachmentPolicy: {
            candidateFilter: (ctx: AttachFilterCtx): boolean =>
                graftKeepsClades(ctx.contracted, ctx.root, ctx.x, ctx.xLeaves, ctx.edge, [resolveS(ctx.history)]),
        },
    } as LogTargetTerm;
}
