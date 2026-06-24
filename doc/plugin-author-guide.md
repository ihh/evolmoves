# EvolMoves plugin author guide (F5.5)

This is the one-page reference for building a plugin against the F5.5
plugin framework.  Read this first when starting a new term (F2.5b TKF-DP,
F3.4 relaxed clock, F3.6 phylogeography, F2.6 partitioned models, etc.).

The framework provides seven additive, backward-compatible extension
points (A–G) plus the foundational `LogTargetTerm` interface.  Each
extension is opt-in: a term that doesn't need it omits the corresponding
field/method and the runner does what it always did.

## Anatomy of a `LogTargetTerm`

A plugin is a value of type `LogTargetTerm` (declared in `ts/priors.ts`).
The minimum-viable term:

```typescript
const myTerm: LogTargetTerm = {
    name: 'my-term',                    // stable identifier for logs/traces
    stateSchema: [],                    // canonical slots this term owns
    requiredConstraints: {},            // tree-structure constraints
    operators: [],                      // MCMC operators this term provides
    sampleInitial: () => new Map(),     // seed extra-state at chain start
    logProb: (state) => 0,              // contribution to log-target
};
```

A no-op term that contributes 0 to the log-target.  Useful as a starting
template.  The rest of this document covers what each extension lets you
plug into.

---

## Extension A — Named tempering-axes registry

**When to use:**  Your term contributes a factor that should be tempered on
a per-chain temperature axis distinct from `'sub'` / `'indel'`.  E.g.
F2.5b's `'coup'` (coupling-side factor) or F3.4's `'clock'` (clock-rate
prior).

**How:**

```typescript
// Read the axis temperature inside any kernel:
import { getTempAxis } from './tkf';
const T = getTempAxis(params, 'coup');
const factorContribution = untempered / T;
```

The runner populates `params.temperatures.set('coup', T_c)` per chain in
replica-exchange.  Single-chain runs leave the map empty; `getTempAxis`
falls back to `temperatureSub` / `temperatureIndel` / `temperature` /
`1`.

**Companion**: extension B for per-axis decomposed contributions to
`logProb`.

---

## Extension B — Decomposed `logProb`

**When to use:**  Your term's contribution to the prior splits across
multiple tempering axes (e.g., F2.5b's CRP-prior contribution belongs on
`'coup'`, but other parts of the same term could land on `'sub'`).

**How:**

```typescript
const myTerm: LogTargetTerm = {
    // ... other fields
    logProb: (state) => crpPriorLogProb(state) + sumDeltaCoup(state),  // total
    logProbDecomposed: (state) => new Map([
        ['coup', crpPriorLogProb(state) + sumDeltaCoup(state)],
    ]),
};
```

Both methods must agree: `sum(logProbDecomposed(state).values()) ===
logProb(state)`.  The decomposed method is OPTIONAL; runners that don't
need per-axis tempering call `logProb` and ignore the decomposition.

**Helper:** `sumTermLogProbsTempered(terms, state, tempLookup)` builds the
tempered prior contribution for runners that DO temper the prior.

---

## Extension C — Likelihood-factor override registry

**When to use:**  Your term wants to REPLACE a piece of the data likelihood
(currently only `'substitution-felsenstein'` is consumed; future:
`'indel-pairhmm'`).  E.g. F2.5b replaces the per-column Felsenstein sum
with a cluster-aware sum; F2.6 partitioned models override per-partition.

**How:**

```typescript
const myTerm: LogTargetTerm = {
    // ... other fields
    likelihoodFactorOverrides: new Map([
        ['substitution-felsenstein', async (history, params, extra) => {
            // Return the UNTEMPERED substitution-side log-likelihood.
            // makeTKFLogLikelihood applies T_sub on the outside.
            return await myCustomSubstitutionLogL(history, params, extra);
        }],
    ]),
};
```

At chain start, `validateLikelihoodOverrideOwnership(terms)` enforces
single ownership per factor name.

---

## Extension D — `StringMap` and `RealMap` slot codecs

**When to use:**  Your term's sampled state is a string-keyed map (string
values for `StringMap`; numeric values for `RealMap`).  Both round-trip
losslessly via JSON.

**Reserved canonical slot:**  F3.2 owns `'tree.branchLengths'` (RealMap,
BranchKey→Real) — do NOT claim this in any term's `stateSchema`.

**How:**

```typescript
const myTerm: LogTargetTerm = {
    name: 'cluster-CRP',
    stateSchema: [
        { slotName: 'column.partition', kind: 'StringMap' },     // coordsHash → clusterId
        { slotName: 'cluster.pottsMatrix', kind: 'RealArray' },  // symmetric Potts
    ],
    // ...
    sampleInitial: (rng, partial) => new Map<string, StateSlot>([
        ['column.partition', { kind: 'StringMap', value: new Map<string, string>() }],
        ['cluster.pottsMatrix', { kind: 'RealArray', value: new Array(K).fill(0) }],
    ]),
};
```

---

## Extension E — Gibbs operator variant

**When to use:**  Your operator samples from the exact conditional
posterior; an M-H test would always accept.  E.g. F2.5b's
`cluster.reassignColumns` sweeps each new column through its CRP-Gibbs
conditional.

**How:**

```typescript
const reassignOp: Operator = {
    name: 'cluster.reassignColumns',
    constraints: { binaryTree: true },
    weight: 1.0,
    kind: 'gibbs',                       // tell the runner to skip the M-H test
    propose: (state, rng) => {
        const newExtra = gibbsSweep(state, rng);
        return { proposed: { history: state.history, extra: newExtra }, logHR: 0 };  // logHR ignored
    },
};
```

Runner accepts deterministically; counts surface as `'termOperator'`
moves with per-op breakdown in `MCMCResult.termOpAcceptanceCounts`.
NaN `logAccept` still throws as a bug signal.

---

## Extension F — Operator adaptation hook

**When to use:**  Your operator has a tunable step size and you want it
adapted toward a target acceptance rate (Atchadé-Roberts-Rosenthal: 0.234
for vector RW, 0.44 for 1D, ~0.5 for Metropolis-on-log-target).

**How:**

```typescript
class PottsSlideOp implements Operator {
    name = 'cluster.pottsSlide';
    constraints = {};
    weight = 0.5;
    private logSigma = Math.log(0.1);
    private readonly targetRate = 0.234;

    propose(state, rng) {
        const sigma = Math.exp(this.logSigma);
        // ... sample step from N(0, sigma^2) ...
    }

    adapt({ acceptanceRate, iter, isBurnIn }) {
        if (!isBurnIn) return;  // freeze adaptation post-burn-in
        const lr = 1 / Math.sqrt(iter + 1);
        this.logSigma += lr * (acceptanceRate - this.targetRate);
    }
}
```

Runner calls `adapt` every 100 iters during burn-in with rolling-window
stats; one final call right after burn-in ends; no calls during sampling
(preserves detailed balance).

---

## Extension G — Topology-validity hook

**When to use:**  Your term constrains tree topology in a way that should
short-circuit constraint-violating proposals.  E.g. F3.3 calibration
constraints, F3.5 tip-dating, monophyly constraints.

**How:**

```typescript
const monophylyTerm: LogTargetTerm = {
    // ... other fields
    isValidHistory: (history) => {
        const cladeOK = checkMonophyly(history.tree, requiredClade);
        return cladeOK
            ? true
            : { ok: false, reason: `Clade ${requiredClade} not monophyletic` };
    },
};
```

Runner calls `isValidHistory` on the proposed history after each move; if
any term rejects, the move auto-rejects.  Reason string is logged.  The
current implementation runs the check AFTER the M-H accept test (so the
LL/prior delta is still computed); a future optimisation moves the
check INSIDE each `try*` move kernel to skip LL evaluation entirely on
constraint violation.

---

## Putting it all together — a worked example

A minimal coupling-prior term that exercises four extensions:

```typescript
import { LogTargetTerm, Operator } from './priors';
import { getTempAxis } from './tkf';

const couplingTerm: LogTargetTerm = {
    name: 'coupling-prior',
    stateSchema: [
        { slotName: 'coupling.strength', kind: 'RealArray' },  // length-1 scalar
    ],
    requiredConstraints: {},
    operators: [{
        name: 'coupling.strengthSlide',
        constraints: {},
        weight: 0.2,
        kind: 'mh',
        propose: (state, rng) => { /* MH slide on log strength */ },
        adapt: ({ acceptanceRate, isBurnIn }) => { /* ARR adaptation */ },
    }],

    // Extension D: declare RealArray slot (existing codec; no codec work)
    sampleInitial: (rng) => new Map([
        ['coupling.strength', { kind: 'RealArray', value: [1.0] }],
    ]),

    // Extension B: this term's contribution lives on the 'coup' axis only
    logProb: (state) => {
        const k = (state.extra.get('coupling.strength')!.value as number[])[0];
        return logPriorOnStrength(k);
    },
    logProbDecomposed: (state) => new Map([
        ['coup', this.logProb(state)],
    ]),

    // (Extensions A, F, G not used by this minimal example.)
};
```

---

## Cross-references

- `ts/priors.ts` — every extension's interface declarations.
- `ts/mcmc.ts` — `makeTKFLogLikelihood(params, factorOverrides?)` for extension C.
- `ts/mcmc-runner.ts` — operator dispatch (E), adaptation loop (F), validity hook (G).
- `ts/tkf.ts` — `getTempAxis`, `getTempSub`, `getTempIndel` for extension A.
- `doc/plans/competitive-platform-roadmap.md` §F5.5 — strategic motivation.
- `doc/plans/f25b-dp-column-clustering.md` §5.5 — the requirements that motivated extensions A–E.
- `doc/migration-playbook.md` — pattern for "this state should live in extra" migrations.
- LaTeX `\secref{tkfdp}` — first concrete plugin's spec (F2.5b TKF-DP).
- `doc/plans/ais-partition-reinstantiation.md` §R.4 — prospective **Extension H**
  (term-supplied alignment-envelope-coords proposer), letting a term steer local
  realignment (e.g. TKF-DP pinning its covariant columns as anchors). The
  underlying kernel already exists (`AlignSubtree` + `MCMCConfig.proposeEnvCoords`
  + `LocalAlignmentEnvelope`); only the plugin hook is missing. Not yet landed.
