/**
 * Generate JSON fixtures for the Rust FSA parity tests.
 *
 * For each FSA module we want to validate (derivatives, NR, pair FB,
 * pair posteriors, distance, BioNJ, Fitch), this script constructs a
 * small test case in the TS reference and dumps all flat inputs +
 * the TS output, in the exact shape the Rust API expects.
 *
 * Writes one JSON file per case under `rust/tests/fixtures/fsa_*.json`.
 *
 * Run from the repo root:
 *   npx tsx ts/experiments/rust-port/gen-fsa-fixtures.ts
 */
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

import {
    chiAndDerivs, chiAtoms, tauObjectiveDerivs, tauObjectiveValue,
} from '../../fsa/derivatives';
import { newtonOnLogTau } from '../../fsa/newton';
import { buildPairHMMParams, forwardBackward } from '../../fsa/pair_fb';
import { pairPosteriors } from '../../fsa/pair_posteriors';
import { distancesFromMSA } from '../../fsa/distance';
import { bionj } from '../../fsa/bionj';
import { fitchPresence } from '../../fsa/fitch';
import { sequenceAnnealing, PairPosterior } from '../../fsa/amap';
import { makeBranchKey, parseBranch, Tree } from '../../tree';

const OUT_DIR = path.resolve(__dirname, '../../../rust/tests/fixtures');
fs.mkdirSync(OUT_DIR, { recursive: true });

const replacer = (_k: string, v: unknown): unknown => {
    if (typeof v !== 'number') return v;
    if (v === -Infinity) return '-Infinity';
    if (v === Infinity) return 'Infinity';
    if (Number.isNaN(v)) return 'NaN';
    return v;
};

function write(name: string, fixture: unknown): void {
    const out = path.join(OUT_DIR, name);
    fs.writeFileSync(out, JSON.stringify(fixture, replacer, 2));
    console.log(`wrote ${out}`);
}

// --- Common toy model parameters --------------------------------------

// Binary alphabet + symmetric rate matrix.  Equilibrium 0.5 / 0.5.
const Q_BIN = [
    [-1.0,  1.0],
    [ 1.0, -1.0],
];
const PI_BIN = [0.5, 0.5];

// 4-letter DNA, JC-like
const Q_DNA = (() => {
    const sub = 1.0 / 3.0;
    return [
        [-1.0,   sub,   sub,   sub],
        [ sub, -1.0,   sub,   sub],
        [ sub,   sub, -1.0,   sub],
        [ sub,   sub,   sub, -1.0],
    ];
})();
const PI_DNA = [0.25, 0.25, 0.25, 0.25];

// --- Case 1: derivatives -- chi + g + objective grad/hess -------------

function derivativesFixture(
    caseName: string,
    lambda: number, mu: number, r: number, tau: number,
    Qsub: number[][], pi: number[],
    N: number[][], W: number[][],
) {
    const cm = chiAndDerivs(lambda, mu, r, tau);
    const atoms = chiAtoms(lambda, mu, tau);
    const { Q1, Q2, gLog, hLog } = tauObjectiveDerivs({ lambda, mu, r, tau, Qsub, N, W });
    const Qval = tauObjectiveValue({ lambda, mu, r, tau, Qsub, pi, N, W });
    write(`fsa_derivatives__${caseName}.json`, {
        kernel: 'fsa_derivatives',
        case: caseName,
        params: { lambda, mu, r, tau },
        inputs: { Qsub, pi, N, W },
        outputs: {
            chi: cm.chi, chi1: cm.chi1, chi2: cm.chi2,
            atoms: { alpha: atoms.alpha, Phi: atoms.Phi, beta: atoms.beta, gamma: atoms.gamma },
            Q1, Q2, gLog, hLog, Qval,
        },
    });
}

// toy N, W for derivatives FD check
const N_BIN = [
    [0,1,0,0,0],
    [0,3,1,0,1],
    [0,1,0,0,0],
    [0,0,0,0,0],
    [0,0,0,0,0],
];
const W_BIN = [
    [2, 1],
    [1, 2],
];
derivativesFixture('basic_bin', 0.03, 0.032, 0.65, 0.8, Q_BIN, PI_BIN, N_BIN, W_BIN);
derivativesFixture('lambda_eq_mu', 0.03, 0.03, 0.5, 1.0, Q_BIN, PI_BIN, N_BIN, W_BIN);
derivativesFixture('high_tau', 0.02, 0.04, 0.3, 2.5, Q_BIN, PI_BIN, N_BIN, W_BIN);

// --- Case 2: Newton-Raphson on log(τ) ---------------------------------

function newtonFixture(
    caseName: string,
    lambda: number, mu: number, r: number, tauInit: number,
    Qsub: number[][], N: number[][], W: number[][], nIters: number,
) {
    const res = newtonOnLogTau({ lambda, mu, r, tauInit, Qsub, N, W, nIters });
    write(`fsa_newton__${caseName}.json`, {
        kernel: 'fsa_newton',
        case: caseName,
        params: { lambda, mu, r, tauInit, nIters },
        inputs: { Qsub, N, W },
        outputs: { tau: res.tau, steps: res.steps },
    });
}

newtonFixture('basic_bin', 0.03, 0.032, 0.65, 1.0, Q_BIN, N_BIN, W_BIN, 5);
newtonFixture('high_init', 0.03, 0.032, 0.65, 4.0, Q_BIN, N_BIN, W_BIN, 5);
newtonFixture('many_iters', 0.03, 0.032, 0.65, 1.0, Q_BIN, N_BIN, W_BIN, 20);

// --- Case 3: pair forward-backward ------------------------------------

function pairFBFixture(
    caseName: string,
    lambda: number, mu: number, r: number, tau: number,
    Qsub: number[][], pi: number[],
    X: number[], Y: number[], threshold: number,
) {
    const params = buildPairHMMParams({ lambda, mu, r, tau, Qsub, pi });
    const res = forwardBackward(X, Y, params, threshold);
    // Sparse matchPost -> [{i, j, p}, ...] for stable JSON
    const matchPost: { i: number; j: number; p: number }[] = [];
    for (const [k, p] of res.matchPost) {
        const [i, j] = k.split(',').map((s) => +s);
        matchPost.push({ i, j, p });
    }
    matchPost.sort((a, b) => a.i - b.i || a.j - b.j);
    write(`fsa_pair_fb__${caseName}.json`, {
        kernel: 'fsa_pair_fb',
        case: caseName,
        params: { lambda, mu, r, tau, threshold },
        inputs: { Qsub, pi, X, Y },
        outputs: {
            logZ: res.logZ,
            N: res.N,
            W: res.W,
            matchPost,
        },
    });
}

pairFBFixture('identical_bin', 0.03, 0.032, 0.65, 0.5, Q_BIN, PI_BIN, [0,1,0,1,1], [0,1,0,1,1], 0.1);
pairFBFixture('diverged_bin', 0.03, 0.032, 0.65, 1.5, Q_BIN, PI_BIN, [0,1,1,0,0,1], [1,0,1,1,0], 0.01);
pairFBFixture('dna_short', 0.05, 0.06, 0.55, 0.4, Q_DNA, PI_DNA, [0,1,2,3,0], [0,1,2,3], 0.05);

// --- Case 4: pair posteriors (FB → NR → FB) ---------------------------

function pairPosteriorsFixture(
    caseName: string,
    lambda: number, mu: number, r: number, tauInit: number,
    Qsub: number[][], pi: number[],
    X: number[], Y: number[], threshold: number, nIters: number,
) {
    const res = pairPosteriors({ X, Y, lambda, mu, r, Qsub, pi, tauInit, threshold, nNewtonIters: nIters });
    const matchPost: { i: number; j: number; p: number }[] = [];
    for (const [k, p] of res.matchPost) {
        const [i, j] = k.split(',').map((s) => +s);
        matchPost.push({ i, j, p });
    }
    matchPost.sort((a, b) => a.i - b.i || a.j - b.j);
    write(`fsa_pair_posteriors__${caseName}.json`, {
        kernel: 'fsa_pair_posteriors',
        case: caseName,
        params: { lambda, mu, r, tauInit, threshold, nIters },
        inputs: { Qsub, pi, X, Y },
        outputs: {
            tauStar: res.tauStar,
            logZ: res.logZ,
            logZInit: res.logZInit,
            matchPost,
        },
    });
}

pairPosteriorsFixture('identical_bin', 0.03, 0.032, 0.65, 1.0, Q_BIN, PI_BIN, [0,1,0,1,0,1], [0,1,0,1,0,1], 1e-2, 5);
pairPosteriorsFixture('diverged_dna', 0.05, 0.06, 0.55, 1.0, Q_DNA, PI_DNA, [0,1,2,3,0,1], [3,2,1,0,1,2], 1e-2, 5);

// --- Case 5: distances from MSA ---------------------------------------

function distanceFixture(
    caseName: string,
    sequences: number[][],
    colAssignments: number[][],
    nCols: number,
    lambda: number, mu: number, r: number,
    Qsub: number[][], pi: number[],
) {
    // The Rust `distances_from_msa` kernel these fixtures validate implements
    // the JOINT (indel+substitution) Newton distance with no sparse-overlap
    // fallback, so pin exactly that: `useIndels: true` restores the historical
    // joint τ (the fixture output is unchanged) and `minAlignedSites: 0`
    // disables the TS-only fallback so the fixture stays a pure Rust-kernel
    // mirror.  (The production default is now substitution-only — see
    // `distancesFromMSA` — but that path has no Rust counterpart to test here.)
    const res = distancesFromMSA({
        sequences, colAssignments, nCols, lambda, mu, r, Qsub, pi,
        tauInit: 1.0, nNewtonIters: 5, useIndels: true, minAlignedSites: 0,
    });
    write(`fsa_distance__${caseName}.json`, {
        kernel: 'fsa_distance',
        case: caseName,
        params: { lambda, mu, r, nCols },
        inputs: { Qsub, pi, sequences, colAssignments },
        outputs: { d: res.d },
    });
}

distanceFixture(
    'three_seq_dna',
    [[0,1,2,3,0], [0,1,2,3,1], [0,2,2,3,0]],
    [[0,1,2,3,4], [0,1,2,3,4], [0,1,2,3,4]],
    5,
    0.05, 0.06, 0.55, Q_DNA, PI_DNA,
);
distanceFixture(
    'with_gaps_bin',
    [[0,1,0], [0,1,1,0], [1,0]],
    [[0,1,3], [0,1,2,3], [1,3]],
    4,
    0.03, 0.032, 0.65, Q_BIN, PI_BIN,
);

// --- Case 6: BioNJ ----------------------------------------------------

function bionjFixture(caseName: string, distances: number[][], taxonNames: string[]) {
    const res = bionj({ distances, taxonNames });
    // Tree as array of [lo, hi] pairs + branch lengths in same order
    const branches: { i: number; j: number; bl: number }[] = [];
    for (const b of res.tree) {
        const [lo, hi] = parseBranch(b);
        const bl = res.branchLengths.get(b)!;
        branches.push({ i: lo, j: hi, bl });
    }
    branches.sort((a, b) => a.i - b.i || a.j - b.j);
    const names: { node: number; name: string }[] = [];
    for (const [node, name] of res.nodeNames.nodeToName) names.push({ node, name });
    names.sort((a, b) => a.node - b.node);
    write(`fsa_bionj__${caseName}.json`, {
        kernel: 'fsa_bionj',
        case: caseName,
        inputs: { distances, taxonNames },
        outputs: { branches, names },
    });
}

bionjFixture(
    'four_cherry',
    [
        [0.0, 0.1, 0.5, 0.5],
        [0.1, 0.0, 0.5, 0.5],
        [0.5, 0.5, 0.0, 0.1],
        [0.5, 0.5, 0.1, 0.0],
    ],
    ['A','B','C','D'],
);
bionjFixture(
    'five_taxa',
    [
        [0.0, 0.2, 0.4, 0.5, 0.6],
        [0.2, 0.0, 0.4, 0.5, 0.6],
        [0.4, 0.4, 0.0, 0.3, 0.5],
        [0.5, 0.5, 0.3, 0.0, 0.4],
        [0.6, 0.6, 0.5, 0.4, 0.0],
    ],
    ['A','B','C','D','E'],
);
bionjFixture(
    'two_taxa',
    [[0.0, 0.3], [0.3, 0.0]],
    ['A','B'],
);

// --- Case 7: Fitch parsimony ------------------------------------------

function fitchFixture(
    caseName: string,
    treeBranches: [number, number][],
    leafNodes: number[],
    internalNodesPostorder: number[],
    root: number,
    leafPresence: boolean[][],
) {
    const tree: Tree = new Set();
    for (const [i, j] of treeBranches) tree.add(makeBranchKey(i, j));
    const res = fitchPresence({ leafPresence, leafNodes, internalNodes: internalNodesPostorder, tree, root });
    write(`fsa_fitch__${caseName}.json`, {
        kernel: 'fsa_fitch',
        case: caseName,
        inputs: {
            treeBranches,
            leafNodes,
            internalNodesPostorder,
            root,
            leafPresence,
        },
        outputs: { presence: res.presence },
    });
}

// 4-taxon balanced tree with cherries (0,1)4 and (2,3)5 joined at root 6.
fitchFixture(
    'two_cherries',
    [[0,4],[1,4],[4,6],[2,5],[3,5],[5,6]],
    [0,1,2,3],
    [4,5,6],
    6,
    [
        [true,  true,  false, false],
        [false, false, true,  true ],
        [true,  false, true,  false],
    ],
);

console.log('all FSA fixtures written.');
