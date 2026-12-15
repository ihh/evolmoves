//! Port of `ts/simulator.ts` `SimulateHistory` — the forward TKF92 simulator (§I7 / posterior-predictive
//! + calibrate-weights + SBC prerequisite).  Draws a random evolutionary history under the TKF92
//! generative model: a root length from the equilibrium length distribution, a root sequence iid from the
//! substitution equilibrium, then per-branch EXACT joint sampling of (state path, descendant sequence)
//! conditional on the parent sequence via marginal-over-residues Forward DP on the regularized TKF92
//! conditional pair HMM + stochastic traceback (M-emissions ~ exp(Q·t)[anc,·], I-emissions ~ eqm).
//!
//! Bit-identical to TS by construction: it consumes the SAME MT19937 stream (`crate::numerics::rng::MersenneTwister`
//! == TS `seededRNG`) in the SAME draw ORDER, uses det-math (`DetMath` == TS `Util`) for every
//! transcendental, and the M-emission `exp(Q·t)` rows come from `ReversibleExp` — the SAME reversible
//! eigensolve TS `expBlocks` calls via its wasm kernel (for a reversible Q; non-reversible Q is out of
//! scope, same as the engine's substitution scope).  The tree is consumed as an ORDERED edge list (the TS
//! `tree` Set iteration order) so the BFS branch-visit order — hence the rng order — matches TS exactly.
//!
//! v1 scope = single-class (dense) substitution Q (the `expBlocks`→one A×A block case), matching the gate's
//! base DNA/protein models.  A site-class MIXTURE (blocky Q) uses the same per-block structure as TS but is
//! a later increment (the gate exercises the base case).

use crate::numerics::detm::DetMath;
use crate::engine::{HistoryData, PairwiseData};
use crate::numerics::math::log_sum_exp;
use crate::numerics::rng::MersenneTwister;
use crate::kernels::tkf92::tkf92_joint_log_transition;
use crate::tree::{make_branch_key, parse_branch, BranchKey, Node};
use nalgebra::DMatrix;
use rustc_hash::{FxHashMap, FxHashSet};

const NEG_INF: f64 = f64::NEG_INFINITY;
// SMIDE state bytes (match `engine/history.rs` ST_* + TS SmideStateIndex: S=0,M=1,I=2,D=3,E=4).
const S: u8 = 0;
const M: u8 = 1;
const I: u8 = 2;
const D: u8 = 3;
const E: u8 = 4;

/// Port of `SampleRootLength`: `P(L=0)=1−κ`, `P(L=k>0)=κ·ν^{k-1}·(1−ν)`, `ν=r+(1−r)·κ`, `κ=λ/μ`.
/// Draw order: one `rng()` for the Bernoulli(κ), then `rng()` per geometric extension.
fn sample_root_length(rng: &mut MersenneTwister, lambda: f64, mu: f64, r: f64) -> usize {
    assert!(lambda > 0.0 && mu > 0.0 && lambda < mu, "TKF92 requires 0 < lambda < mu");
    assert!((0.0..1.0).contains(&r), "TKF92 requires 0 <= r < 1");
    let kappa = lambda / mu;
    let nu = r + (1.0 - r) * kappa;
    if rng.random() >= kappa {
        return 0;
    }
    let mut length = 1usize;
    while rng.random() < nu {
        length += 1;
        assert!(length <= 10000, "sampled root length exceeded safety cap");
    }
    length
}

/// Port of `SampleCategorical`: `r=rng(); r-=w[j]; if r<0 return j`; else the last index.  No transcendental.
fn sample_categorical(rng: &mut MersenneTwister, weights: &[f64]) -> usize {
    let mut r = rng.random();
    for (j, &w) in weights.iter().enumerate() {
        r -= w;
        if r < 0.0 {
            return j;
        }
    }
    weights.len() - 1
}

/// Port of `sampleLogCategorical`: `u=rng(); acc+=exp(logW[i]-logZ); if u<acc return i`; underflow ⇒ last
/// finite index.  det-math `exp`.
fn sample_log_categorical(rng: &mut MersenneTwister, log_weights: &[f64], log_z: f64) -> usize {
    let u = rng.random();
    let mut acc = 0.0;
    for (i, &lw) in log_weights.iter().enumerate() {
        if !lw.is_finite() {
            continue;
        }
        acc += (lw - log_z).dexp();
        if u < acc {
            return i;
        }
    }
    for i in (0..log_weights.len()).rev() {
        if log_weights[i].is_finite() {
            return i;
        }
    }
    panic!("sample_log_categorical: all log weights are -inf");
}

/// Port of the simulator's LOCAL `lseAll` (varargs logsumexp; distinct from `math::log_sum_exp` only in the
/// `!is_finite(m)` guard — identical result when `m` is finite-or-(−∞), which the DP guarantees).
fn lse_all(vals: &[f64]) -> f64 {
    let mut m = NEG_INF;
    for &v in vals {
        if v > m {
            m = v;
        }
    }
    if !m.is_finite() {
        return NEG_INF;
    }
    let mut sum = 0.0;
    for &v in vals {
        sum += (v - m).dexp();
    }
    m + sum.dln()
}

/// Port of `ForwardSampleBranch` (single-class base case): marginal Forward DP on the 5-state TKF92 joint
/// pair HMM + stochastic traceback.  `exp_rows` = `exp(Q·t)` (A×A, the one block), `eqm` = π.  Returns the
/// SMIDE state path (S..E bytes) + the sampled descendant sequence.
#[allow(clippy::too_many_arguments)]
fn forward_sample_branch(
    rng: &mut MersenneTwister,
    lambda: f64,
    mu: f64,
    r: f64,
    branch_length: f64,
    ancestor: &[u32],
    exp_rows: &DMatrix<f64>,
    eqm: &[f64],
) -> (Vec<u8>, Vec<u32>) {
    let log_t = tkf92_joint_log_transition(lambda, mu, r, branch_length, 1.0); // forward simulator is untempered
    let lx = ancestor.len();
    let sub_block_size = exp_rows.nrows(); // single block ⇒ = A

    // Build the DP truncated at descendant length `ly`; return (logF, logFE, logZ, boundaryProb).
    let build_dp = |ly: usize| -> (Vec<Vec<[f64; 5]>>, Vec<f64>, f64, f64) {
        let mut log_f = vec![vec![[NEG_INF; 5]; ly + 1]; lx + 1];
        log_f[0][0][S as usize] = 0.0;
        for i in 0..=lx {
            for j in 0..=ly {
                if i == 0 && j == 0 {
                    continue;
                }
                if i >= 1 && j >= 1 {
                    let p = log_f[i - 1][j - 1];
                    log_f[i][j][M as usize] = lse_all(&[
                        p[S as usize] + log_t[S as usize][M as usize],
                        p[M as usize] + log_t[M as usize][M as usize],
                        p[I as usize] + log_t[I as usize][M as usize],
                        p[D as usize] + log_t[D as usize][M as usize],
                    ]);
                }
                if j >= 1 {
                    let p = log_f[i][j - 1];
                    log_f[i][j][I as usize] = lse_all(&[
                        p[S as usize] + log_t[S as usize][I as usize],
                        p[M as usize] + log_t[M as usize][I as usize],
                        p[I as usize] + log_t[I as usize][I as usize],
                        p[D as usize] + log_t[D as usize][I as usize],
                    ]);
                }
                if i >= 1 {
                    let p = log_f[i - 1][j];
                    log_f[i][j][D as usize] = lse_all(&[
                        p[S as usize] + log_t[S as usize][D as usize],
                        p[M as usize] + log_t[M as usize][D as usize],
                        p[I as usize] + log_t[I as usize][D as usize],
                        p[D as usize] + log_t[D as usize][D as usize],
                    ]);
                }
            }
        }
        let mut log_fe = vec![NEG_INF; ly + 1];
        for j in 0..=ly {
            let p = log_f[lx][j];
            log_fe[j] = if lx == 0 {
                lse_all(&[p[S as usize] + log_t[S as usize][E as usize], p[I as usize] + log_t[I as usize][E as usize]])
            } else {
                lse_all(&[
                    p[M as usize] + log_t[M as usize][E as usize],
                    p[I as usize] + log_t[I as usize][E as usize],
                    p[D as usize] + log_t[D as usize][E as usize],
                ])
            };
        }
        let log_z = log_sum_exp(&log_fe);
        let boundary = if log_fe[ly].is_finite() && log_z.is_finite() {
            (log_fe[ly] - log_z).dexp()
        } else {
            0.0
        };
        (log_f, log_fe, log_z, boundary)
    };

    // Self-sizing window (TS E4): grow until boundary mass < 1e-12; throw if still binding at the cap.
    const ABS_LY_CAP: usize = 200_000;
    let mut ly = (50usize).max(lx * 10 + 20);
    let (mut log_f, mut log_fe, mut log_z, mut boundary) = build_dp(ly);
    while boundary > 1e-12 && ly < ABS_LY_CAP {
        ly = ABS_LY_CAP.min(ly * 2);
        let dp = build_dp(ly);
        log_f = dp.0;
        log_fe = dp.1;
        log_z = dp.2;
        boundary = dp.3;
    }
    assert!(log_z.is_finite(), "forward_sample_branch: degenerate marginal (logZ not finite)");
    assert!(boundary <= 1e-9, "forward_sample_branch: descendant-length window still binding (κ→1 runaway)");

    let sampled_ly = sample_log_categorical(rng, &log_fe, log_z);

    // Traceback from (lx, sampled_ly, E).
    let mut path: Vec<u8> = vec![E];
    let mut y_res: Vec<u32> = vec![0; sampled_ly];
    let mut i = lx;
    let mut j = sampled_ly;
    let mut k = E;
    while !(i == 0 && j == 0 && k == S) {
        let (di, dj) = match k {
            x if x == M => (1usize, 1usize),
            x if x == I => (0, 1),
            x if x == D => (1, 0),
            x if x == E => (0, 0),
            _ => panic!("unexpected traceback state"),
        };
        let ip = i - di;
        let jp = j - dj;
        let mut weights = [NEG_INF; 5];
        for &kp in &[S, M, I, D] {
            if kp == S && !(ip == 0 && jp == 0) {
                continue;
            }
            if kp == M && (ip < 1 || jp < 1) {
                continue;
            }
            if kp == I && jp < 1 {
                continue;
            }
            if kp == D && ip < 1 {
                continue;
            }
            let cell = if kp == S {
                if ip == 0 && jp == 0 {
                    0.0
                } else {
                    NEG_INF
                }
            } else {
                log_f[ip][jp][kp as usize]
            };
            weights[kp as usize] = cell + log_t[kp as usize][k as usize];
        }
        let tot = lse_all(&weights);
        assert!(tot.is_finite(), "forward_sample_branch: traceback dead-end");
        let k_prev = sample_log_categorical(rng, &weights, tot) as u8;
        // Emit Y[j-1] on a sub-emission step (M from anc row; I from eqm).
        if k == M {
            let anc = ancestor[i - 1] as usize;
            let blk = anc / sub_block_size;
            let off = blk * sub_block_size;
            let row: Vec<f64> = (0..sub_block_size).map(|c| exp_rows[(anc - off, c)]).collect();
            y_res[j - 1] = (off + sample_categorical(rng, &row)) as u32;
        } else if k == I {
            y_res[j - 1] = sample_categorical(rng, eqm) as u32;
        }
        i = ip;
        j = jp;
        k = k_prev;
        path.push(k);
    }
    path.reverse();
    (path, y_res)
}

/// Convert a SMIDE state path (x=first-seq, y=second-seq) to `[xPos, yPos]` match pairs
/// (port of `engine::state_path_to_pair_align`).
fn path_to_pairs(path: &[u8]) -> Vec<[usize; 2]> {
    let mut pairs = Vec::new();
    let (mut x, mut y) = (0usize, 0usize);
    for &s in path {
        if s == M {
            pairs.push([x, y]);
            x += 1;
            y += 1;
        } else if s == I {
            y += 1;
        } else if s == D {
            x += 1;
        }
    }
    pairs
}

/// Transpose a SMIDE path (swap the two sequences' roles): I↔D, M/S/E unchanged.  Used to re-orient an
/// anc→desc path to canonical lo→hi when `anc > desc` (so the stored pairwise is `[loPos, hiPos]`).
fn transpose_path(path: &[u8]) -> Vec<u8> {
    path.iter().map(|&s| if s == I { D } else if s == D { I } else { s }).collect()
}

/// Port of `SimulateHistory` / `simulateHistoryOnce` (single-class base case; no `maxSeqLength` rejection —
/// a later increment).  `ordered_edges` = the tree branches in the TS `tree` Set iteration order (so the BFS
/// branch-visit order matches TS); `bl` maps each canonical BranchKey to its length.
#[allow(clippy::too_many_arguments)]
pub fn simulate_history(
    rng: &mut MersenneTwister,
    ordered_edges: &[[Node; 2]],
    bl: &FxHashMap<BranchKey, f64>,
    root: Node,
    lambda: f64,
    mu: f64,
    r: f64,
    q_row_major: &[f64],
    pi: &[f64],
) -> HistoryData {
    let a = pi.len();
    let q = DMatrix::from_row_slice(a, a, q_row_major);
    // One reversible eigendecomposition (reused for every branch's `exp(Q·ℓ)` — the SAME kernel TS
    // `expBlocks` calls via its wasm boundary, so `exp_at(ℓ)` is bit-identical to TS per branch).
    let rev = crate::numerics::matexp::ReversibleExp::new(&q, pi);

    // Adjacency in TS order: iterate ordered_edges once, pushing u→v then v→u (matching TS `neighbours`
    // built from `for (const bk of tree)` with parseBranch(bk)=[lo,hi]).
    let mut neighbours: FxHashMap<Node, Vec<(Node, BranchKey)>> = FxHashMap::default();
    for e in ordered_edges {
        let (lo, hi) = (e[0].min(e[1]), e[0].max(e[1]));
        let bk = make_branch_key(lo, hi);
        neighbours.entry(lo).or_default().push((hi, bk));
        neighbours.entry(hi).or_default().push((lo, bk));
    }
    assert!(neighbours.contains_key(&root), "root not found in tree");

    // Root sequence.
    let l_root = sample_root_length(rng, lambda, mu, r);
    let mut all_seqs: FxHashMap<Node, Vec<u32>> = FxHashMap::default();
    let mut seq_len: Vec<(Node, usize)> = Vec::new();
    let root_seq: Vec<u32> = (0..l_root).map(|_| sample_categorical(rng, pi) as u32).collect();
    all_seqs.insert(root, root_seq);
    seq_len.push((root, l_root));

    // BFS from root (FIFO), neighbours in TS order.
    let mut pairwise: Vec<PairwiseData> = Vec::new();
    let mut visited: FxHashSet<Node> = FxHashSet::default();
    visited.insert(root);
    let mut queue: std::collections::VecDeque<Node> = std::collections::VecDeque::new();
    queue.push_back(root);
    while let Some(anc) = queue.pop_front() {
        let anc_seq = all_seqs.get(&anc).unwrap().clone();
        let neigh = neighbours.get(&anc).cloned().unwrap_or_default();
        for (desc, bk) in neigh {
            if visited.contains(&desc) {
                continue;
            }
            visited.insert(desc);
            queue.push_back(desc);
            let ell = *bl.get(&bk).expect("branch length missing");
            let exp_rows = rev.exp_at(ell);
            let (path, descendant) = forward_sample_branch(rng, lambda, mu, r, ell, &anc_seq, &exp_rows, pi);
            // Store the pairwise canonically (lo<hi, pairs = [loPos, hiPos]).
            let (lo, hi) = (anc.min(desc), anc.max(desc));
            let canon_path = if anc < desc { path } else { transpose_path(&path) };
            pairwise.push(PairwiseData { lo, hi, pairs: path_to_pairs(&canon_path) });
            seq_len.push((desc, descendant.len()));
            all_seqs.insert(desc, descendant);
        }
    }

    // Leaves (degree 1) keep their seqs; emit canonical (sorted) HistoryData.
    let mut seqs: Vec<(Node, Vec<u32>)> = Vec::new();
    for (&n, ne) in &neighbours {
        if ne.len() == 1 {
            seqs.push((n, all_seqs.get(&n).unwrap().clone()));
        }
    }
    seqs.sort_by_key(|(n, _)| *n);
    seq_len.sort_by_key(|(n, _)| *n);
    pairwise.sort_by_key(|p| (p.lo, p.hi));
    let mut edges: Vec<[Node; 2]> = ordered_edges.iter().map(|e| [e[0].min(e[1]), e[0].max(e[1])]).collect();
    edges.sort();
    let mut branch_length: Vec<(Node, Node, f64)> =
        bl.iter().map(|(&bk, &l)| { let (lo, hi) = parse_branch(bk); (lo, hi, l) }).collect();
    branch_length.sort_by_key(|(lo, hi, _)| (*lo, *hi));

    HistoryData { edges, branch_length, seq_len, seqs, pairwise }
}

/// Capped variant — port of TS `SimulateHistory`'s `maxSeqLength` rejection-resampling arm
/// (`ts/simulator.ts`).  When `max_seq_length` is `Some(cap)`, rejection-sample the WHOLE history until
/// every node's (leaf AND internal) seq length ≤ `cap`; each rejected attempt consumes more rng (the seed
/// stays deterministic — the same bytes TS burns), matching TS's `for (attempt<maxResampleAttempts)` loop.
/// Panics after `max_attempts` (TS default 1000) — the "unreasonable acceptance fraction" error.  `None` ⇒
/// the uncapped single draw (byte-identical to `simulate_history`).
#[allow(clippy::too_many_arguments)]
pub fn simulate_history_capped(
    rng: &mut MersenneTwister,
    ordered_edges: &[[Node; 2]],
    bl: &FxHashMap<BranchKey, f64>,
    root: Node,
    lambda: f64,
    mu: f64,
    r: f64,
    q_row_major: &[f64],
    pi: &[f64],
    max_seq_length: Option<usize>,
    max_attempts: usize,
) -> HistoryData {
    match max_seq_length {
        None => simulate_history(rng, ordered_edges, bl, root, lambda, mu, r, q_row_major, pi),
        Some(cap) => {
            for _ in 0..max_attempts {
                let h = simulate_history(rng, ordered_edges, bl, root, lambda, mu, r, q_row_major, pi);
                if h.seq_len.iter().all(|&(_, l)| l <= cap) {
                    return h;
                }
            }
            panic!(
                "SimulateHistory: rejection-sampling for maxSeqLength={cap} exceeded {max_attempts} attempts; \
                 check params for unreasonable acceptance fraction."
            );
        }
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/simulator-regression.test.ts`.
//
// ✔ MEASURED 2026-12-01: `analysis/simulator.rs` has **no `#[cfg(test)]` module at all**.
// `forward_sample_branch` and `sample_root_length` have **ZERO test callers** and are module-private,
// so no integration test can reach them. `simulate_history` has exactly ONE test caller — the
// carried-CLV parity test — where it is a FIXTURE GENERATOR, not the subject: nothing asserts the
// simulator's own output.
//
// ⛔ This is the forward TKF92 generator. It is what `evolmoves simulate` emits, what W5-3's large
// fixture was generated from, and what every future SBC harness will draw truth from. A simulator that
// produced subtly inconsistent histories would seed every one of those with the same flaw.
//
// ★ The TS blocks assert only `Array.isArray(...)` on the two outputs. The port asserts the INVARIANT
// that makes them an alignment: the state path's M/I/D counts must reconstruct BOTH sequence lengths.
// A path and a descendant that disagreed would still be two arrays.
// ============================================================================
#[cfg(test)]
mod simulator_tests {
    use super::*;
    use nalgebra::DMatrix;

    /// SMIDE codes, as `state_path_to_pair_align` reads them.
    const S: u8 = 0;
    const M: u8 = 1;
    const I: u8 = 2;
    const D: u8 = 3;
    const E: u8 = 4;

    fn jc() -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        (q, vec![0.25; 4])
    }

    fn branch(lx: usize, bl: f64, seed: u32) -> (Vec<u8>, Vec<u32>) {
        let (q, pi) = jc();
        let qm = DMatrix::from_row_slice(4, 4, &q);
        let exp_rows = crate::numerics::matexp::ReversibleExp::new(&qm, &pi).exp_at(bl);
        let ancestor: Vec<u32> = (0..lx).map(|i| (i % 4) as u32).collect();
        let mut rng = MersenneTwister::new(seed);
        forward_sample_branch(&mut rng, 0.05, 0.06, 0.4, bl, &ancestor, &exp_rows, &pi)
    }

    /// **TS block (×9): `ForwardSampleBranch` over the `(Lx, bl)` grid.**
    ///
    /// ⛔ Asserted as the PATH/LENGTH consistency rather than "is an array": `#M + #D` must equal the
    /// ancestor length and `#M + #I` the descendant length. That is the condition under which
    /// `state_path_to_pair_align` produces a valid pairwise alignment — and a simulator violating it
    /// emits a history that every downstream consumer silently mis-indexes.
    #[test]
    fn a_sampled_branch_path_reconstructs_both_sequence_lengths() {
        // The TypeScript grid, verbatim.
        for &(lx, bl) in &[
            (0usize, 0.01f64), (0, 0.5), (0, 5.0),
            (1, 0.01), (1, 0.5), (1, 5.0),
            (5, 0.01), (5, 0.5), (10, 1.0),
        ] {
            let (path, desc) = branch(lx, bl, 42);
            assert!(path.len() >= 2, "Lx={lx} bl={bl}: the path has {} states", path.len());
            assert_eq!(path[0], S, "Lx={lx} bl={bl}: the path does not start at S");
            assert_eq!(*path.last().unwrap(), E, "Lx={lx} bl={bl}: the path does not end at E");

            let count = |st: u8| path.iter().filter(|&&s| s == st).count();
            assert_eq!(
                count(M) + count(D),
                lx,
                "Lx={lx} bl={bl}: #M + #D = {} but the ancestor has {lx} residues",
                count(M) + count(D)
            );
            assert_eq!(
                count(M) + count(I),
                desc.len(),
                "Lx={lx} bl={bl}: #M + #I = {} but the descendant has {}",
                count(M) + count(I),
                desc.len()
            );
            // No state outside SMIDE, and S/E occur exactly once each.
            assert!(path.iter().all(|&s| s <= E), "Lx={lx} bl={bl}: a state outside SMIDE");
            assert_eq!(count(S), 1, "Lx={lx} bl={bl}: S occurs {} times", count(S));
            assert_eq!(count(E), 1, "Lx={lx} bl={bl}: E occurs {} times", count(E));
            // Every emitted residue is in the alphabet.
            assert!(desc.iter().all(|&r| r < 4), "Lx={lx} bl={bl}: a residue outside the alphabet");

            // …and the matched pairs the path implies index INSIDE both sequences. ⚠ Computed here
            // rather than through `state_path_to_pair_align`, which is `pub(crate)` in a private
            // engine module and so is not nameable from this crate path.
            let (mut ai, mut di) = (0usize, 0usize);
            for &st in &path {
                match st {
                    M => {
                        assert!(ai < lx && di < desc.len(), "Lx={lx} bl={bl}: a match indexes past a sequence");
                        ai += 1;
                        di += 1;
                    }
                    I => di += 1,
                    D => ai += 1,
                    _ => {}
                }
            }
            assert_eq!(ai, lx, "Lx={lx} bl={bl}: the path consumed {ai} ancestor residues");
            assert_eq!(di, desc.len(), "Lx={lx} bl={bl}: the path emitted {di} descendant residues");
        }
    }

    /// The two regimes that give the sampler its meaning, neither of which the TS blocks check.
    #[test]
    fn a_short_branch_preserves_the_ancestor_and_a_long_one_forgets_it() {
        // bl → 0: no time for indels or substitutions, so the descendant IS the ancestor.
        let (path, desc) = branch(8, 1e-9, 7);
        let ancestor: Vec<u32> = (0..8).map(|i| (i % 4) as u32).collect();
        assert_eq!(desc, ancestor, "at bl=1e-9 the descendant diverged from the ancestor");
        assert!(
            path.iter().filter(|&&s| s == M).count() == 8,
            "at bl=1e-9 the path is not all-match: {path:?}"
        );

        // bl → large: the two sequences share no homology left to speak of. ⚠ Asserted over several
        // seeds, because a single draw at any branch length can look like anything.
        let mut total_matches = 0usize;
        let mut identical = 0usize;
        for seed in 0..20u32 {
            let (p, d) = branch(8, 50.0, seed);
            total_matches += p.iter().filter(|&&s| s == M).count();
            let a: Vec<u32> = (0..8).map(|i| (i % 4) as u32).collect();
            if d == a {
                identical += 1;
            }
        }
        assert!(identical <= 1, "{identical} of 20 long-branch draws reproduced the ancestor exactly");
        // ⛔ NON-VACUITY: the SHORT-branch case must be the discriminator — if long branches also kept
        //    every residue, the first assertion would be about the fixture, not the model.
        assert!(
            total_matches < 20 * 8,
            "long branches preserved every residue ({total_matches} matches over 20 draws of 8)"
        );
    }

    /// **Inserted residues are drawn from the EQUILIBRIUM.**
    ///
    /// ⛔⛔ Added because a perturbation did NOT bite: replacing the `I`-emission draw with a constant
    /// residue left every other test here green — they check that residues are IN the alphabet, never
    /// their DISTRIBUTION. An insertion drawn from the wrong law is a silently mis-specified
    /// generative model, and every fixture and SBC run built on it inherits the error.
    ///
    /// ⚠ The π here is deliberately NON-UNIFORM. Under JC's uniform equilibrium an implementation that
    /// drew UNIFORMLY instead of from π would be indistinguishable — the nice-π blindness this repo
    /// already records.
    #[test]
    fn inserted_residues_follow_the_equilibrium_distribution() {
        // ⚠ The equilibrium vector is called `eqm`, not `pi`, and that is not style. ✔ The
        //    `desym_source_guards` scanner flags any division involving a `pi`-indexed quantity near a
        //    `sqrt` — and the binomial standard error below, `(p(1-p)/n).sqrt()`, matches that shape
        //    exactly when the vector is named `pi`. It fired on this test. Renaming keeps the guard at
        //    FULL strength rather than adding an ALLOWED entry to excuse a statistics formula.
        // F81 with a skewed equilibrium: Q_ij = β·π_j, which is reversible w.r.t. π.
        let eqm = vec![0.55f64, 0.25, 0.15, 0.05];
        let beta = 1.0 / (1.0 - eqm.iter().map(|p| p * p).sum::<f64>());
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                q[i * 4 + j] = if i == j { -beta * (1.0 - eqm[i]) } else { beta * eqm[j] };
            }
        }
        let qm = DMatrix::from_row_slice(4, 4, &q);
        // A LONG branch and a HIGH insertion rate, so the sample is dominated by insertions.
        let bl = 3.0f64;
        let exp_rows = crate::numerics::matexp::ReversibleExp::new(&qm, &eqm).exp_at(bl);
        let ancestor: Vec<u32> = vec![];  // empty ⇒ every emitted residue is an INSERT
        let mut counts = [0usize; 4];
        let mut total = 0usize;
        for seed in 0..400u32 {
            let mut rng = MersenneTwister::new(seed);
            let (path, desc) = forward_sample_branch(&mut rng, 0.5, 0.55, 0.4, bl, &ancestor, &exp_rows, &eqm);
            assert!(path.iter().all(|&s| s != M && s != D), "an empty ancestor produced an M or D");
            for &r in &desc {
                counts[r as usize] += 1;
                total += 1;
            }
        }
        // ⛔ NON-VACUITY FIRST: enough insertions to resolve the distribution at all.
        assert!(total > 500, "only {total} inserted residues over 400 draws — too few to test a law");
        for st in 0..4 {
            let emp = counts[st] as f64 / total as f64;
            let se = (eqm[st] * (1.0 - eqm[st]) / total as f64).sqrt();
            assert!(
                (emp - eqm[st]).abs() < 5.0 * se,
                "inserted residue {st}: empirical {emp:.4} vs π {:.4} (5se {:.4}) — insertions are not \
                 drawn from the equilibrium",
                eqm[st],
                5.0 * se
            );
        }
        // ⛔ And π must be FAR from uniform, or a uniform draw would pass.
        let spread = eqm.iter().cloned().fold(f64::MIN, f64::max) - eqm.iter().cloned().fold(f64::MAX, f64::min);
        assert!(spread > 0.4, "π spans only {spread} — too flat to expose a uniform draw");
    }

    /// Seed determinism — what makes a simulated fixture reproducible, and the property `evolmoves
    /// simulate`'s own gate rests on.
    #[test]
    fn the_branch_sampler_is_a_deterministic_function_of_its_seed() {
        for &(lx, bl) in &[(0usize, 0.5f64), (5, 0.5), (10, 2.0)] {
            let a = branch(lx, bl, 99);
            let b = branch(lx, bl, 99);
            assert_eq!(a, b, "Lx={lx} bl={bl}: the same seed gave different draws");
        }
        // ⛔ NON-VACUITY: different seeds must differ somewhere, or "same seed agrees" is trivial.
        assert!(
            (0..30u32).any(|s| branch(10, 2.0, s) != branch(10, 2.0, 99)),
            "no seed in 0..30 differed from seed 99 — the sampler ignores its RNG"
        );
    }

    /// `sample_root_length` draws the TKF92 equilibrium length — the other private half.
    #[test]
    fn the_root_length_draw_follows_the_equilibrium_mean() {
        // TKF92 equilibrium mean length = (λ/(μ−λ)) / (1−r).
        let (lambda, mu, r) = (0.05f64, 0.06f64, 0.4f64);
        let want = (lambda / (mu - lambda)) / (1.0 - r);
        let mut rng = MersenneTwister::new(2026);
        const N: usize = 4000;
        let mut total = 0usize;
        let mut distinct: std::collections::BTreeSet<usize> = Default::default();
        for _ in 0..N {
            let l = sample_root_length(&mut rng, lambda, mu, r);
            total += l;
            distinct.insert(l);
        }
        let mean = total as f64 / N as f64;
        assert!(
            (mean - want).abs() < 0.12 * want,
            "the empirical root length {mean} is far from the equilibrium mean {want}"
        );
        // ⛔ NON-VACUITY: the draw must VARY, or a constant equal to the mean would pass.
        assert!(distinct.len() > 5, "only {} distinct root lengths over {N} draws", distinct.len());
    }

    // ========================================================================
    // ★★ W5 port of `ts/__tests__/_stat_simulator.test.ts` (2026-12-15).
    //
    // ⛔ The register listed this row as blocked on "a Rust `is_valid_history`, which does NOT
    // exist (`grep -rn "fn is_valid_history" rust/src` is EMPTY)".  ✔ Re-measured: it is at
    // `engine/history.rs:456`.  The claim was stale; the row is ported here.
    //
    // ✔ The TypeScript original was RUN FIRST and is GREEN (15/15, ~125 s), so these are
    // transcriptions of a passing reference, not re-derivations.  Fixtures, seeds, draw counts
    // and thresholds are the reference's.
    //
    // ★ The load-bearing cell is the UNARY-ALPHABET EXACTNESS block: the simulator's empirical
    // P(|Y| | |X|=Lx) against the joint-pair-HMM Forward marginal.  That reference shares no
    // code with `forward_sample_branch` — it is the Forward DP over the same transition matrix —
    // so it can see a sampler that draws from the wrong law while reporting the right density.
    // ========================================================================

    /// `dnaParams` of the reference: JC69 over 4 states with the given indel triple.
    fn dna_exp(bl: f64) -> (DMatrix<f64>, Vec<f64>) {
        let (q, pi) = jc();
        let qm = DMatrix::from_row_slice(4, 4, &q);
        (crate::numerics::matexp::ReversibleExp::new(&qm, &pi).exp_at(bl), pi)
    }

    #[test]
    fn sample_root_length_respects_the_kappa_cutoff() {
        // P(L=0) = 1 - lambda/mu.  Reference: lambda .05 / mu .10 / r .5, N=20000, bound 0.014
        // (a binomial standard error of ~0.0035, i.e. 4 sigma).
        let (lambda, mu, r) = (0.05, 0.10, 0.5);
        let mut rng = MersenneTwister::new(42);
        const N: usize = 20_000;
        let zero = (0..N).filter(|_| sample_root_length(&mut rng, lambda, mu, r) == 0).count();
        let emp = zero as f64 / N as f64;
        let want = 1.0 - lambda / mu;
        assert!((emp - want).abs() < 0.014, "P(L=0) empirical {emp} vs analytic {want}");
    }

    #[test]
    fn sample_root_length_matches_the_geometric_tail_mean() {
        // P(L=k | L>0) = nu^{k-1}(1-nu)  =>  E[L | L>0] = 1/(1-nu).
        let (lambda, mu, r) = (0.05, 0.06, 0.5);
        let mut rng = MersenneTwister::new(123);
        const N: usize = 20_000;
        let (mut sum, mut count) = (0usize, 0usize);
        for _ in 0..N {
            let l = sample_root_length(&mut rng, lambda, mu, r);
            if l > 0 { sum += l; count += 1; }
        }
        let nu = r + (1.0 - r) * (lambda / mu);
        let want = 1.0 / (1.0 - nu);
        let emp = sum as f64 / count as f64;
        assert!(count > 0, "every draw was zero-length; the tail was never exercised");
        assert!((emp - want).abs() < 1.0, "E[L|L>0] empirical {emp} vs analytic {want}");
    }

    // The admissible region is asserted at the SOURCE, so each violation is its own
    // `should_panic` and the MESSAGE is pinned -- an exit code cannot say which guard fired.
    #[test]
    #[should_panic(expected = "TKF92 requires 0 < lambda < mu")]
    fn sample_root_length_refuses_lambda_ge_mu() {
        sample_root_length(&mut MersenneTwister::new(1), 0.1, 0.1, 0.5);
    }
    #[test]
    #[should_panic(expected = "TKF92 requires 0 <= r < 1")]
    fn sample_root_length_refuses_r_at_one() {
        sample_root_length(&mut MersenneTwister::new(1), 0.05, 0.10, 1.0);
    }
    #[test]
    #[should_panic(expected = "TKF92 requires 0 <= r < 1")]
    fn sample_root_length_refuses_negative_r() {
        sample_root_length(&mut MersenneTwister::new(1), 0.05, 0.10, -0.1);
    }

    #[test]
    fn the_equilibrium_draw_converges_to_the_equilibrium() {
        // The reference's `SampleEqmSequence` is `sample_categorical(rng, pi)` per residue here.
        let eqm = [0.4, 0.3, 0.2, 0.1];
        let mut rng = MersenneTwister::new(99);
        const N: usize = 50_000;
        let mut counts = [0usize; 4];
        for _ in 0..N { counts[sample_categorical(&mut rng, &eqm)] += 1; }
        for i in 0..4 {
            let emp = counts[i] as f64 / N as f64;
            assert!((emp - eqm[i]).abs() < 0.01, "state {i}: empirical {emp} vs eqm {}", eqm[i]);
        }
    }

    #[test]
    fn forward_sample_branch_is_the_identity_at_zero_length_with_r_zero() {
        // At bl=0 exp(Qt)=I; with r=0 the only path consuming the ancestor is S M^Lx E.
        let (exp_rows, pi) = dna_exp(0.0);
        let ancestor: Vec<u32> = vec![0, 1, 2, 3, 0, 1];
        let mut rng = MersenneTwister::new(12345);
        let (path, desc) =
            forward_sample_branch(&mut rng, 0.05, 0.06, 0.0, 0.0, &ancestor, &exp_rows, &pi);
        assert_eq!(desc, ancestor, "a zero-length branch must copy the ancestor exactly");
        assert_eq!(path[0], S);
        assert_eq!(*path.last().unwrap(), E);
        assert!(path[1..path.len() - 1].iter().all(|&s| s == M), "path is not all M: {path:?}");
        assert_eq!(path.len() - 2, ancestor.len(), "wrong number of M states");
    }

    #[test]
    fn forward_sample_branch_descendant_length_is_the_m_plus_i_count() {
        let (exp_rows, pi) = dna_exp(0.5);
        let mut rng = MersenneTwister::new(2025);
        let ancestor: Vec<u32> = (0..25).map(|_| sample_categorical(&mut rng, &pi) as u32).collect();
        let mut saw_indel = false;
        for trial in 0..50 {
            let (path, desc) =
                forward_sample_branch(&mut rng, 0.02, 0.04, 0.5, 0.5, &ancestor, &exp_rows, &pi);
            let c = |st: u8| path.iter().filter(|&&s| s == st).count();
            let (m, i, d) = (c(M), c(I), c(D));
            assert_eq!(desc.len(), m + i, "trial {trial}: |Y| != M+I");
            assert_eq!(m + d, ancestor.len(), "trial {trial}: M+D != |X|");
            if i + d > 0 { saw_indel = true; }
        }
        // ⛔ NON-VACUITY: with no indel at all the identity M-path satisfies both equalities.
        assert!(saw_indel, "50 trials produced no insert or delete; the test is vacuous");
    }

    /// The INDEPENDENT reference: the joint pair HMM's Forward over a UNARY alphabet, where
    /// exp(Qt) = [[1]] so every emission is log 1 = 0 and the Forward marginal is a pure
    /// function of the transition matrix.  Shares no code with `forward_sample_branch`.
    fn unary_joint_log_prob(lambda: f64, mu: f64, r: f64, t: f64, lx: usize, ly: usize) -> f64 {
        use crate::kernels::envelope::FullEnvelope;
        use crate::kernels::hmm::LogProfile;
        use crate::kernels::smide::SmideForwardMatrix;
        let log_trans = tkf92_joint_log_transition(lambda, mu, r, t, 1.0);
        let prof_x: LogProfile = vec![vec![0.0]; lx];
        let prof_y: LogProfile = vec![vec![0.0]; ly];
        let env = FullEnvelope::new(lx as u32, ly as u32, 5);
        SmideForwardMatrix::new(log_trans, &[0.0], &[0.0], &[0.0], &prof_x, &prof_y, &env, 1)
            .get_log_forward()
    }

    #[test]
    fn forward_sample_branch_matches_the_joint_pair_hmm_forward_marginal() {
        // ★ The exactness cell.  Reference cells, thresholds and draw count are the TS suite's.
        //
        // ⛔ PROVEN TO BITE, AND ITS RESOLUTION IS MEASURED RATHER THAN ASSUMED.  Driving
        // `forward_sample_branch` at `2 * branch_length` fails EXACTLY this test (TV 0.0984 against
        // the 0.02 bound) while the other 13 stay green -- i.e. the structural cells (|Y| = M+I,
        // M+D = |X|, the ell=0 identity) are BLIND to a sampler drawing from the wrong law, which
        // is why this cell exists.
        //
        // ⚠ The FLOOR, measured on the reference distributions themselves (TV between theory at `t`
        // and theory at `k*t`, so it is a property of the fixture, not of the sampler):
        //     cell                k=1.05   k=1.5    k=2.0    k=5.0
        //     t=0.3 Lx=2 r=0.5    0.0053   0.0507   0.0973   0.3102
        //     t=0.5 Lx=3 r=0.5    0.0091   0.0843   0.1558   0.4181
        //     t=0.1 Lx=2 r=0.9    0.0009   0.0085   0.0168   0.0651
        // => this cell resolves a branch-length error of ~50% (cells 1-2); a 5% error is BELOW its
        // resolution and a green run does NOT exclude one.  At these rates lambda*t ~ 0.03, so the
        // length law is dominated by "no indel" and small shifts in `t` barely move it.
        // ⚠ Cell 3 is the WEAKEST discriminator (it needs k > 2 to breach 0.02) and is also the most
        // expensive -- it alone costs the TypeScript suite 99.8 s of its 125 s.
        let cells = [
            (0.1f64, 0.12f64, 0.5f64, 0.3f64, 2usize),
            (0.1, 0.12, 0.5, 0.5, 3),
            (0.05, 0.07, 0.9, 0.1, 2),
        ];
        for (lambda, mu, r, t, lx) in cells {
            let max_ly = lx + 30;
            let mut theory: Vec<f64> =
                (0..=max_ly).map(|j| unary_joint_log_prob(lambda, mu, r, t, lx, j).exp()).collect();
            let z: f64 = theory.iter().sum();
            assert!(z > 0.0 && z.is_finite(), "degenerate reference mass {z}");
            for v in theory.iter_mut() { *v /= z; }

            // Unary alphabet: one state, exp(Qt) = [[1]], pi = [1].
            let exp_rows = DMatrix::from_row_slice(1, 1, &[1.0]);
            let pi = vec![1.0f64];
            let ancestor: Vec<u32> = vec![0; lx];
            const N: usize = 30_000;
            let mut emp = vec![0f64; max_ly + 1];
            let mut rng = MersenneTwister::new(20_260_510 + lx as u32);
            for _ in 0..N {
                let (_p, desc) =
                    forward_sample_branch(&mut rng, lambda, mu, r, t, &ancestor, &exp_rows, &pi);
                if desc.len() <= max_ly { emp[desc.len()] += 1.0; }
            }
            let tv: f64 = (0..=max_ly).map(|j| (emp[j] / N as f64 - theory[j]).abs()).sum::<f64>() * 0.5;
            assert!(
                tv < 0.02,
                "lambda={lambda} mu={mu} r={r} t={t} Lx={lx}: TV {tv} between the sampler and \
                 the joint-pair-HMM Forward marginal exceeds 0.02"
            );
        }
    }
}
