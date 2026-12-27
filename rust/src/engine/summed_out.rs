//! Summed-out-MSA target (`--summed-out-msa`).
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

// ============================ CO-3: summed-out-MSA target `ell` (--summed-out-msa) ============================
// Port of ts/ancestral-target.ts `ell(full,p) = seqLogLik(full) + logServiceA(full,p,'tkf92')` — the
// both-factors summed-out SEQUENCE target that REPLACES base TKF92, co-sampling ancestral sequences.
// Increment 1 = the VALUE of `ell` on a FULL-residue History (every node has explicit residues), for the two
// CLI P_seq models, bit-identical (0.00e+0) to TS.  model 0 = fixed-pairhmm (ts/summed-out-examples.ts
// `makeFixedPairHMM` defaults λ=0.4,α=0.5,β=0.15), model 1 = tkf92-identity (`tkf92SummedOutSeqLogL`, which
// recovers the base-TKF92 joint via the summed-out decomposition).  The per-branch Forward (`summed_out_pair_forward`)
// is the engine's probspace Forward (already bit-identical to TS `smideProbspaceLogForward`); it appears +once
// in the summed-out `sub` and −once in the alignment-aux total, both in CANONICAL ascending-BranchKey order
// (the ledger-repro fix applied symmetrically to BOTH tiers — TS `tkf92AlignmentAuxTotal`/`fixedPairHMMSeqLogLik`
// were iterating `pairwise` Map order), so the Forward terms bit-cancel.

/// One-hot (`log 1 / log 0`) delta log-profile of an explicit residue sequence (single-class ⇒ aug=A).
/// == TS `deltaLogProfile` for a trivial mixture (the leaf-broadcast one-hot).
pub(crate) fn summed_out_delta_profile(seq: &[u32], a: usize) -> Vec<Vec<f64>> {
    seq.iter()
        .map(|&res| {
            let mut row = vec![NEG_INF; a];
            row[res as usize] = 0.0;
            row
        })
        .collect()
}

/// `log P(x, y | TKF92, t)` over two EXPLICIT residue sequences (== TS `tkf92PairForward`, non-neutral):
/// the probspace Forward over one-hot delta profiles.
pub(crate) fn summed_out_pair_forward(x: &[u32], y: &[u32], t: f64, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64) -> f64 {
    let a = pi.len();
    let px = summed_out_delta_profile(x, a);
    let py = summed_out_delta_profile(y, a);
    let log_trans = tkf92_joint_log_transition(lambda, mu, r, t, 1.0);
    let (log_sub, log_ins, log_del) = build_smide_emission_tables(SubSpace::new(q, pi, MixtureCfg::trivial(), &ObsTable::default()), t);
    build_fwd_matrix(&log_trans, &log_sub, &log_ins, &log_del, &px, &py, a, a, None).get_log_forward()
}

/// `logPairAlignProb(a, x, y, t)` over explicit residues (== TS `logPairAlignProb` with delta profiles):
/// emit (match = `log(π_a·exp(Qt)_ab)`, ins/del = `log π`) + gap (summed over indel orderings).  With
/// one-hot profiles TS's per-cell `logSumExp` collapses to the single finite term ⇒ a direct add is
/// bit-identical (`logSumExp([v]) == v`).  Accumulation order = TS: matches (in `pairs` order), then
/// inserts (y-index order), then deletes (x-index order), then `+ logGapProb`.
pub(crate) fn summed_out_pair_align_prob(pairs: &[[usize; 2]], x: &[u32], y: &[u32], t: f64, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64) -> f64 {
    let a = pi.len();
    let log_trans = tkf92_joint_log_transition(lambda, mu, r, t, 1.0);
    let (log_sub, log_ins, log_del) = build_smide_emission_tables(SubSpace::new(q, pi, MixtureCfg::trivial(), &ObsTable::default()), t);
    let mut visited_x = vec![false; x.len()];
    let mut visited_y = vec![false; y.len()];
    let mut log_prob = 0.0;
    for p in pairs {
        let (i, j) = (p[0], p[1]);
        log_prob += log_sub[x[i] as usize * a + y[j] as usize];
        visited_x[i] = true;
        visited_y[j] = true;
    }
    for (j, &vy) in visited_y.iter().enumerate() {
        if !vy {
            log_prob += log_ins[y[j] as usize];
        }
    }
    for (i, &vx) in visited_x.iter().enumerate() {
        if !vx {
            log_prob += log_del[x[i] as usize];
        }
    }
    log_prob + log_pair_align_gap_prob(&log_trans, pairs, x.len(), y.len())
}

/// `log C(n, k)` — the port of `ts/alignment-auxiliary.ts logBinom`:
/// `lgamma(n+1) − lgamma(k+1) − lgamma(n−k+1)`, `−∞` outside `0 ≤ k ≤ n`.
///
/// ⚠ The reference imports its `lgamma` from `ts/substmodels/block-gibbs.ts`, NOT from
/// `ts/substmodels/gamma.ts` — two separate definitions, which is the shape that has bitten this
/// estate before (`logGammaPdf` has two copies that genuinely DISAGREE on their support guard).
/// ✔ CHECKED here rather than assumed: the two `lgamma`s are the SAME function — identical Lanczos
/// coefficients, identical `g = 7`, identical reflection, identical final expression — so
/// `numerics::gamma::log_gamma`, which ports `gamma.ts`, serves this call site too.
fn log_binom(n: f64, k: f64) -> f64 {
    if k < 0.0 || k > n || n < 0.0 {
        return f64::NEG_INFINITY;
    }
    crate::numerics::gamma::log_gamma(n + 1.0)
        - crate::numerics::gamma::log_gamma(k + 1.0)
        - crate::numerics::gamma::log_gamma(n - k + 1.0)
}

/// `log q(a | x, y)` under the UNIFORM-MATCHES reference measure — the port of
/// `ts/alignment-auxiliary.ts logUniformMatchesAux`:
///
/// ```text
///   log q = −log(min(Lx,Ly)+1) − logBinom(Lx, m) − logBinom(Ly, m)
/// ```
///
/// ★ It depends on the alignment ONLY through `m`, its number of match cells, and on the sequences
/// only through their LENGTHS — which is what makes it `O(1)` per branch where the `tkf92`
/// auxiliary is `O(L²)`.  It normalises to 1 over all monotone match sets, because there are
/// `C(Lx,m)·C(Ly,m)` alignments at match count `m` and each is weighted by the reciprocal of that
/// and by `1/(min+1)`.
pub(crate) fn log_uniform_matches_aux(lx: usize, ly: usize, m: usize) -> f64 {
    let min_l = lx.min(ly);
    if m > min_l {
        return f64::NEG_INFINITY;
    }
    -((min_l as f64 + 1.0).dln()) - log_binom(lx as f64, m as f64) - log_binom(ly as f64, m as f64)
}

/// Which normalised alignment-nuisance factor `P(align | seqs)` carries the explicit MSA.
/// Mirrors the reference's `AlignAuxMode` (`ts/ancestral-target.ts:89`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AlignAux {
    /// The model-based per-branch specific-path / joint-Forward conditional (default, `O(L²)`).
    Tkf92,
    /// The combinatorial uniform-matches reference (`O(1)` per branch).
    Uniform,
}

/// `Σ_branch [logPairAlignProb(a,x,y,t) − pairForward(x,y,t)]` in CANONICAL sorted-BranchKey order
/// (== TS `tkf92AlignmentAuxTotal` + the ledger-repro canonical-sort fix applied on BOTH tiers).
///
/// ⚠ The CANONICAL ORDER is load-bearing for BOTH modes, not just `Tkf92`: the reference's own
/// uniform branch sorts the keys with the comment *"the per-branch aux sum is order-dependent in
/// f64, so iterate a content-derived order, NOT the `pairwise` Map insertion order"*.
pub(crate) fn summed_out_aux_total_mode(
    h: &History, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64, mode: AlignAux,
) -> f64 {
    if mode == AlignAux::Tkf92 {
        return summed_out_aux_total(h, q, pi, lambda, mu, r);
    }
    let mut branches: Vec<BranchKey> = h.pairwise.keys().copied().collect();
    branches.sort_unstable();
    let mut total = 0.0;
    for bk in branches {
        let (lo, hi) = parse_branch(bk);
        total += log_uniform_matches_aux(h.seq_len[&lo], h.seq_len[&hi], h.pairwise[&bk].len());
    }
    total
}

pub(crate) fn summed_out_aux_total(h: &History, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64) -> f64 {
    let mut branches: Vec<BranchKey> = h.pairwise.keys().copied().collect();
    branches.sort_unstable();
    let mut total = 0.0;
    for bk in branches {
        let (lo, hi) = parse_branch(bk);
        let (x, y) = (&h.seqs[&lo], &h.seqs[&hi]);
        let t = h.branch_length[&bk];
        let pairs = &h.pairwise[&bk];
        let log_joint = summed_out_pair_align_prob(pairs, x, y, t, q, pi, lambda, mu, r);
        let log_z = summed_out_pair_forward(x, y, t, q, pi, lambda, mu, r);
        total += log_joint - log_z;
    }
    total
}

/// `tkf92SummedOutSeqLogL = indel + sub` (== TS `tkf92SummedOutParts` summed): the TKF92 summed-out marginal
/// `P(seqs)`.  indel = `−Σ_internal (deg−1)·tkf92RootLengthLogProb(seqLen, 1)`; sub = `Σ_branch(sorted)
/// pairForward − Σ_internal (deg−1)·Σ_res logπ`.  Nodes iterated ascending-id (= TS `GetTreeNodes`).
pub(crate) fn summed_out_tkf92_seq_logl(h: &History, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64) -> f64 {
    let mut nodes: Vec<Node> = get_tree_nodes(&h.tree).into_iter().collect();
    nodes.sort_unstable();
    let mut indel = 0.0;
    for &n in &nodes {
        let deg = degree(n, &h.tree);
        if deg <= 1 {
            continue;
        }
        indel -= (deg as f64 - 1.0) * tkf92_root_length_log_prob(h.seq_len[&n], lambda, mu, r, 1.0);
    }
    let mut branches: Vec<BranchKey> = h.pairwise.keys().copied().collect();
    branches.sort_unstable();
    let mut sub = 0.0;
    for bk in branches {
        let (lo, hi) = parse_branch(bk);
        sub += summed_out_pair_forward(&h.seqs[&lo], &h.seqs[&hi], h.branch_length[&bk], q, pi, lambda, mu, r);
    }
    let log_pi: Vec<f64> = pi.iter().map(|&p| if p > 0.0 { p.dln() } else { NEG_INF }).collect();
    for &n in &nodes {
        let deg = degree(n, &h.tree);
        if deg <= 1 {
            continue;
        }
        let mut comp = 0.0;
        for &res in &h.seqs[&n] {
            comp += log_pi[res as usize];
        }
        sub -= (deg as f64 - 1.0) * comp;
    }
    indel + sub
}

/// The fixed, time-INDEPENDENT pair HMM `P_seq` of Example A (== ts/summed-out-examples.ts `makeFixedPairHMM`).
pub(crate) struct SummedOutFixedPairHmm {
    pub(crate) lambda: f64,
    pub(crate) alpha: f64,
    pub(crate) beta: f64,
    pub(crate) log_pi: Vec<f64>,
    pub(crate) pi: Vec<f64>,
}
impl SummedOutFixedPairHmm {
    pub(crate) fn new(pi: &[f64]) -> Self {
        let log_pi: Vec<f64> = pi.iter().map(|&p| if p > 0.0 { p.dln() } else { NEG_INF }).collect();
        SummedOutFixedPairHmm { lambda: 0.4, alpha: 0.5, beta: 0.15, log_pi, pi: pi.to_vec() }
    }
    /// `logPi[a] + log((a==b?1−λ:0) + λ·pi[b])` — the symmetric joint match emission.
    pub(crate) fn log_emit_m(&self, a: usize, b: usize) -> f64 {
        let inner = (if a == b { 1.0 - self.lambda } else { 0.0 }) + self.lambda * self.pi[b];
        self.log_pi[a] + inner.dln()
    }
    /// The 2D forward `logJoint(x,y)` over M/I/D (pushed in [M, Insert, Delete] order per cell).
    pub(crate) fn log_joint(&self, x: &[u32], y: &[u32]) -> f64 {
        let (lx, ly) = (x.len(), y.len());
        let e = 1.0 - self.alpha - 2.0 * self.beta;
        let (log_alpha, log_beta, log_e) = (self.alpha.dln(), self.beta.dln(), e.dln());
        let mut t = vec![vec![NEG_INF; ly + 1]; lx + 1];
        t[0][0] = 0.0;
        for i in 0..=lx {
            for j in 0..=ly {
                if i == 0 && j == 0 {
                    continue;
                }
                let mut terms: Vec<f64> = Vec::new();
                if i > 0 && j > 0 {
                    terms.push(self.log_emit_m(x[i - 1] as usize, y[j - 1] as usize) + log_alpha + t[i - 1][j - 1]);
                }
                if j > 0 {
                    terms.push(self.log_pi[y[j - 1] as usize] + log_beta + t[i][j - 1]);
                }
                if i > 0 {
                    terms.push(self.log_pi[x[i - 1] as usize] + log_beta + t[i - 1][j]);
                }
                t[i][j] = log_sum_exp(&terms);
            }
        }
        log_e + t[lx][ly]
    }
    /// `logMargConst + |x|·logRho + Σ logPi` (geometric length).
    pub(crate) fn log_marginal(&self, x: &[u32]) -> f64 {
        let e = 1.0 - self.alpha - 2.0 * self.beta;
        let rho = (self.alpha + self.beta) / (1.0 - self.beta);
        let log_marg_const = (e / (1.0 - self.beta)).dln();
        let mut s = log_marg_const + (x.len() as f64) * rho.dln();
        for &c in x {
            s += self.log_pi[c as usize];
        }
        s
    }
}

/// `fixedPairHMMSeqLogLik(full)` = `Σ_branch(sorted) logJoint + nodeMarginalCorrection` where
/// `nodeMarginalCorrection = −Σ_internal (deg−1)·logMarginal` (ledger-repro canonical-sort fix on BOTH tiers).
pub(crate) fn summed_out_fixed_seq_logl(h: &History, hmm: &SummedOutFixedPairHmm) -> f64 {
    let mut branches: Vec<BranchKey> = h.pairwise.keys().copied().collect();
    branches.sort_unstable();
    let mut v = 0.0;
    for bk in branches {
        let (lo, hi) = parse_branch(bk);
        v += hmm.log_joint(&h.seqs[&lo], &h.seqs[&hi]);
    }
    // `nodeMarginalCorrection` is a SEPARATE accumulator (starts 0) that TS then ADDS to the branch sum
    // (`v += nodeMarginalCorrection(...)`) — NOT a subtraction into `v`.  The float association
    // `branchSum + (0 − t1 − t2 − …)` differs from `((branchSum − t1) − t2) …` at the ULP on protein's
    // many internal nodes (DNA's few happened to coincide), so match TS exactly.
    let mut nodes: Vec<Node> = get_tree_nodes(&h.tree).into_iter().collect();
    nodes.sort_unstable();
    let mut corr = 0.0;
    for &n in &nodes {
        let deg = degree(n, &h.tree);
        if deg <= 1 {
            continue;
        }
        corr -= (deg as f64 - 1.0) * hmm.log_marginal(&h.seqs[&n]);
    }
    v + corr
}

/// Value-gate entry (CO-3 Inc-1): `ell(full) = seqLogLik(full) + logServiceA(full,'tkf92')` for a FULL-residue
/// History.  model 0 = fixed-pairhmm (`pi` = base eqm), 1 = tkf92-identity.  Exported via wasm
/// `engine_summed_out_ell`; bit-identical to TS `ell`.
/// `ell` core over a FULL-residue history — the verbatim Inc-1 seq/aux fns (H2: delegate, never reimplement,
/// or the Inc-1 nodeMarginalCorrection float-association ULP returns).
pub(crate) fn summed_out_ell_history(full: &History, model: u8, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64) -> f64 {
    // The value-gate / direct-API entry: base == live, so one pair serves both halves.
    summed_out_ell_history_split(full, model, q, pi, q, pi, lambda, mu, r)
}

/// `ell` with the two halves' substitution parameters supplied SEPARATELY.
///
/// ⛔ **The split is the W6.A-2 fix and it is not cosmetic.**  The reference evaluates
/// `opts.seqLogLik(full) + logServiceA(full, p, …)` (`ts/ancestral-target.ts:147`) where `seqLogLik` closes
/// over a pair HMM built ONCE from the BASE equilibrium and `p` is the LIVE params.  Passing one pair for
/// both halves — which is what this function used to do — makes a GTR frequency move move the P_seq half,
/// which the reference's never does.
///
/// ⚠ `lambda`/`mu`/`r` are deliberately NOT split: they reach only the auxiliary half and the
/// `tkf92-identity` P_seq, and `--summed-out-msa × --sample-indel` is refused by name, so they cannot move
/// under this owner.  Splitting them would be unreachable code asserting a distinction nothing can observe.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn summed_out_ell_history_split_mode(
    full: &History,
    model: u8,
    seq_q: &[f64],
    seq_pi: &[f64],
    q: &[f64],
    pi: &[f64],
    lambda: f64,
    mu: f64,
    r: f64,
    align_aux: AlignAux,
) -> f64 {
    let seq_ll = if model == 0 {
        summed_out_fixed_seq_logl(full, &SummedOutFixedPairHmm::new(seq_pi))
    } else {
        summed_out_tkf92_seq_logl(full, seq_q, seq_pi, lambda, mu, r)
    };
    seq_ll + summed_out_aux_total_mode(full, q, pi, lambda, mu, r, align_aux)
}

/// The `Tkf92` (default) spelling, kept so the value-gate / wasm entries and every pre-existing
/// caller stay byte-identical by construction.
#[allow(clippy::too_many_arguments)]
pub(crate) fn summed_out_ell_history_split(
    full: &History, model: u8, seq_q: &[f64], seq_pi: &[f64], q: &[f64], pi: &[f64],
    lambda: f64, mu: f64, r: f64,
) -> f64 {
    summed_out_ell_history_split_mode(full, model, seq_q, seq_pi, q, pi, lambda, mu, r, AlignAux::Tkf92)
}

pub fn summed_out_ell_from_data(d: &HistoryData, model: u8, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64) -> f64 {
    summed_out_ell_history(&History::from_data(d), model, q, pi, lambda, mu, r)
}

/// Overlay the ancestral (internal) residues onto a LEAVES-ONLY history to get the FULL-residue history the
/// `ell` / density evals peel (== TS `historyWithAncestralSeqs`).  Every tree node gets a seqs entry (EMPTY
/// for a zero-length internal) so the per-branch `h.seqs[&lo]` indexing never panics (H1: a hard precondition,
/// not a nicety — the all-gap branch factor).  Used ONLY inside evals; the resident history stays leaves-only
/// (H3 — else the DECOUPLED base peel would silently pin internals and the non-telescoped cancellation breaks).
pub(crate) fn with_summed_out_seqs(h: &History, anc: &FxHashMap<Node, Vec<u32>>) -> History {
    let mut full = h.clone();
    for (&n, seq) in anc {
        full.seqs.insert(n, seq.clone());
    }
    for n in get_tree_nodes(&h.tree) {
        full.seqs.entry(n).or_insert_with(Vec::new);
    }
    full
}

/// `log π_Fels(anc | H)` = `Σ_col [ColumnLogProb(internals PINNED) − ColumnLogProb(leaves only, internals
/// FREE)]` (== TS `logAncestralSequencesProb`, ts/ancestral.ts:138).  THE ONE canonical density (A1) the MH
/// resampleAncestral op + the realign reconcile both call.  Reuses the EXACT `log_sub_history` column peel
/// (`column_log_prob_probspace`) — pinning internals is just ADDING their (node,residue) pairs to the per-column
/// `leaf_residues` list (the peel treats any listed node as observed, leaf or internal; H5).  Per-column
/// `pinned − free` DIFFERENCED INSIDE the loop (float association — never `(Σpinned)−(Σfree)`).  Single-class
/// only (the pinned-minus-free peel is class-summed-exact; a mixture is deferred-by-name).
pub(crate) fn log_ancestral_sequences_prob(h: &History, anc: &FxHashMap<Node, Vec<u32>>, q: &[f64], pi: &[f64], table: &ObsTable) -> f64 {
    if h.tree.is_empty() {
        return 0.0;
    }
    let a = pi.len();
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let (params, branch) = build_felsenstein_params(h, root, q, pi, table);
    let full = with_summed_out_seqs(h, anc);
    let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, a);
    let mut total = 0.0f64;
    for col in &msa {
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut pinned: Vec<(Node, u8)> = Vec::new(); // ColumnResidues(col, full)  — internals PINNED
        let mut free: Vec<(Node, u8)> = Vec::new(); // ColumnResidues(col, h.seqs) — internals FREE
        for &(n, pos) in col {
            if let Some(seq) = full.seqs.get(&n) {
                if pos < seq.len() {
                    pinned.push((n, seq[pos] as u8));
                }
            }
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    free.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(&params, &branch, &column_nodes, &pinned, sroot, &mut scratch)
            - column_log_prob_probspace(&params, &branch, &column_nodes, &free, sroot, &mut scratch);
    }
    total
}

/// `ell(h, anc)` — the chain's both-factors TARGET (overlay anc, then the `ell` core).  cur_ll carries this.
#[allow(dead_code)]
/// The chain target `ell(h, anc)`.
///
/// ★ Takes the RESIDENT rather than loose `(anc, model)`, so the FROZEN P_seq parameters travel with it and
/// a call site cannot pass the live ones by accident — the same "make the wrong call unrepresentable" shape
/// as `ProposalSpace`/`TargetSpace` in `engine/target.rs`.  `anc` is passed separately because one caller
/// (the ancestral resample arm) scores a PROPOSED overlay that is not yet the resident's.
pub(crate) fn summed_out_ell(
    h: &History,
    so: &SummedOutResident,
    anc: &FxHashMap<Node, Vec<u32>>,
    q: &[f64],
    pi: &[f64],
    lambda: f64,
    mu: f64,
    r: f64,
) -> f64 {
    // ★ The PRODUCTION path reads the mode off the term's own configuration, so a run cannot
    //   disagree with itself about which auxiliary it is scoring; the value-gate / wasm entries
    //   keep the `Tkf92` default and are byte-unmoved.
    summed_out_ell_history_split_mode(
        &with_summed_out_seqs(h, anc), so.cfg.model, &so.cfg.seq_q, &so.cfg.seq_pi, q, pi, lambda, mu, r,
        so.cfg.align_aux,
    )
}

/// The chain TARGET `ell(h, anc) / T_sub` — [`summed_out_ell`] with the `'sub'`-axis tempering applied.
///
/// ⛔⛔ **THE TEMPERING IS NOT OPTIONAL AND IT IS THE REFERENCE'S OWN SHAPE.**  Summed-out registers
/// its whole target as a `'substitution-felsenstein'` OVERRIDE (`ts/ancestral-target.ts:166`) with
/// `'indel-pairhmm'` overridden to a constant 0, and `ts/mcmc.ts:1148` applies
/// `temperSubLogL(invT_sub, subOverride(…))` to an override's RESULT exactly as to Felsenstein's.
/// ⇒ on a rung at `T_sub != 1` the reference's target is `ell / T_sub`, and a port that scored `ell`
/// raw would sample a DIFFERENT LAW on every hot rung — at exit 0, with a plausible output file.
///
/// ★ `temper_logsub` EARLY-RETURNS at `t_sub == 1.0`, so every REACHABLE run is byte-identical by
/// construction rather than by measurement: the two routes to a non-1 `t_sub` for this owner — a hot
/// `--replica` rung and `--beta-power != 1` — are BOTH refused on a measured REFERENCE defect
/// (GitHub issue #76: the reference's alignment auxiliary divides a tempered numerator by an
/// untempered memoised normaliser, reporting a log-conditional of +103.80).  ⚠ The tempering is
/// fixed anyway, because it is the reference's own shape and it becomes wrong the day that refusal
/// lifts — at which point nothing would connect the two changes.  ⚠ The indel half needs no counterpart — summed-out's `'indel-pairhmm'` override
/// is identically 0, and `0 / T` is 0.
pub(crate) fn summed_out_target(
    h: &History,
    so: &SummedOutResident,
    anc: &FxHashMap<Node, Vec<u32>>,
    q: &[f64],
    pi: &[f64],
    lambda: f64,
    mu: f64,
    r: f64,
    t_sub: f64,
    trait_ref: Option<&TraitModel>,
) -> f64 {
    let owned = crate::engine::adapt::temper_logsub(summed_out_ell(h, so, anc, q, pi, lambda, mu, r), t_sub);
    // \u{2605} The \u{a7}A5 trait factor \u{2014} see `mixdom_target`'s note for the derivation; the two owners
    // take the identical shape because both REPLACE the sub+indel pair and neither owns the trait channel.
    match trait_ref {
        None => owned,
        Some(tm) => owned + trait_log_likelihood(h, tm),
    }
}

/// CO-3 summed-out-MSA resident (`ts/ancestral-target.ts withAncestralSeqs`): owns the ancestral-sequence
/// slot `anc` (NodeSeqMap) + the P_seq `model` selector (0 = fixed-pairhmm, 1 = tkf92-identity).  Like MixDom
/// it OWNS BOTH likelihood factors — the chain TARGET is `ell(h, anc)` (NOT base TKF92), carried in `cur_ll`;
/// the base q/pi/λ/μ/r come from `EngineState`.  Topology + indel_off/mixfrag + a non-trivial sub.mix are
/// refused (the reconcile is align-only, single-class; deferred-by-name).  The op weight rides the EXISTING
/// `x5.w_resample_ancestral` channel (the MH variant of op-108).
pub struct SummedOutResident {
    /// This term's sampler state — the chain's POSITION.
    pub sampled: SummedOutSampled,
    /// This term's fixed configuration, including move WEIGHTS (a weight is in no density).
    pub cfg: SummedOutCfg,
}

/// `SummedOutResident`'s sampler state — the chain's POSITION.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct SummedOutSampled {
    #[serde(with = "crate::engine::checkpoint::canonical_map")]
    pub anc: FxHashMap<Node, Vec<u32>>,
}

/// `SummedOutResident`'s fixed configuration, including move WEIGHTS (a weight is in no density).
#[derive(Clone)]
pub struct SummedOutCfg {
    pub model: u8,
    pub seq_q: Vec<f64>,
    pub seq_pi: Vec<f64>,
    /// Which normalised alignment-nuisance factor carries the explicit MSA (`--align-aux`).
    /// ★ A readable FIELD on the term's fixed configuration, not a thread-local: this IS
    /// configuration, and the no-closures rule wants config as fields you can read back.
    /// `Tkf92` is the default on both tiers ⇒ a run that does not pass `--align-aux uniform`
    /// takes the identical path it took before.
    pub align_aux: AlignAux,
}

/// Value-gate entry (CO-3 Inc-2a): `logAncestralSequencesProb`.  Takes the BASE (leaves-only) history + the
/// FULL (leaves+internals) history; reconstructs `anc` by seq-map membership difference (NOT degree — H6, the
/// faithful-port hazard for FBD observed-internal nodes) and calls the canonical density.
pub fn log_ancestral_seqs_prob_from_data(base: &HistoryData, full: &HistoryData, q: &[f64], pi: &[f64]) -> f64 {
    let hb = History::from_data(base);
    let hf = History::from_data(full);
    let mut anc: FxHashMap<Node, Vec<u32>> = FxHashMap::default();
    for (&n, seq) in &hf.seqs {
        if !hb.seqs.contains_key(&n) {
            anc.insert(n, seq.clone());
        }
    }
    log_ancestral_sequences_prob(&hb, &anc, q, pi, &ObsTable::default())
}

/// SummedOut: the explicit ancestral residues the `--summed-out-msa` target samples over.
///
/// ⛔ THE SIXTH AND LAST CHECKPOINT RESIDENT THAT COULD NOT SAY WHAT STATE IT HOLDS.  The five
/// shipped with I7a; this one was declared OUTSTANDING by a self-disposing test, for a reason that
/// was not effort — its slot `ancestral.sequences` declares the kind `AncestralSeqs`, which
/// `SlotValue` did not have.  ✔ The cause of that absence is MEASURED and recorded in `slots.rs`:
/// the port read the codec registry as `ts/priors.ts`'s four, and the reference's registry is
/// EXTENSIBLE and extended twice by plugins.  ⇒ the variant is a transcription after all, once the
/// registry's real extent is known.
///
/// ⚠ AND IT DOES **NOT** LIFT THE RESUME REFUSAL, which is the honest half.  `summed-out` keeps its
/// `SNAPSHOT_REFUSED` row: the state is now ENUMERABLE (this impl), and that is a different thing
/// from being RESTORABLE — there is still no restore block, and the independent blocker the row
/// names is untouched, namely that the overlay is DRAWN AT CONSTRUCTION with no skip-on-resume
/// guard (`run.rs` asserts `!(summed_out && resume_rng_hex)` as the lib-level backstop).  Routing
/// this resident needs that guard, not only transport.
impl crate::engine::slots::SampledSlots for SummedOutResident {
    fn slot_names(&self) -> Vec<String> {
        vec!["ancestral.sequences".to_string()]
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        // ⚠ Sorted by node id, and that is the reference's own emission order rather than a Rust
        // tidiness choice: `ts/ancestral-sampling.ts`'s codec writes `{[String(node)]: seq}`, whose
        // keys are integer-like, so V8 emits them ASCENDING NUMERIC.  A `BTreeMap<String,_>` or a
        // lexicographic sort would put node 10 before node 2 — the measured I6-groundwork trap.
        let mut rows: Vec<(i64, Vec<i64>)> = self
            .sampled
            .anc
            .iter()
            .map(|(n, seq)| (*n as i64, seq.iter().map(|x| *x as i64).collect()))
            .collect();
        rows.sort_by_key(|(n, _)| *n);
        vec![("ancestral.sequences".to_string(), SlotValue::AncestralSeqs(rows))]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::ancestral_seqs;
        self.sampled.anc = ancestral_seqs(slots, "ancestral.sequences")?
            .iter()
            .map(|(n, seq)| (*n as Node, seq.iter().map(|x| *x as u32).collect()))
            .collect();
        Ok(())
    }
    /// No trace column — the overlay is a per-node residue vector, not a scalar.
    fn trace_entries(&self) -> Vec<(String, f64)> {
        Vec::new()
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/ancestral-target.test.ts` — the SUMMED-OUT-MSA target's two sequence
// models (`withAncestralSeqs`'s `P_seq` seam).
//
// ✔ `summed_out.rs` has **no `#[cfg(test)]` module at all**, and the two models' entry points had zero
// test callers.
// ============================================================================
#[cfg(test)]
mod summed_out_seq_model_tests {
    use super::*;

    const PI: [f64; 4] = [0.3, 0.2, 0.25, 0.25];

    /// **`log_marginal(x)` IS `log_joint(x, ·)` summed over every `y` — the model's own consistency.**
    ///
    /// ⛔ The marginal has a CLOSED FORM (a geometric length factor times the per-residue stationary
    /// product) while the joint is a 2D forward DP, so the two share almost no arithmetic. If they
    /// disagreed, `withAncestralSeqs` would score a history against one model and its reconcile density
    /// against another — the WRONG-FACTOR class, on a target whose whole purpose is to be a drop-in
    /// `P_seq`.
    ///
    /// ⚠ Verified by EXHAUSTIVE enumeration over short `y`. The sum is TRUNCATED, so the tolerance is
    /// DERIVED rather than chosen: the test records the last included length's contribution and
    /// requires the comparison to hold to a multiple of it. ✔ Measured — my first version used a flat
    /// `1e-6` and failed at 9.6e-6, which was the truncation tail, not a disagreement.
    #[test]
    fn the_fixed_pair_hmm_marginal_is_its_joint_summed_over_the_descendant() {
        let m = SummedOutFixedPairHmm::new(&PI);
        // ⚠ SHORT `x` only: the enumeration is `4^|y|` and the joint ties `|y|` to `|x|`, so a
            // length-3 `x` still carries 2.7e-4 of its mass in the length-9 shell (measured) — i.e. it
            // would need `|y| ≳ 12`, which is 16M enumerations. The identity is a property of the
            // MODEL, not of `|x|`, so verifying it where the sum converges is the right scope.
            for x in [vec![0u32], vec![1, 2], vec![3, 3]] {
            let want = m.log_marginal(&x);
            // Σ_y exp(logJoint(x,y)) over every y up to length 7.
            let mut acc = 0.0f64;
            let mut last_term = 0.0f64;
            for ly in 0..=9usize {
                let before = acc;
                let mut y = vec![0u32; ly];
                loop {
                    acc += m.log_joint(&x, &y).dexp();
                    // odometer over the 4-letter alphabet
                    let mut k = 0usize;
                    while k < ly {
                        y[k] += 1;
                        if y[k] < 4 { break; }
                        y[k] = 0;
                        k += 1;
                    }
                    if k == ly { break; }
                }
                last_term = acc - before;
            }
            let got = acc.dln();
            // The truncation residual, in LOG terms, is bounded by the relative size of the last
            // included length's contribution — so that is the tolerance, scaled by 10 for the tail
            // beyond it.
            let tol = (10.0 * last_term / acc).max(1e-12);
            assert!(
                (got - want).abs() < tol,
                "x={x:?}: Σ_y joint = {got}, closed-form marginal = {want} (tol {tol:.3e} from a last term of {last_term:.3e})"
            );
            // ⛔ NON-VACUITY on the TRUNCATION: the sum must have CONVERGED, or the derived tolerance
            //    is large enough to hide a real disagreement.
            assert!(last_term / acc < 1e-4, "x={x:?}: the length-9 shell still carries {:.3e} of the mass", last_term / acc);
        }
        // ⛔ NON-VACUITY: the marginal must genuinely VARY with `x`, or the identity is about a constant.
        let a = m.log_marginal(&[0]);
        let b = m.log_marginal(&[0, 3, 1]);
        assert!((a - b).abs() > 1e-3, "the marginal does not depend on x");
    }

    /// **The match emission is SYMMETRIC in the stationary measure, and λ interpolates identity ↔ noise.**
    ///
    /// ⛔ `π_a·E(a→b) == π_b·E(b→a)` is reversibility, and it is what makes the pair HMM usable in
    /// either direction — the summed-out target peels it on branches whose orientation the history
    /// chooses. ⚠ At `λ = 0` the emission is the IDENTITY (`−∞` off-diagonal) and at `λ = 1` it is pure
    /// stationary noise; the shipped 0.4 sits strictly between, which is what the interpolation
    /// assertion pins.
    #[test]
    fn the_match_emission_is_reversible_and_lambda_interpolates_identity_and_noise() {
        let m = SummedOutFixedPairHmm::new(&PI);
        for a in 0..4 {
            for b in 0..4 {
                let l = m.log_emit_m(a, b);
                let r = m.log_emit_m(b, a);
                assert!((l - r).abs() < 1e-12, "not symmetric at ({a},{b}): {l} vs {r}");
                assert!(l.is_finite() && l < 0.0, "emission ({a},{b}) = {l}");
            }
        }
        // The diagonal must DOMINATE: a match to the same residue is more likely than to another.
        for a in 0..4 {
            for b in 0..4 {
                if a != b {
                    assert!(m.log_emit_m(a, a) > m.log_emit_m(a, b), "diag ({a},{a}) does not dominate ({a},{b})");
                }
            }
        }
        // Each row sums (over b, in probability) to π_a — the emission is a joint, not a conditional.
        for a in 0..4 {
            let s: f64 = (0..4).map(|b| m.log_emit_m(a, b).dexp()).sum();
            assert!((s - PI[a]).abs() < 1e-12, "row {a} sums to {s}, expected π_{a} = {}", PI[a]);
        }
    }

    /// **THE `(deg − 1)` COMPENSATION, pinned by DECOMPOSING a star into its edges.**
    ///
    /// ⛔ The identity model is a per-branch PAIRWISE product, so every node's own sequence prior is
    /// charged once per INCIDENT branch. The `(deg − 1)` subtraction is what removes the surplus — and
    /// it is the part a reader would most easily drop, because the result stays finite, stays negative
    /// and stays monotone in the data.
    ///
    /// ★ The reference is the DECOMPOSITION, not a magic number: a 2-node sub-history has both
    /// endpoints at degree 1, so the `deg <= 1` guard skips them and NO compensation is charged. Hence
    ///     `f(star) == Σ_b f(edge_b) − (deg_root − 1)·(rootLengthLogProb + Σ_i log π_i)`
    /// exactly, with every term computed by the function itself on a smaller input.
    ///
    /// ⚠⚠ ✔ MEASURED, and worth recording: `summed_out_tkf92_seq_logl` is NOT
    /// `engine_log_sub + log_indel_history` — they differ by 4.2e-3 on this fixture. That is correct,
    /// not a defect: TKF92 is not Chapman-Kolmogorov, so a per-branch pairwise product is an
    /// APPROXIMATION to the tree likelihood rather than equal to it. A test that assumed the equality
    /// would have been pinning a falsehood.
    #[test]
    fn the_identity_sequence_model_charges_each_node_exactly_once() {
        let pi = PI.to_vec();
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
        let (lambda, mu, r) = (0.05f64, 0.06f64, 0.4f64);
        let ung: Vec<[usize; 2]> = (0..3).map(|i| [i, i]).collect();
        let leaf_seqs: Vec<Vec<u32>> = vec![vec![0, 1, 2], vec![0, 1, 3], vec![1, 1, 2]];
        let root_seq: Vec<u32> = vec![0, 1, 2];
        let bl = [0.3f64, 0.5, 0.7];

        let star = History::from_data(&HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, bl[0]), (1, 3, bl[1]), (2, 3, bl[2])],
            seq_len: vec![(0, 3), (1, 3), (2, 3), (3, 3)],
            seqs: vec![(0, leaf_seqs[0].clone()), (1, leaf_seqs[1].clone()), (2, leaf_seqs[2].clone()), (3, root_seq.clone())],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 3, pairs: ung.clone() },
            ],
        });
        let whole = summed_out_tkf92_seq_logl(&star, &q, &pi, lambda, mu, r);
        assert!(whole.is_finite() && whole < 0.0, "the identity model scored {whole}");

        // Each branch as its OWN two-node history — degree 1 at both ends ⇒ no compensation.
        let mut edge_sum = 0.0f64;
        for (i, seq) in leaf_seqs.iter().enumerate() {
            let e = History::from_data(&HistoryData {
                edges: vec![[0, 1]],
                branch_length: vec![(0, 1, bl[i])],
                seq_len: vec![(0, 3), (1, 3)],
                seqs: vec![(0, seq.clone()), (1, root_seq.clone())],
                pairwise: vec![PairwiseData { lo: 0, hi: 1, pairs: ung.clone() }],
            });
            edge_sum += summed_out_tkf92_seq_logl(&e, &q, &pi, lambda, mu, r);
        }

        let log_pi: Vec<f64> = pi.iter().map(|p| p.dln()).collect();
        let comp: f64 = root_seq.iter().map(|&c| log_pi[c as usize]).sum::<f64>()
            + tkf92_root_length_log_prob(root_seq.len(), lambda, mu, r, 1.0);
        let want = edge_sum - 2.0 * comp; // deg_root − 1 == 2
        assert!(
            (whole - want).abs() < 1e-9,
            "star {whole} != Σ edges {edge_sum} − 2·comp {comp} = {want}"
        );

        // ⛔ NON-VACUITY: the compensation must be a LARGE correction, or the identity would hold for
        //    an uninteresting reason and a ±1 in the count would be a rounding detail.
        assert!(comp.abs() > 1.0, "the per-node compensation is only {comp}");
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/ancestral-sampling.test.ts` — the SAMPLER and its DENSITY COMPANION
// as a MATCHED PAIR.
//
// ⛔⛔ THE PAIR IS THE POINT, and it is the gate that was missing.  ✔ MEASURED:
// `log_ancestral_sequences_prob` has SIX call sites and ZERO tests, and FOUR of those sites are the
// `log_q_old` / `log_q_new` halves of an MH acceptance ratio (`state.rs:5314/:5316`,
// `align/moves.rs:591/:593`).  A density that does not score the sampler's OWN draw is a WRONG
// STATIONARY LAW — every run still exits 0, every number is still finite, and no differential gate
// can see it, because both tiers would have to be wrong the same way for the bug to exist.
//
// ★ The checkable form is the INVERSE IDENTITY this repo uses for every sampler/density pair: draw
// with the sampler, score with the companion, and require the companion's score to equal the
// EXACT per-column posterior mass of the drawn configuration.  That is an algebraic identity, not a
// statistical one, so it needs no chain and no tolerance beyond f64.
// ============================================================================
#[cfg(test)]
mod ancestral_sampler_density_tests {
    use super::*;

    /// A 3-leaf star over internal node 3, FOUR columns, with one GAP (leaf 1 is absent from
    /// column 2).
    ///
    /// ⛔ The gap is load-bearing: a column in which a node is ABSENT must contribute NOTHING to the
    /// density, and an implementation that scored absent nodes would still be finite and plausible.
    /// ⚠ Residues differ across columns so the per-column posteriors are not all the same
    /// distribution — a fixture of identical columns cannot see a column-indexing slip.
    fn fixture() -> History {
        History::from_data(&HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.55), (2, 3, 0.8)],
            seq_len: vec![(0, 4), (1, 3), (2, 4), (3, 4)],
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 2, 3]), (2, vec![1, 1, 2, 0])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
                // leaf 1 skips column 2.
                PairwiseData { lo: 1, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 3]] },
                PairwiseData { lo: 2, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
            ],
        })
    }

    fn dna() -> (Vec<f64>, Vec<f64>) {
        let pi = vec![0.4, 0.3, 0.2, 0.1];
        let exch = vec![1.0, 2.6, 0.8, 1.3, 0.9, 1.7];
        (crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true), pi)
    }

    /// **The density companion scores the SAMPLER'S OWN DRAW as its exact per-column posterior mass
    /// — the inverse identity that makes the MH ratio correct.**
    ///
    /// ★ The reference is assembled INDEPENDENTLY: for each column, the posterior over the single
    /// internal node's state is `P(r_I | data) ∝ π(r_I)·Π_leaves P(r_I → r_leaf)`, normalised over
    /// the four states.  ⛔ That is a closed form on this fixture BECAUSE the tree is a star with
    /// one internal node — the whole point of choosing it — so the reference shares no bookkeeping
    /// with the production peel.
    #[test]
    fn the_density_companion_scores_the_samplers_own_draw_exactly() {
        let h = fixture();
        let (q, pi) = dna();
        let a = pi.len();
        let table = ObsTable::default();
        let rev = crate::numerics::matexp::ReversibleExp::new(&nalgebra::DMatrix::from_row_slice(a, a, &q), &pi);
        // Per-branch log P(parent → child) at this fixture's three branch lengths.
        let lp: Vec<Vec<f64>> = [0.3f64, 0.55, 0.8]
            .iter()
            .map(|&t| {
                let m = rev.log_exp_at(t);
                (0..a).flat_map(|i| (0..a).map(move |j| (i, j))).map(|(i, j)| m[(i, j)]).collect()
            })
            .collect();

        let mut rng = MersenneTwister::new(4242);
        let mut checked = 0usize;
        let mut saw_absent = false;
        for _ in 0..40 {
            let anc = sample_ancestral_sequences(&h, &q, &pi, &table, &mut rng);
            let got = log_ancestral_sequences_prob(&h, &anc, &q, &pi, &table);
            assert!(got.is_finite(), "the companion scored the sampler's own draw as {got}");

            // Independent reference: Σ_col log P(drawn state | that column's leaves).
            let seq = anc.get(&3u32).expect("the internal node has no sampled sequence");
            assert_eq!(seq.len(), 4, "the internal sequence has {} residues, expected 4", seq.len());
            let mut want = 0.0f64;
            for col in 0..4usize {
                // Which leaves are PRESENT in this column, and at which residue.
                let leaves: Vec<(usize, usize)> = [(0usize, 0usize), (1, 1), (2, 2)]
                    .iter()
                    .filter_map(|&(leaf, bi)| {
                        let pos = match (leaf, col) {
                            (1, 2) => return None, // the gap
                            (1, 3) => Some(2usize),
                            _ => Some(col),
                        }?;
                        let r = h.seqs[&(leaf as u32)][pos] as usize;
                        Some((bi, r))
                    })
                    .collect();
                if leaves.len() < 3 {
                    saw_absent = true;
                }
                let terms: Vec<f64> = (0..a)
                    .map(|s| pi[s].ln() + leaves.iter().map(|&(bi, r)| lp[bi][s * a + r]).sum::<f64>())
                    .collect();
                let z = crate::numerics::math::log_sum_exp(&terms);
                want += terms[seq[col] as usize] - z;
            }
            assert!(
                (got - want).abs() < 1e-9,
                "the companion scored {got}; the exact per-column posterior mass of that draw is {want}"
            );
            checked += 1;
        }
        assert_eq!(checked, 40);
        assert!(saw_absent, "the fixture never exercised a column with an ABSENT leaf");
    }

    /// **The SAMPLER draws from the exact per-column posterior — the half the inverse identity
    /// CANNOT see.**
    ///
    /// ⛔⛔ MEASURED, and it is why this test exists: making the sampler IGNORE THE LEAF EVIDENCE
    /// entirely (an empty residue list into `column_log_profile_into`) leaves BOTH the identity and
    /// the normalisation test GREEN.  The identity compares the density against the exact posterior
    /// mass OF THE DRAWN CONFIGURATION, so it holds for ANY draw — including a uniform one.  ⇒ the
    /// identity tests the DENSITY; only an empirical-frequency check tests the SAMPLER.
    ///
    /// ⚠ The tolerance is DERIVED, not fitted: the per-column state count is multinomial, so a cell
    /// with true probability `p` has s.e. `√(p(1−p)/N)`, and the bound is 5 s.e. with a Bonferroni
    /// widening to 6 for the 16 cells tested.  At N = 20 000 that is a few parts in a thousand.
    #[test]
    fn the_sampler_draws_from_the_exact_per_column_posterior() {
        let h = fixture();
        let (q, pi) = dna();
        let a = pi.len();
        let table = ObsTable::default();
        let rev = crate::numerics::matexp::ReversibleExp::new(&nalgebra::DMatrix::from_row_slice(a, a, &q), &pi);
        let lp: Vec<Vec<f64>> = [0.3f64, 0.55, 0.8]
            .iter()
            .map(|&t| {
                let m = rev.log_exp_at(t);
                (0..a).flat_map(|i| (0..a).map(move |j| (i, j))).map(|(i, j)| m[(i, j)]).collect()
            })
            .collect();

        // The exact per-column posterior over the internal node's state.
        let exact: Vec<Vec<f64>> = (0..4usize)
            .map(|col| {
                let leaves: Vec<(usize, usize)> = [(0usize, 0usize), (1, 1), (2, 2)]
                    .iter()
                    .filter_map(|&(leaf, bi)| {
                        let pos = match (leaf, col) {
                            (1, 2) => return None,
                            (1, 3) => Some(2usize),
                            _ => Some(col),
                        }?;
                        Some((bi, h.seqs[&(leaf as u32)][pos] as usize))
                    })
                    .collect();
                let terms: Vec<f64> = (0..a)
                    .map(|st| pi[st].ln() + leaves.iter().map(|&(bi, r)| lp[bi][st * a + r]).sum::<f64>())
                    .collect();
                let z = crate::numerics::math::log_sum_exp(&terms);
                terms.iter().map(|t| (t - z).exp()).collect()
            })
            .collect();

        // ⛔ NON-VACUITY: the posterior must be FAR from uniform, or a uniform sampler passes.
        let flattest = exact
            .iter()
            .map(|c| c.iter().cloned().fold(f64::NEG_INFINITY, f64::max))
            .fold(f64::INFINITY, f64::min);
        assert!(flattest > 0.45, "the flattest column's modal mass is {flattest} — too close to uniform");

        let n = 20_000usize;
        let mut counts = vec![vec![0usize; a]; 4];
        let mut rng = MersenneTwister::new(99);
        for _ in 0..n {
            let anc = sample_ancestral_sequences(&h, &q, &pi, &table, &mut rng);
            let seq = &anc[&3u32];
            for (col, &r) in seq.iter().enumerate() {
                counts[col][r as usize] += 1;
            }
        }
        for col in 0..4usize {
            for st in 0..a {
                let p = exact[col][st];
                let emp = counts[col][st] as f64 / n as f64;
                let se = (p * (1.0 - p) / n as f64).sqrt().max(1.0 / n as f64);
                assert!(
                    (emp - p).abs() < 6.0 * se,
                    "column {col} state {st}: empirical {emp} vs exact {p} ({:.1} s.e.)",
                    (emp - p).abs() / se
                );
            }
        }
    }

    /// **The companion is a PROPER log-probability: it is ≤ 0, and the per-column masses it scores
    /// SUM TO ONE over the state space.**
    ///
    /// ⛔ Separate from the identity above, which compares two assemblies and would survive both
    /// being un-normalised by the same factor.  ⚠ Exhaustive over all `4^4 = 256` internal
    /// sequences, so this is a NORMALISATION check, not a sample.
    #[test]
    fn the_companion_is_a_normalised_distribution_over_internal_sequences() {
        let h = fixture();
        let (q, pi) = dna();
        let table = ObsTable::default();
        let mut mass = 0.0f64;
        let mut worst = f64::NEG_INFINITY;
        for code in 0..256u32 {
            let seq: Vec<u32> = (0..4).map(|k| (code >> (2 * k)) & 3).collect();
            let mut anc: FxHashMap<Node, Vec<u32>> = FxHashMap::default();
            anc.insert(3u32, seq);
            let lp = log_ancestral_sequences_prob(&h, &anc, &q, &pi, &table);
            assert!(lp <= 1e-12, "a log-probability of {lp} is positive");
            worst = worst.max(lp);
            mass += lp.exp();
        }
        assert!((mass - 1.0).abs() < 1e-9, "the 256 internal sequences carry mass {mass}, not 1");
        // ⛔ NON-VACUITY: the distribution must not be degenerate — the best configuration must be
        //    well short of certainty, or "sums to 1" is a statement about a point mass.
        assert!(worst < -0.05, "the modal configuration already carries mass {}", worst.exp());
    }

    /// **The sampler returns ONLY internal nodes — the observed leaves are never re-drawn.**
    ///
    /// ★ The TS assertion is "observed leaves are sampled at their pinned residue"; the port is the
    /// STRONGER structural property, because a leaf that is not in the returned map cannot be
    /// perturbed at all.  ⚠ Stated as the stronger form rather than translated, so a reader does
    /// not look for a pinned-residue check that would be vacuous here.
    #[test]
    fn the_sampler_returns_only_internal_nodes() {
        let h = fixture();
        let (q, pi) = dna();
        let mut rng = MersenneTwister::new(7);
        let anc = sample_ancestral_sequences(&h, &q, &pi, &ObsTable::default(), &mut rng);
        assert!(!anc.is_empty(), "the sampler returned nothing");
        for (&n, seq) in anc.iter() {
            assert!(!h.seqs.contains_key(&n), "node {n} is OBSERVED but was re-sampled");
            assert!(degree(n, &h.tree) >= 2, "node {n} has degree {}", degree(n, &h.tree));
            assert!(seq.iter().all(|&r| (r as usize) < pi.len()), "a sampled residue is out of alphabet");
        }
        // ⛔ NON-VACUITY: the fixture must HAVE observed leaves, or "none were re-sampled" is empty.
        assert_eq!(h.seqs.len(), 3, "the fixture has {} observed nodes", h.seqs.len());
    }
}

// ★ The CHECKPOINT pair for this file's residents, generated from ONE field list each so the
// capture and the restore cannot disagree about which groups travel.  See
// `engine::checkpoint` for the rule and `engine::residents` for the census that checks it.
crate::impl_resident_state!(SummedOutResident, sampled);

/// Reference-free pins on the UNIFORM alignment auxiliary (`--align-aux uniform`).
///
/// ★ These need NO TypeScript: the uniform auxiliary's defining property is that it is a proper
/// probability distribution over monotone match sets, which is checkable by brute force against
/// the combinatorics alone.  So unlike a cross-tier byte comparison, they survive the retirement.
#[cfg(test)]
mod uniform_aux_tests {
    use super::*;

    fn n_choose_k(n: u64, k: u64) -> f64 {
        if k > n { return 0.0; }
        let mut r = 1.0f64;
        for i in 0..k { r = r * ((n - i) as f64) / ((i + 1) as f64); }
        r
    }

    /// ★★ THE DEFINING PROPERTY: `Σ_a q(a) = 1` over every monotone match set.  There are
    /// `C(Lx,m)·C(Ly,m)` alignments at match count `m`, and the closed form weights each by the
    /// reciprocal of that and by `1/(min(Lx,Ly)+1)` — so the sum telescopes to 1 for EVERY pair of
    /// lengths.  Checked here against `C(n,k)` computed independently of the `log_gamma` route the
    /// production function takes, so a defect in `log_binom` cannot hide behind a matching error.
    #[test]
    fn the_uniform_auxiliary_is_a_normalised_distribution_over_match_sets() {
        for (lx, ly) in [(3usize, 4usize), (5, 5), (1, 7), (0, 3), (6, 2), (0, 0), (9, 9)] {
            let mut total = 0.0;
            for m in 0..=lx.min(ly) {
                let q = log_uniform_matches_aux(lx, ly, m);
                assert!(q.is_finite(), "q must be finite at m={m} (Lx={lx}, Ly={ly})");
                total += n_choose_k(lx as u64, m as u64) * n_choose_k(ly as u64, m as u64) * q.exp();
            }
            assert!(
                (total - 1.0).abs() < 1e-12,
                "the uniform auxiliary must normalise to 1 over monotone match sets, but \
                 Lx={lx} Ly={ly} sums to {total}",
            );
        }
    }

    /// ⚠ Out of support is `−∞`, NOT a panic and NOT a finite number: more matches than the shorter
    /// sequence has residues is an alignment that does not exist, and a FINITE value there would
    /// put mass on it.
    #[test]
    fn more_matches_than_the_shorter_sequence_is_impossible() {
        assert_eq!(log_uniform_matches_aux(3, 4, 4), f64::NEG_INFINITY);
        assert_eq!(log_uniform_matches_aux(0, 5, 1), f64::NEG_INFINITY);
        assert!(log_uniform_matches_aux(3, 4, 3).is_finite());
    }

    /// ★ The all-gap alignment (`m = 0`) carries `1/(min+1)`, since `C(n,0) = 1` — the one value of
    /// the closed form readable without any combinatorics, so it pins the `−log(min+1)` prefactor
    /// independently of the binomials.
    ///
    /// ⛔⛔ BUT NOT TO THE BIT, and the reason is a property this estate has already measured and
    /// recorded: **`log_gamma(1)` is NOT exactly 0** in the Lanczos form — it is exactly
    /// `−2⁻⁵⁰ = −8.881784197001252e-16` (the W12-108 cap-2-CRP finding, where the reference's own
    /// *"(bit-identical)"* parenthetical was false for precisely this reason).  `log_binom(n, 0)` is
    /// `lgamma(n+1) − lgamma(1) − lgamma(n+1)`, so it carries `−lgamma(1)` rather than a clean zero,
    /// and TWO of them enter here.  ⚠ The residual is NOT a fixed `2·2⁻⁵⁰` across lengths: for a
    /// large `n` the subtraction `lgamma(n+1) − lgamma(1)` rounds back to `lgamma(n+1)` and the term
    /// vanishes, so the offset is length-dependent — which is why this asserts a BOUND and the exact
    /// value is pinned on `log_gamma(1)` itself, below, where it is a property of one function.
    #[test]
    fn the_match_free_alignment_carries_the_bare_prefactor() {
        for (lx, ly) in [(3usize, 4usize), (7, 2), (0, 0), (1, 9)] {
            let expect = -((lx.min(ly) as f64 + 1.0).dln());
            let got = log_uniform_matches_aux(lx, ly, 0);
            // 4·2⁻⁵⁰ ≈ 3.6e-15 — room for both `log_binom(·,0)` residuals and the `dln` ULP, and
            // far below anything that could move a chain.
            assert!(
                (got - expect).abs() < 4.0 * 2f64.powi(-50),
                "m=0 must be the bare prefactor up to the log_gamma(1) residual: \
                 Lx={lx} Ly={ly} got {got}, bare {expect}, diff {}",
                got - expect,
            );
        }
    }

    /// ⚠ THE RESIDUAL ITSELF, pinned where it belongs — on `log_gamma(1)`, exactly.  It is an exact
    /// power of two, so this is a BIT assertion, not a tolerance.  If someone "fixes" the Lanczos
    /// evaluation to return a clean zero there, this fails and the fix becomes a deliberate
    /// re-baseline of every `log_binom` consumer rather than a silent one.
    #[test]
    fn log_gamma_of_one_is_minus_two_to_the_minus_fifty_not_zero() {
        assert_eq!(
            crate::numerics::gamma::log_gamma(1.0).to_bits(),
            (-(2f64.powi(-50))).to_bits(),
            "log_gamma(1) = {} (expected exactly −2⁻⁵⁰)",
            crate::numerics::gamma::log_gamma(1.0),
        );
    }

    /// ⚠ SYMMETRY: the auxiliary depends on the two sequences only through their lengths, and
    /// symmetrically — so it cannot depend on which endpoint of a branch is called the ancestor.
    /// That is what makes it safe to sum over CANONICAL (lo,hi) branch keys.
    #[test]
    fn the_auxiliary_is_symmetric_in_the_two_lengths() {
        for (lx, ly, m) in [(3usize, 7usize, 2usize), (5, 2, 1), (4, 4, 4), (6, 1, 0)] {
            assert_eq!(
                log_uniform_matches_aux(lx, ly, m).to_bits(),
                log_uniform_matches_aux(ly, lx, m).to_bits(),
                "Lx/Ly swap must be BITWISE identical (Lx={lx} Ly={ly} m={m})",
            );
        }
    }
}
