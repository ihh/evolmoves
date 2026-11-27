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

/// `Σ_branch [logPairAlignProb(a,x,y,t) − pairForward(x,y,t)]` in CANONICAL sorted-BranchKey order
/// (== TS `tkf92AlignmentAuxTotal` + the ledger-repro canonical-sort fix applied on BOTH tiers).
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
pub(crate) fn summed_out_ell_history_split(
    full: &History,
    model: u8,
    seq_q: &[f64],
    seq_pi: &[f64],
    q: &[f64],
    pi: &[f64],
    lambda: f64,
    mu: f64,
    r: f64,
) -> f64 {
    let seq_ll = if model == 0 {
        summed_out_fixed_seq_logl(full, &SummedOutFixedPairHmm::new(seq_pi))
    } else {
        summed_out_tkf92_seq_logl(full, seq_q, seq_pi, lambda, mu, r)
    };
    seq_ll + summed_out_aux_total(full, q, pi, lambda, mu, r)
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
    summed_out_ell_history_split(
        &with_summed_out_seqs(h, anc), so.model, &so.seq_q, &so.seq_pi, q, pi, lambda, mu, r,
    )
}

/// CO-3 summed-out-MSA resident (`ts/ancestral-target.ts withAncestralSeqs`): owns the ancestral-sequence
/// slot `anc` (NodeSeqMap) + the P_seq `model` selector (0 = fixed-pairhmm, 1 = tkf92-identity).  Like MixDom
/// it OWNS BOTH likelihood factors — the chain TARGET is `ell(h, anc)` (NOT base TKF92), carried in `cur_ll`;
/// the base q/pi/λ/μ/r come from `EngineState`.  Topology + indel_off/mixfrag + a non-trivial sub.mix are
/// refused (the reconcile is align-only, single-class; deferred-by-name).  The op weight rides the EXISTING
/// `x5.w_resample_ancestral` channel (the MH variant of op-108).
pub struct SummedOutResident {
    pub model: u8,
    pub anc: FxHashMap<Node, Vec<u32>>,
    /// ★ **The FROZEN substitution parameters the P_seq half is evaluated at — NOT the live resident
    /// ones.**  Captured once at construction from the base model, because that is what the reference
    /// does: `ts/run-analysis.ts:578` builds the term as
    /// `fixedPairHMMAncestralTarget(params, params.sub.getEqmProbs(), …)` and
    /// `ts/summed-out-examples.ts:140` then does `const hmm = makeFixedPairHMM(pi, …)` ONCE, so
    /// `seqLogLik` closes over a pair HMM built from the BASE equilibrium.  The `tkf92-identity` model
    /// freezes the same way (`tkf92IdentitySeqLogLik` builds one `AlignmentAuxiliaryForwardCache(params)`
    /// "at the fixed `params.sub`").
    ///
    /// ⛔ **W6.A-2 — this is the byte-31 divergence.**  `summed_out_ell` used the LIVE `q`/`pi` for BOTH
    /// halves, so a GTR frequency move moved the native's P_seq and not the reference's.  ✔ MEASURED: with
    /// no substitution sampler the two agree (q/pi never move — which is why `--summed-out-msa` ALONE was
    /// always byte-identical), and under `--gtr` they diverge from the first accepted freq move.
    ///
    /// ★ Only the P_seq half freezes.  `logServiceA` takes the LIVE params in the reference too
    /// (`ts/ancestral-target.ts:147` — `opts.seqLogLik(full) + logServiceA(full, p, …)` with
    /// `p = liveParams ?? params`), so `summed_out_aux_total` must keep reading the resident `q`/`pi`.
    /// Freezing both halves would make the GTR move a no-op on the target, which is NOT what the
    /// reference does.
    pub seq_q: Vec<f64>,
    pub seq_pi: Vec<f64>,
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
