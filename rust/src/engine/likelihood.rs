//! The substitution likelihood: Felsenstein params (single-class + rate/profile mixtures), `engine_log_sub`, the Holmes-Rubin E-step, `log_sub_history`.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// Port of `ts/tree.ts` `SubtreeRoot`: BFS down from `root`, the FIRST column-present
/// node reached — the read-out node for the column's induced subtree (reversible-Q
/// root-independence holds within it).  `present` is the column's node set.
pub(crate) fn subtree_root(present: &FxHashSet<Node>, root: Node, dir: &Directed) -> Node {
    let mut q = VecDeque::new();
    q.push_back(root);
    let mut visited: FxHashSet<Node> = FxHashSet::default();
    visited.insert(root);
    while let Some(n) = q.pop_front() {
        if present.contains(&n) {
            return n;
        }
        if let Some(kids) = dir.children.get(&n) {
            for &c in kids {
                if visited.insert(c) {
                    q.push_back(c);
                }
            }
        }
    }
    root // unreachable for a valid (connected) column; matches "no node reachable" guard shape
}

/// Cluster F — the per-column peel INPUTS, extracted from the ~16 verbatim copies of this prefix.
///
/// Every probspace per-column peel in the engine opens with the identical four statements: the column's
/// `present` node set, its `column_nodes` vector, its `leaf_residues` (the observed symbol at each
/// column-present node that actually carries a pinned sequence), and the column's `subtree_root`.  This
/// returns exactly those, STATEMENT FOR STATEMENT, so each caller keeps its own accumulation.
///
/// ⚠ SCOPE NOTE (a deliberate deviation from the batch plan, which specified
/// `fold_columns(…, f: fn(&Column)->…) -> f64`).  The call sites do NOT share an accumulation shape: some
/// `total += v`, some `p_smarg.push(v)`, and `tkfdp.rs` both stores `p_smarg[ci] = v` AND sums into
/// `f_sub` AND pushes a `column_coords_key`.  A `-> f64` fold cannot express the latter without
/// RE-ASSOCIATING the sum (`Σ` of a returned-per-column vector vs the live `f_sub += v` interleaving),
/// which is precisely the non-associativity this batch must not touch.  So the extraction is the uniform
/// PREFIX, which is provably byte-neutral and needs no function pointer at all (hence no closure question).
///
/// `present` is returned too: `subtree_root` is computed here, but two callers also want the set.
/// Generic over [`HistoryRead`] because the copies were split between `&History` (`h.seqs.get(&n)`) and
/// `impl HistoryRead` (`h.seq(n)`) — identical semantics, since `History::seq` IS
/// `self.seqs.get(&node).map(Vec::as_slice)`.
#[inline]
pub(crate) fn column_peel_inputs(
    h: &(impl HistoryRead + ?Sized), col: &[(Node, usize)], root: Node, dir: &Directed,
) -> (Vec<Node>, Vec<(Node, u8)>, Node) {
    let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
    let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
    let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
    for &(n, pos) in col {
        if let Some(seq) = h.seq(n) {
            if pos < seq.len() {
                leaf_residues.push((n, seq[pos] as u8));
            }
        }
    }
    let sroot = subtree_root(&present, root, dir);
    (column_nodes, leaf_residues, sroot)
}

/// The substitution half of the target log-likelihood — the Rust port of
/// `ts/mcmc.ts` `computeLogSub` for a single-class REVERSIBLE `Q` (row-major
/// `q_row_major`, equilibrium `pi`).  `BuildMSA`, then per column the rescaled
/// probability-space Felsenstein at the column's subtree root, summed.  Matches
/// `computeLogSub` to ~1e-9 (probspace machine precision + summation-order ULP).
pub fn engine_log_sub(d: &HistoryData, q_row_major: &[f64], pi: &[f64], table: &ObsTable) -> f64 {
    log_sub_history(&History::from_data(d), q_row_major, pi, table)
}

/// The CSR observed→augmented expansion table (§27 IUPAC): `flat[offsets[o]..offsets[o+1]]` is the set
/// of augmented (C·A) states an observed symbol `o` lights up.  Built HOST-side by TS `buildObservationMap`
/// (`ts/wasm/felsenstein-wasm.ts obsExpansionTableCSR`) — the SINGLE source of truth shared by all tiers —
/// and threaded in verbatim; the engine NEVER reconstructs it (that would need alphabet info + risk
/// divergence).  EMPTY ⇒ the legacy `obs + c·bs` block-replication fallback (bit-identical for canonical
/// residues, where table == legacy).  NOT `Copy` (held separately from `SubModel`).
#[derive(Clone, Default)]
pub struct ObsTable {
    pub offsets: Vec<u32>,
    pub flat: Vec<u32>,
}

/// Cluster D — the TARGET/weight observation table, as a distinct TYPE.
///
/// For a RASER / RASER-per-site chain the resident generator is the COMPOUND (rate-class × residue) m·A
/// matrix, and this table is the m·A leaf-broadcast CSR.  Every WEIGHT / TARGET peel
/// (`log_sub_history_mix`, `log_lh_prime`, `log_lh_history`, `engine_likelihood`) must use it.
#[derive(Clone, Copy)]
pub(crate) struct TargetTable<'a>(pub(crate) &'a ObsTable);

/// Cluster D — the PROPOSAL-emission observation table, as a distinct TYPE.
///
/// The align/realign PROPOSAL peels over the BASE generator (`scorer_q`/`scorer_pi`, base-A) — TS's
/// `params.sub` — so it must use the BASE-A table.  Feeding the m·A [`TargetTable`] here is the documented
/// silent bug this newtype exists to prevent: RASER's `light_up` would then write OUT OF BOUNDS augmented
/// states `{k·A+x}` into a base-A-sized CLV.
#[derive(Clone, Copy)]
pub(crate) struct ProposalTable<'a>(pub(crate) &'a ObsTable);

/// Cluster D — the TARGET + PROPOSAL observation tables as ONE value.
///
/// This replaces the former pair of ADJACENT, MUTUALLY ASSIGNABLE `&ObsTable` parameters on
/// `prune_graft_align_forward` (and the `obs_table`/`table` + `scorer_table`/`prop_table` naming tangle
/// that pair created).  Because [`TargetTable`] and [`ProposalTable`] are distinct types, passing the same
/// table twice is no longer merely a convention to remember — it has to be SPELLED, which is what turned
/// the three `prune_graft_align_forward(…, table, table, /*deferred for RASER*/…)` excuse sites into
/// compile errors that had to be resolved rather than commented.
#[derive(Clone, Copy)]
pub(crate) struct PeelTables<'a> {
    pub(crate) target: TargetTable<'a>,
    pub(crate) proposal: ProposalTable<'a>,
}

impl<'a> PeelTables<'a> {
    /// The general pair: an m·A target + a base-A proposal (they coincide for every non-RASER chain).
    #[inline]
    pub(crate) fn new(target: &'a ObsTable, proposal: &'a ObsTable) -> Self {
        PeelTables { target: TargetTable(target), proposal: ProposalTable(proposal) }
    }
    /// ONE table serving both roles — valid only where no m·A compound shadow exists (every chain whose
    /// resident generator IS the base generator).  Spelling it this way makes the claim explicit at the
    /// call site instead of hiding it in a repeated positional argument.
    #[inline]
    pub(crate) fn same(t: &'a ObsTable) -> Self {
        PeelTables::new(t, t)
    }
    #[inline]
    pub(crate) fn target(&self) -> &'a ObsTable {
        self.target.0
    }
    #[inline]
    pub(crate) fn proposal(&self) -> &'a ObsTable {
        self.proposal.0
    }
}

/// Light up the augmented CLV states an observed symbol maps to — matching the kernel's `use_table`
/// branch (`felsenstein.rs` / `felsenstein_probspace.rs`) EXACTLY.  `aug_dim` = full CLV dim (C·A),
/// `bs` = per-class block size (A).  With a non-empty table + in-range `obs`, iterates the CSR set;
/// else the legacy `c·bs + obs` replication over the `aug_dim/bs` blocks.  `set1(aug)` marks state `aug`.
#[inline]
pub(crate) fn light_up(obs: u8, aug_dim: usize, bs: usize, table: &ObsTable, mut set1: impl FnMut(usize)) {
    let o = obs as usize;
    if !table.offsets.is_empty() && o + 1 < table.offsets.len() {
        let (s, e) = (table.offsets[o] as usize, table.offsets[o + 1] as usize);
        for &aug in &table.flat[s..e] {
            set1(aug as usize);
        }
    } else {
        let n_blocks = if bs == 0 { 1 } else { aug_dim / bs };
        for c in 0..n_blocks {
            set1(c * bs + o);
        }
    }
}

/// Cluster C — ONE augmented-alphabet block, as pure data.
///
/// The engine had THREE near-identical `FelsensteinParams` builders (single-class, rate-mixture,
/// profile-mixture) differing only in how each block's `ReversibleExp` and root prior are obtained.  This
/// enum is that difference, so the three collapse onto one builder keyed by the tag.
///
/// ⛔ `Base` and `Scaled(1.0)` are NOT interchangeable, and this is load-bearing for byte-identity.
/// `Base` hands the caller's `Q` to `ReversibleExp` UNTOUCHED — including its DIAGONAL as loaded.
/// `Scaled(s)` RECOMPUTES the diagonal as `−Σ_{j≠i} s·Q_ij` (j ascending, == TS `setNegativeDiagonal`),
/// which for `s == 1.0` need not reproduce the loaded diagonal bit-for-bit.  So the single-class path MUST
/// route to `[(Base, 1.0)]`; collapsing `Base` into `Scaled(1.0)` would be a re-baseline, not a refactor.
#[derive(Clone, Copy)]
pub(crate) enum PeelBlock {
    /// The base `Q` passed through AS-IS (diagonal untouched) — the single-class path.
    Base,
    /// The base `Q` with off-diagonals ×s and the diagonal recomputed — one +Γ/+I rate class.
    Scaled(f64),
    /// A zero generator ⇒ `exp(0·t) = I` ⇒ identity log-transition (the +I invariable class).  Never fed
    /// through `ReversibleExp` (the zero-matrix eigensolve is degenerate).
    Invariant,
    /// The class's OWN generator + OWN stationary (`class_q[class]`, `class_pi[class]`) — one
    /// profile-mixture / C-mixture / CAT-GTR class.
    OwnQ { class: usize },
}

/// Cluster C — the full recipe for an augmented (C·A) Felsenstein peel: the per-block kinds + weights,
/// plus the two generator sources the blocks draw on.  `blocks` ORDER is load-bearing for byte-identity
/// (TS `tkf92ParamsFromState`: invariant FIRST, then the gamma/base blocks).
pub(crate) struct PeelSpec<'a> {
    pub(crate) blocks: Vec<(PeelBlock, f64)>,
    pub(crate) base_q: &'a [f64],
    pub(crate) base_pi: &'a [f64],
    pub(crate) class_q: &'a [Vec<f64>],
    pub(crate) class_pi: &'a [Vec<f64>],
}

const NO_CLASSES: &[Vec<f64>] = &[];

impl<'a> PeelSpec<'a> {
    /// The single-class spec — ONE [`PeelBlock::Base`] block at weight 1.  `(1.0 * π_i)` is exactly `π_i`
    /// in IEEE, so `log_pi` is bit-identical to the old `pi.iter().map(ln)`.
    pub(crate) fn single(q: &'a [f64], pi: &'a [f64]) -> Self {
        PeelSpec { blocks: vec![(PeelBlock::Base, 1.0)], base_q: q, base_pi: pi, class_q: NO_CLASSES, class_pi: NO_CLASSES }
    }
    /// The rate-mixture spec (+Γ / +I / +I+Γ) from the `MixtureBlock` list, in order.
    pub(crate) fn rate_mixture(q: &'a [f64], pi: &'a [f64], blocks: &[MixtureBlock]) -> Self {
        let b = blocks
            .iter()
            .map(|m| {
                let k = match m.kind {
                    RateBlockKind::Invariant => PeelBlock::Invariant,
                    RateBlockKind::Scaled(s) => PeelBlock::Scaled(s),
                };
                (k, m.weight)
            })
            .collect();
        PeelSpec { blocks: b, base_q: q, base_pi: pi, class_q: NO_CLASSES, class_pi: NO_CLASSES }
    }
    /// The profile-mixture spec (C-mixture / LG+C / CAT-GTR): one [`PeelBlock::OwnQ`] per class.
    pub(crate) fn profile_mixture(class_q: &'a [Vec<f64>], class_pi: &'a [Vec<f64>], weights: &[f64]) -> Self {
        let b = weights.iter().enumerate().map(|(c, &w)| (PeelBlock::OwnQ { class: c }, w)).collect();
        PeelSpec { blocks: b, base_q: &[], base_pi: &[], class_q, class_pi }
    }
    /// The equilibrium a block's root prior + `ReversibleExp` are taken against.
    #[inline]
    pub(crate) fn block_pi(&self, blk: &PeelBlock) -> &[f64] {
        match blk {
            PeelBlock::OwnQ { class } => &self.class_pi[*class],
            _ => self.base_pi,
        }
    }
    /// The per-block `ReversibleExp` (`None` for [`PeelBlock::Invariant`]).
    pub(crate) fn block_rev(&self, blk: &PeelBlock, a: usize) -> Option<ReversibleExp> {
        match *blk {
            // ⛔ AS-IS: the loaded diagonal, NOT a recomputed one (see [`PeelBlock`]).
            PeelBlock::Base => Some(reversible_exp_cached(self.base_q, a, self.base_pi)),
            PeelBlock::Invariant => None,
            PeelBlock::Scaled(s) => {
                let mut scaled = vec![0.0f64; a * a];
                for i in 0..a {
                    let mut diag = 0.0f64;
                    for jj in 0..a {
                        if i != jj {
                            let v = self.base_q[i * a + jj] * s;
                            scaled[i * a + jj] = v;
                            diag -= v; // −Σ_{j≠i} s·Q_ij, j ascending (== TS setNegativeDiagonal)
                        }
                    }
                    scaled[i * a + i] = diag;
                }
                Some(reversible_exp_cached(&scaled, a, self.base_pi))
            }
            PeelBlock::OwnQ { class } => {
                Some(reversible_exp_cached(&self.class_q[class], a, &self.class_pi[class]))
            }
        }
    }
}

/// Cluster C — THE augmented-alphabet `FelsensteinParams` builder, keyed by [`PeelSpec`].
///
/// Replaces the three near-identical builders (`build_felsenstein_params`,
/// `..._mixture`, `..._profile_mixture`) which shared the same 7-step skeleton and the same 10-field
/// `FelsensteinParams` literal.  Those three remain as thin wrappers, so every call site is untouched.
///
/// `log_pi[c·A+i] = ln(w_c · π^(block c)_i)` — the PRODUCT then ln, matching TS
/// `BlockyRateMatrix.eqmProbs[c·A+i] = weights[c]·blockEqm_c[i]` then `logPi = eqmProbs.map(ln)`.  NOT
/// `ln(w_c) + ln(π_i)`: that differs by a ULP (the +Γ DNA-4 divergence).
pub(crate) fn build_felsenstein_params_spec(
    h: &(impl HistoryRead + ?Sized), root: Node, spec: &PeelSpec, a: usize, table: &ObsTable,
) -> (FelsensteinParams, ProbspaceBranchMatrices) {
    // Each block's generator must be REVERSIBLE w.r.t. the stationary it is paired with (`ReversibleExp`
    // symmetrises via π and assumes detailed balance).  `Scaled` inherits reversibility from the base;
    // `build_gtr_q(ρ, π_c)` guarantees it per class.  A genuinely non-reversible Q would be silently
    // force-symmetrised, so this dev backstop is an inert CORRECT guard (never fires on a reachable
    // model) — see §27 / rust-port.md §15.
    debug_assert!(
        {
            let mut ok = true;
            for (blk, _) in &spec.blocks {
                if matches!(blk, PeelBlock::Invariant) {
                    continue;
                }
                let (bq, bpi): (&[f64], &[f64]) = match blk {
                    PeelBlock::OwnQ { class } => (&spec.class_q[*class], &spec.class_pi[*class]),
                    _ => (spec.base_q, spec.base_pi),
                };
                for i in 0..a {
                    for j in 0..a {
                        let (lhs, rhs) = (bpi[i] * bq[i * a + j], bpi[j] * bq[j * a + i]);
                        if (lhs - rhs).abs() > 1e-9 * (1.0 + lhs.abs() + rhs.abs()) {
                            ok = false;
                        }
                    }
                }
            }
            ok
        },
        "engine Felsenstein peel requires each block's Q REVERSIBLE w.r.t. its own π (π_i Q_ij = π_j Q_ji); \
         non-reversible generators are out of P2 scope (§27)."
    );
    let c = spec.blocks.len();
    let aug = c * a;
    let tree = h.edges();
    let dir = directed_topology(&tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let n_nodes = (get_tree_nodes(&tree).into_iter().max().unwrap() as usize) + 1;
    let revs: Vec<Option<ReversibleExp>> = spec.blocks.iter().map(|(b, _)| spec.block_rev(b, a)).collect();
    let mut children_of: Vec<Vec<Node>> = vec![Vec::new(); n_nodes];
    for (&p, kids) in &dir.children {
        children_of[p as usize] = kids.clone();
    }
    let mut log_branch: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    for cn in 0..n_nodes {
        if let Some(&p) = dir.parent.get(&(cn as Node)) {
            let bk = make_branch_key(p, cn as Node);
            let len = h.branch_length(bk);
            let mut flat = vec![0.0f64; c * a * a]; // C contiguous a×a blocks (block-packed)
            for (bi, rv) in revs.iter().enumerate() {
                let base = bi * a * a;
                match rv {
                    None => {
                        // invariant: exp(0·t) = I ⇒ 0 on the diagonal, −∞ off.
                        for i in 0..a {
                            for jj in 0..a {
                                flat[base + i * a + jj] = if i == jj { 0.0 } else { NEG_INF };
                            }
                        }
                    }
                    Some(rev) => {
                        let le = rev.log_exp_at(len); // ln(max(exp(Q·t), 0)), dense A×A
                        for i in 0..a {
                            for jj in 0..a {
                                flat[base + i * a + jj] = le[(i, jj)];
                            }
                        }
                    }
                }
            }
            log_branch[cn] = flat;
        }
    }
    let mut log_pi = vec![0.0f64; aug];
    for (bi, (blk, w)) in spec.blocks.iter().enumerate() {
        let bpi = spec.block_pi(blk);
        for i in 0..a {
            log_pi[bi * a + i] = (w * bpi[i]).dln();
        }
    }
    // ── THE (q, pi, table) COHERENCE INVARIANT.  This is the SINGLE chokepoint every Felsenstein-params
    // builder passes through, and it is the one place where `alphabet_size: aug` sits literally next to the
    // copied `table.offsets` / `table.flat` — so it is where the triple can be checked at all.
    //
    // `obs_to_aug_flat` holds AUGMENTED state indices, which the probspace kernel writes straight into a
    // per-leaf CLV slice of width `alphabet_size`
    // (`kernels/felsenstein_probspace.rs`: `scratch.clv[base + aug as usize] = 1.0`).  So an entry ≥ `aug`
    // is an out-of-bounds write into the NEXT leaf's CLV — or a panic deep in the kernel with an index that
    // names neither the model nor the move.  Both known RASER panics were exactly this: a base-A table fed
    // where the m·A compound was resident, or vice versa ("len is 20 but the index is 20" / "len is 140 but
    // the index is 140").  Cluster D's `TargetTable`/`ProposalTable` newtypes stop the two tables being
    // SWAPPED; this stops an INCOHERENT one being built at all, and localises the failure to the builder's
    // caller instead of the kernel.
    //
    // A real `assert!` (not `debug_assert!`): this runs once per params BUILD, never per column, so it is
    // off the hot path — and a guard that is compiled out of release does not protect the shipped binary.
    if !table.offsets.is_empty() {
        // Well-formedness first, so a malformed table reports as malformed rather than as out-of-range.
        assert!(
            *table.offsets.last().unwrap() as usize == table.flat.len()
                && table.offsets.windows(2).all(|w| w[0] <= w[1]),
            "engine Felsenstein params: incoherent observation table — offsets must be non-decreasing and \
             end at flat.len() (offsets.len()={}, last={:?}, flat.len()={})",
            table.offsets.len(),
            table.offsets.last(),
            table.flat.len()
        );
        // ★ PLAN CORRECTION — `max(table.flat) < alphabet_size` is NOT an invariant of this engine, so it
        // cannot be asserted as such.  A shipped, byte-identical config violates it benignly:
        // `--electric-monk --invariable` builds the gaps-as-missing CSR with `C = block_count` from the
        // STRUCTURE flags (`run.rs`: 2 for +I), but `MixtureCfg::is_trivial()` is `p_inv <= 0 && gamma_k <= 1`
        // and `--invariable` SEEDS `p_inv = 0`, so `EngineState::new`'s initial `cur_ll` takes the
        // SINGLE-class peel (`aug = 1·4`) against that 2-block (max state 7) table.  The window is benign —
        // that `cur_ll` is always replaced by `recompute_cur_ll()` right after `sample_initial_pinv` (or the
        // resume restore) — and the trivial collapse is itself a PINNED reduction
        // (`engine_log_sub_invariable(p_inv=0) == engine_log_sub`), so neither side can simply be changed.
        //
        // No predicate over `(table, a, aug)` alone can separate that benign widening from the RASER
        // base-A-vs-m·A WIRING mistake: `m·A` is also a whole-block widening of `A`.  So what is asserted
        // here is the part that IS invariant:
        //  (i) the table addresses a whole number of `a`-wide blocks — i.e. it was built over the SAME base
        //      alphabet as this spec.  A table built over a DIFFERENT base (a 61-codon table against a
        //      20-aa spec, an off-by-one in the CSR build) breaks the modulo.
        //  (ii) the table provides AT LEAST the spec's `c` blocks.  Fewer ⇒ the leaf `light_up` under-lights
        //      the augmented CLV (a silently too-narrow support) — the ProposalTable-into-m·A-spec direction.
        // The remaining direction (table WIDER than the spec) stays unasserted-by-necessity: the leaf fill
        // then writes past the leaf's own slice, which is what produced the confusing deep-kernel
        // "len is 20 but the index is 20" / "len is 140 but the index is 140" RASER panics.  Closing it
        // needs `ObsTable` to carry its own `block_count` (17 construction sites, incl. wasm entries fed
        // from JS arrays that do not know it) plus a coherent fix for the +I p_inv=0 window — DEFERRED-BY-NAME.
        let max_state = table.flat.iter().copied().max().unwrap_or(0) as usize;
        let table_blocks = (max_state + 1).div_ceil(a);
        assert!(
            (max_state + 1) % a == 0 && table_blocks >= c,
            "engine Felsenstein params: observation table is incoherent with the generator — it addresses \
             augmented states 0..={max_state} ({} whole blocks of {a}) but the spec is {c} block(s) × {a} \
             base symbols (={aug} states).  The table must cover a WHOLE number of `a`-wide blocks over the \
             SAME base alphabet, and at least as many blocks as the spec: a different base alphabet breaks \
             the modulo, and too few blocks means the leaf light-up under-lights the augmented CLV (the \
             base-A-table-against-an-m·A-generator mismatch, e.g. a ProposalTable fed where RASER's m·A \
             TargetTable belongs).",
            (max_state + 1) as f64 / a as f64,
        );
    }
    let params = FelsensteinParams {
        alphabet_size: aug,
        block_size: a,
        postorder: post,
        children_of,
        log_branch_matrix_per_child: log_branch,
        log_pi,
        n_nodes,
        obs_to_aug_offsets: table.offsets.clone(),
        obs_to_aug_flat: table.flat.clone(),
    };
    let branch = ProbspaceBranchMatrices::from_params(&params);
    (params, branch)
}

/// Cluster C — the shared per-column peel-and-sum.  The body of `log_sub_history` /
/// `log_sub_history_mixture` / `cmixture_log_sub_h` was the SAME 15-line loop; this is it, once.
pub(crate) fn peel_columns_sum(
    h: &(impl HistoryRead + ?Sized), root: Node, dir: &Directed, msa: &[Vec<(Node, usize)>],
    params: &FelsensteinParams, branch: &ProbspaceBranchMatrices,
) -> f64 {
    let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, params.alphabet_size);
    let mut total = 0.0f64;
    for col in msa {
        let (column_nodes, leaf_residues, sroot) = column_peel_inputs(h, col, root, dir);
        total += column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// Build the single-class `FelsensteinParams` (block_size = A) + its exp'd `ProbspaceBranchMatrices`,
/// for the tree ROOTED
/// AT `root` (directed topology + postorder + per-child `ln(max(exp(Q·t),0))`).  Shared by
/// `log_sub_history` (rooted at the canonical root) and `log_history_root_pswm` (rooted at
/// the profile node), mirroring the TS `precomputeFelsensteinParams(rateMatrix, bl, tree, root)`.
///
/// Cluster C: a thin wrapper over [`build_felsenstein_params_spec`] with the ONE
/// [`PeelBlock::Base`] block (⛔ NOT `Scaled(1.0)` — see [`PeelBlock`]).
pub(crate) fn build_felsenstein_params(
    h: &(impl HistoryRead + ?Sized), root: Node, q_row_major: &[f64], pi: &[f64], table: &ObsTable,
) -> (FelsensteinParams, ProbspaceBranchMatrices) {
    build_felsenstein_params_spec(h, root, &PeelSpec::single(q_row_major, pi), pi.len(), table)
}

/// A rate-mixture block for the augmented-alphabet Felsenstein (+Γ / +I).  One rate class:
/// `Invariant` (a zero generator ⇒ identity transition ⇒ the invariable-sites class) or `Scaled(s)`
/// (the base Q with off-diagonals ×s ⇒ rate s), with mixing weight `weight`.  The augmented alphabet
/// is `C·A` with `log_pi[c·A+i] = ln(weight_c · π_i)` and block-diagonal transitions — the layout
/// `column_log_prob_probspace` already consumes.  Block ORDER is load-bearing for byte-identity (TS
/// tkf92ParamsFromState: invariant FIRST, then the gamma/base blocks).
#[derive(Clone, Copy)]
pub(crate) enum RateBlockKind {
    Invariant,
    Scaled(f64),
}
#[derive(Clone, Copy)]
pub(crate) struct MixtureBlock {
    pub(crate) kind: RateBlockKind,
    pub(crate) weight: f64,
}

/// Mixture variant of [`build_felsenstein_params`]: the C-block augmented (C·A) params from `blocks`
/// (in order).  A `Scaled(s)` block builds `ReversibleExp` on the scaled generator constructed the
/// SAME way as TS `scaleDenseRateMatrix` (off-diagonals ×s, then `setNegativeDiagonal` = `diag_i =
/// −Σ_{j≠i} s·Q_ij`, j ascending — byte-identical to TS, and −(Σ)≡Σ(−) in IEEE), then `log_exp_at(t)`
/// — the P0.3 scale-then-exp discipline (NOT base-Q at length s·t, which forms the eigen-product in a
/// different order ⇒ last-ULP drift).  The `Invariant` block is the identity log-transition (0 on the
/// diagonal, −∞ off) — NOT fed through `ReversibleExp` (the zero-matrix eigensolve is degenerate).
/// `log_pi[c·A+i] = ln(weight_c · π_i)` (the PRODUCT then ln, per TS — see the body).  A single
/// `Scaled(1.0)` block at weight 1 is byte-identical to [`build_felsenstein_params`] (Q·1 ≡ Q, ln(1·π) = ln π).
/// Mixture variant of [`build_felsenstein_params`]: the C-block augmented (C·A) params from `blocks`
/// (in order).  Cluster C: a thin wrapper over [`build_felsenstein_params_spec`] with
/// [`PeelBlock::Scaled`] / [`PeelBlock::Invariant`] blocks.  A `Scaled(s)` block builds `ReversibleExp`
/// on the scaled generator constructed the SAME way as TS `scaleDenseRateMatrix` (off-diagonals ×s, then
/// `setNegativeDiagonal`), then `log_exp_at(t)` — the P0.3 scale-then-exp discipline (NOT base-Q at
/// length s·t, which forms the eigen-product in a different order ⇒ last-ULP drift).
pub(crate) fn build_felsenstein_params_mixture(
    h: &(impl HistoryRead + ?Sized), root: Node, q_row_major: &[f64], pi: &[f64], blocks: &[MixtureBlock], table: &ObsTable,
) -> (FelsensteinParams, ProbspaceBranchMatrices) {
    build_felsenstein_params_spec(h, root, &PeelSpec::rate_mixture(q_row_major, pi, blocks), pi.len(), table)
}

/// The C-block augmented Felsenstein params for a PROFILE mixture (C-mixture / LG+C) — the per-class-
/// GENERATOR sibling of [`build_felsenstein_params_mixture`] (which rate-SCALES one shared base Q).  Each
/// block `c` is its OWN reversible generator `Q_c` (reversible w.r.t. its OWN stationary `π^(c)`), and the
/// root prior is per-class `log_pi[c·A+i] = ln(w_c·π^(c)_i)` — the PRODUCT then ln, matching TS
/// `BlockyRateMatrix.eqmProbs[c·A+i]=weights[c]·blockEqm_c[i]` then `logPi=eqmProbs.map(ln)`.  The blocks are
/// block-diagonal (no cross-class transitions), so `column_log_prob_probspace` gives `Σ_col log Σ_c
/// w_c·f_c(col)` — the marginalised profile mixture — == TS `computeLogSub(BlockyRateMatrix)`.
/// The C-block augmented Felsenstein params for a PROFILE mixture (C-mixture / LG+C) — the per-class-
/// GENERATOR sibling of [`build_felsenstein_params_mixture`] (which rate-SCALES one shared base Q).  Each
/// block `c` is its OWN reversible generator `Q_c` (reversible w.r.t. its OWN stationary `π^(c)`), and the
/// root prior is per-class `log_pi[c·A+i] = ln(w_c·π^(c)_i)`.  The blocks are block-diagonal (no
/// cross-class transitions), so `column_log_prob_probspace` gives `Σ_col log Σ_c w_c·f_c(col)` — the
/// marginalised profile mixture — == TS `computeLogSub(BlockyRateMatrix)`.
///
/// Cluster C: a thin wrapper over [`build_felsenstein_params_spec`] with [`PeelBlock::OwnQ`] blocks.
pub(crate) fn build_felsenstein_params_profile_mixture(
    h: &History, root: Node, class_q: &[Vec<f64>], class_pi: &[Vec<f64>], weights: &[f64], table: &ObsTable,
) -> (FelsensteinParams, ProbspaceBranchMatrices) {
    let a = class_pi[0].len();
    build_felsenstein_params_spec(h, root, &PeelSpec::profile_mixture(class_q, class_pi, weights), a, table)
}

/// `logSub` for a rate-MIXTURE (+Γ / +I) history: the C-block augmented Felsenstein.  Reuses the
/// (already block-aware) `column_log_prob_probspace` per column — the per-class marginalisation is
/// implicit in the block-diagonal peel + the root `Σ_s (w_c·π_i)·clv[s]`.  A single `Scaled(1.0)`
/// block reduces to `log_sub_history`.
pub(crate) fn log_sub_history_mixture(h: &(impl HistoryRead + ?Sized), q_row_major: &[f64], pi: &[f64], blocks: &[MixtureBlock], table: &ObsTable) -> f64 {
    let tree = h.edges();
    if tree.is_empty() {
        return 0.0;
    }
    let a = pi.len();
    let aug = blocks.len() * a;
    let root = canonical_root(&tree);
    let dir = directed_topology(&tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let (params, branch) = build_felsenstein_params_mixture(h, root, q_row_major, pi, blocks, table);
    debug_assert_eq!(params.alphabet_size, aug);
    peel_columns_sum(h, root, &dir, &msa, &params, &branch)
}

/// WASM/test entry: `logSub` under the +I (invariable-sites) mixture at a FIXED `p_inv` — the 2-class
/// mixture `[Invariant(w=p_inv), Scaled(1/(1−p_inv), w=1−p_inv)]` (invariant-first, MrBayes rescale
/// so the mixture-mean rate stays 1).  Parity target: TS `computeLogSub` on the `tkf92ParamsFromState`
/// blocky matrix with `rates.invariantFraction = p_inv`.  `p_inv=0` ⇒ single-class (== engine_log_sub).
pub fn engine_log_sub_invariable(d: &HistoryData, q_row_major: &[f64], pi: &[f64], p_inv: f64, table: &ObsTable) -> f64 {
    let h = History::from_data(d);
    // +I alone == the k=1 gamma case: MixtureCfg::blocks gives [Invariant(p_inv), Scaled(1/(1−p_inv), 1−p_inv)].
    log_sub_history_mix(&h, q_row_major, pi, MixtureCfg { p_inv, gamma_alpha: 0.0, gamma_k: 1, t_sub: 1.0, t_indel: 1.0 }, table)
}

/// WASM/test entry: `logSub` under the discretised-Γ (+Γ) rate mixture — K classes with Yang-median
/// rates `r_k = yang_gamma_rates(K, α)` (mean 1), optionally with a +I invariant class (`p_inv>0`).
/// Blocks (invariant-FIRST if present): `Scaled(r_k · invScale)` at weight `(1−p_inv)/K`, `invScale =
/// 1/(1−p_inv)` (the MrBayes rescale ⇒ mixture-mean rate 1).  `K==1 && p_inv≤0` ⇒ single-class (== the
/// TS `tkf92ParamsFromState` K==1-&&-!pInv bail).  Parity target: TS `computeLogSub` on the +Γ (/+I+G)
/// BlockyRateMatrix from `tkf92ParamsFromState` with `rates.gammaAlpha`/`rates.gammaK`
/// (/`rates.invariantFraction`).
pub fn engine_log_sub_gamma(d: &HistoryData, q_row_major: &[f64], pi: &[f64], alpha: f64, k: usize, p_inv: f64, table: &ObsTable) -> f64 {
    let h = History::from_data(d);
    log_sub_history_mix(&h, q_row_major, pi, MixtureCfg { p_inv, gamma_alpha: alpha, gamma_k: k, t_sub: 1.0, t_indel: 1.0 }, table)
}

// ============================================================================
// Rate-mixture STATE + substitution-parameter MOVE config (P2 1b/2b: +I pInvSlide, +Γ alphaSlide).
// ============================================================================

/// The MUTABLE rate-mixture state read by every move's `logSub`.  `p_inv` (+I invariant fraction; ≤0
/// ⇒ no +I) + `gamma_alpha`/`gamma_k` (discretised-Γ shape + category count; `gamma_k ≤ 1` ⇒ no +Γ).
/// `pInvSlide` mutates `p_inv`, `alphaSlide` mutates `gamma_alpha`; `gamma_k` is fixed for the run.
#[derive(Clone, Copy)]
pub struct MixtureCfg {
    pub p_inv: f64,
    pub gamma_alpha: f64,
    pub gamma_k: usize,
    /// C2a replica MC³ substitution-axis temperature `T_sub`.  `1.0` ⇒ untempered (the single-chain
    /// default; every non-`--replica` run leaves it 1.0 ⇒ byte-identical).  A rung at `T_sub ≠ 1` scales
    /// the substitution emissions (`build_smide_emission_tables`, the proposal Forward) AND the Felsenstein
    /// `logSub` (`SubFactor::Folded`) RESULT-LEVEL by `1/T_sub` — `ts/tkf.ts` TKF92JointPairHMM lines
    /// 1111-1124 + `ts/mcmc.ts` `invT_sub·felsenstein`.  Carried on `MixtureCfg` because `mix` is already
    /// threaded to every substitution build site; NOT part of `is_trivial` (it is orthogonal to the
    /// rate-mixture STRUCTURE — a tempered single-class mix stays "trivial").
    pub t_sub: f64,
    /// C2a replica MC³ indel-axis temperature `T_indel`.  `1.0` ⇒ untempered.  A rung at `T_indel ≠ 1`
    /// scales every TKF92 joint/triad pair-HMM transition log-prob by `1/T_indel` (PER-TRANSITION, the
    /// EvolMoves-bespoke base-TKF92 scheme — `ts/tkf.ts` lines 1090-1097) and the marginal-length prob
    /// RESULT-LEVEL (`tkf92RootLengthLogProb` line 1313).  Read as `mix.t_indel` at the sites that have a
    /// mix; the pure-indel primitives (`sample_paths`/`log_sampled_paths_prob`/`log_indel_history`) take an
    /// explicit `temp_indel` param instead (they carry no mix).
    pub t_indel: f64,
}
impl MixtureCfg {
    /// No mixture (single-class Q) — the DEFAULT; `log_sub_history_mix` routes it to `log_sub_history`.
    pub fn trivial() -> Self {
        MixtureCfg { p_inv: 0.0, gamma_alpha: 0.0, gamma_k: 0, t_sub: 1.0, t_indel: 1.0 }
    }
    pub(crate) fn is_trivial(&self) -> bool {
        self.p_inv <= 0.0 && self.gamma_k <= 1
    }
    /// The number of mixture blocks (== `blocks().len()`) without recomputing the Yang rates — the
    /// invariant block (if `p_inv>0`) plus `max(1, gamma_k)` scaled blocks.
    pub(crate) fn block_count(&self) -> usize {
        let k = self.gamma_k.max(1);
        if self.p_inv > 0.0 {
            k + 1
        } else {
            k
        }
    }
    /// The ordered mixture blocks — invariant FIRST (if `p_inv>0`), then `K = max(1, gamma_k)` scaled
    /// blocks `Scaled(r_k · invScale)` at weight `(1−p_inv)/K`.  EXACTLY the `engine_log_sub_gamma`
    /// assembly (so the +Γ/+I byte-identity gate validates the runtime path); the +I-alone case is `K=1`.
    pub(crate) fn blocks(&self) -> Vec<MixtureBlock> {
        let pv = if self.p_inv > 0.0 { self.p_inv } else { 0.0 };
        let k = self.gamma_k.max(1);
        let inv_scale = if pv > 0.0 { 1.0 / (1.0 - pv) } else { 1.0 };
        let w = (1.0 - pv) / k as f64;
        let rates = crate::numerics::gamma::yang_gamma_rates(k, self.gamma_alpha);
        let mut blocks: Vec<MixtureBlock> = Vec::with_capacity(k + 1);
        if pv > 0.0 {
            blocks.push(MixtureBlock { kind: RateBlockKind::Invariant, weight: pv });
        }
        for &rk in &rates {
            blocks.push(MixtureBlock { kind: RateBlockKind::Scaled(rk * inv_scale), weight: w });
        }
        blocks
    }
}

/// `logSub` under the current mixture STATE: single-Q when trivial (byte-identical to the default
/// chain), else the C-block augmented Felsenstein.
pub(crate) fn log_sub_history_mix(h: &(impl HistoryRead + ?Sized), q_row_major: &[f64], pi: &[f64], mix: MixtureCfg, table: &ObsTable) -> f64 {
    if mix.is_trivial() {
        log_sub_history(h, q_row_major, pi, table)
    } else {
        log_sub_history_mixture(h, q_row_major, pi, &mix.blocks(), table)
    }
}

/// The Holmes-Rubin E-step root — port of `ts/substmodels/holmes-rubin.ts chooseRoot`: the
/// HIGHEST-degree node (degree ≥ 2), ties broken by SMALLEST node id.  DISTINCT from
/// [`canonical_root`] (max id); the E-step's `rootOcc` + its numerical scaling path key off it, so
/// it must match TS for byte-identity.  (No degree-≥2 node — a lone edge — is not a real fixture;
/// falls back to the smallest id, deterministically.)
pub(crate) fn choose_root_hr(t: &Tree) -> Node {
    let mut nodes: Vec<Node> = get_tree_nodes(t).into_iter().collect();
    nodes.sort_unstable();
    let mut best = nodes[0];
    let mut best_deg: i64 = -1;
    for &n in &nodes {
        let d = degree(n, t) as i64;
        if d >= 2 && d > best_deg {
            best = n;
            best_deg = d;
        }
        // ties: nodes ascending ⇒ the first (smallest id) at the max degree already wins (no `<` needed).
    }
    best
}

/// Engine-side Holmes-Rubin E-step from a resident `History` + the current generator — the adapter
/// that packs the CSR inputs EXACTLY as `ts/wasm/holmes-rubin-wasm.ts holmesRubinEStepAuto` does (so
/// the shared `holmes_rubin_estep` returns byte-identical stats): the tree orientation from
/// [`choose_root_hr`] (parentOf + branchLen), the columns from [`build_msa`] (canonical root —
/// byte-matched to TS `BuildMSA`/`computeLogSub`), present nodes per column + leaf residues (nodes in
/// `seqs`).  Returns the expected sufficient stats `{ti, root_occ, nij}` the GTR block conditionals read.
pub(crate) fn engine_holmes_rubin_estep(
    h: &History, q: &[f64], pi: &[f64],
) -> crate::kernels::holmes_rubin::HrResult {
    let a = pi.len();
    let nodes = get_tree_nodes(&h.tree);
    let n_nodes = (nodes.iter().copied().max().unwrap_or(0) as usize) + 1;
    // Tree orientation: the chooseRoot DFS (parentOf/branchLen).
    let root_hr = choose_root_hr(&h.tree);
    let dir_hr = directed_topology(&h.tree, root_hr);
    let mut parent_of = vec![-1i32; n_nodes];
    for (&c, &p) in &dir_hr.parent {
        parent_of[c as usize] = p as i32;
    }
    let mut branch_len = vec![0.0f64; n_nodes];
    for c in 0..n_nodes {
        if parent_of[c] >= 0 {
            let bk = make_branch_key(parent_of[c] as Node, c as Node);
            branch_len[c] = *h.branch_length.get(&bk).unwrap_or(&0.0);
        }
    }
    // Columns via BuildMSA (canonical root — the construction byte-matched to TS BuildMSA in log_sub).
    let root_c = canonical_root(&h.tree);
    let dir_c = directed_topology(&h.tree, root_c);
    let post_c = postorder(&h.tree, root_c);
    let msa = build_msa(h, root_c, &dir_c, &post_c);
    let mut col_offsets = vec![0u32];
    let mut col_nodes: Vec<u32> = Vec::new();
    let mut res_offsets = vec![0u32];
    let mut res_nodes: Vec<u32> = Vec::new();
    let mut res_obs: Vec<i32> = Vec::new();
    for col in &msa {
        for &(n, _pos) in col {
            col_nodes.push(n as u32);
        }
        col_offsets.push(col_nodes.len() as u32);
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    res_nodes.push(n as u32);
                    res_obs.push(seq[pos] as i32);
                }
            }
        }
        res_offsets.push(res_nodes.len() as u32);
    }
    let n_columns = msa.len();
    crate::kernels::holmes_rubin::holmes_rubin_estep(
        a, q, pi, n_nodes, &parent_of, &branch_len, &col_offsets, &col_nodes, &res_offsets,
        &res_nodes, &res_obs, n_columns,
    )
}

/// Expected substitution rate of a generator at equilibrium: `Σ_i π_i·(−M_ii)` (i ascending — the
/// summation order matched to TS `equilibriumRate` in `holmes-rubin.ts` for bit-identity).
pub(crate) fn equilibrium_rate(m: &[f64], pi: &[f64], a: usize) -> f64 {
    let mut s = 0.0;
    for i in 0..a {
        s += pi[i] * (-m[i * a + i]);
    }
    s
}

/// Mixture-aware GTR Holmes–Rubin E-step: the SHARED-ρ/π pooled statistics of `\secref{gtrmixgibbs}`
/// (`\eqref{eq:gtrmixpool}`).  Base generator `base_q` + equilibrium `pi`; the rate mixture `mix`
/// supplies per-class weights + scales.  Builds each class generator `s_c·Q_base` the SAME way as
/// [`build_felsenstein_params_mixture`] (off-diagonals ×s, `setNegativeDiagonal`; invariant ⇒ zero),
/// recovers `s_c` as the equilibrium-flux ratio (matching TS `holmesRubinGtrMixtureEStep` bit-for-bit,
/// 0 for the invariant class), runs [`holmes_rubin_mixture_estep`], and pools: `N_ij=Σ_c N^(c)_ij`,
/// `T̃_i=Σ_c s_c·T^(c)_i`, `r_x=Σ_c r^(c)_x`.  Returns the base-alphabet `HrResult` the GTR conditionals
/// consume with the BASE Q/π.  Only reached when the mixture is non-trivial (`sub.mix.is_trivial()`
/// ⇒ the single-class [`engine_holmes_rubin_estep`] path, byte-identical to the pre-mixture code).
/// The GTR block-Gibbs E-step, mixture-gated: a trivial mixture uses the single-class
/// [`engine_holmes_rubin_estep`] (byte-identical to the pre-mixture path); a +I/+Γ mixture uses the
/// pooled [`engine_holmes_rubin_estep_gtrmix`] (`\secref{gtrmixgibbs}`).
pub(crate) fn hr_estep_gated(h: &History, q: &[f64], pi: &[f64], mix: &MixtureCfg) -> crate::kernels::holmes_rubin::HrResult {
    if mix.is_trivial() {
        engine_holmes_rubin_estep(h, q, pi)
    } else {
        engine_holmes_rubin_estep_gtrmix(h, q, pi, mix)
    }
}

pub(crate) fn engine_holmes_rubin_estep_gtrmix(h: &History, base_q: &[f64], pi: &[f64], mix: &MixtureCfg) -> crate::kernels::holmes_rubin::HrResult {
    let a = pi.len();
    let blocks = mix.blocks();
    let rate_base = equilibrium_rate(base_q, pi, a);
    let mut class_q: Vec<Vec<f64>> = Vec::with_capacity(blocks.len());
    let mut class_w: Vec<f64> = Vec::with_capacity(blocks.len());
    let mut scale: Vec<f64> = Vec::with_capacity(blocks.len());
    for b in &blocks {
        // Class weight = TS `BlockyRateMatrix.getClassWeight(c)` = Σ_i (w_c·π_i) — the block's total
        // weighted-equilibrium mass (block eqm = the shared base π for a rate mixture), NOT the raw w_c.
        // For π summing to ~1 they match to the bit (why the GTR×mixture gate was already 0.00e+0 with the
        // raw weight), but computing the sum makes this consistent with the C-mixture `cmixture_estep` fix
        // and robust if π ever departs from unit sum.  Accumulated i-order/mult-first (== getClassWeight).
        let mut w = 0.0f64;
        for &p in pi {
            w += b.weight * p;
        }
        class_w.push(w);
        match b.kind {
            RateBlockKind::Invariant => {
                class_q.push(vec![0.0f64; a * a]); // exp(0·t)=I ⇒ no substitutions; rate 0 ⇒ drops out
                scale.push(0.0);
            }
            RateBlockKind::Scaled(s) => {
                let mut sq = vec![0.0f64; a * a];
                for i in 0..a {
                    let mut diag = 0.0f64;
                    for jj in 0..a {
                        if i != jj {
                            let v = base_q[i * a + jj] * s;
                            sq[i * a + jj] = v;
                            diag -= v;
                        }
                    }
                    sq[i * a + i] = diag;
                }
                scale.push(equilibrium_rate(&sq, pi, a) / rate_base); // == s (recovered identically to TS)
                class_q.push(sq);
            }
        }
    }
    // CSR pack (identical to `engine_holmes_rubin_estep`): tree orientation + BuildMSA columns/residues.
    let nodes = get_tree_nodes(&h.tree);
    let n_nodes = (nodes.iter().copied().max().unwrap_or(0) as usize) + 1;
    let root_hr = choose_root_hr(&h.tree);
    let dir_hr = directed_topology(&h.tree, root_hr);
    let mut parent_of = vec![-1i32; n_nodes];
    for (&c, &p) in &dir_hr.parent {
        parent_of[c as usize] = p as i32;
    }
    let mut branch_len = vec![0.0f64; n_nodes];
    for c in 0..n_nodes {
        if parent_of[c] >= 0 {
            let bk = make_branch_key(parent_of[c] as Node, c as Node);
            branch_len[c] = *h.branch_length.get(&bk).unwrap_or(&0.0);
        }
    }
    let root_c = canonical_root(&h.tree);
    let dir_c = directed_topology(&h.tree, root_c);
    let post_c = postorder(&h.tree, root_c);
    let msa = build_msa(h, root_c, &dir_c, &post_c);
    let mut col_offsets = vec![0u32];
    let mut col_nodes: Vec<u32> = Vec::new();
    let mut res_offsets = vec![0u32];
    let mut res_nodes: Vec<u32> = Vec::new();
    let mut res_obs: Vec<i32> = Vec::new();
    for col in &msa {
        for &(n, _pos) in col {
            col_nodes.push(n as u32);
        }
        col_offsets.push(col_nodes.len() as u32);
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    res_nodes.push(n as u32);
                    res_obs.push(seq[pos] as i32);
                }
            }
        }
        res_offsets.push(res_nodes.len() as u32);
    }
    let n_columns = msa.len();
    // GTR × rate-mixture shares ONE π across rate classes ⇒ pass it per-class (bit-identical).
    let class_pi: Vec<Vec<f64>> = vec![pi.to_vec(); class_q.len()];
    let (log_l, per_class, _class_mass) = crate::kernels::holmes_rubin::holmes_rubin_mixture_estep(
        a, &class_q, &class_w, &class_pi, n_nodes, &parent_of, &branch_len, &col_offsets, &col_nodes,
        &res_offsets, &res_nodes, &res_obs, n_columns,
    );
    // Pool: N_ij summed, T̃_i RATE-weighted, r_x summed (`\eqref{eq:gtrmixpool}`).
    let mut ti = vec![0.0f64; a];
    let mut root_occ = vec![0.0f64; a];
    let mut nij = vec![0.0f64; a * a];
    for (c, pc) in per_class.iter().enumerate() {
        let sc = scale[c];
        for i in 0..a {
            ti[i] += sc * pc.ti[i];
            root_occ[i] += pc.root_occ[i];
            for jj in 0..a {
                nij[i * a + jj] += pc.nij[i * a + jj];
            }
        }
    }
    crate::kernels::holmes_rubin::HrResult { log_l, ti, root_occ, nij }
}

/// WASM/test entry: the engine-side Holmes-Rubin E-step from a serialized History + generator, as
/// `[Ti(A) ‖ rootOcc(A) ‖ Nij(A·A row-major)]` (length `A·(A+2)`).  Parity target: TS
/// `holmesRubinEStepAuto(h, buildGtrRateMatrix(...))`.  Empty on a malformed payload.
pub fn engine_holmes_rubin_estep_flat(d: &HistoryData, q: &[f64], pi: &[f64]) -> Vec<f64> {
    let h = History::from_data(d);
    let r = engine_holmes_rubin_estep(&h, q, pi);
    let mut out = Vec::with_capacity(pi.len() * (pi.len() + 2));
    out.extend_from_slice(&r.ti);
    out.extend_from_slice(&r.root_occ);
    out.extend_from_slice(&r.nij);
    out
}

/// The POOLED mixture Holmes-Rubin E-step as flat `[Ti(A) ‖ rootOcc(A) ‖ Nij(A·A row-major)]` — the
/// production entry TS `foldedStats` routes the mixture E-step to (so it is bit-identical to the engine's
/// own move-time E-step).  Mirrors [`engine_holmes_rubin_estep_flat`] for the mixture.
pub fn engine_holmes_rubin_estep_gtrmix_flat(d: &HistoryData, q: &[f64], pi: &[f64], alpha: f64, k: usize, p_inv: f64) -> Vec<f64> {
    let h = History::from_data(d);
    let mix = MixtureCfg { p_inv, gamma_alpha: alpha, gamma_k: k, t_sub: 1.0, t_indel: 1.0 };
    let r = engine_holmes_rubin_estep_gtrmix(&h, q, pi, &mix);
    let mut out = Vec::with_capacity(pi.len() * (pi.len() + 2));
    out.extend_from_slice(&r.ti);
    out.extend_from_slice(&r.root_occ);
    out.extend_from_slice(&r.nij);
    out
}


/// INC-O6a: the column count at/above which the GPU-f32 Felsenstein offload is worth its per-dispatch
/// overhead (~5–20 µs native) — below it the CPU peel wins (`webgpu-port.md §8` crossover ~500 cols).  A
/// starting default, not yet measured-tuned (the dispatcher's per-node submit count is reduced in O6b); a
/// settable atomic so a perf sweep / the parity test can retune it without a recompile.
#[cfg(feature = "gpu")]
static GPU_FELS_MIN_COLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(500);

/// Set the GPU Felsenstein-offload column crossover (INC-O6a).  Used by the parity test (to fire the GPU
/// branch on a small gapped fixture) and by a future perf sweep.
#[cfg(feature = "gpu")]
pub fn set_gpu_fels_min_cols(n: usize) {
    GPU_FELS_MIN_COLS.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// `logSub` on an already-built `History` (the chain reuses this without
/// re-deserializing each iteration).
pub(crate) fn log_sub_history(h: &(impl HistoryRead + ?Sized), q_row_major: &[f64], pi: &[f64], table: &ObsTable) -> f64 {
    let tree = h.edges();
    if tree.is_empty() {
        return 0.0;
    }
    let a = pi.len();
    let root = canonical_root(&tree);
    let dir = directed_topology(&tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let (params, branch) = build_felsenstein_params(h, root, q_row_major, pi, table);
    let n_nodes = params.n_nodes;

    // INC-O6a: GPU-f32 throughput-tier offload of the per-column peel (one batched dispatch over all MSA
    // columns → per-column f32 logProb → upcast + sum on CPU).  Gated to the single-class, identity-obs-table
    // (no IUPAC ambiguity ⇒ the GPU init_likelihood is a plain one-hot) path at/above the column crossover,
    // with a live device.  Any miss (no device, below crossover, IUPAC table, dispatch error) falls through to
    // the exact CPU loop below.  f32 ⇒ the sampled posterior is the GPU-f32 tier's (~1e-3-perturbed) target.
    #[cfg(feature = "gpu")]
    {
        let min_cols = GPU_FELS_MIN_COLS.load(std::sync::atomic::Ordering::Relaxed);
        // Single-class only (block_size == A): the dispatcher is the single-class Felsenstein kernel, so a
        // rate/profile mixture (block_size = C·A) MUST stay on the CPU (its C·A-state peel ≠ this A-state
        // kernel).  Identity obs table (no IUPAC ambiguity) ⇒ the GPU init_likelihood is a plain one-hot.
        if crate::numerics::exec_mode::gpu_felsenstein()
            && table.offsets.is_empty()
            && params.block_size == a
            && msa.len() >= min_cols
        {
            if let Some(host) = crate::wgpu_host::wgpu_host() {
                let c = msa.len();
                // Branch sub-matrices, LINEAR space exp(Q·ℓ); n_nodes × A × A (root/leaf entries empty → 0).
                // Read the EXACT exp'd matrices the CPU probspace peel uses (`branch.per_child`) — no
                // separate exp (which would also trip the det-math-seam lint).
                let mut sub = vec![0.0f32; n_nodes * a * a];
                for node in 0..n_nodes {
                    let lm = branch.per_child_mat(node);
                    if lm.len() == a * a {
                        for k in 0..a * a {
                            sub[node * a * a + k] = lm[k] as f32;
                        }
                    }
                }
                let mut parent_of = vec![u32::MAX; n_nodes];
                for (p, kids) in params.children_of.iter().enumerate() {
                    for &k in kids {
                        parent_of[k as usize] = p as u32;
                    }
                }
                let postorder_u32: Vec<u32> = params.postorder.iter().map(|&n| n as u32).collect();
                let log_pi_f32: Vec<f32> = params.log_pi.iter().map(|&v| v as f32).collect();
                // init_likelihood n_nodes × C × A: observed leaves one-hot at the (identity) symbol; all else 1.0.
                let mut col_sr = vec![0u32; c];
                let mut init = vec![1.0f32; n_nodes * c * a];
                for (ci, col) in msa.iter().enumerate() {
                    let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
                    col_sr[ci] = subtree_root(&present, root, &dir) as u32;
                    for &(n, pos) in col {
                        if let Some(seq) = h.seq(n) {
                            if pos < seq.len() {
                                let base = (n as usize) * c * a + ci * a;
                                for b in 0..a {
                                    init[base + b] = 0.0;
                                }
                                let sym = seq[pos] as usize;
                                if sym < a {
                                    init[base + sym] = 1.0;
                                }
                            }
                        }
                    }
                }
                let job = crate::wgpu::felsenstein::FelsensteinJob {
                    alphabet_size: a as u32,
                    n_nodes: n_nodes as u32,
                    n_columns: c as u32,
                    root: root as u32,
                    col_subtree_roots: &col_sr,
                    log_pi: &log_pi_f32,
                    postorder: &postorder_u32,
                    parent_of: &parent_of,
                    sub_matrix_per_child: &sub,
                    init_likelihood: &init,
                };
                if let Ok(per_col) = crate::wgpu::felsenstein::felsenstein_log_col_prob(host, &job) {
                    return per_col.iter().map(|&v| v as f64).sum();
                }
                // dispatch error ⇒ fall through to the exact CPU peel.
            }
        }
    }

    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for col in &msa {
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seq(n) {
                if pos < seq.len() {
                    // matches ts ColumnResidues' `col.get(n) < s.length` guard
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}
