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

/// B3 step 1 — the DERIVATION of an [`ObsTable`], as PURE DATA (never a closure: repo HARD RULE).
///
/// `ObsTable`'s CSR is not one formula but one of four structurally different FAMILIES, and only the first
/// is a function of the base alphabet — which is why "derive the CSR from `base_alph`" cannot be the whole
/// answer (see the [`ObsTable`] doc).  Recording which family built a table is what lets the table be
/// RE-DERIVED at a different canonical block count (see [`MixtureCfg::peel_blocks`]) instead of being
/// silently reused at a block count it does not address.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ObsSource {
    /// Empty CSR ⇒ the legacy `obs + c·bs` block-replication fallback.  Addresses no particular space.
    #[default]
    Legacy,
    /// `iupac::obs_expansion_table_csr_mixture(base_alph, C)` — the §27b extended-alphabet expansion,
    /// replicated over `C` rate-mixture blocks.  THE one family whose block count follows the live rate
    /// mixture, so it is the only one [`ObsTable::rederive_blocks`] acts on.
    Iupac { base_alph: Vec<String> },
    /// `models::raser::raser_obs_expansion_csr(m, a)` — the RASER / RASER-per-site m·A leaf broadcast
    /// (canonical residues only, no IUPAC rows).  `m` is a COMPOUND-generator axis, NOT a rate mixture:
    /// the resident `q`/`pi` already ARE the m·A compound, so the peel's `aug` is `m·a` at ONE block.
    Compound { m: usize, a: usize },
    /// A CSR built by the HOST and threaded across the wasm boundary.  There the deriving authority is
    /// TS itself (`RateMatrix.getAlphabetMapping()` → `buildObservationMap`), which cannot disagree with
    /// the matrix it came from, so the engine records "host-authoritative" and asserts nothing.
    Supplied,
}

/// The CSR observed→augmented expansion table (§27 IUPAC): `flat[offsets[o]..offsets[o+1]]` is the set
/// of augmented (C·A) states an observed symbol `o` lights up.  Byte-equal to TS `buildObservationMap`
/// (`ts/wasm/felsenstein-wasm.ts obsExpansionTableCSR`).  EMPTY ⇒ the legacy `obs + c·bs`
/// block-replication fallback (bit-identical for canonical residues, where table == legacy).  NOT `Copy`
/// (held separately from `SubModel`).
///
/// ── B3 step 1: the table CARRIES THE DIMENSION IT DESCRIBES.
///
/// TS cannot have the "table disagrees with its generator" bug class because its table is a DERIVED
/// FUNCTION of the rate matrix: `RateMatrix.getAlphabetMapping()` (`ts/submat.ts`) means the matrix OWNS
/// its `AlphabetMapping`, and `buildObservationMap(alphabetMapping)` (`ts/felsenstein.ts`) derives the CSR
/// from it — so a space and its table cannot disagree.  Rust instead threaded raw `(q, pi, mix)` numbers
/// with the table as an INDEPENDENT 4th parameter, and the two measured RASER panics
/// (`carried_clv.rs` "len is 20 but the index is 20"; `felsenstein_probspace.rs` "len is 140 but the index
/// is 140") were both exactly that disagreement, surfacing deep in a kernel with an index that names
/// neither the model nor the move.
///
/// The missing piece is NOT the base alphabet (three of the four [`ObsSource`] families are not functions
/// of it) — it is `aug`, the augmented dimension the CSR addresses, which every construction site already
/// knows because it is building for a specific generator.  `aug` is PRIVATE and can only be set by a
/// constructor that computes it TOGETHER with the CSR, so "`max(flat) < aug`" is a theorem of construction
/// rather than a check, and `build_felsenstein_params_spec` can assert plain EQUALITY against the space it
/// is building (closing the "table wider than the spec" direction that used to reach the kernel).
///
/// `aug == 0` means "addresses no particular space" — [`ObsSource::Legacy`] (empty, the broadcast
/// fallback) and [`ObsSource::Supplied`] (host-authoritative).
#[derive(Clone, Default)]
pub struct ObsTable {
    pub offsets: Vec<u32>,
    pub flat: Vec<u32>,
    /// The augmented dimension this CSR addresses (`> max(flat)`), or 0 for "no particular space".
    /// PRIVATE: only the deriving constructors below may set it, which is what makes the coherence of
    /// `(CSR, aug)` unrepresentable-if-wrong rather than merely conventional.
    aug: usize,
    /// Which family derived the CSR — kept so it can be re-derived at another block count.  PRIVATE for
    /// the same reason as `aug`: the pair must move together.
    src: ObsSource,
}

impl ObsTable {
    /// The empty table ⇒ the legacy `obs + c·bs` broadcast fallback.  Identical to `ObsTable::default()`
    /// (kept so the ~48 existing `::default()` sites need no edit), spelled out where the intent is
    /// "deliberately no table" rather than "a default value".
    pub fn legacy() -> Self {
        ObsTable { offsets: Vec::new(), flat: Vec::new(), aug: 0, src: ObsSource::Legacy }
    }

    /// The §27b extended-alphabet (IUPAC / gaps-as-missing) CSR over `base_alph`, replicated over `c`
    /// rate-mixture blocks.  `aug = c · base_alph.len()` BY CONSTRUCTION (the mixture expansion emits
    /// exactly `k·A + s` for `k < c`, `s < A`).  `c <= 1` ⇒ the single-class table.
    pub fn iupac_blocks(base_alph: &[String], c: usize) -> Self {
        let (offsets, flat) = crate::iupac::obs_expansion_table_csr_mixture(base_alph, c);
        ObsTable { offsets, flat, aug: c.max(1) * base_alph.len(), src: ObsSource::Iupac { base_alph: base_alph.to_vec() } }
    }

    /// [`Self::iupac_blocks`] at one block — the single-class extended-alphabet CSR.
    pub fn iupac(base_alph: &[String]) -> Self {
        Self::iupac_blocks(base_alph, 1)
    }

    /// The RASER / RASER-per-site m·A leaf-broadcast CSR (residue `x` lights `{k·a + x}`).  `aug = m · a`.
    pub fn compound(m: usize, a: usize) -> Self {
        let (offsets, flat) = crate::models::raser::raser_obs_expansion_csr(m, a);
        ObsTable { offsets, flat, aug: m * a, src: ObsSource::Compound { m, a } }
    }

    /// A host-built CSR crossing the wasm boundary.  `aug = 0` (host-authoritative, see [`ObsSource::Supplied`]):
    /// the host derived the CSR from the very matrix it is about to peel with, and — unlike the native
    /// path, where `--electric-monk` disables the align moves so one table serves exactly one `aug` — a
    /// host chain may legitimately serve peels at SEVERAL `aug`s (a base-A align proposal AND a C·A mixture
    /// target) from one CSR, so a single declared `aug` would be a FALSE invariant.
    pub fn supplied(offsets: Vec<u32>, flat: Vec<u32>) -> Self {
        ObsTable { offsets, flat, aug: 0, src: ObsSource::Supplied }
    }

    /// The augmented dimension this table addresses, or 0 for "no particular space".
    #[inline]
    pub(crate) fn aug(&self) -> usize {
        self.aug
    }

    /// Re-derive this table at `c` blocks, or `None` when nothing needs to change.
    ///
    /// This is the mechanism that keeps the table and the peel space on ONE canonical block count (see
    /// [`MixtureCfg::peel_blocks`]).  `None` for every family but [`ObsSource::Iupac`] — `Compound`'s `m`
    /// is a compound-generator axis (and RASER's `OwnerCaps::needs_trivial_mix` means it never coexists
    /// with a rate mixture), `Legacy` addresses no space, and `Supplied` is host-authoritative — and also
    /// `None` when the table ALREADY addresses `c` blocks, so the steady state allocates nothing.
    pub(crate) fn rederive_blocks(&self, c: usize) -> Option<Self> {
        match &self.src {
            ObsSource::Iupac { base_alph } if self.aug != c.max(1) * base_alph.len() => {
                Some(Self::iupac_blocks(base_alph, c))
            }
            _ => None,
        }
    }
}

/// ★ B3 step 2 — a substitution PEEL SPACE: the generator, its stationary, the rate mixture AND the
/// observation table that addresses the augmented space they produce, as ONE value.
///
/// This is the Rust answer to TS's `RateMatrix.getAlphabetMapping()`.  Cluster D had already bound the
/// two TABLES together ([`PeelTables`], now folded in here), but the table was still separable from the
/// GENERATOR it must match: every peel entry point took a loose `(q, pi, mix, table)` four-tuple, so
/// `f(…, scorer_q, scorer_pi, mix, tables.target())` — a BASE-A generator with the m·A compound table —
/// type-checked fine.  That exact expression is both measured RASER panics.
///
/// Construction CHECKS the pairing once (`aug == mix.peel_blocks() · pi.len()`), so the four-tuple can no
/// longer be assembled wrong in the first place; the [`TargetSpace`] / [`ProposalSpace`] role newtypes then
/// stop a correctly-built space being used in the wrong ROLE.
#[derive(Clone, Copy)]
pub(crate) struct SubSpace<'a> {
    q: &'a [f64],
    pi: &'a [f64],
    mix: MixtureCfg,
    /// PRIVATE — only the constructors set it.  That is the whole point: a space and its table cannot be
    /// assembled into disagreement.
    table: &'a ObsTable,
    /// ★ B3 step 3 — the PROFILE-mixture generator, when this space is one.
    ///
    /// `None` (the default) ⇒ the space is `q`/`pi` under the rate mixture `mix`, i.e. ONE shared
    /// stationary with rate-scaled classes.  `Some` ⇒ per-class `(Q_c, π^(c), w_c)`, which a
    /// [`MixtureCfg`] **cannot express**: it is strictly a RATE mixture (one shared π, scaled rates).
    /// That inexpressibility is precisely what blocked the C-mixture align/topology widening — TS folds a
    /// C-mixture into `params.sub` as a blocky per-class matrix, so its align/attachment PROPOSAL peels
    /// per-class generators, while the engine's proposal could only ever peel one A×A matrix.
    profile: Option<ProfileMix<'a>>,
}

/// ★ B3 step 3 — a PROFILE mixture (C-mixture / LG+C / CAT-GTR) as pure data: per-class generator,
/// per-class stationary, mixing weights.  All borrows, so [`SubSpace`] stays `Copy` and `MoveCtx` stays
/// an all-`Copy` bundle (the repo's no-stored-closures rule: every parameter is a readable field).
///
/// ⛔ `class_q` must be the RAW per-class matrices as the owner holds them.  Rebuilding them from
/// `(ρ, π^(c))` via `build_gtr_q` round-trips **3.7e-7** off for `lg-c10` — not a ULP — so a "derive it
/// again here" shortcut is a re-baseline, not a refactor.  Likewise `weights` must be the raw file/slot
/// weights, NOT a renormalised `class_weight(c)`.
#[derive(Clone, Copy)]
pub(crate) struct ProfileMix<'a> {
    pub(crate) class_q: &'a [Vec<f64>],
    pub(crate) class_pi: &'a [Vec<f64>],
    pub(crate) weights: &'a [f64],
}

impl<'a> SubSpace<'a> {
    /// Bind a generator to the observation table it must be peeled with, so the two travel together and
    /// cannot be re-paired downstream.
    ///
    /// ★ PLAN CORRECTION — this constructor deliberately does NOT check the pairing, and a measured
    /// counterexample is why.  The design this came from had `SubSpace::new` verify
    /// `table.aug == mix.peel_blocks() · pi.len()`, which would make a disagreement unrepresentable.  It
    /// does not hold at the `MoveCtx` level, because for a per-column substitution OWNER the ctx's `q`/`pi`
    /// are NOT the generator the target peel uses: the owner's `SubFactor` builds its own per-class
    /// generators internally.  `--sample-raser-persite` is the concrete case — `EngineState::new` gives a
    /// `site_nu` chain the m·A compound obs-table (`aug = m·A = 16` on DNA at the default grid) while
    /// leaving `q`/`pi` at the BASE (4), since `site_nu` is absent from the `q_res`/`pi_res` owner list and
    /// `site_nu_log_sub_h` derives its grid of compound generators per class.  Asserting here turned all
    /// six `native-cli-raser-persite` byte-identity cases into exit-101 panics.
    ///
    /// So the division of labour is: this type makes the pairing INSEPARABLE (and the
    /// [`TargetSpace`]/[`ProposalSpace`] roles make it non-interchangeable), which is what closes the
    /// crossing; the CHECK lives at `build_felsenstein_params_spec`, the single chokepoint that holds the
    /// real [`PeelSpec`] — i.e. the actual generator being peeled, owner overrides included — next to the
    /// table.  Checking where the pairing is DECIDED would be nicer, but at that point the engine does not
    /// yet know which generator will do the peeling.
    #[inline]
    pub(crate) fn new(q: &'a [f64], pi: &'a [f64], mix: MixtureCfg, table: &'a ObsTable) -> Self {
        SubSpace { q, pi, mix, table, profile: None }
    }
    /// ★ B3 step 3 — a PROFILE-mixture space: per-class `(Q_c, π^(c), w_c)` instead of one shared
    /// generator under a rate mixture.  `q`/`pi` are still carried (the owner's BASE matrix) because the
    /// non-peel readers of a space — e.g. a weight fast-path's single-class guard — ask for them; the PEEL
    /// recipe comes from [`Self::peel_spec`], which routes to [`PeelSpec::profile_mixture`].
    ///
    /// The mixture must be trivial: a profile mixture IS the model, so a folded +Γ on top would
    /// double-count (and `OWNER_CAPS`'s `needs_trivial_mix` already refuses that composition upstream).
    #[inline]
    pub(crate) fn profile(q: &'a [f64], pi: &'a [f64], mix: MixtureCfg, table: &'a ObsTable, pm: ProfileMix<'a>) -> Self {
        debug_assert!(mix.is_trivial(), "a profile mixture composes only with a trivial rate mixture");
        SubSpace { q, pi, mix, table, profile: Some(pm) }
    }
    /// **THE peel recipe this space produces** — the one canonical `(q, pi, mix, profile) → PeelSpec`
    /// derivation, so no call site re-decides it with its own `if mix.is_trivial()` ladder.  Three cases,
    /// matching the three former `build_felsenstein_params*` wrappers exactly: profile mixture ⇒
    /// [`PeelSpec::profile_mixture`]; trivial rate mixture ⇒ [`PeelSpec::single`] (⛔ `Base`, NOT
    /// `Scaled(1.0)` — see [`PeelBlock`]); else [`PeelSpec::rate_mixture`].
    pub(crate) fn peel_spec(&self) -> PeelSpec<'a> {
        match self.profile {
            Some(pm) => PeelSpec::profile_mixture(pm.class_q, pm.class_pi, pm.weights),
            None if self.mix.is_trivial() => PeelSpec::single(self.q, self.pi),
            None => PeelSpec::rate_mixture(self.q, self.pi, &self.mix.blocks()),
        }
    }
    /// The per-class residue alphabet size `A` (the peel's `block_size`).
    #[inline]
    pub(crate) fn block_a(&self) -> usize {
        match self.profile {
            Some(pm) => pm.class_pi[0].len(),
            None => self.pi.len(),
        }
    }
    /// The canonical block count `C` of the peel this space produces (== `peel_spec().blocks.len()`).
    #[inline]
    pub(crate) fn peel_blocks(&self) -> usize {
        match self.profile {
            Some(pm) => pm.weights.len(),
            None => self.mix.peel_blocks(),
        }
    }
    /// The augmented CLV dimension `C·A` this space's peel allocates at.
    #[inline]
    pub(crate) fn aug(&self) -> usize {
        self.peel_blocks() * self.block_a()
    }
    /// `true` iff the peel is a SINGLE class — the guard every substitution fast path needs (TS's
    /// `params.sub.getConnectedComponents().length === 1`).  A profile mixture is never single-class
    /// here even at C=1, because its one block is an `OwnQ`, not the base `Base` block.
    #[inline]
    pub(crate) fn is_single_class(&self) -> bool {
        self.profile.is_none() && self.mix.is_trivial()
    }
    #[inline]
    pub(crate) fn q(&self) -> &'a [f64] {
        self.q
    }
    #[inline]
    pub(crate) fn pi(&self) -> &'a [f64] {
        self.pi
    }
    #[inline]
    pub(crate) fn mix(&self) -> MixtureCfg {
        self.mix
    }
    #[inline]
    pub(crate) fn table(&self) -> &'a ObsTable {
        self.table
    }
    #[inline]
    pub(crate) fn profile_mix(&self) -> Option<ProfileMix<'a>> {
        self.profile
    }
}

/// The TARGET / weight peel space.
///
/// For a RASER / RASER-per-site chain the resident generator is the COMPOUND (rate-class × residue) m·A
/// matrix paired with the m·A leaf-broadcast CSR.  Every WEIGHT / TARGET peel (`log_sub_history_mix`,
/// `log_lh_prime`, `log_lh_history`, `engine_likelihood`) belongs here.
#[derive(Clone, Copy)]
pub(crate) struct TargetSpace<'a>(SubSpace<'a>);

/// The PROPOSAL-emission peel space.
///
/// The align/realign/attachment PROPOSAL peels over the BASE generator (`scorer_q`/`scorer_pi`) — TS's
/// `params.sub` — paired with the BASE table.  Handing it the m·A [`TargetSpace`] is the silent bug this
/// newtype exists to prevent: RASER's `light_up` then writes out-of-bounds augmented states `{k·A+x}` into
/// a base-A-sized CLV, which is what the kernel reports as "len is 20 but the index is 20" (BMTR's
/// carried-CLV surrogate) and "len is 140 but the index is 140" (the Mode-2 dated attach scorer, = the
/// last of 7 nodes' 20-wide slices at `6·20 + 20`).
#[derive(Clone, Copy)]
pub(crate) struct ProposalSpace<'a>(SubSpace<'a>);

impl<'a> ProposalSpace<'a> {
    /// ⛔ THE ONE legitimate way a TARGET space becomes a proposal space: the **DECOUPLED BASE** inside an
    /// owner's realign fold (`align/moves.rs` mixdom / summed-out / CAT / branch-site arms).
    ///
    /// Those arms run with the owner RESIDENT and score the realign on the base `Folded` fold BY DESIGN —
    /// the non-telescoped structure is load-bearing (telescoping was bit-exact for single-branch
    /// alignBranch but left a ~1e-14 canary for multi-branch alignNode/alignSubtree).  Spelling it with a
    /// named constructor keeps `PeelSpaces::proposal()` the only OTHER source of a proposal space, so the
    /// base-A-vs-m·A crossing stays a compile error everywhere else, and makes each exception greppable.
    #[inline]
    pub(crate) fn decoupled_base(t: TargetSpace<'a>) -> Self {
        ProposalSpace(t.sub())
    }
}

macro_rules! roled_space {
    ($t:ident) => {
        impl<'a> $t<'a> {
            /// Drop the ROLE to reach the shared numeric kernels.  Deliberately explicit: a kernel that
            /// serves both roles should be handed a space whose role the CALLER has decided out loud.
            #[allow(dead_code)]
            #[inline]
            pub(crate) fn sub(self) -> SubSpace<'a> {
                self.0
            }
            #[allow(dead_code)]
            #[inline]
            pub(crate) fn q(self) -> &'a [f64] {
                self.0.q
            }
            #[allow(dead_code)]
            #[inline]
            pub(crate) fn pi(self) -> &'a [f64] {
                self.0.pi
            }
            #[allow(dead_code)]
            #[inline]
            pub(crate) fn mix(self) -> MixtureCfg {
                self.0.mix
            }
            #[allow(dead_code)]
            #[inline]
            pub(crate) fn table(self) -> &'a ObsTable {
                self.0.table
            }
            /// ★ B3 step 3 — the peel recipe (see [`SubSpace::peel_spec`]).  `allow(dead_code)`: the
            /// macro generates the full accessor set for BOTH roles, and each role only needs some of
            /// them — dropping the unused ones would make the two roles structurally asymmetric for no
            /// reason, and the next consumer would have to re-add them.
            #[allow(dead_code)]
            #[inline]
            pub(crate) fn peel_spec(self) -> PeelSpec<'a> {
                self.0.peel_spec()
            }
            #[allow(dead_code)]
            #[inline]
            pub(crate) fn block_a(self) -> usize {
                self.0.block_a()
            }
            #[allow(dead_code)]
            #[inline]
            pub(crate) fn aug(self) -> usize {
                self.0.aug()
            }
            #[allow(dead_code)]
            #[inline]
            pub(crate) fn is_single_class(self) -> bool {
                self.0.is_single_class()
            }
        }
    };
}
roled_space!(TargetSpace);
roled_space!(ProposalSpace);

/// The TARGET + PROPOSAL peel spaces as ONE value — Cluster D's `PeelTables` with the generator folded
/// in, so a table can never be separated from the generator it must match.
#[derive(Clone, Copy)]
pub(crate) struct PeelSpaces<'a> {
    target: TargetSpace<'a>,
    proposal: ProposalSpace<'a>,
}

impl<'a> PeelSpaces<'a> {
    /// The general pair: an m·A compound target + a base-A proposal (they coincide for every non-RASER /
    /// non-RASER-per-site chain).
    #[inline]
    pub(crate) fn new(target: SubSpace<'a>, proposal: SubSpace<'a>) -> Self {
        PeelSpaces { target: TargetSpace(target), proposal: ProposalSpace(proposal) }
    }
    /// ONE space serving both roles — valid only where no m·A compound shadow exists (every chain whose
    /// resident generator IS the base generator).  Spelling it this way makes the claim explicit at the
    /// call site instead of hiding it in a repeated positional argument.
    #[inline]
    pub(crate) fn same(s: SubSpace<'a>) -> Self {
        PeelSpaces::new(s, s)
    }
    #[inline]
    pub(crate) fn target(&self) -> TargetSpace<'a> {
        self.target
    }
    #[inline]
    pub(crate) fn proposal(&self) -> ProposalSpace<'a> {
        self.proposal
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
    /// ★ B3 step 3 — the `a×a` row-major LOG transition for ONE block at branch length `ell`, i.e.
    /// [`Self::block_rev`] evaluated (with the `None` ⇒ identity convention spelled once).
    ///
    /// This is the ONE mechanism; `align/kernels.rs block_log_exp_at` used to be a second, independent
    /// copy that knew only `Invariant`/`Scaled` — so the align PROPOSAL emission could not express a
    /// per-class generator at all, which is exactly why `--sample-cmixture` × alignNode/alignSubtree
    /// diverged from TS (whose `params.sub` for a FOLDED profile mixture IS the blocky per-class matrix).
    /// Byte-identical to that copy: `Scaled(s)` builds the same scaled generator and feeds the same
    /// `reversible_exp_cached`; `Invariant` is the same identity log-transition.
    pub(crate) fn block_log_exp_flat(&self, blk: &PeelBlock, a: usize, ell: f64) -> Vec<f64> {
        match self.block_rev(blk, a) {
            None => {
                let mut m = vec![NEG_INF; a * a];
                for i in 0..a {
                    m[i * a + i] = 0.0;
                }
                m
            }
            Some(rev) => {
                let le = rev.log_exp_at(ell);
                let mut out = vec![0.0f64; a * a];
                for i in 0..a {
                    for j in 0..a {
                        out[i * a + j] = le[(i, j)];
                    }
                }
                out
            }
        }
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
        // ★ B3 step 1 — now an EXACT equality, in BOTH directions, because the table carries the dimension
        // it describes ([`ObsTable::aug`], set only by a deriving constructor).  This closes the direction
        // the predecessor guard had to leave open: a table WIDER than the spec, whose leaf fill writes past
        // the leaf's own CLV slice and surfaces as the confusing deep-kernel "len is 20 but the index is 20"
        // / "len is 140 but the index is 140" RASER panics (both = a base-A peel fed the m·A compound table).
        //
        // The predecessor could only check `(max_state+1) % a == 0 && blocks >= c`, because no predicate
        // over `(table, a, aug)` alone separates the RASER base-A-vs-m·A WIRING mistake (m·A is a
        // whole-block widening of A) from the one BENIGN widening a shipped config produced: a `+I` chain's
        // pre-`sampleInitial` window, where the gaps-as-missing CSR was sized from the STRUCTURE flags
        // (C=2) while `is_trivial()` (p_inv still the 0.0 placeholder) routed that transient `cur_ll` through
        // the SINGLE-class peel.  That is now gone at the source: the table is DERIVED at
        // ⛔ 2026-12-15 — CORRECTED.  This previously asserted both sides "come from the same provenance
        // and agreeing is a property of construction, not luck".  ✔ MEASURED FALSE: the table was derived
        // from `MixtureCfg::peel_blocks()` (the RATE-mixture count — 1 for a plain cmixture chain) while
        // this spec comes from `SubSpace::peel_blocks()` (profile-aware — 10 there).  Two functions of the
        // same name; the derivation called the wrong one, so a single IUPAC `X` in a protein alignment
        // PANICKED here under `--sample-cmixture` while the reference ran the same file to completion.
        // Both derivation sites now call `state::canonical_peel_blocks`, sharing ONE predicate
        // (`profile_mixture_owner`) with the `ProfileMix` construction — so the agreement IS now a
        // property of construction, which is what the old comment claimed where it was not true.
        //
        // `aug == 0` opts out (empty/legacy, or a host-authoritative wasm CSR — see `ObsSource::Supplied`).
        //
        // A real `assert!` (not `debug_assert!`): this runs once per params BUILD, never per column, so it
        // is off the hot path — and a guard compiled out of release does not protect the shipped binary.
        let declared = table.aug();
        assert!(
            declared == 0 || declared == aug,
            "engine Felsenstein params: observation table is incoherent with the generator — the table was \
             DERIVED for an augmented space of {declared} states, but this spec is {c} block(s) × {a} base \
             symbols (= {aug} states).  The two must be equal.  Too WIDE ⇒ the leaf light-up writes past the \
             leaf's own CLV slice (the deep-kernel \"len is N but the index is N\" panics); too NARROW ⇒ it \
             silently under-lights the augmented CLV.  The usual cause is a base-A proposal space handed \
             RASER's m·A compound TARGET table, or vice versa."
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
    /// \u{2605} The SINGLE-CLASS variant of this mixture, KEEPING both temperatures \u{2014} the substitution
    /// space a `--final-target` swap model peels in.
    ///
    /// \u{26d4} `MixtureCfg::trivial()` is NOT this: it resets `t_sub`/`t_indel` to 1.0, which would silently
    /// UN-TEMPER the target on a hot `--replica` rung.  The rate mixture is what the swap target does not
    /// see; the rung's temperature is not.
    ///
    /// \u{2714} WHY the swap target is single-class, read off the reference rather than inferred: the chain's
    /// `--gamma`/`--invariable` mixture is folded into `params.sub` by `tkf92ParamsFromState`, while
    /// `ts/evolbrew/build-run.ts:511` hands `makeSubstitutionSwapTarget` the RAW `ftModel.params.sub` from
    /// the `--final-target` FILE, and that override's `columnLogProb: (history, _params, col)` DISCARDS the
    /// params it is handed (`ts/mcmc.ts:1148` passes them).  Three independent lines, one conclusion.
    pub(crate) fn single_class_keeping_temperatures(&self) -> Self {
        // \u{2714} An ALREADY-trivial mixture is returned UNCHANGED, which makes every pre-existing
        //   `--final-target` run byte-neutral BY CONSTRUCTION rather than by measurement: those chains
        //   peel single-class either way, so the only thing a rebuilt struct could move is a field no
        //   peel reads -- and `temper_logsub`'s early return is the estate's precedent for saying so in
        //   code instead of in a comment.
        if self.is_trivial() {
            return *self;
        }
        MixtureCfg { p_inv: 0.0, gamma_alpha: 0.0, gamma_k: 0, t_sub: self.t_sub, t_indel: self.t_indel }
    }
    pub(crate) fn is_trivial(&self) -> bool {
        self.p_inv <= 0.0 && self.gamma_k <= 1
    }
    /// ★ B3 step 1 — **THE canonical block count `C` of the substitution peel this mixture produces.**
    ///
    /// There were TWO notions of `C` in the engine and they disagreed, which is the root of the
    /// table-vs-generator bug class:
    ///  1. the STRUCTURE flags (`engine/run.rs`: `(has_gamma ? gamma_k : 1) + has_invariable`), a
    ///     config-time constant, used to size the gaps-as-missing obs-table; and
    ///  2. this one — what the PEEL actually does, which is `1` when [`Self::is_trivial`] routes
    ///     `log_sub_history_mix` to the single-class peel and [`Self::block_count`] (== `blocks().len()`,
    ///     == `PeelSpec::blocks.len()`) otherwise.
    ///
    /// **(2) is canonical.**  It is the dimension the CLV is actually allocated at
    /// (`FelsensteinParams::alphabet_size`), hence the dimension an obs-table entry is indexed against;
    /// anything else leaves a gap that must be CHECKED rather than DERIVED.  It is also TS's choice — TS's
    /// table comes from `params.sub.getAlphabetMapping()`, and under a mixture `params.sub` IS the blocky
    /// matrix `tkf92ParamsFromState` built from the LIVE mixture state, not from a flag set.  And it is the
    /// only notion that can be single: the structure flags are blind to the RASER / RASER-per-site compound
    /// axis (which widens `aug` to `m·A` with no rate mixture at all), so they could never be the one
    /// provenance for both.
    ///
    /// The structure-flags expression is therefore DEMOTED to a prediction of this, and the one config
    /// where the two disagreed — a `+I` chain's pre-`sampleInitial` window, where `p_inv` is still the
    /// `0.0` placeholder so `is_trivial()` is true (C=1) while the flags claim 2 — is closed by DERIVING
    /// the table from this (`ObsTable::rederive_blocks` at `EngineState::new` and in `recompute_cur_ll`),
    /// NOT by changing any mixture semantics.  That choice is byte-neutral where the alternatives are not:
    /// seeding the placeholder (or making the invariant block structural) would flip `is_trivial()` at
    /// construction time, and `is_trivial()` is load-bearing for the `OWNER_CAPS needs_trivial_mix` and
    /// `sliceBranch` asserts in `EngineState::new` — it can turn a currently-constructing config into a
    /// panic.  Re-deriving touches exactly one value, the window's `cur_ll`, which both the `p_inv` draw
    /// and the `resume_sub_mix` restore unconditionally replace via `recompute_cur_ll()`.
    pub(crate) fn peel_blocks(&self) -> usize {
        if self.is_trivial() {
            1
        } else {
            self.block_count()
        }
    }

    /// The number of mixture blocks (== `blocks().len()`) without recomputing the Yang rates — the
    /// invariant block (if `p_inv>0`) plus `max(1, gamma_k)` scaled blocks.  NOT the peel's block count
    /// when the mixture is trivial — use [`Self::peel_blocks`] for that.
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

/// ★ B3 step 5 — `logSub` for a whole peel SPACE: the space's [`SubSpace::peel_spec`] recipe, which is
/// the single-class `Q`, a rate mixture, or (new) a PROFILE mixture.
///
/// This is the TARGET/WEIGHT-side counterpart of the proposal-side generalisation.  The reattach/SPR/nni
/// WEIGHT (`history_weight_target` → `log_lh_prime`) used to peel a loose `(q, pi, mix, table)`, i.e. ONE
/// A×A generator — so for a FOLDED profile mixture (C-mixture) it scored the BASE matrix while TS's weight
/// is the full folded blocky `params.sub`.  Routing it through the space closes that half.
///
/// ⛔ Byte-neutral for every pre-existing config BY CONSTRUCTION: with no profile this is exactly
/// `log_sub_history_mix`, whose single-class arm is the untouched `log_sub_history` (⛔ `Base`, not
/// `Scaled(1.0)`).  The profile arm reproduces `cmixture_log_sub_h`'s assembly
/// (canonical_root → directed_topology → postorder → BuildMSA → spec params → `peel_columns_sum`).
pub(crate) fn log_sub_history_space(h: &(impl HistoryRead + ?Sized), space: SubSpace) -> f64 {
    match space.profile_mix() {
        None => log_sub_history_mix(h, space.q(), space.pi(), space.mix(), space.table()),
        Some(_) => {
            let tree = h.edges();
            if tree.is_empty() {
                return 0.0;
            }
            let root = canonical_root(&tree);
            let dir = directed_topology(&tree, root);
            let post = crate::tree::postorder_from_dir(&dir, root);
            let msa = build_msa(h, root, &dir, &post);
            let spec = space.peel_spec();
            let (params, branch) =
                build_felsenstein_params_spec(h, root, &spec, space.block_a(), space.table());
            debug_assert_eq!(params.alphabet_size, space.aug());
            peel_columns_sum(h, root, &dir, &msa, &params, &branch)
        }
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
        // and robust if π ever departs from unit sum.  The i-order/mult-first fold lives once, in
        // [`crate::engine::class_weight`].
        class_w.push(crate::engine::class_weight(b.weight, pi));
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
        //
        // ⛔ **EVERY DECLINE IS RECORDED, because the user asked for the GPU and silently got the CPU.**
        // ✔ MEASURED on 2× RTX 2080 Ti with a `--features 'cli gpu'` binary: `--gpu felsenstein` gave
        // output BYTE-IDENTICAL to a plain run at 10 columns AND at 600, exit 0, stderr 0 bytes — while
        // the device demonstrably comes up.  Four preconditions can decline and the user was told about
        // none of them, which is the same defect as accepting `--gpu` on a build with no GPU host, one
        // layer down and on a machine that HAS one.  One relaxed atomic, first-writer-wins, off the hot
        // inner loop (this gate runs once per peel, not per column).
        use crate::numerics::exec_mode::{note_gpu_offload, GpuOffload};
        let gpu_want = crate::numerics::exec_mode::gpu_felsenstein();
        if gpu_want {
            if !table.offsets.is_empty() {
                note_gpu_offload(GpuOffload::NonIdentityObsTable);
            } else if params.block_size != a {
                note_gpu_offload(GpuOffload::Mixture);
            } else if msa.len() < min_cols {
                note_gpu_offload(GpuOffload::BelowCrossover);
            } else if crate::wgpu_host::wgpu_host().is_none() {
                note_gpu_offload(GpuOffload::NoDevice);
            } else {
                note_gpu_offload(GpuOffload::Offloaded);
            }
        }
        if gpu_want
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
        // ★ PORT-DEBT **A-1 CLOSED (2026-12-21)**: this was a verbatim inline copy of
        // `column_peel_inputs`, and the duplication was MEASURED to bite — W12-86 perturbed the shared
        // helper to drop observed INTERNAL nodes and the sampled-ancestor factorisation test stayed
        // GREEN, because the production loop re-spelled the same five lines and never called it.
        // ⚠ It is the hot per-column path of every peel, so the merge is gated on BOTH byte-neutrality
        // (14 configs, `-o` and the full trace) and the instruction counter (`npm run test:perf`).
        let (column_nodes, leaf_residues, sroot) = column_peel_inputs(h, col, root, &dir);
        total += column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

// ============================================================================
// B3 step 1 — the obs-table/generator COHERENCE guards.
//
// `ObsTable` now carries the augmented dimension it describes (`aug`, PRIVATE, settable only by a
// deriving constructor), and `build_felsenstein_params_spec` asserts plain equality against the space it
// is building.  These tests pin the three claims that makes:
//   (1) `aug` is a theorem of construction (`max(flat) < aug`, and `aug` is exactly `C·A` / `m·a`);
//   (2) re-derivation at the canonical `MixtureCfg::peel_blocks()` reproduces the structure-flag table
//       BYTE-FOR-BYTE (the byte-neutrality of the canonical-C settlement) and is a no-op otherwise;
//   (3) the two measured RASER crossings — a base-A peel handed the m·A compound table, and the reverse —
//       are now LOCATED construction failures instead of deep-kernel index panics.
// ============================================================================
#[cfg(test)]
mod b3_obs_coherence_tests {
    use super::*;


    /// ★★ **W12 port of `ts/__tests__/felsenstein-degenerate.test.ts` — the IUPAC MARGINALISATION
    /// identity, which nothing in Rust asserted.**
    ///
    /// A degenerate tip lights a MULTI-one-hot leaf vector: the set of bases it might be. Because the
    /// column likelihood is LINEAR in each leaf's observation vector, the column log-prob of a
    /// degenerate observation must equal the **log-sum-exp of the column log-probs of its constituent
    /// one-hot bases**. That identity is the entire specification of what `ObsTable::iupac` is for.
    ///
    /// ⚠ The existing tests in this module check the obs table's SHAPE — that the CSR is well-formed,
    /// that a base-A table is not fed to an m·A peel. None of them peels a degenerate observation and
    /// compares it to the marginal it is supposed to equal. A table that expanded `R` to the wrong
    /// base set, or lit one base instead of two, satisfies every shape check and silently scores the
    /// wrong likelihood for every ambiguous residue in the input.
    ///
    /// ⛔ The generator is deliberately NON-symmetric with NON-uniform π (the reference's own values):
    /// under JC69 with uniform π several of these identities hold for the wrong reason — `R` and `Y`
    /// would be interchangeable, and a wrong-but-symmetric expansion would pass.
    #[test]
    fn a_degenerate_tip_equals_the_log_sum_exp_over_the_bases_it_stands_for() {
        use crate::iupac::extended_observed_alphabet;
        use crate::kernels::felsenstein::{column_log_prob, FelsensteinScratch};
        use crate::numerics::math::log_sum_exp;

        // 2-leaf tree: leaves 0 and 1 under root 2, branch lengths 0.4 / 0.7.
        let d = HistoryData {
            edges: vec![[0, 2], [1, 2]],
            branch_length: vec![(0, 2, 0.4), (1, 2, 0.7)],
            seq_len: vec![(0, 1), (1, 1), (2, 1)],
            seqs: vec![(0, vec![0]), (1, vec![0])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: vec![[0, 0]] },
                PairwiseData { lo: 1, hi: 2, pairs: vec![[0, 0]] },
            ],
        };
        let h = History::from_data(&d);

        // The reference's generator: non-symmetric off-diagonals, non-uniform equilibrium.
        let a = 4usize;
        let rates = [
            [0.0, 0.3, 1.0, 0.4],
            [0.5, 0.0, 0.2, 1.1],
            [0.9, 0.25, 0.0, 0.35],
            [0.45, 1.2, 0.3, 0.0],
        ];
        let pi = vec![0.15f64, 0.30, 0.35, 0.20];
        // ⚠ `build_felsenstein_params` debug-asserts REVERSIBILITY, so the raw rate table above cannot
        //    be used directly — it is not reversible w.r.t. this π. Symmetrise into a GTR generator
        //    `Q_ij = s_ij · π_j` with `s_ij = s_ji`, which keeps the asymmetry of `Q` itself (because
        //    π differs) while satisfying `π_i Q_ij = π_j Q_ji`. The marginalisation identity is
        //    linear in the leaf vector and holds for ANY generator; what matters is only that the
        //    generator is not accidentally symmetric, which would let a wrong expansion pass.
        let mut q = vec![0.0f64; a * a];
        for i in 0..a {
            let mut off = 0.0;
            for j in 0..a {
                if i != j {
                    let sym = 0.5 * (rates[i][j] + rates[j][i]);
                    q[i * a + j] = sym * pi[j];
                    off += q[i * a + j];
                }
            }
            q[i * a + i] = -off;
        }

        let ext = extended_observed_alphabet(&dna());
        let table = ObsTable::iupac(&dna());
        let (params, _) = build_felsenstein_params(&h, 2, &q, &pi, &table);
        let nodes: Vec<Node> = vec![0, 1, 2];
        // ⚠ A fresh scratch per call rather than one captured by a closure: the closure would hold a
        //    mutable borrow for its whole lifetime, and these assertions interleave `lp` with a direct
        //    `column_log_prob` for the leaf-absent case.
        let lp = |o0: usize, o1: usize| -> f64 {
            let mut sc = FelsensteinScratch::new(params.n_nodes, params.alphabet_size);
            column_log_prob(&params, &nodes, &[(0u32, o0 as u8), (1u32, o1 as u8)], 2, &mut sc)
        };

        let idx = |sym: &str| ext.alphabet.iter().position(|x| x == sym).expect("symbol present");

        // ── 'N' (every base) == logSumExp over A, C, G, T, with leaf 1 held at C.
        let n_idx = ext.wildcard_index;
        let degen_n = lp(n_idx, 1);
        let marg_n = log_sum_exp(&[lp(0, 1), lp(1, 1), lp(2, 1), lp(3, 1)]);
        assert!(
            degen_n.to_bits() == marg_n.to_bits(),
            "'N' peeled to {degen_n} but the marginal over A,C,G,T is {marg_n}"
        );

        // ── 'R' (A or G) == logSumExp over A, G only. ⛔ The sharp one: it pins the EXPANSION SET.
        //    A table that expanded R to {C,T} — the pyrimidines — would satisfy the 'N' case above
        //    and fail only here.
        let degen_r = lp(idx("R"), 2);
        let marg_r = log_sum_exp(&[lp(0, 2), lp(2, 2)]);
        assert!(
            degen_r.to_bits() == marg_r.to_bits(),
            "'R' peeled to {degen_r} but the marginal over A,G is {marg_r}"
        );
        // …and R must NOT equal the pyrimidine marginal, or the assertion above is insensitive to the
        // expansion on this fixture.
        let marg_y = log_sum_exp(&[lp(1, 2), lp(3, 2)]);
        assert!(
            (marg_r - marg_y).abs() > 1e-6,
            "the purine and pyrimidine marginals coincide ({marg_r}) — this generator cannot \
             distinguish a wrong expansion set"
        );

        // ── A SINGLETON degenerate: 'U' is uracil ⇒ thymine, one base, so it must equal plain T.
        assert!(
            (lp(idx("U"), 0) - lp(3, 0)).abs() < 1e-12,
            "'U' must peel exactly as 'T' (a singleton expansion is not a marginalisation)"
        );

        // ── A fully-degenerate tip is UNINFORMATIVE: its leaf→parent message is all-ones, so the
        //    column equals one in which that leaf is simply ABSENT.
        let mut sc2 = FelsensteinScratch::new(params.n_nodes, params.alphabet_size);
        let only_leaf1 = column_log_prob(&params, &[1u32, 2u32], &[(1u32, 1u8)], 2, &mut sc2);
        assert!(
            (degen_n - only_leaf1).abs() < 1e-9,
            "'N' on leaf 0 scored {degen_n}, but dropping leaf 0 entirely scores {only_leaf1} — a \
             wildcard must contribute no information"
        );

        // ⛔ NON-VACUITY: the four base observations must give GENUINELY different column
        //    log-probs, or every identity above is being checked against a constant.
        let mut vals: Vec<u64> = (0..4).map(|b| lp(b, 1).to_bits()).collect();
        vals.sort_unstable();
        vals.dedup();
        assert_eq!(vals.len(), 4, "the four bases do not give four distinct column log-probs");
    }

    fn dna() -> Vec<String> {
        ["A", "C", "G", "T"].iter().map(|s| s.to_string()).collect()
    }

    /// (1) Every deriving constructor leaves `max(flat) < aug`, with `aug` exactly the space it claims.
    /// This is what lets the chokepoint assert be an equality rather than a modulo/≥ pair.
    #[test]
    fn derived_aug_bounds_the_csr() {
        for c in 1..=5usize {
            let t = ObsTable::iupac_blocks(&dna(), c);
            assert_eq!(t.aug(), c * 4, "iupac_blocks aug must be C·A");
            let mx = t.flat.iter().copied().max().unwrap() as usize;
            assert!(mx < t.aug(), "C={c}: max flat state {mx} must be < aug {}", t.aug());
        }
        for (m, a) in [(1usize, 4usize), (4, 20), (7, 20), (3, 61)] {
            let t = ObsTable::compound(m, a);
            assert_eq!(t.aug(), m * a, "compound aug must be m·a");
            let mx = t.flat.iter().copied().max().unwrap() as usize;
            assert!(mx < t.aug(), "m={m},a={a}: max flat state {mx} must be < aug {}", t.aug());
        }
        // The two "addresses no particular space" families opt out of the check.
        assert_eq!(ObsTable::legacy().aug(), 0);
        assert_eq!(ObsTable::default().aug(), 0, "::default() must stay == ::legacy()");
        assert_eq!(ObsTable::supplied(vec![0, 1], vec![0]).aug(), 0);
    }

    /// (2) BYTE-NEUTRALITY of the canonical-C settlement: deriving the one-block table up to `C` blocks
    /// reproduces exactly the CSR the demoted structure-flags expression used to build directly
    /// (`obs_expansion_table_csr_mixture(alphabet, C)`), and re-deriving at the count a table already
    /// addresses is a no-op (so the steady state allocates nothing).
    #[test]
    fn rederive_reproduces_the_direct_build_and_is_idempotent() {
        for c in 1..=5usize {
            let direct = crate::iupac::obs_expansion_table_csr_mixture(&dna(), c);
            let derived = ObsTable::iupac(&dna()).rederive_blocks(c).unwrap_or_else(ObsTable::legacy);
            if c == 1 {
                // already at one block ⇒ no-op ⇒ `rederive_blocks` must decline
                assert!(ObsTable::iupac(&dna()).rederive_blocks(1).is_none(), "C=1 must be a no-op");
                continue;
            }
            assert_eq!(derived.offsets, direct.0, "C={c}: offsets must match the direct build");
            assert_eq!(derived.flat, direct.1, "C={c}: flat must match the direct build");
            assert_eq!(derived.aug(), c * 4);
            assert!(derived.rederive_blocks(c).is_none(), "C={c}: re-deriving at the same count is a no-op");
            // and it can come back down (the window direction: C=2 settled ⇒ nothing; a fresh C=1 ask)
            assert_eq!(derived.rederive_blocks(1).map(|t| t.aug()), Some(4));
        }
        // Families whose block count is NOT the rate mixture are never re-derived.
        for t in [ObsTable::legacy(), ObsTable::compound(4, 20), ObsTable::supplied(vec![0, 1], vec![0])] {
            for c in 1..=4usize {
                assert!(t.rederive_blocks(c).is_none(), "only ObsSource::Iupac may be re-derived");
            }
        }
    }

    /// The canonical C itself: `peel_blocks()` must equal what the peel does — `1` where `is_trivial()`
    /// routes to the single-class peel, `blocks().len()` otherwise.  (The structure-flags expression
    /// `(has_gamma ? gamma_k : 1) + has_invariable` is NOT this at `p_inv == 0`, which was the disagreement.)
    #[test]
    fn peel_blocks_is_the_peel_spec_block_count() {
        let cases = [
            (0.0, 0usize), (0.0, 1), (0.0, 4),   // +Γ only (p_inv == 0)
            (0.3, 0), (0.3, 1), (0.3, 4),        // +I and +I+Γ
        ];
        for (p_inv, gamma_k) in cases {
            let mix = MixtureCfg { p_inv, gamma_alpha: 0.7, gamma_k, t_sub: 1.0, t_indel: 1.0 };
            let want = if mix.is_trivial() { 1 } else { mix.blocks().len() };
            assert_eq!(mix.peel_blocks(), want, "peel_blocks must equal the PeelSpec block count ({p_inv}, {gamma_k})");
        }
        // The disagreement this settlement removed, stated explicitly.
        let window = MixtureCfg { p_inv: 0.0, gamma_alpha: 1.0, gamma_k: 1, t_sub: 1.0, t_indel: 1.0 };
        assert_eq!(window.peel_blocks(), 1, "a +I chain's p_inv=0 placeholder window peels at ONE block");
        let settled = MixtureCfg { p_inv: 0.2, ..window };
        assert_eq!(settled.peel_blocks(), 2, "once p_inv is drawn the peel is two blocks");
    }

    /// (3) ★ The make-or-break: the m·A-compound-table-into-a-base-A-peel crossing — the exact wiring
    /// behind the two measured RASER panics (`carried_clv.rs` "len is 20 but the index is 20" and
    /// `felsenstein_probspace.rs` "len is 140 but the index is 140") — now fails at the params BUILD with
    /// a message naming both dimensions, instead of deep inside a kernel with an index that names neither
    /// the model nor the move.
    #[test]
    fn compound_table_against_a_base_peel_is_a_located_failure() {
        // Smallest well-formed history the params builder needs: one branch, root = 1.
        let d = HistoryData {
            edges: vec![[0, 1]],
            branch_length: vec![(0, 1, 0.1)],
            seq_len: vec![(0, 1), (1, 1)],
            seqs: vec![(0, vec![0]), (1, vec![0])],
            pairwise: vec![PairwiseData { lo: 0, hi: 1, pairs: vec![[0, 0]] }],
        };
        let h = History::from_data(&d);
        // JC69 on DNA (reversible w.r.t. uniform π — the builder debug-asserts reversibility).
        let a = 4usize;
        let mut q = vec![1.0 / 3.0; a * a];
        for i in 0..a {
            q[i * a + i] = -1.0;
        }
        let pi = vec![0.25f64; a];

        // POSITIVE control: the base-A table against the base-A generator builds.
        let _ = build_felsenstein_params(&h, 1, &q, &pi, &ObsTable::iupac(&dna()));

        // NEGATIVE: RASER's m=7 compound table (aug 28) against that same base-A (4) generator.
        let compound = ObsTable::compound(7, a);
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {})); // the panic IS the assertion — keep the test output clean
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            build_felsenstein_params(&h, 1, &q, &pi, &compound);
        }))
        .expect_err("a base-A peel fed the m·A compound table must fail at the builder");
        std::panic::set_hook(prev);
        let msg = err
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        assert!(msg.contains("incoherent with the generator"), "unexpected panic message: {msg}");
        assert!(msg.contains("28") && msg.contains('4'), "the message must name BOTH dimensions: {msg}");
    }
}

// ============================================================================
// ★ B3 step 3 — the PROFILE-mixture peel space.
//
// `SubSpace` gained an optional `ProfileMix` (per-class `(Q_c, π^(c), w_c)`), and the ONE canonical
// `peel_spec()` derivation replaced the `if mix.is_trivial() { single } else { mixture }` ladder that each
// proposal-side call site used to re-decide for itself.  These tests pin the two claims that rests on:
//   (1) BYTE-NEUTRALITY of the generalisation — the unified per-block emission loop reproduces the former
//       hand-written single-class and rate-mixture branches BIT-FOR-BIT (`to_bits()`, not an epsilon), so
//       the pre-existing align/realign proposal is unchanged;
//   (2) EXPRESSIVENESS — a profile-mixture space produces per-class generators AND per-class stationaries,
//       which is precisely what a `MixtureCfg` cannot encode (one shared π, rate-scaled classes) and
//       therefore what blocked the C-mixture align/topology widening.
// ============================================================================
#[cfg(test)]
mod b3_profile_space_tests {
    use super::*;

    fn dna_alph() -> Vec<String> {
        ["A", "C", "G", "T"].iter().map(|s| s.to_string()).collect()
    }
    /// A reversible 4-state generator (JC-like with unequal π) + its stationary.
    fn rev_q(pi: &[f64]) -> Vec<f64> {
        let a = pi.len();
        let mut q = vec![0.0f64; a * a];
        for i in 0..a {
            let mut d = 0.0;
            for j in 0..a {
                if i != j {
                    q[i * a + j] = pi[j]; // π_i·π_j symmetric ⇒ reversible
                    d -= pi[j];
                }
            }
            q[i * a + i] = d;
        }
        q
    }

    /// (1) The unified per-block emission loop == the former SINGLE-CLASS branch, bit-for-bit.
    ///
    /// The old branch computed `log_pi[i] = if π_i > 0 { ln π_i } else { −∞ }`; the unified loop computes
    /// `ln(w_c · π^(c)_i)` with `w_0 = 1.0`.  `1.0 * x` is exact in IEEE and `ln(0) == −∞`, so the two must
    /// agree on EVERY bit — including a forced zero-π entry, which is the one input where the dropped
    /// explicit guard could have mattered.
    #[test]
    fn smide_emission_single_class_is_bit_identical_to_the_legacy_branch() {
        for pi in [vec![0.1, 0.2, 0.3, 0.4], vec![0.0, 0.25, 0.35, 0.4]] {
            let (a, q) = (pi.len(), rev_q(&pi));
            let table = ObsTable::default();
            let space = SubSpace::new(&q, &pi, MixtureCfg::trivial(), &table);
            let ell = 0.37;
            let (ls, li, ld) = build_smide_emission_tables(space, ell);

            // The legacy single-class branch, transcribed verbatim from the pre-B3-step-3 source.
            let rev = reversible_exp_cached(&q, a, &pi);
            let le = rev.log_exp_at(ell);
            let log_pi: Vec<f64> = pi.iter().map(|&p| if p > 0.0 { p.dln() } else { NEG_INF }).collect();
            let mut want = vec![0.0f64; a * a];
            for i in 0..a {
                for j in 0..a {
                    let v = le[(i, j)];
                    want[i * a + j] =
                        if log_pi[i] == NEG_INF || v == NEG_INF { NEG_INF } else { log_pi[i] + v };
                }
            }
            for k in 0..a * a {
                assert_eq!(ls[k].to_bits(), want[k].to_bits(), "log_sub[{k}] drifted (pi={pi:?})");
            }
            for i in 0..a {
                assert_eq!(li[i].to_bits(), log_pi[i].to_bits(), "log_ins[{i}] drifted");
                assert_eq!(ld[i].to_bits(), log_pi[i].to_bits(), "log_del[{i}] drifted");
            }
        }
    }

    /// (1b) The unified loop == the former RATE-MIXTURE branch, bit-for-bit, over +Γ / +I / +I+Γ.
    ///
    /// The old branch obtained each block's `a×a` log-transition from a SECOND, independent builder
    /// (`align/kernels.rs block_log_exp_at`) that knew only `Invariant`/`Scaled`.  That copy is deleted;
    /// this pins that routing through `PeelSpec::block_log_exp_flat` moved no bit.
    #[test]
    fn smide_emission_rate_mixture_is_bit_identical_to_the_legacy_branch() {
        let pi = vec![0.1, 0.2, 0.3, 0.4];
        let (a, q) = (pi.len(), rev_q(&pi));
        let table = ObsTable::default();
        for mix in [
            MixtureCfg { p_inv: 0.0, gamma_alpha: 0.5, gamma_k: 4, t_sub: 1.0, t_indel: 1.0 },
            MixtureCfg { p_inv: 0.3, gamma_alpha: 0.0, gamma_k: 1, t_sub: 1.0, t_indel: 1.0 },
            MixtureCfg { p_inv: 0.2, gamma_alpha: 0.8, gamma_k: 3, t_sub: 1.0, t_indel: 1.0 },
        ] {
            let space = SubSpace::new(&q, &pi, mix, &table);
            let ell = 0.37;
            let (ls, li, _ld) = build_smide_emission_tables(space, ell);

            // The legacy mixture branch + the legacy `block_log_exp_at`, transcribed verbatim.
            let blocks = mix.blocks();
            let aug = blocks.len() * a;
            let mut want_sub = vec![NEG_INF; aug * a];
            let mut want_ins = vec![NEG_INF; aug];
            for (bi, blk) in blocks.iter().enumerate() {
                let le: Vec<f64> = match blk.kind {
                    RateBlockKind::Invariant => {
                        let mut m = vec![NEG_INF; a * a];
                        for i in 0..a {
                            m[i * a + i] = 0.0;
                        }
                        m
                    }
                    RateBlockKind::Scaled(s) => {
                        let mut scaled = vec![0.0f64; a * a];
                        for i in 0..a {
                            let mut diag = 0.0f64;
                            for jj in 0..a {
                                if i != jj {
                                    let v = q[i * a + jj] * s;
                                    scaled[i * a + jj] = v;
                                    diag -= v;
                                }
                            }
                            scaled[i * a + i] = diag;
                        }
                        let r = reversible_exp_cached(&scaled, a, &pi);
                        let l = r.log_exp_at(ell);
                        let mut out = vec![0.0f64; a * a];
                        for i in 0..a {
                            for j in 0..a {
                                out[i * a + j] = l[(i, j)];
                            }
                        }
                        out
                    }
                };
                for i in 0..a {
                    let lpi = (blk.weight * pi[i]).dln();
                    want_ins[bi * a + i] = lpi;
                    for j in 0..a {
                        let v = le[i * a + j];
                        want_sub[bi * a * a + i * a + j] =
                            if lpi == NEG_INF || v == NEG_INF { NEG_INF } else { lpi + v };
                    }
                }
            }
            assert_eq!(ls.len(), want_sub.len());
            for k in 0..want_sub.len() {
                assert_eq!(ls[k].to_bits(), want_sub[k].to_bits(), "log_sub[{k}] drifted");
            }
            for k in 0..want_ins.len() {
                assert_eq!(li[k].to_bits(), want_ins[k].to_bits(), "log_ins[{k}] drifted");
            }
        }
    }

    /// (2) A PROFILE-mixture space emits per-class generators AND per-class stationaries.
    ///
    /// The discriminator against the old shape: `log_ins[c·A+i]` must be `ln(w_c · π^(c)_i)` — reading the
    /// CLASS's π, not one shared π.  Two classes with DIFFERENT stationaries therefore give different
    /// ins/del emissions, which no `MixtureCfg` can produce (it scales rates under one shared π).
    #[test]
    fn profile_space_emission_uses_per_class_q_and_pi() {
        let pi0 = vec![0.4, 0.3, 0.2, 0.1];
        let pi1 = vec![0.1, 0.2, 0.3, 0.4];
        let (a, w) = (4usize, vec![0.6, 0.4]);
        let class_q = vec![rev_q(&pi0), rev_q(&pi1)];
        let class_pi = vec![pi0.clone(), pi1.clone()];
        let base_q = rev_q(&pi0);
        let table = ObsTable::default();
        let space = SubSpace::profile(
            &base_q,
            &pi0,
            MixtureCfg::trivial(),
            &table,
            ProfileMix { class_q: &class_q, class_pi: &class_pi, weights: &w },
        );
        assert_eq!(space.peel_blocks(), 2);
        assert_eq!(space.block_a(), a);
        assert_eq!(space.aug(), 8);
        assert!(!space.is_single_class(), "a profile mixture is never the single-class fast path");

        let (ls, li, _) = build_smide_emission_tables(space, 0.37);
        assert_eq!(li.len(), 8);
        assert_eq!(ls.len(), 8 * a);
        for i in 0..a {
            assert_eq!(li[i].to_bits(), (w[0] * pi0[i]).dln().to_bits(), "class-0 log_ins[{i}]");
            assert_eq!(li[a + i].to_bits(), (w[1] * pi1[i]).dln().to_bits(), "class-1 log_ins[{i}]");
        }
        // The two classes' M-emission blocks must DIFFER (different Q_c AND different π^(c)).
        let blk0 = &ls[0..a * a];
        let blk1 = &ls[a * a..2 * a * a];
        assert!(blk0.iter().zip(blk1).any(|(x, y)| x.to_bits() != y.to_bits()),
                "per-class blocks are identical — the space collapsed to one shared generator");

        // And the space's peel recipe must be the profile-mixture one (OwnQ blocks), per class.
        let spec = space.peel_spec();
        assert_eq!(spec.blocks.len(), 2);
        assert!(matches!(spec.blocks[0].0, PeelBlock::OwnQ { class: 0 }));
        assert!(matches!(spec.blocks[1].0, PeelBlock::OwnQ { class: 1 }));
        assert_eq!(spec.block_pi(&spec.blocks[1].0), &pi1[..]);
    }

    /// (2b) `peel_spec()` is the ONE canonical derivation: single ⇒ `[Base]` (⛔ NOT `Scaled(1.0)`, whose
    /// recomputed diagonal need not reproduce the loaded one), rate mixture ⇒ the `MixtureBlock` list,
    /// profile ⇒ `OwnQ` per class.  And `aug()` always equals the spec's `blocks.len() · block_a`.
    #[test]
    fn peel_spec_is_the_one_canonical_derivation() {
        let pi = vec![0.1, 0.2, 0.3, 0.4];
        let q = rev_q(&pi);
        let table = ObsTable::default();
        let s0 = SubSpace::new(&q, &pi, MixtureCfg::trivial(), &table);
        let sp0 = s0.peel_spec();
        assert_eq!(sp0.blocks.len(), 1);
        assert!(matches!(sp0.blocks[0].0, PeelBlock::Base), "single-class must be Base, never Scaled(1.0)");
        assert_eq!(s0.aug(), 4);

        let mix = MixtureCfg { p_inv: 0.2, gamma_alpha: 0.8, gamma_k: 3, t_sub: 1.0, t_indel: 1.0 };
        let s1 = SubSpace::new(&q, &pi, mix, &table);
        let sp1 = s1.peel_spec();
        assert_eq!(sp1.blocks.len(), mix.block_count());
        assert_eq!(s1.aug(), sp1.blocks.len() * 4);
        assert!(matches!(sp1.blocks[0].0, PeelBlock::Invariant), "invariant block comes FIRST");
        let _ = dna_alph();
    }
}

// ============================================================================
// ★★ W12 port of the MIXTURE blocks of `ts/__tests__/felsenstein.test.ts`.
//
// ✔ MEASURED 2026-12-01: no test anywhere asserts the DEFINING property of the rate mixture — that a
// mixture column likelihood is `logSumExp_c (log w_c + per-class column log-prob)`. The existing
// coverage compares the mixture against ITSELF in other forms (probspace vs log-space, carried vs
// from-scratch), never against an independently built per-class decomposition.
//
// ⛔⛔ **AND THE MIXING LEVEL IS THE TRAP.** The mixture is per-COLUMN: each site independently draws
// its rate class, so the likelihood is `Σ_cols logSumExp_c (log w_c + L_c(col))`. An implementation
// that mixed at the HISTORY level — `logSumExp_c (log w_c + Σ_cols L_c(col))` — is a DIFFERENT model
// (one rate class for the whole alignment) and **agrees exactly on a single-column history**. The test
// below pins the per-column form and asserts that the two levels genuinely differ on a multi-column
// one, so the discrimination is not accidental.
// ============================================================================
#[cfg(test)]
mod mixture_decomposition_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};

    fn jc() -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        (q, vec![0.25; 4])
    }

    /// `Q` with off-diagonals scaled by `s` and the diagonal recomputed — one rate class.
    fn scaled(q: &[f64], a: usize, s: f64) -> Vec<f64> {
        let mut out = vec![0.0f64; a * a];
        for i in 0..a {
            let mut row = 0.0f64;
            for j in 0..a {
                if i != j {
                    out[i * a + j] = s * q[i * a + j];
                    row += out[i * a + j];
                }
            }
            out[i * a + i] = -row;
        }
        out
    }

    /// `n_cols` ungapped columns over 3 leaves, with per-column residues from `cols`.
    fn fixture(cols: &[[u32; 3]]) -> HistoryData {
        let n = cols.len();
        let ung: Vec<[usize; 2]> = (0..n).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.55), (2, 3, 0.8)],
            seq_len: vec![(0, n), (1, n), (2, n), (3, n)],
            seqs: (0..3u32).map(|k| (k, cols.iter().map(|c| c[k as usize]).collect())).collect(),
            pairwise: (0..3u32)
                .map(|k| PairwiseData { lo: k, hi: 3, pairs: ung.clone() })
                .collect(),
        }
    }

    /// **TS block: "ColumnLogProb equals the weighted per-class mixture".**
    #[test]
    fn the_rate_mixture_is_the_per_column_weighted_sum_of_independently_built_class_peels() {
        let (q, pi) = jc();
        let (k, alpha) = (4usize, 0.7f64);
        let rates = crate::numerics::gamma::yang_gamma_rates(k, alpha);
        let log_w = (1.0f64 / k as f64).ln();

        let cols = [[0u32, 1, 2], [3, 3, 3], [1, 2, 1], [0, 0, 3], [2, 2, 2]];
        let d = fixture(&cols);
        let h = History::from_data(&d);

        let mixed = log_sub_history_mix(
            &h,
            &q,
            &pi,
            MixtureCfg { p_inv: 0.0, gamma_alpha: alpha, gamma_k: k, t_sub: 1.0, t_indel: 1.0 },
            &ObsTable::default(),
        );

        // INDEPENDENT reference: per-COLUMN logSumExp over classes, summed over columns. Each class's
        // per-column likelihood is computed from its OWN single-class peel over a one-column history.
        let per_column: f64 = cols
            .iter()
            .map(|c| {
                let one = fixture(std::slice::from_ref(c));
                let terms: Vec<f64> = rates
                    .iter()
                    .map(|&r| log_w + engine_log_sub(&one, &scaled(&q, 4, r), &pi, &ObsTable::default()))
                    .collect();
                crate::numerics::math::log_sum_exp(&terms)
            })
            .sum();
        assert!(
            // ⛔ EXACT, not the 1e-9 the first port used — the reference asserts `toBeCloseTo(.,10)`
            //   (~5e-11) and the port had re-baselined it LOOSER with no reason given (2026-12-06
            //   audit, H-3).  ✔ MEASURED residual **0.000e0**: both sides fold the same per-column
            //   `logSumExp` over the same class peels in the same order, so the identity is exact in
            //   f64 and the tolerance was hiding nothing.  A non-zero residual is a reordering to
            //   diagnose, not a bound to widen.
            mixed.to_bits() == per_column.to_bits(),
            "the mixture {mixed} != the per-column weighted sum {per_column} (Δ {:e})",
            mixed - per_column
        );

        // ⛔⛔ THE DISCRIMINATOR: the HISTORY-level mixture is a different model, and must DIFFER.
        let history_level = {
            let terms: Vec<f64> = rates
                .iter()
                .map(|&r| log_w + engine_log_sub(&d, &scaled(&q, 4, r), &pi, &ObsTable::default()))
                .collect();
            crate::numerics::math::log_sum_exp(&terms)
        };
        assert!(
            (mixed - history_level).abs() > 1e-3,
            "the per-column and per-HISTORY mixtures agree ({mixed} vs {history_level}) — this fixture \
             cannot tell the two models apart, so the equality above proves nothing about mixing level"
        );

        // ⛔ NON-VACUITY: on a SINGLE column the two levels COINCIDE by construction — asserted so the
        //    discrimination above is understood as a property of the fixture's width, not luck.
        let one = fixture(std::slice::from_ref(&cols[0]));
        let h1 = History::from_data(&one);
        let mixed1 = log_sub_history_mix(
            &h1,
            &q,
            &pi,
            MixtureCfg { p_inv: 0.0, gamma_alpha: alpha, gamma_k: k, t_sub: 1.0, t_indel: 1.0 },
            &ObsTable::default(),
        );
        let level1 = {
            let terms: Vec<f64> = rates
                .iter()
                .map(|&r| log_w + engine_log_sub(&one, &scaled(&q, 4, r), &pi, &ObsTable::default()))
                .collect();
            crate::numerics::math::log_sum_exp(&terms)
        };
        assert!((mixed1 - level1).abs() < 1e-9, "on ONE column the two mixing levels disagree");
    }

    /// **TS block: "+I invariant class survives the log-space Felsenstein peel".**
    ///
    /// ⛔ The invariable class is `exp(0·t) = I`, so a column contributes `π_x` when every observed
    /// residue is the SAME `x`, and ZERO otherwise. That is a closed form, which makes it checkable
    /// without a reference peel — and it is the class a generic eigensolve cannot handle (the
    /// zero-matrix decomposition is degenerate), so it is the one most likely to be wrong.
    #[test]
    fn the_invariable_class_contributes_exactly_the_equilibrium_on_a_constant_column() {
        let (q, pi) = jc();
        let p_inv = 0.3f64;

        // A CONSTANT column (all leaves at residue 2) and a VARIABLE one.
        for (col, constant) in [([2u32, 2, 2], true), ([0u32, 1, 2], false)] {
            let d = fixture(&[col]);
            let h = History::from_data(&d);
            let with_inv = log_sub_history_mix(
                &h,
                &q,
                &pi,
                MixtureCfg { p_inv, gamma_alpha: 1.0, gamma_k: 1, t_sub: 1.0, t_indel: 1.0 },
                &ObsTable::default(),
            );
            // Reference: p_inv·[constant ? π_x : 0] + (1−p_inv)·L_variable, built independently.
            // ⚠ At gamma_k = 1 the variable class runs at rate 1/(1−p_inv) so the MEAN rate stays 1 —
            //    which is what `yang_gamma_rates` + the p_inv fold do, and getting it wrong is a
            //    silent rescaling of every branch.
            let variable = engine_log_sub(&d, &scaled(&q, 4, 1.0 / (1.0 - p_inv)), &pi, &ObsTable::default());
            let inv_term = if constant { p_inv.ln() + pi[col[0] as usize].ln() } else { f64::NEG_INFINITY };
            let want = crate::numerics::math::log_sum_exp(&[inv_term, (1.0 - p_inv).ln() + variable]);
            assert!(
                (with_inv - want).abs() < 1e-9,
                "column {col:?} (constant={constant}): +I peel {with_inv} != {want} (Δ {:e})",
                with_inv - want
            );
        }

        // ⛔ NON-VACUITY: the invariable class must MATTER — a constant column must score higher with
        //    +I than without, and a variable column must be unaffected by it except through the
        //    rescaling.
        let const_with = {
            let d = fixture(&[[2u32, 2, 2]]);
            log_sub_history_mix(
                &History::from_data(&d),
                &q,
                &pi,
                MixtureCfg { p_inv, gamma_alpha: 1.0, gamma_k: 1, t_sub: 1.0, t_indel: 1.0 },
                &ObsTable::default(),
            )
        };
        let const_without = engine_log_sub(&fixture(&[[2u32, 2, 2]]), &q, &pi, &ObsTable::default());
        assert!(
            const_with > const_without,
            "+I did not raise a constant column's likelihood ({const_with} vs {const_without}) — the \
             invariable class is contributing nothing"
        );
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/substmodels-invariable.test.ts` — the +I composition and the #163
    // MrBayes rescale.
    // ========================================================================

    /// **THE #163 RESCALE: the overall mean rate is INDEPENDENT of `p_inv`.**
    ///
    /// ⛔ This is the whole content of the invariable-sites parameterisation and it is three lines from
    /// the code it pins. The invariant class contributes rate 0 with weight `p_inv`, so without the
    /// `1/(1−p_inv)` rescale on the variable classes the tree's effective length would SHRINK as
    /// `p_inv` rises — and the chain would compensate by inflating every branch, silently trading one
    /// parameter for another. With the rescale, `Σ_b w_b · rate_b == 1` for every `p_inv`.
    ///
    /// ⚠ Asserted across `p_inv` AND across `K`, because the rescale and the `(1−p_inv)/K` weight are a
    /// pair: either one alone gives a mean rate that is right at exactly one `K`.
    #[test]
    fn the_invariable_sites_rescale_keeps_the_mean_rate_at_one() {
        for &pv in &[0.0f64, 0.1, 0.35, 0.8] {
            for &k in &[1usize, 2, 4, 8] {
                let mix = MixtureCfg { p_inv: pv, gamma_alpha: 0.5, gamma_k: k, t_sub: 1.0, t_indel: 1.0 };
                let blocks = mix.blocks();
                let mut mean = 0.0f64;
                let mut mass = 0.0f64;
                for b in &blocks {
                    mass += b.weight;
                    mean += b.weight * match b.kind {
                        RateBlockKind::Invariant => 0.0,
                        RateBlockKind::Scaled(r) => r,
                    };
                }
                assert!((mass - 1.0).abs() < 1e-12, "p_inv={pv} K={k}: weights sum to {mass}");
                assert!((mean - 1.0).abs() < 1e-9, "p_inv={pv} K={k}: mean rate {mean} != 1");
            }
        }
        // ⛔ NON-VACUITY: the rescale must actually CHANGE the per-class rates, or "mean = 1" would
        //    hold trivially because nothing was scaled.
        let no_inv = MixtureCfg { p_inv: 0.0, gamma_alpha: 0.5, gamma_k: 4, t_sub: 1.0, t_indel: 1.0 };
        let with_inv = MixtureCfg { p_inv: 0.5, gamma_alpha: 0.5, gamma_k: 4, t_sub: 1.0, t_indel: 1.0 };
        let rate_of = |m: &MixtureCfg| -> Vec<f64> {
            m.blocks().iter().filter_map(|b| match b.kind {
                RateBlockKind::Scaled(r) => Some(r),
                _ => None,
            }).collect()
        };
        let (a, b) = (rate_of(&no_inv), rate_of(&with_inv));
        assert_eq!(a.len(), b.len(), "the two mixtures have different class counts");
        assert!(a.iter().zip(b.iter()).any(|(x, y)| (x - y).abs() > 1e-6), "p_inv=0.5 did not rescale any rate");
        // And the scaling is exactly 1/(1−p_inv).
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((y - x / 0.5).abs() < 1e-9, "rescale {y} != {x}/(1−0.5)");
        }
    }

    /// **The BLOCK STRUCTURE: the invariant class comes FIRST, and only when `p_inv > 0`.**
    ///
    /// ⛔ Order is load-bearing, not cosmetic: the blocks index the augmented `C·A` alphabet, so the
    /// observation table's state numbering and every leaf light-up are written against this order.
    /// ⚠ And `p_inv == 0` must produce NO invariant block at all rather than one at weight zero —
    /// a zero-weight block would still widen `C`, changing the augmented alphabet size and therefore
    /// the obs table, for a class that contributes nothing.
    #[test]
    fn the_invariant_block_is_first_and_absent_at_zero_p_inv() {
        for &k in &[1usize, 4] {
            let none = MixtureCfg { p_inv: 0.0, gamma_alpha: 0.5, gamma_k: k, t_sub: 1.0, t_indel: 1.0 };
            let blocks = none.blocks();
            assert_eq!(blocks.len(), k, "p_inv=0 K={k}: {} blocks, expected {k}", blocks.len());
            assert!(
                !blocks.iter().any(|b| matches!(b.kind, RateBlockKind::Invariant)),
                "p_inv=0 K={k} still carries an invariant block"
            );

            let some = MixtureCfg { p_inv: 0.3, gamma_alpha: 0.5, gamma_k: k, t_sub: 1.0, t_indel: 1.0 };
            let blocks = some.blocks();
            assert_eq!(blocks.len(), k + 1, "p_inv>0 K={k}: {} blocks, expected {}", blocks.len(), k + 1);
            assert!(matches!(blocks[0].kind, RateBlockKind::Invariant), "the invariant block is not FIRST");
            assert!((blocks[0].weight - 0.3).abs() < 1e-12, "the invariant weight is {}", blocks[0].weight);
            // The block count is what `peel_blocks()` reports — the canonical `C`.
            assert_eq!(some.peel_blocks(), k + 1, "peel_blocks disagrees with blocks()");
        }
    }
}

/// ★ **W12-105 — the observed→augmented INVERSION (`ts/__tests__/sequence.test.ts`).**
///
/// THE SUBJECT: `ts/sequence.ts:403 invertObservedSym` and `:422 LatentAlphabetMapping` — the two
/// halves of "which augmented states project to this observed residue?", which is what a leaf
/// light-up needs.  ⛔ **Neither NAME exists in Rust, and that is correct rather than a gap**: the
/// port carries the inversion as DATA ([`ObsTable`], a CSR) instead of as a function to be inverted
/// at use, so `ObsTable::compound(m, a)` IS `LatentAlphabetMapping(alph, m)` already inverted.  The
/// reference inverts a closure; this crate's HARD RULE forbids storing one.
///
/// ⇒ what is ported is the SEMANTICS, pinned against the reference's own expected values.
///
/// ⚠⚠ **TWO of the suite's blocks are DECLARED NOT PORTED, on a MEASUREMENT: `lookupSymIndex` and
/// `symbolsToSequence` are DEAD TypeScript.**  ✔ `grep` across `ts/` excluding `__tests__` and
/// `sequence.ts` itself finds their only mention in `ts/unit-census.ts` — i.e. in the register that
/// schedules this port, and nowhere else.  ⛔ Synthesising a Rust twin would be ADDING surface to the
/// port on the strength of a test, which is the opposite of what D13 asks for; and it is not filed as
/// a `DROPPED-BECAUSE` because the row is only PARTLY dead (`invertObservedSym` and
/// `LatentAlphabetMapping` both have live consumers — `felsenstein.ts`/`gamma.ts` and `raser.ts`).
/// The measurement is recorded here so the next reader does not re-derive it.
#[cfg(test)]
mod observed_inversion_tests {
    use super::*;

    /// Expand a CSR row: the augmented states observed residue `x` lights up, IN TABLE ORDER.
    fn row(t: &ObsTable, x: usize) -> Vec<u32> {
        let (lo, hi) = (t.offsets[x] as usize, t.offsets[x + 1] as usize);
        t.flat[lo..hi].to_vec()
    }

    /// TS `invertObservedSym: should correctly invert the observedSym function` — VERBATIM.  The
    /// reference inverts `j => j % 3` over an augmented alphabet of 9 and expects
    /// `{0:[0,3,6], 1:[1,4,7], 2:[2,5,8]}`; `ObsTable::compound(3, 3)` is that table.
    ///
    /// ⚠ The ORDER is asserted, not just the set.  A leaf light-up sums over the row, and f64 `+` is
    /// not associative, so re-ordering a row is a re-baseline of every chain that lights a degenerate
    /// or compound leaf — invisible to a set comparison.
    #[test]
    fn the_inversion_of_j_mod_three_matches_the_references_expected_map() {
        let t = ObsTable::compound(3, 3);
        assert_eq!(row(&t, 0), vec![0, 3, 6]);
        assert_eq!(row(&t, 1), vec![1, 4, 7]);
        assert_eq!(row(&t, 2), vec![2, 5, 8]);
        assert_eq!(t.aug(), 9, "the table must declare the augmented size the reference passed");
    }

    /// TS `LatentAlphabetMapping: creates an augmented alphabet and map` — the behavioural half.
    /// The reference builds `['A1','C1','G1','T1','A2','C2','G2','T2']` with
    /// `observedSym(j) = j % 4`; the port keeps no augmented NAMES (they are display-only and nothing
    /// reads them), so what is checked is the projection those names encode.
    #[test]
    fn the_latent_mapping_projects_each_augmented_state_to_its_base_residue() {
        let (m, a) = (2usize, 4usize);
        let t = ObsTable::compound(m, a);
        // Reconstruct the reference's `observedSym` FROM the table: residue x lights j ⟺ observedSym(j)=x.
        let mut observed_of = vec![usize::MAX; m * a];
        for x in 0..a {
            for &j in row(&t, x).iter() {
                assert_eq!(observed_of[j as usize], usize::MAX, "state {j} is claimed by two residues");
                observed_of[j as usize] = x;
            }
        }
        // The reference's eight explicit expectations: A1..T1 → 0..3, A2..T2 → 0..3.
        assert_eq!(observed_of, vec![0, 1, 2, 3, 0, 1, 2, 3]);
    }

    /// ⛔ **THE PARTITION PROPERTY, which the reference's fixtures do not state and which is what a
    /// leaf light-up actually depends on**: every augmented state is claimed by EXACTLY ONE observed
    /// residue.  A table that dropped a state would under-light a leaf (a silently smaller
    /// likelihood, never an error); one that double-claimed would double-count it.
    ///
    /// ⚠ This holds for `compound` by construction but NOT for `iupac`, where a degenerate code
    /// legitimately lights several base states — so the property is asserted over the family it is
    /// true of, and the IUPAC family's own coherence is `b3_obs_coherence_tests`' business.
    #[test]
    fn the_compound_inversion_partitions_the_augmented_alphabet() {
        for (m, a) in [(1usize, 4usize), (2, 4), (3, 3), (4, 20), (7, 2)] {
            let t = ObsTable::compound(m, a);
            let mut seen = vec![0usize; m * a];
            for x in 0..a {
                for &j in row(&t, x).iter() {
                    seen[j as usize] += 1;
                }
            }
            assert!(
                seen.iter().all(|&c| c == 1),
                "m={m} a={a}: the inversion is not a partition ({seen:?})"
            );
            assert_eq!(t.aug(), m * a);
        }
    }

    /// ★ **m = 1 REDUCES to the identity**, which is the anchor the whole compound family rests on:
    /// a one-class RASER chain must light exactly the residue it observed, or every non-mixture peel
    /// through this table would be wrong.
    #[test]
    fn one_latent_class_is_the_identity_inversion() {
        let t = ObsTable::compound(1, 20);
        for x in 0..20 {
            assert_eq!(row(&t, x), vec![x as u32], "residue {x} does not light itself alone");
        }
    }
}
