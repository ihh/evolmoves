# IMPLEMENTATION PLAN — history-overlay refactor (INC-O2 item 10)

Bit-safe (Audit-tier 0.00e+0) elimination of per-candidate `History` deep-copies on the reattach / BMTR / align hot path. The four facets agree on the shape; below is the reconciled, staged, editable plan.

---

## 0. The one simplification that drives the whole design

Of the five `History` fields (`engine/history.rs:42-49`), **only `pairwise` and `seqs` are O(N·L)**; `tree`, `branch_length`, `seq_len` are all O(N) (u64 / f64 / usize). And for every in-scope candidate `h'` (reattach, BMTR, align), the diff vs the shared base is (surgery-diff facet):

| field | delta for reattach `h'` | cost |
|---|---|---|
| `tree` | −`(l,n)`, +`(l,m)`,`(m,n)`,`(m,x)` | O(N) — **materialize cheaply** |
| `branch_length` | same 1 del / 3 add (+ dated overwrite, `regraft.rs:440`) | O(N) — **materialize cheaply** |
| `seq_len` | +`m` | O(N) — **materialize cheaply** |
| `pairwise` | −`(l,n)`, +3 fresh O(L) Vecs | **share base, diff 3 entries** |
| `seqs` | **0 changes** | **share base, never diff** |

So the overlay only needs to avoid cloning **`pairwise` and `seqs`**; the three small maps can be materialized owned per candidate at O(N). `seqs` is pure pass-through in v1 (no in-scope move edits it — the `summed_out.rs:239` insert and `trait_ctmc.rs:124` whole-clone are explicitly out of scope, §5). Iteration order is **not** an obligation (bit-safety facet §2: every consumer sorts/canonicalizes — `indel.rs:135-137`, `tree.rs:76-86` — before any float-sum/rng/hash), which removes the usual COW landmine entirely.

---

## 1. Overlay representation (the concrete types to build)

Add to `engine/history.rs` (keeps `History` the concrete resident type — no viral lifetimes):

```rust
pub(crate) struct HistoryOverlay {
    base_c: Rc<History>,                 // history_ik (contracted: i–k joined, m=j & x removed)
    base_x: Rc<History>,                 // history_x  (pruned subtree; disjoint node space)
    tree_add: SmallVec<[BranchKey; 3]>,  // (l,m),(m,n),(m,x)  — orientation-robust ({e,f}={l,n}, carried_clv.rs:84,95)
    tree_del: BranchKey,                 // (l,n)
    bl:       SmallVec<[(BranchKey, f64); 4]>,   // 3 added (+ dated (i,k) overwrite, regraft.rs:440)
    seqlen_m: (Node, usize),
    pw:       SmallVec<[(BranchKey, Vec<[usize;2]>); 3]>,   // the only O(L) owned data
}
```

Accessor trait (the single seam the hot readers consume):

```rust
pub(crate) trait HistoryRead {
    fn tree_set(&self) -> Cow<'_, Tree>;          // History → Borrowed; overlay → Owned O(N) set
    fn branch_length_get(&self, bk: BranchKey) -> Option<f64>;
    fn seq_len_get(&self, n: Node) -> Option<usize>;
    fn seqs_get(&self, n: Node) -> Option<&[u32]>;
    fn pairwise_get(&self, bk: BranchKey) -> Option<&[[usize;2]]>;
    fn pairwise_entries(&self) -> impl Iterator<Item = (BranchKey, &[[usize;2]])>;  // log_indel whole-map
}
impl HistoryRead for History { … }         // trivial passthrough; keeps the resident path concrete
impl HistoryRead for HistoryOverlay { … }   // diff → tombstone → base_c → base_x
impl HistoryOverlay { fn materialize(&self) -> History { … } }   // escape hatch; install + any un-ported consumer
```

Accessor rule (the bit-safety contract, bit-safety facet §2): **every** accessor resolves in one order — *diff → tombstone(`tree_del`) → `base_c` → `base_x`* — so the key SET presented by `tree_set()`, `pairwise_entries()`, `branch_length_get`, and `get_tree_nodes` (derived from `tree_set()`) are mutually consistent. `tree_set()` = `(base_c.tree ∪ base_x.tree ∪ tree_add) − {tree_del}`.

**Why this design** (vs the facet's alternatives): per-field `Cow<History>` (design b) degrades to a full clone precisely on reattach (it touches ~all fields) and makes `'a` viral through `PgaBreakdown`/`MoveCtx`/the accept-install; a full `HistoryView`/trait-ify of all ~159 `&History` sites (design c) is maximal churn. This two-base-`Rc` + small-diff + ~6-reader trait is the least-invasive bit-safe form, and it leaves `directed_topology`/`postorder`/`canonical_root`/`get_tree_nodes` (`tree.rs:52,72`) **unchanged** — they keep taking `&Tree`, fed the cheaply-materialized `tree_set()`.

---

## 2. Signature changes — what moves, what stays

**Becomes generic `<H: HistoryRead>` / takes `&impl HistoryRead` (the ~8 hot readers):**
- `build_msa` — `history.rs:211` (reads tree, seq_len, pairwise)
- `build_felsenstein_params` / `_mixture` / `_profile_mixture` — `likelihood.rs:77,~200,~320` (reads tree→`directed_topology`, branch_length)
- `log_sub_history_mix` + leaf-residue extraction — `likelihood.rs:383,756-762` (reads seqs by `(node,pos)` with `pos<len` guard)
- `log_indel_history` / `mixfrag_indel_score` — `indel.rs:126,166` (whole-map `pairwise_entries`, tree, branch_length, seq_len)
- `midpoint_seqm_edge_peel` — `align/kernels.rs:214` (contracted + h_m: all five)
- `column_content_key` — `kernels.rs:102` + `oriented_pairs`/`get_pair` — `kernels.rs:876-886`, `attach.rs:436`
- `build_carried_hprime` → returns `HistoryOverlay`; `CarriedClvScorer::score_edge`/`score_external_hprime` — `carried_clv.rs:78,460,586`
- `log_bl_prior` / `engine_prior` — `target.rs:12` (iterates whole branch_length; generic from B2 for the per-candidate weight fold, `moves.rs:228,276,295`)

**Stays concrete `&History` / `&Tree` (materialize at the boundary):**
- `directed_topology`, `postorder_from_dir`, `canonical_root`, `get_tree_nodes` — `tree.rs:52,72` (fed `tree_set()`)
- all surgery primitives `delete_branch`/`add_branch`/`split_branch`/`merge_branches` — `surgery.rs:32-150` (they *construct* fresh `History`)
- the Felsenstein kernels `column_log_prob_probspace` / `updown_*` — `kernels/felsenstein_probspace.rs:234+` (take `&FelsensteinParams`, never a History — confirmed consumption facet §3)
- `trait_log_likelihood` (`trait_ctmc.rs:119`), serializers/`run.rs`/`postproc.rs`/`summed_out.rs` — call `overlay.materialize()`

---

## 3. Staged increments (each independently gate-able)

### Stage A — no new types, pure restructuring + Rc sharing

**A1 — MINIMAL FIRST INCREMENT (one clone site): Rc the scorer base.** `CarriedClvScorer.base: History` → `Rc<History>` (`carried_clv.rs:253,391-392`) and `obs_table` → `Rc<ObsTable>` (`:414`). `new()` takes `Rc<History>`; the move driver builds one `Rc` per distinct host and hands `Rc::clone` to the fwd+rev **selection** scorer (`attach.rs:242,338`) and the fwd+rev **weight** scorer (`moves.rs:209,279`). Because `Rc<History>` derefs to `&History`, **no reader changes**. Bit-safe by the most trivial argument (shared identical bytes). Collapses the 4 base clones/move (clone-sites #2). This proves the gate loop + the Rc pattern B2 reuses. Gate: `-t "(D3)"`.

**A2 — LICM hoist of the candidate-invariant sub-histories.** In `reattach_mtm_move` / `batch_reattach_move`, compute `history_x` + `history_ik` (= `delete_branch` + `merge_branches`, currently redone every try at `regraft.rs:435-436`) **once per reattach direction** and reuse across the K fwd + (K−1) rev tries (`moves.rs:218-231,285-298`); add a `prune_graft_align_forward` arg accepting pre-contracted `&history_ik`/`&history_x`. Bit-safe by x−x construction (inputs `(i,j,x)`+base identical every try — bit-safety facet §1). Removes `(2K−2)` `delete`+`merge` clone-pairs/direction and is the Rc-shared base B2 wraps. Gate: `-t "(D3)"` + `-t "BMTR"`.

### Stage B — the overlay type (the dominant #1 win)

**B1 — overlay in attachment SELECTION (the O(N²·L) offender, clone-sites #1).** `build_carried_hprime` (`carried_clv.rs:78-97`) returns `HistoryOverlay` over the A2-hoisted `Rc<history_ik>`/`Rc<history_x>` instead of a materialized `History`; `score_edge` (`carried_clv.rs:460-504`) reads it through `HistoryRead` (its `build_msa` `:494` + `hp.seqs` `:500-504`). Make `build_msa` + `build_felsenstein_params*` + the leaf-residue read generic first (they are shared with B2). This kills the per-candidate clone+MSA across every candidate × fwd+rev selection pass. **Turn on the materialize guard** (§5). Gate: `-t "(D3)"`.

**B2 — overlay in the WEIGHT path (clone-sites #3, #7).** `PgaBreakdown.h_prime: History` → `HistoryOverlay` (`regraft.rs:92`); `prune_graft_align_forward`'s `split_and_align`→`split_branch`+`add_branch` (`regraft.rs:435-479`, `triad.rs:514,579`) produces the diff instead of surgery. The fwd Vec now retains K small overlays, not K full Histories (`moves.rs:224-231`). Make `log_sub_history_mix`, `log_indel_history`/`mixfrag`, `midpoint_seqm_edge_peel`, `engine_prior`/`log_bl_prior` generic. Winner materializes once at `moves.rs:252,318` (`*history = h_prime`). Include the Mode-2 dated overwrite (`regraft.rs:440`) as a `bl` diff entry. BMTR (#7) falls out of this for free. Gate: `-t "(D3)"`, `-t "BMTR"`, `-t "§29"` (dated).

**B3 — align family (clone-sites #4, #5).** `align_branch_move` (`moves.rs:282-283`): overlay = `Rc<history>` base + single `pw[bk]` diff (the facet-identified ideal case); score through the accessor, materialize on accept. `align_node_move` (`moves.rs:847-856`) likewise. Gate: the align suites + `-t "§A2"`.

**Explicitly OUT of scope** (keep concrete `History` + `materialize`, surfaced per "don't silently reduce scope"): FBD-SA reversible-jump toggle (`timetree/densities.rs:681-745` — rewires tree membership + seq_len), `trait_ctmc.rs:124` whole-clone rate-scale, `summed_out.rs:239` seqs insert, and the clone-then-revert branch-length/slice moves (`target.rs:399-484`, `basic_moves.rs:93-104`, `moves.rs:1262-1272`) — these mutate/clone cheaply and are not the hot offender.

---

## 4. Biggest bit-safety risk + how it's caught

**A silent key-set leak** (bit-safety facet §5): if one accessor honors `tree_del` but another leaks it (e.g. `pairwise_get` hides `(l,n)` while `tree_set()` still yields it from `base_c`), `directed_topology`/`get_tree_nodes` (`tree.rs:52,72`) build a *different-but-finite* canonical tree → a finite-but-**wrong** `log_hr`. This does **NOT** trip the native==wasm O0b gate — `trajectory_fnv1a` (`run.rs:501-518`) digests only `move_type`/`log_hr.to_bits()`/`accepted`/`final_rng_state`, never a History field — so it surfaces **only** as a nonzero `maxHRΔ` at the engine-logsub-parity backstop: exactly the "machine-precision residual is a canary" trap. (The field-skew variant instead *panics* via index reads `h.pairwise[&bk]`/`h.seqs[&lo]` in `summed_out.rs:82-120`/`postproc.rs:57` — louder but only on those paths.)

**Mitigation (bake in with B1, keep through B3):** under `debug_assert`, assert `overlay.materialize()` equals the from-scratch `build_carried_hprime(...)` / `split_and_align(...)` result **field-for-field** — the same discipline as the existing hoist assertion at `regraft.rs:558-562`. Any accessor/tombstone/key-set skew then fails in debug *before* it can masquerade as a float-noise canary. Run with `--features cli` debug build through the targeted gates, then the release backstop.

**Gating cadence** (per memory): targeted `-t` per increment (`(D3)` selection, `BMTR` weight, `§29` dated, the `§A2`/align suites); the full ~90-min engine-logsub-parity backstop **once per batch** (A1+A2 together; then B1; then B2+B3) — must stay **exactly 0.00e+0** at `ExecMode::Audit` (the default). Never run jest concurrently with the backstop. This is a bit-neutral refactor — no re-baseline is permitted; a nonzero Δ means a real leak, not noise.

---

## 5. Intricacy / effort / staging call (honest)

**Stage A is low-risk, high-ratio, do it first and standalone.** A1 is ~1 field + call-site threading, bit-safe by Rc sharing; A2 is one loop restructure + one signature arg, bit-safe by x−x. Together ~0.5–1 day, no new types, and they de-risk the gate loop and hand B2 its `Rc`-shared contracted base. Ship and gate them before touching the overlay.

**Stage B is the intricate part — stage it B1 → B2 → B3, one gated increment each.** The cost is the new `HistoryOverlay`/`HistoryRead` + making ~8 readers generic + the accessor-resolution discipline + the materialize guard. The hard correctness surface is small (key-set consistency across accessors) but unforgiving (silent canary), so the `debug_assert` materialize-equality guard is non-negotiable and the backstop must gate each B step. B1 alone captures the dominant O(N²·L) selection win; B2 captures the K-try/BMTR weight win; B3 is the smaller, cleanest align wins. Estimate B at multi-day, high-attention. **Do not attempt the overlay in one shot** — each reader you make generic is a backstop-gated step, and B1 is independently valuable if B2/B3 slip.

**Start-here:** A1 at `carried_clv.rs:392,414` + its four construction sites (`attach.rs:242,338`, `moves.rs:209,279`).