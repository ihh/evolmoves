//! `--families` — the multi-family collection driver (F2.8 linkage, `\secref{linkage}`).
//!
//! `-i` plus each `--families` file is a COLLECTION of families that SHARE the canonical
//! substitution+indel parameters, each sampling its OWN tree + alignment.  Port of
//! `ts/multifamily-mcmc.ts runMultiFamilyMCMC`.
//!
//! ★ **This lives in the `[[bin]]` crate, beside `replica.rs`, deliberately.**  Both are multi-chain
//! DRIVERS over `run_mcmc_native`: they orchestrate blocks, they do not compute a likelihood.  Keeping
//! them out of the lib means the engine (and therefore the wasm artifact) is untouched by this
//! workstream — which is also why this increment owes no wasm rebuild.
//!
//! ## Scope — the REFERENCE's own first cut, mirrored
//!
//! ✔ MEASURED in `ts/cli/evolmoves.ts runFamiliesMode`, which refuses four things BY NAME:
//! `--replica`, `--time-tree`, `--auto`/`--target-ess`, `--sample-cmixture`.  ⛔ The port targets THAT
//! cut.  The general case is scope the reference does not itself have.
//!
//! ## This increment (F-1): the UNCOUPLED path only
//!
//! With no shared ('global') slots the families are INDEPENDENT, so the driver is a loop.  The
//! coupled path — a shared-parameter MH accepted over `Σ_f ΔLL` — is F-4 and is refused by name until
//! it exists, rather than silently running families that were asked to share parameters as if they
//! did not.

use evolmoves::engine::linkage::{link_shared, LinkageSpec};
use evolmoves::engine::{HistoryData, MoveChainOut, NativeRunConfig};

/// TS `FAMILY_SEED_STRIDE` (`multifamily-mcmc.ts:133`) — the golden-ratio stride that decorrelates
/// the per-family seeds.
pub(crate) const FAMILY_SEED_STRIDE: u32 = 0x9e37_79b9;

// ============================================================================
// The GLOBAL-slot registry — increment 2 of `doc/proposals/rust-slot-scope-for-families.md`.
//
// ⛔⛔ THIS IS THE CONDITION THE OWNER ATTACHED TO APPROVING THE SHIPPED DESIGN.  The coupled path
// runs N `EngineState`s with DUPLICATED global residents, which is equivalent to one shared resident
// *only while the global move is the sole writer of global slots*.  The approval (Ian, 2026-12-15)
// was explicit that duplication is acceptable "on the explicit understanding that its invariant is
// only safe BECAUSE the `writes` declaration makes it checkable".
//
// ⛔ WHAT IT REPLACES, and why that shape was unsafe: the per-family block config zeroed FIVE
// weights by hand (`w_indel_kappa`, `w_indel_rate`, `w_indel_r`, `gtr.w_freq`, `gtr.w_exch`) with
// nothing relating that list to the set of slots actually shared.  Add a sixth shared parameter and
// NOTHING fails — each family would walk its own copy of a shared parameter, which is not a slower
// chain but a DIFFERENT stationary law (`globalPrior^F` instead of `globalPrior`).  This estate has
// measured that drift class 7 for 7.
//
// ★ WHAT IS CHECKED, and what is not.  CHECKED: every weight field named here exists on the config
// it is applied to (the compiler, since the suppression ASSIGNS through the field); the suppression
// zeroes exactly the union of the declared fields, and the runtime assertion re-reads the config
// AFTER it is built, so a later edit that re-enables one PANICS rather than sampling; and the
// user-visible note, the suppression and the `LinkageSpec` all read ONE function.  ⚠ NOT CHECKED: a
// slot that SHOULD be global and is simply absent from this table — no mechanism can know the
// modeller's intent.  That is why `coupled` is itself derived from the same table rather than from a
// parallel flag ladder: a new shared parameter is added in one place or it is not shared at all.
//
// ⛔ A `writes` declaration on all 89 move arms was DESIGNED AND REJECTED here, on a measurement:
// ✔ only 13 of the 50 term-op arms assign a resident field inside their own accept block — the rest
// delegate to a helper taking `&mut` (`cat_repair_accept_fold` and friends), so an
// "an arm declares what it assigns" census would be VACUOUS for them and would have to be trusted
// by hand exactly where it matters most.  The weight-suppression invariant is narrower AND fully
// checkable, and it is the property the approval actually named.
// ============================================================================

/// One shared ("global") slot, and the move-weight fields that WRITE it.
///
/// The slot name is the REFERENCE's (`ts/factor-registry.ts` `stateSchema`), because it is what the
/// user-visible note prints and what a `LinkageSpec` is keyed by — `\secref{linkage}` makes scope a
/// runtime configuration over slot NAMES, never over term identity.
pub(crate) struct GlobalSlot {
    pub(crate) slot: &'static str,
    /// Human-readable `NativeRunConfig` (or `GtrCfg`) field names, for the census and the panic
    /// message.  ⚠ Prose, not a handle: the SUPPRESSION assigns through the real fields, so the
    /// compiler owns that half and this list exists to make the panic legible and the census able to
    /// state WHICH mover was left live.
    pub(crate) weight_fields: &'static [&'static str],
}

/// ⛔ The two families the shipped coupled path supports.  A third entry here is the whole of
/// "add a shared parameter" — `global_slots`, the note, the suppression and the refusal all read it.
pub(crate) const GLOBAL_SLOTS_INDEL: &[GlobalSlot] = &[GlobalSlot {
    slot: "indel.rates",
    weight_fields: &["w_indel_kappa", "w_indel_rate", "w_indel_r"],
}];
pub(crate) const GLOBAL_SLOTS_GTR: &[GlobalSlot] = &[
    GlobalSlot { slot: "gtr.exchangeabilities", weight_fields: &["gtr.w_exch"] },
    GlobalSlot { slot: "gtr.frequencies", weight_fields: &["gtr.w_freq"] },
    // ⚠ CONFIGURATION, not sampler state — it rides the same slot channel because the reference puts
    // it in `stateSchema` "so the term reads it as a field rather than capturing it in a closure"
    // (its own words).  It therefore has NO mover, and an empty `weight_fields` is the correct
    // declaration rather than an omission: the census requires the empty case to be DELIBERATE.
    GlobalSlot { slot: "gtr.normalize", weight_fields: &[] },
];
/// ★ The THIRD family, added 2026-12-21 after ✔ MEASURING that the reference pools it
/// (`Shared (global) parameters: mixfrag.mixture`) while the native was running N INDEPENDENT
/// families — each walking its own copy, i.e. targeting `mixfragPrior^F`.  ⚠ ONE slot carrying BOTH
/// halves of the mixture `{(r_f, w_f)}`, because that is how the reference names it: a single
/// `mixfrag.mixture` slot with two movers, not one slot per half.
pub(crate) const GLOBAL_SLOTS_MIXFRAG: &[GlobalSlot] = &[GlobalSlot {
    slot: "mixfrag.mixture",
    weight_fields: &["mixfrag.sample.ext_weight", "mixfrag.sample.weight_weight"],
}];
/// ★ The FOURTH family (F-7).  ⚠ FIVE slots, because MixDom’s shared state spans BOTH likelihood
/// factors: per-domain equilibria and exchangeabilities (substitution), per-domain indel rates, and
/// the two top-level scalars.  The reference names them exactly this way.
pub(crate) const GLOBAL_SLOTS_MIXDOM: &[GlobalSlot] = &[
    GlobalSlot { slot: "mixdom.sub.frequencies", weight_fields: &["mixdom_term.w_freq"] },
    GlobalSlot { slot: "mixdom.sub.exchangeabilities", weight_fields: &["mixdom_term.w_exch"] },
    GlobalSlot { slot: "mixdom.indel", weight_fields: &["mixdom_term.w_indel_kappa", "mixdom_term.w_indel_rate"] },
    GlobalSlot { slot: "mixdom.top.kappa", weight_fields: &["mixdom_term.w_kappa_main"] },
    GlobalSlot { slot: "mixdom.top.nu", weight_fields: &["mixdom_term.w_nu"] },
];

/// The slots a coupled run actually shares, in the reference's own order.
///
/// ★ ONE function, three consumers: the user-visible note, the `LinkageSpec` handed to
/// `resolve_scope`, and the suppression's own assertion.  Before this they were three hand ladders
/// over the same flags, and only the note was ever read.
pub(crate) fn global_slots(cfg: &NativeRunConfig) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = Vec::new();
    if shares_indel(cfg) {
        v.extend(GLOBAL_SLOTS_INDEL.iter().map(|g| g.slot));
    }
    if cfg.gtr.is_some() {
        v.extend(GLOBAL_SLOTS_GTR.iter().map(|g| g.slot));
    }
    if shares_mixfrag(cfg) {
        v.extend(GLOBAL_SLOTS_MIXFRAG.iter().map(|g| g.slot));
    }
    if shares_mixdom(cfg) {
        v.extend(GLOBAL_SLOTS_MIXDOM.iter().map(|g| g.slot));
    }
    v
}

/// The MixDom parameters are shared only when they are TRAINED.  ⚠ A FIXED `--mixdom` model is
/// shared as CONFIGURATION — like the `-m` rates — which is the uncoupled case.  ✔ The predicate is
/// the TRAIN weights, not the flag: `mixdom_d3f1_term_wire(.., train)` sets all six to 1.0 or all six
/// to 0.0, so a zero `w_freq` IS "`--mixdom`, not `--sample-mixdom`".
pub(crate) fn shares_mixdom(cfg: &NativeRunConfig) -> bool {
    cfg.mixdom_term.as_ref().is_some_and(|w| {
        w.w_freq > 0.0 || w.w_exch > 0.0 || w.w_indel_kappa > 0.0
            || w.w_indel_rate > 0.0 || w.w_nu > 0.0 || w.w_kappa_main > 0.0
    })
}

/// The fragtype mixture is shared only when it is SAMPLED.  ⚠ A FIXED `--mixfrag` mixture is shared
/// too, but as CONFIGURATION — like the `-m` rates, it needs no mover and no pooled accept, which is
/// the uncoupled case and prints a different note.
pub(crate) fn shares_mixfrag(cfg: &NativeRunConfig) -> bool {
    cfg.mixfrag.as_ref().and_then(|m| m.sample.as_ref()).is_some()
}

/// The indel rates are shared only when they are SAMPLED — with no indel mover the families share
/// the FIXED `-m` rates, which is the uncoupled case and prints a different note.
pub(crate) fn shares_indel(cfg: &NativeRunConfig) -> bool {
    cfg.indel_prior_h > 0.0
        && (cfg.w_indel_kappa > 0.0 || cfg.w_indel_rate > 0.0 || cfg.w_indel_r > 0.0)
}

/// The `LinkageSpec` for this run — `resolve_scope`'s first PRODUCTION consumer.
///
/// ⛔ Until this existed, `engine::linkage` was a declaration nothing read (the `slot_names()`
/// shape this estate keeps recording): `resolve_scope` had ZERO non-test callers while the coupled
/// path decided sharing from a hand ladder over flags.
pub(crate) fn linkage_for(cfg: &NativeRunConfig) -> LinkageSpec {
    link_shared(global_slots(cfg).into_iter().map(|s| s.to_string()))
}

/// Zero every per-family mover that writes a global slot, and say so through the type system where
/// possible: `gtr` is `Option`, so its half only applies when a GTR resident exists.
pub(crate) fn suppress_global_movers(c: &mut NativeRunConfig) {
    c.w_indel_kappa = 0.0;
    c.w_indel_rate = 0.0;
    c.w_indel_r = 0.0;
    if let Some(g) = c.gtr.as_mut() {
        g.w_freq = 0.0;
        g.w_exch = 0.0;
    }
    if let Some(sm) = c.mixfrag.as_mut().and_then(|m| m.sample.as_mut()) {
        sm.ext_weight = 0.0;
        sm.weight_weight = 0.0;
    }
    // ⚠ `w_resample` is DELIBERATELY left live: ψ (the within-gap ordering) is PER-FAMILY state the
    //   block is supposed to sample.  Only the six shared PARAMETER movers are suppressed.
    if let Some(w) = c.mixdom_term.as_mut() {
        w.w_freq = 0.0;
        w.w_exch = 0.0;
        w.w_indel_kappa = 0.0;
        w.w_indel_rate = 0.0;
        w.w_nu = 0.0;
        w.w_kappa_main = 0.0;
    }
}

/// ★ THE INVARIANT, re-read from the BUILT config rather than assumed from the call above it.
///
/// ⛔ It PANICS rather than refusing, deliberately: reaching here with a live global mover means the
/// per-family blocks are about to walk F independent copies of a shared parameter, which produces a
/// plausible output file at exit 0 under the WRONG stationary law.  A loud abort is the only outcome
/// that cannot be mistaken for a working run.
pub(crate) fn assert_global_movers_suppressed(c: &NativeRunConfig) {
    // ★ The weight VALUES are read here, but WHICH names can appear comes from the registry's own
    //   `weight_fields` — so a declared field that no branch below tests is a compile-time-visible
    //   inconsistency (the registry claims a mover this function cannot see) rather than a silent one.
    let declared: Vec<&'static str> = GLOBAL_SLOTS_INDEL
        .iter()
        .chain(GLOBAL_SLOTS_GTR.iter())
        .chain(GLOBAL_SLOTS_MIXFRAG.iter())
        .chain(GLOBAL_SLOTS_MIXDOM.iter())
        .flat_map(|g| g.weight_fields.iter().copied())
        .collect();
    let mut live: Vec<&'static str> = Vec::new();
    let mut seen: Vec<&'static str> = Vec::new();
    let mut check = |name: &'static str, w: f64| {
        seen.push(name);
        if w != 0.0 {
            live.push(name);
        }
    };
    check("w_indel_kappa", c.w_indel_kappa);
    check("w_indel_rate", c.w_indel_rate);
    check("w_indel_r", c.w_indel_r);
    if let Some(g) = c.gtr.as_ref() {
        check("gtr.w_freq", g.w_freq);
        check("gtr.w_exch", g.w_exch);
    }
    if let Some(sm) = c.mixfrag.as_ref().and_then(|m| m.sample.as_ref()) {
        check("mixfrag.sample.ext_weight", sm.ext_weight);
        check("mixfrag.sample.weight_weight", sm.weight_weight);
    }
    if let Some(w) = c.mixdom_term.as_ref() {
        check("mixdom_term.w_freq", w.w_freq);
        check("mixdom_term.w_exch", w.w_exch);
        check("mixdom_term.w_indel_kappa", w.w_indel_kappa);
        check("mixdom_term.w_indel_rate", w.w_indel_rate);
        check("mixdom_term.w_kappa_main", w.w_kappa_main);
        check("mixdom_term.w_nu", w.w_nu);
    }
    // ⛔ Every DECLARED mover must be one this function actually inspects — otherwise the registry
    //    would name a suppression nobody performs, which is the exact drift it exists to close.
    //    (Skipped when there is no GTR resident: its two fields are then legitimately absent.)
    let present = |d: &str| -> bool {
        if d.starts_with("gtr.") { c.gtr.is_some() }
        else if d.starts_with("mixfrag.") { c.mixfrag.as_ref().and_then(|m| m.sample.as_ref()).is_some() }
        else if d.starts_with("mixdom_term.") { c.mixdom_term.is_some() }
        else { true }
    };
    {
        for d in declared.iter().filter(|d| present(d)) {
            assert!(
                seen.contains(d),
                "GLOBAL_SLOTS_* declares the mover `{d}`, but assert_global_movers_suppressed does \
                 not inspect it — add the check, or the registry is claiming a suppression that is \
                 never verified"
            );
        }
    }
    assert!(
        live.is_empty(),
        "coupled --families: the per-family block still has LIVE movers on shared slots ({}). \
         Each family would walk its OWN copy of a shared parameter — that is not a slower chain, it \
         targets globalPrior^F instead of globalPrior. Add the mover to suppress_global_movers (and \
         its slot to GLOBAL_SLOTS_*), do not remove this assertion.",
        live.join(", ")
    );
}

/// The per-family DATA likelihood, `logSub + logIndel`, under a given parameter set.
///
/// ★ ONE evaluator for BOTH multi-family drivers.  Mode (a) (`run_families_coupled`) differences it
/// over the shared PARAMETERS; mode (b) (`sharedtree.rs`) differences it over the shared TREE and the
/// per-family rate multipliers.  They ask the same question of the same engine, so a second copy
/// would be the duplicated-derivation class — and the two would drift at exactly the ULP level that
/// makes a cross-tier byte gate fail for a reason nobody can localise.
///
/// ⛔ It is the FULL likelihood, never the part a move changes: the reference caches
/// `familyDataLogLik` whole and differences the cache, so a "just the moved factor" shortcut would
/// drop a term that cancels analytically but NOT in f64 (the Class-E pattern).
pub(crate) struct FamilyLikelihood {
    table: evolmoves::engine::ObsTable,
    mix: bool,
    gk: usize,
}

impl FamilyLikelihood {
    pub(crate) fn new(cfg: &NativeRunConfig) -> Self {
        Self {
            table: if cfg.gaps_as_missing || cfg.extended_obs {
                evolmoves::engine::ObsTable::iupac(&cfg.alphabet)
            } else {
                evolmoves::engine::ObsTable::legacy()
            },
            mix: cfg.has_gamma || cfg.has_invariable,
            gk: if cfg.has_gamma { cfg.gamma_k.max(1) } else { 1 },
        }
    }

    /// `sub_mix` is the family's `[p_inv, gamma_alpha]` pair, in `MoveChainOut::final_sub_mix` order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn of(
        &self, h: &HistoryData, sub_mix: [f64; 2], q: &[f64], pi: &[f64], lam: f64, mu: f64, r: f64,
        mixfrag: Option<&evolmoves::models::mixfrag::MixFragMixture>,
        mixdom: Option<(&evolmoves::engine::MixDomParamsR, &[(evolmoves::tree::Node, evolmoves::tree::Node, Vec<u8>)], &[(evolmoves::tree::Node, String)])>,
    ) -> f64 {
        // ⛔⛔ MIXDOM OWNS **BOTH** LIKELIHOOD FACTORS, so it REPLACES this sum rather than adding to
        //    it: the target is `exp(mixdom_forward_logz_ordered(H, ψ))` via the `withIndelOrdering`
        //    seam.  Scoring `logSub + logIndel` here for a MixDom collection would difference a
        //    quantity the per-family blocks are not sampling under — the #86/#90D wrong-factor class,
        //    which is why this arm comes FIRST.
        if let Some((p, psi, names)) = mixdom {
            return evolmoves::engine::mixdom_forward_logz_ordered_from_data(h, p, psi, names);
        }
        let ls = if self.mix {
            evolmoves::engine::engine_log_sub_gamma(h, q, pi, sub_mix[1], self.gk, sub_mix[0], &self.table)
        } else {
            evolmoves::engine::engine_log_sub(h, q, pi, &self.table)
        };
        ls + self.log_indel(h, lam, mu, r, mixfrag)
    }

    /// ⛔⛔ THE INDEL FACTOR IS DISPATCHED, NOT ASSUMED — the #86/#90D WRONG-FACTOR class.
    ///
    /// With a MixFrag mixture resident the indel likelihood is an OVERRIDE, not TKF92, so scoring
    /// `engine_log_indel` here would difference a factor the per-family blocks are not sampling
    /// under: the coupled sweep accepts on `Σ_f ΔLL_f`, and an `LL_f` built from the wrong factor
    /// gives a wrong stationary law at exit 0.  ⚠ `r` is DELIBERATELY unused in the override arm —
    /// MixFrag OWNS the fragment-extension parameter, which is why the engine auto-disables the
    /// r-slide when it is resident.
    fn log_indel(
        &self, h: &HistoryData, lam: f64, mu: f64, r: f64,
        mixfrag: Option<&evolmoves::models::mixfrag::MixFragMixture>,
    ) -> f64 {
        match mixfrag {
            Some(m) => evolmoves::engine::mixfrag_indel_score_from_data(h, lam, mu, &m.exts, &m.weights),
            None => evolmoves::engine::engine_log_indel(h, lam, mu, r),
        }
    }
}

/// TS `options.rounds ?? 8` — the number of (per-family block, global sweep) alternations.
pub(crate) const DEFAULT_ROUNDS: usize = 8;

/// The per-family seed, a PURE function of the family INDEX — TS's "F2.8 determinism firewall", so
/// the result is identical whether the families run serially or across a worker pool.
///
/// ⛔ **Family 0 keeps the BASE seed, and that is load-bearing**: it is what makes `N = 1` a literal
/// pass-through to a plain run, i.e. the master reduction this increment is anchored on.
///
/// ⚠ TS computes `(seed + f·STRIDE) >>> 0` in f64 and takes the result mod 2³², where this wraps at
/// each step.  They agree because `mod` distributes over `+` and `·`: `(a + (b mod 2³²)) mod 2³²` is
/// `(a + b) mod 2³²`.  Written out because the two spellings look like they could differ.
pub(crate) fn family_seed(base: u32, f: usize) -> u32 {
    if f == 0 { base } else { base.wrapping_add((f as u32).wrapping_mul(FAMILY_SEED_STRIDE)) }
}

/// Run N INDEPENDENT families — the uncoupled path (no shared global slots).
///
/// Port of `runMultiFamilyMCMC`'s serial loop: family `f` runs `run_mcmc_native` on its own history
/// at `family_seed(cfg.seed, f)`, everything else in the config unchanged.
///
/// ★ **THE MASTER REDUCTION**: at `N = 1` this is `run_mcmc_native(histories[0], cfg)` with the
/// config UNTOUCHED — `family_seed(s, 0) == s` — so a one-family collection is BIT-IDENTICAL to a
/// plain `mcmc` run.  The reference states the same guarantee in as many words (*"N=1, empty extra,
/// original seed ⇒ delegate with the ORIGINAL config object (no spread) so the call is a literal
/// pass-through to `runMCMC`"*), and `the_single_family_reduction_is_a_literal_pass_through` pins it.
pub(crate) fn run_families_uncoupled(
    histories: &[HistoryData],
    q_row_major: &[f64],
    pi: &[f64],
    cfg: &NativeRunConfig,
) -> Vec<MoveChainOut> {
    assert!(!histories.is_empty(), "run_families_uncoupled: empty family collection");
    histories
        .iter()
        .enumerate()
        .map(|(f, h)| {
            let mut c = cfg.clone();
            c.seed = family_seed(cfg.seed, f);
            evolmoves::engine::run_mcmc_native(h, q_row_major, pi, c)
        })
        .collect()
}

/// Ingest ONE `--families` file — the port of the reference's per-family loader.
///
/// ✔ MEASURED against `ts/cli/evolmoves.ts runFamiliesMode`, whose loader is deliberately NARROWER
/// than the primary input's: `parseStockholm` → `noteDegenerate` → `suppressDegree2Nodes` → a
/// validation WARNING.  Three consequences are ported as they stand rather than "improved":
///
/// 1. **A family file must carry its own `#=GF NH` tree.**  The reference calls `parseStockholm`,
///    NOT the tree-less `historyFromTreelessInput` path the primary `-i` gets, so a tree-less family
///    file is an error there too.  ⇒ this is NOT a narrowing of the reference.
/// 2. **Degree-2 suppression (Mode-1 un-rooting)** is applied, matching the primary input's own
///    `suppress_degree2_nodes` — the two must agree or the families would not be scored alike.
/// 3. **A validation failure is a WARNING, not a refusal** — again the reference's behaviour.  ⚠ It
///    looks like something to harden; do not, without changing the reference too.
fn ingest_family(
    path: &str,
    alphabet: &[String],
    tolerance: evolmoves::iupac::InputTolerance,
    quiet: bool,
) -> (HistoryData, Vec<String>, bool) {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| crate::util::die(format!("--families: read {path}: {e}")));
    let (newick_opt, rows) =
        evolmoves::io::parse_stockholm_min_opt(&text).unwrap_or_else(|e| crate::util::die(e));
    let Some(nwk) = newick_opt else {
        crate::util::die(format!(
            "--families: '{path}' has no `#=GF NH` tree.  A family file must carry its own tree — \
             the reference loads a family with `parseStockholm`, not the tree-less warm-start path \
             the primary `-i` input gets.  Run `evolmoves init` on it first."
        ))
    };
    let parsed = evolmoves::io::parse_tree_and_msa_tol(&nwk, &rows, alphabet, '-', tolerance)
        .unwrap_or_else(|e| crate::util::die(e));
    let h = evolmoves::engine::suppress_degree2_nodes(&parsed.history);
    if !quiet && h.edges.is_empty() {
        eprintln!("Warning: family '{path}' failed validation");
    }
    // ⛔ The family's OWN node names travel with it.  Writing a family's history against the
    //    PRIMARY's name table would mislabel every taxon whose id differs between the two files —
    //    silently, since the output would still be well-formed Stockholm.
    // ⛔⛔ And its `uses_extended` travels with it too.  Dropping that bit is what made a clean
    //    primary plus an IUPAC-bearing family PANIC: see `ingest_families`.
    (h, parsed.node_names, parsed.uses_extended)
}

/// Parse every `--families` file ONCE, returning the collection's histories, its per-family name
/// tables, and — the bit this function exists for — whether ANY family decoded an EXTENDED-alphabet
/// residue.
///
/// ⛔⛔ **`extended_obs` is a property of the COLLECTION, not of the primary `-i` input, and reading
/// it off the primary alone was a reachable capability loss.**  ✔ MEASURED on a clean 4-taxon
/// protein primary plus a `--families` member whose only unusual character is one IUPAC `X`: the
/// primary's `uses_extended = false` installed `ObsTable::legacy()` (the identity broadcast) while
/// the family's own parse emitted an EXTENDED index, so the Felsenstein leaf fill addressed a row
/// that table has no entry for and the chain reached `NaN logAccept` — **exit 101, where the
/// reference runs the same input at exit 0 and writes both families.**
///
/// ★ The asymmetry is what identified the mechanism rather than merely reporting it: with the
/// files SWAPPED (X primary, clean family) the run is clean, because `ObsTable::iupac` is a strict
/// WIDENING of the identity table — a canonical residue resolves correctly inside it, so the union
/// is not just safe but exactly right.  Measured both ways, plus the two same-kind controls:
///
/// ```text
///   clean(-i) + clean(--families)   exit 0
///   X(-i)     + X(--families)       exit 0
///   clean(-i) + X(--families)       exit 101  NaN logAccept   ← the defect
///   X(-i)     + clean(--families)   exit 0
/// ```
///
/// ⛔ It is NOT enough to widen the obs table inside this driver, and that is the reason this parse
/// had to move AHEAD of the `NativeRunConfig`: `cfg.extended_obs` also drives the
/// `extended_leaf_obs_uncomposed_owner` CAPABILITY REFUSAL, whose owners' peels run over an m·A
/// compound alphabet that the base-alphabet table cannot index.  A family that introduces a
/// degenerate residue must make that gate fire for the whole collection — otherwise the run would
/// exit 0 against an owner that cannot compose, which is strictly worse than the panic it replaced.
pub(crate) fn ingest_families(
    paths: &[String],
    alphabet: &[String],
    tolerance: evolmoves::iupac::InputTolerance,
    quiet: bool,
) -> (Vec<HistoryData>, Vec<Vec<String>>, bool) {
    let mut histories = Vec::with_capacity(paths.len());
    let mut names = Vec::with_capacity(paths.len());
    let mut any_extended = false;
    for p in paths {
        let (h, n, ext) = ingest_family(p, alphabet, tolerance, quiet);
        histories.push(h);
        names.push(n);
        any_extended |= ext;
    }
    (histories, names, any_extended)
}

/// The `--families` CLI driver (F-1: the UNCOUPLED cut).
///
/// ⛔ The COUPLED path is refused by the caller BEFORE this runs, so reaching here means the run has
/// no shared sampling terms and the families are genuinely independent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_families_cli(
    family_histories: &[HistoryData],
    family_names: &[Vec<String>],
    primary: &HistoryData,
    primary_names: &[String],
    q_row_major: &[f64],
    pi: &[f64],
    cfg: &NativeRunConfig,
    out_alphabet: &[String],
    output: Option<&str>,
    quiet: bool,
    coupled: bool,
) {
    // ⛔ The families are ingested by `ingest_families` BEFORE the `NativeRunConfig` is built, not
    //    here — their `uses_extended` has to reach `cfg.extended_obs` and the capability refusal
    //    that reads it.  See `ingest_families` for the measurement that forced the move.
    let mut histories: Vec<HistoryData> = vec![primary.clone()];
    let mut names: Vec<Vec<String>> = vec![primary_names.to_vec()];
    histories.extend_from_slice(family_histories);
    names.extend_from_slice(family_names);
    if !quiet {
        // Both notes are the reference's own wording (`runFamiliesMode`), including the one that
        // DISCRIMINATES this cut: reaching it at all means no canonical parameter slot is sampled.
        eprintln!(
            "Multi-family: {} families (1 primary + {} via --families).",
            histories.len(),
            histories.len() - 1
        );
        // Both notes are the reference's own wording, and the SECOND one DISCRIMINATES the path
        // taken — which is the only user-visible signal that the families did (or did not) share
        // parameters.
        if coupled {
            // ★ DERIVED from the ONE registry the suppression and the `LinkageSpec` also read — it
            //   used to be a hand ladder over the same flags, so the note could agree with the user's
            //   intent while the suppression disagreed with both.
            let slots = global_slots(cfg);
            eprintln!(
                "Shared (global) parameters: {}; each family samples its own tree + alignment.",
                slots.join(", ")
            );
        } else {
            eprintln!("No shared sampling terms — families share the FIXED -m parameters; each samples its own tree + alignment.");
        }
    }
    let mut global_acc: Option<(usize, usize)> = None;
    let outs = if coupled {
        // F-4: the families SHARE the indel parameters, so a shared-parameter move is accepted over
        // Σ_f ΔLL between per-family blocks.  `rounds` is the reference's own default.
        let (o, acc) = run_families_coupled(&mut histories, &names, q_row_major, pi, cfg, DEFAULT_ROUNDS);
        global_acc = Some(acc);
        o
    } else {
        run_families_uncoupled(&histories, q_row_major, pi, cfg)
    };
    // Per-family output path: the reference strips a `.sto|.stk|.stockholm` suffix and writes
    // `<base>.fam<f>.sto`; with no `-o` every family goes to stdout, concatenated.
    let base = output.map(|o| {
        let lower = o.to_ascii_lowercase();
        for ext in [".sto", ".stk", ".stockholm"] {
            if lower.ends_with(ext) {
                return o[..o.len() - ext.len()].to_string();
            }
        }
        o.to_string()
    });
    if let (Some((a, pr)), false) = (global_acc, quiet) {
        // The reference's own wording and rounding (`toFixed(1)`).
        // ⚠ `{:.1}` rounds half-to-EVEN and JS `toFixed(1)` half-AWAY-from-zero, so 9/16 = 56.25 %
        //   renders 56.2 natively and 56.3 in the reference — the documented ~30-site tie-convention
        //   class.  This line exists to mirror the reference, so it rounds the reference's way rather
        //   than exporting the divergence to a user-visible string.
        let pct = if pr > 0 { 100.0 * a as f64 / pr as f64 } else { 0.0 };
        let pct = (pct * 10.0 + 0.5).floor() / 10.0;
        eprintln!("Shared-parameter moves: {a}/{pr} accepted ({pct:.1}%).");
    }
    for (f, out) in outs.iter().enumerate() {
        let stk = evolmoves::engine::history_to_stockholm(
            &out.final_history.to_history_data(), out_alphabet, &names[f], '-', '*', &[],
        );
        match &base {
            Some(b) => {
                let p = format!("{b}.fam{f}.sto");
                std::fs::write(&p, stk)
                    .unwrap_or_else(|e| crate::util::die(format!("--families: write {p}: {e}")));
                if !quiet {
                    eprintln!("Family {f} written to {p}");
                }
            }
            None => print!("{stk}"),
        }
    }
}

/// The COUPLED path (F-4): N families SHARING the indel parameters, each sampling its own tree +
/// alignment, with a shared-parameter move accepted over `Σ_f ΔLL`.
///
/// Port of `ts/multifamily-mcmc.ts runCoupledMultiFamilyMCMC`, restricted to the shared-INDEL case.
///
/// ## The loop, and every constant in it is the reference's
///
/// `rounds` (default 8) × { a per-family BLOCK, then `globalMovesPerRound` GLOBAL moves }.  A block
/// is a FRESH `run_mcmc_native` on the family's carried history with the CURRENT shared rates baked
/// in and their SAMPLING DISABLED (weights 0), at the positional seed
/// `seed + (round·N + f + 1)·FAMILY_SEED_STRIDE`.  After the blocks, `cur_ll` is REFRESHED — the
/// histories moved, so the stored per-family likelihoods are stale.
///
/// ## ⛔ Two float details that decide byte-identity
///
/// 1. **`cur_ll` is the FULL per-family likelihood (`logSub + logIndel`), not the indel part.**  The
///    reference's `familyDataLogLik` calls the whole target, and `dData` is `Σ_f (prop_f − cur_f)`.
///    Shortcutting to `Σ_f Δ logIndel` is the SAME number in exact arithmetic and a DIFFERENT f64:
///    a shared addend changes the fold — the Class-E pattern this estate has recorded five times.
/// 2. **The shared prior is counted ONCE, not summed over families.**  It is one prior on one
///    parameter; summing it would weight it by N and tighten it as families are added.
///
/// ## The rng
///
/// A SEPARATE stream, `seed ^ 0x9e3779b9`, and the draw ORDER per global move is exactly: the
/// weighted pick, then the proposal's `sample_normal`, then the accept draw.
#[allow(clippy::too_many_arguments)]
/// Which shared-parameter move the global sweep is making.  PURE DATA keyed by a tag — the
/// no-closures rule — so the sweep's dispatch is a `match` and every mover is inspectable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mover {
    /// A TKF92 indel axis (2 = κ, 3 = rate, 4 = r), drawn from the global stream DIRECTLY.
    IndelAxis(u8),
    /// The ordinary single-family `freqBlockGibbs`, informed by family 0 ALONE, drawn DIRECTLY.
    GtrFreqSingle,
    /// The POOLED `gtrPooledFreq` collection operator, informed by EVERY family — and drawn from a
    /// FORK of the global stream, because the reference hands a collection operator `forkRng(gRng)`.
    GtrFreqPooled,
    /// `mixfragExtSlide` — logit-slide one fragtype's extension r_f.  Drawn DIRECTLY (a single op).
    MixfragExt,
    /// `mixfragWeightSlide` — logit-slide the split of mass between two fragtypes.  Drawn DIRECTLY.
    MixfragWeight,
    /// The six MixDom training movers (engine ops 89..94) in the engine's own push order, which is
    /// the reference's `pushTerm` order for that term.  ⚠ Four are DATA-INFORMED and propose from the
    /// POOLED corpus statistics; the two indel slides read no data and are pure prior-Metropolis.
    MixdomFreq,
    MixdomExch,
    MixdomIndelKappa,
    MixdomIndelRate,
    MixdomNu,
    MixdomKappaMain,
}

/// The coupled sweep's mover list, in the REFERENCE'S TERM ORDER.
///
/// ★ EXTRACTED so the ORDER can be ASSERTED, because it is a property whose behavioural effect is
/// NOT observable on the fixtures to hand.  ✔ MEASURED: permuting the mixfrag block ahead of the
/// indel block leaves a `--sample-mixfrag --sample-indel` collection BYTE-IDENTICAL and its
/// shared-parameter tally unmoved at 37/40 — so a behavioural gate would be VACUOUS here and
/// claiming the order "bites" would be an assertion nobody measured.
///
/// ⛔ It is load-bearing ANYWAY, which is why it is pinned structurally instead: the weighted pick
/// INDEXES this list, so on some other collection a permutation sends the same draw to a different
/// mover.  F-5 measured exactly that for gtr-vs-indel — each owner ALONE was byte-identical and only
/// the COMBINATION diverged, which is the signature of a wrong order and nothing else.
///
/// ✔ The order is read off `ts/run-analysis.ts`: gtr `pushTerm` at :650, indel at :685,
/// mixfragSampling at :739; COLLECTION operators come last (`[...globalOps, ...collectionOps]`).
pub(crate) fn coupled_movers(cfg: &NativeRunConfig) -> Vec<(Mover, f64)> {
    let mut movers: Vec<(Mover, f64)> = Vec::new();
    // ⛔⛔ THE ORDER IS THE REFERENCE'S TERM ORDER, and it is GTR BEFORE INDEL.  ✔ MEASURED in
    //    `ts/run-analysis.ts`: `pushTerm({type:'gtrBlockGibbs'})` is at :650 and
    //    `pushTerm({type:'indelRates'})` at :685.  The weighted pick INDEXES this list, so a
    //    permutation sends the same draw to a different mover.  ✔ With indel first, each owner ALONE
    //    was byte-identical at n=400 (order cannot matter with one) and only the COMBINATION
    //    diverged — which is the signature of a wrong order and nothing else.
    if let Some(g) = cfg.gtr.as_ref() {
        // The gtr term registers [ExchBlockOperator, FreqBlockOperator]; exch defaults to weight 0
        // and is filtered out, so the term contributes the single-family freq move.
        if g.w_freq > 0.0 { movers.push((Mover::GtrFreqSingle, g.w_freq)); }
    }
    // ⛔ The indel axes ride on the indel PRIOR being active, mirroring how the engine builds its own
    //    `IndelMoveCfg` (`if cfg.indel_prior_h > 0.0`).  Without that gate a `--gtr`-only run picked up
    //    indel movers whose prior `h` is 0 ⇒ `ln(0)` = −∞ on BOTH sides ⇒ `d_prior` = NaN.
    //    ✔ The NaN assertion below CAUGHT exactly that, which is what it is for.
    if cfg.indel_prior_h > 0.0 {
        for (axis, w) in [(2u8, cfg.w_indel_kappa), (3, cfg.w_indel_rate), (4, cfg.w_indel_r)] {
            if w > 0.0 { movers.push((Mover::IndelAxis(axis), w)); }
        }
    }
    // ★ COLLECTION operators come LAST, after every single-ChainState one — the reference assembles
    //   `[...globalOps, ...collectionOps]`.
    // ⛔⛔ THE TERM ORDER IS THE REFERENCE'S, and mixfrag comes LAST among the single-ChainState
    //    global ops: ✔ `ts/run-analysis.ts` pushes gtr at :650, indel at :685, mixfragSampling at
    //    :739.  The weighted pick INDEXES this list, so a permutation sends the same draw to a
    //    different mover — the defect F-5 measured when indel was placed before gtr.
    if shares_mixfrag(cfg) {
        let sm = cfg.mixfrag.as_ref().and_then(|m| m.sample.as_ref()).expect("shares_mixfrag");
        let f_count = cfg.mixfrag.as_ref().map(|m| m.exts.len()).unwrap_or(0);
        if sm.ext_weight > 0.0 { movers.push((Mover::MixfragExt, sm.ext_weight)); }
        // ⚠ The weight slide needs TWO fragtypes to move mass between; the engine's own rule
        //   ("op absent if F<2"), not a guess.
        if sm.weight_weight > 0.0 && f_count >= 2 { movers.push((Mover::MixfragWeight, sm.weight_weight)); }
    }
    // ⛔ The MixDom six, in the ENGINE'S OWN push order (`state.rs` `term_axes.push`, 89..94).  MixDom
    //   owns both factors, so it is mutually exclusive with gtr/mixfrag and only its INTERNAL order
    //   can be observed — but the weighted pick INDEXES this list, so it is still the order.
    if shares_mixdom(cfg) {
        let w = cfg.mixdom_term.as_ref().expect("shares_mixdom");
        for (m, wt) in [
            (Mover::MixdomFreq, w.w_freq),
            (Mover::MixdomExch, w.w_exch),
            (Mover::MixdomIndelKappa, w.w_indel_kappa),
            (Mover::MixdomIndelRate, w.w_indel_rate),
            (Mover::MixdomNu, w.w_nu),
            (Mover::MixdomKappaMain, w.w_kappa_main),
        ] {
            if wt > 0.0 { movers.push((m, wt)); }
        }
    }
    if cfg.gtr.is_some() {
        movers.push((Mover::GtrFreqPooled, 1.0)); // the TS default weight
    }
    movers
}

/// The SHARED MixDom parameter prior.
///
/// ⚠ `mixdom_param_prior_pub` wants a RESIDENT, and the coupled sweep carries only the PARAMETERS
/// (ψ and the adaptation are per-family).  So a resident is rebuilt from the run's own wire with the
/// shared parameters written in — the priors and hyper-parameters come from the wire, which is where
/// the reference reads them too.
fn mixdom_param_prior_of(cfg: &NativeRunConfig, p: &evolmoves::engine::MixDomParamsR) -> f64 {
    let Some(w) = cfg.mixdom_term.clone() else { return 0.0 };
    let Some(mut res) = w.to_resident() else { return 0.0 };
    res.sampled.params = p.clone();
    evolmoves::engine::mixdom_param_prior_pub(&res)
}

/// The COUPLED path (F-4/F-5): N families SHARING parameters, each sampling its own tree +
/// alignment, with a shared-parameter move accepted over `Σ_f ΔLL`.
///
/// Port of `ts/multifamily-mcmc.ts runCoupledMultiFamilyMCMC`.
///
/// ## The loop, and every constant in it is the reference's
///
/// `rounds` (default 8) × { a per-family BLOCK, then one global move per mover }.  A block is a
/// FRESH `run_mcmc_native` on the family's carried history at the CURRENT shared parameters with
/// their SAMPLING DISABLED, at the positional seed `seed + (round·N + f + 1)·FAMILY_SEED_STRIDE`.
/// After the blocks, `cur_ll` is REFRESHED — the histories moved, so the stored likelihoods are stale.
///
/// ## ⛔ Three details that decide byte-identity
///
/// 1. **`cur_ll` is the FULL per-family likelihood**, not the part the move changes.  The reference's
///    `familyDataLogLik` calls the whole target and `dData` is `Σ_f (prop_f − cur_f)`; differencing
///    only the moved factor is the same number in exact arithmetic and a different f64, because a
///    shared addend changes the fold — the Class-E pattern recorded five times in this estate.
/// 2. **The shared prior is counted ONCE**, not summed over families: it is one prior on one
///    parameter, and summing would weight it by N and tighten it as families are added.
/// 3. **A collection operator draws from a FORK** of the global stream (one parent draw, then the
///    child), where a single operator draws from it directly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_families_coupled(
    histories: &mut [HistoryData],
    names: &[Vec<String>],
    q_row_major: &[f64],
    pi_in: &[f64],
    cfg: &NativeRunConfig,
    rounds: usize,
) -> (Vec<MoveChainOut>, (usize, usize)) {
    use evolmoves::engine::{
        freq_block_gibbs_step_data, gtr_prior_slot, indel_axis_step, log_indel_rates_prior, sample_normal,
    };
    use evolmoves::numerics::detm::DetMath;
    use evolmoves::numerics::rng::MersenneTwister;

    let n = histories.len();
    let mut g_rng = MersenneTwister::new(cfg.seed ^ FAMILY_SEED_STRIDE);
    let (mut lam, mut mu, mut r) = (cfg.lambda, cfg.mu, cfg.r);
    // The shared SUBSTITUTION generator, carried like the rates: a GTR move rebuilds it, every
    // family's block runs at it, and every per-family likelihood scores under it.
    let mut cur_q: Vec<f64> = q_row_major.to_vec();
    let mut cur_pi: Vec<f64> = pi_in.to_vec();
    // ⚠ NOT `mut`: both GTR movers resample FREQUENCIES only (`gtrPooledFreqCollectionOperator`
    //   and the single-family `freqBlockGibbs`), so the exchangeabilities are constant for the whole
    //   coupled run.  The compiler says so; leaving the `mut` would imply a mover that does not exist.
    let cur_exch: Vec<f64> = cfg.gtr.as_ref().map(|g| g.exch.clone()).unwrap_or_default();
    // ★ The SHARED fragtype mixture (F-6).  `None` unless it is SAMPLED — a FIXED `--mixfrag`
    //   mixture is shared as CONFIGURATION and rides in the per-family config untouched.
    let mut cur_mix: Option<evolmoves::models::mixfrag::MixFragMixture> = if shares_mixfrag(cfg) {
        cfg.mixfrag.as_ref().map(|m| evolmoves::models::mixfrag::MixFragMixture { exts: m.exts.clone(), weights: m.weights.clone() })
    } else {
        None
    };
    // ⚠ The INITIAL σ, not an adapted one — the reference's coupled loop never calls `op.adapt`,
    //   the same rule the indel axes already follow.
    let mf_sigma: [f64; 2] = cfg.mixfrag.as_ref().and_then(|m| m.sample.as_ref())
        .map(|sm| [sm.ext_sigma, sm.weight_sigma]).unwrap_or([0.3, 0.3]);
    let mf_conc: f64 = cfg.mixfrag.as_ref().and_then(|m| m.sample.as_ref())
        .map(|sm| sm.weight_conc).unwrap_or(1.0);
    // ★ The SHARED MixDom parameters (F-7) and, beside them, each family’s OWN ψ.  ⚠ ψ is NOT shared:
    //   the reference’s own note is "each family keeps its own within-gap ordering ψ + alignment", and
    //   pooling it would make one family’s column order score another’s columns.
    let mut cur_md: Option<evolmoves::engine::MixDomParamsR> = if shares_mixdom(cfg) {
        cfg.mixdom_term.clone().and_then(|w| w.to_resident()).map(|r| r.sampled.params)
    } else {
        None
    };
    let mut md_resume: Vec<Option<evolmoves::engine::MixDomResumeState>> = (0..n).map(|_| None).collect();
    // ★★ ψ IS SEEDED UP FRONT, ON A DEDICATED STREAM, BEFORE ANY BLOCK — the reference's order.
    //    `runMultiFamilyMCMC` seeds every GLOBAL term's slots from `MT((seed ^ 0x1234567) >>> 0)` and
    //    then every family's LOCAL slots from the SAME stream, in family order.  So by the time a
    //    block runs, ψ is already in its `extra` and `runMCMC` never seeds it — whereas a block that
    //    seeds its own ψ picks DIFFERENT values *and* re-phases its entire move stream.
    //    ⛔⛔ THE THROWAWAY DRAW IS REAL, not a safety margin.  `splitOverrideTerm`'s `globalTerm`
    //       keeps the term's `sampleInitial` whole and only DELETES the latent slots from the map it
    //       returns — so seeding the five shared parameter slots still runs `withIndelOrdering`'s
    //       `sampleOrdering` against FAMILY 0's history first, consuming draws whose result is
    //       discarded.  Dropping it shifts every family's ψ.
    //    ⚠ ψ is PER-FAMILY here, against each family's OWN history: `splitOverrideTerm` routes
    //      `indel.ordering` (and every `effectClass: 'ordering'` op) to a per-family LATENT term, so
    //      the five parameter slots are the only GLOBAL ones.  A previous note here claimed ψ was a
    //      global override slot frozen at family 0's draw; it is not, and seeding it that way would
    //      hand family f an ordering keyed by another family's branches.
    if shares_mixdom(cfg) {
        let base = cfg.mixdom_term.clone().and_then(|w| w.to_resident())
            .expect("shares_mixdom implies a MixDom resident");
        let mut seed_rng = MersenneTwister::new(cfg.seed ^ 0x0123_4567);
        let _discarded = evolmoves::engine::mixdom_seed_psi_from_data(
            &histories[0], cfg.lambda, cfg.mu, cfg.r, &mut seed_rng);
        for f in 0..n {
            let mut rs = evolmoves::engine::MixDomResumeState::from_resident(&base);
            rs.psi = evolmoves::engine::mixdom_seed_psi_from_data(
                &histories[f], cfg.lambda, cfg.mu, cfg.r, &mut seed_rng);
            md_resume[f] = Some(rs);
        }
    }
    // Per-family leaf names in the shape the ordered forward wants.
    let leaf_names: Vec<Vec<(evolmoves::tree::Node, String)>> = names.iter()
        .map(|v| v.iter().enumerate().map(|(i, s)| (i as evolmoves::tree::Node, s.clone())).collect())
        .collect();
    let empty_psi: Vec<(evolmoves::tree::Node, evolmoves::tree::Node, Vec<u8>)> = Vec::new();
    let h_prior = cfg.indel_prior_h;
    // ⛔⛔ The prior's second argument is `kappa_max`, NOT a spare.  Passing 0.0 makes its guard
    //    `kappa < kappa_max` ALWAYS fail, so both priors return −∞, `d_prior` is `(−∞)−(−∞)` = NaN,
    //    and `log(u) < NaN` is FALSE in IEEE ⇒ every move SILENTLY rejected.  ✔ MEASURED exactly
    //    that: 0/24 accepted against the reference's 18/24, with `-o` BYTE-IDENTICAL throughout.
    //    The `<= 0 ⇒ 1.0` normalisation is the engine's own (an unset value is the full support).
    let kappa_max = if cfg.indel_kappa_max > 0.0 { cfg.indel_kappa_max } else { 1.0 };

    // ⛔ The mover list and its ORDER are the reference's: `globalOps` (single operators, in global
    //    TERM order) THEN `collectionOps`, filtered to weight > 0.  The filter is not a detail —
    //    `ExchBlockOperator` is constructed with `exchWeight ?? 0` (protein exchangeabilities are
    //    weakly identified), so a DEFAULT `--gtr` run has TWO movers, not three.  ✔ MEASURED against
    //    the reference: `--gtr` reports 16 moves over 8 rounds (= 2), `--gtr --sample-indel` 40 (= 5).
    let movers = coupled_movers(cfg);
    assert!(!movers.is_empty(), "run_families_coupled: no global movers to sample the shared parameters");
    let total_w: f64 = movers.iter().map(|&(_, w)| w).sum();
    let moves_per_round = movers.len();
    let block_iters = (cfg.n / rounds).max(1);

    // The engine's own obs-table rule, not a guess.
    // ⚠ The per-family mixture values are PER-FAMILY state (the reference merges the global slots
    //    over each family's own extra), so they travel with the histories.
    let fl = FamilyLikelihood::new(cfg);
    let family_ll = |hs: &[HistoryData], sm: &[[f64; 2]], q: &[f64], p: &[f64], lam: f64, mu: f64, r: f64,
                     mix: &Option<evolmoves::models::mixfrag::MixFragMixture>,
                     md: &Option<evolmoves::engine::MixDomParamsR>,
                     psis: &[Option<evolmoves::engine::MixDomResumeState>]| -> Vec<f64> {
        hs.iter().enumerate().zip(sm.iter()).map(|((f, h), m)| {
            // ⚠ Per-family ψ, from THIS family's last block; the PARAMETERS are the shared ones.
            let mdc = md.as_ref().map(|p| {
                let psi = psis[f].as_ref().map(|r| r.psi.as_slice()).unwrap_or(empty_psi.as_slice());
                (p, psi, leaf_names[f].as_slice())
            });
            fl.of(h, *m, q, p, lam, mu, r, mix.as_ref(), mdc)
        }).collect()
    };
    // ⛔⛔ The SHARED prior is differenced WHOLE, not per-moved-parameter.  The reference is
    //    `globalLogPrior(proposed) − globalLogPrior(current)`, a sum over EVERY global term, so an
    //    indel move in a `--gtr` run carries the UNCHANGED GTR prior on both sides.  That cancels
    //    analytically and NOT in f64 — a shared addend changes the fold, the Class-E pattern this
    //    estate has recorded five times.  ✔ MEASURED: differencing only the moved parameter gave
    //    30/40 accepted against the reference's 29/40 — one move, and exactly this.
    let indel_shared = cfg.indel_prior_h > 0.0
        && (cfg.w_indel_kappa > 0.0 || cfg.w_indel_rate > 0.0 || cfg.w_indel_r > 0.0);
    let global_log_prior = |lam: f64, mu: f64, r: f64, exch: &[f64], p: &[f64],
                            mix: &Option<evolmoves::models::mixfrag::MixFragMixture>,
                            md: &Option<evolmoves::engine::MixDomParamsR>| -> f64 {
        let mut lp = 0.0;
        if indel_shared {
            lp += log_indel_rates_prior(lam, mu, r, Some((h_prior, kappa_max)));
        }
        if let Some(g) = cfg.gtr.as_ref() {
            lp += gtr_prior_slot(Some((exch, p, g.a_rho, g.b_rho, g.a_pi)));
        }
        // ⚠ Only when SAMPLED: a FIXED mixture contributes the same constant to both legs and
        //   the reference registers no term for it.
        if let Some(m) = mix.as_ref() {
            lp += evolmoves::engine::mixfrag_log_prior(m, mf_conc);
        }
        if let Some(p) = md.as_ref() {
            // ⚠ The SHARED MixDom parameter prior, counted ONCE — it is one object, so it enters as a
            //   single difference while the DATA term sums over families.  Counting it F times targets
            //   `mixdomPrior^F`, a different law.
            lp += mixdom_param_prior_of(cfg, p);
        }
        lp
    };

    let mut sub_mix: Vec<[f64; 2]> = vec![[0.0, 1.0]; n];
    let mut last: Vec<Option<MoveChainOut>> = (0..n).map(|_| None).collect();
    // The sweep's own acceptance, reported like the reference's — and the ONLY user-visible signal
    // that the shared-parameter moves ran at all, so a 0/0 here is a silently inert coupling.
    let (mut accepted, mut proposed) = (0usize, 0usize);

    for round in 0..rounds {
        // (a) the per-family block: the shared parameters are FIXED here (their sampling weights
        //     zeroed), so the block samples tree + alignment only.
        for f in 0..n {
            let mut c = cfg.clone();
            c.seed = cfg.seed.wrapping_add(((round * n + f + 1) as u32).wrapping_mul(FAMILY_SEED_STRIDE));
            c.n = block_iters;
            c.lambda = lam;
            c.mu = mu;
            c.r = r;
            if let Some(g) = c.gtr.as_mut() {
                g.exch = cur_exch.clone();
                g.freq = cur_pi.clone();
            }
            // ★ The shared mixture, as the sweep last left it.  ⚠ Written even though the block's own
            //   mixfrag movers are suppressed below: the mixture is the block's INDEL FACTOR, so a
            //   stale copy here would have every family realign under a mixture the sweep has moved
            //   away from — the carried-vs-recomputed seam, in the one place it would be silent.
            if let (Some(m), Some(w)) = (cur_mix.as_ref(), c.mixfrag.as_mut()) {
                w.exts = m.exts.clone();
                w.weights = m.weights.clone();
            }
            // ★ MixDom: the block gets the SHARED parameters and its OWN ψ + adaptation, via the
            //   existing `resume_mixdom` channel — the same one `--resume` uses, so this needs no new
            //   transport.  ⚠ Its leaf NAMES must be this family's: the ordered forward keys ψ and the
            //   column order by name, and the primary's names would silently mis-key every other
            //   family's columns.
            if let Some(w) = c.mixdom_term.as_mut() {
                w.leaf_names = names[f].iter().enumerate().map(|(i, s)| (i as i64, s.clone())).collect();
            }
            if let Some(p) = cur_md.as_ref() {
                if let Some(prev) = md_resume[f].as_ref() {
                    let mut rs = prev.clone();
                    rs.domains = p.domains.iter().map(|dm| (dm.freq.clone(), dm.exch.clone(), dm.ins_rate, dm.del_rate)).collect();
                    rs.dom_dist = p.dom_dist.clone();
                    rs.kappa_main = p.kappa_main;
                    c.resume_mixdom = Some(rs);
                }
                // ★ Round 0 is NOT a special case any more: ψ is pre-seeded above, so `md_resume[f]`
                //   is `Some` from the start and every block — round 0 included — receives its ψ
                //   through this same channel rather than drawing one from its own rng.
            }
            // ★ DERIVED, then RE-READ: the suppression and the check are separate so a later edit
            //   that re-enables a shared mover AFTER this line still aborts.
            suppress_global_movers(&mut c);
            assert_global_movers_suppressed(&c);
            let out = evolmoves::engine::run_mcmc_native(&histories[f], &cur_q, &cur_pi, c);
            histories[f] = out.final_history.to_history_data();
            sub_mix[f] = out.final_sub_mix;
            md_resume[f] = out.final_mixdom_resume.clone();
            last[f] = Some(out);
        }
        // ⛔ The per-family likelihoods are computed HERE, after the blocks and before the sweep that
        //    reads them — never carried across rounds.  ⚠ There used to be a seeding call before the
        //    loop as well; the compiler flagged its value as never read, and it was right: the block
        //    above always runs first and moves every history, so the seed was recomputed before any
        //    reader saw it.  Dropping it removes one whole N-family likelihood evaluation per run and
        //    is byte-neutral by construction — `family_ll` is pure and draws no rng.
        let mut cur_ll = family_ll(histories, &sub_mix, &cur_q, &cur_pi, lam, mu, r, &cur_mix, &cur_md, &md_resume);

        // (b) the global sweep, families FIXED.
        for _ in 0..moves_per_round {
            let mut pick = g_rng.random() * total_w;
            let mut mi = 0usize;
            while mi < movers.len() - 1 {
                pick -= movers[mi].1;
                if pick < 0.0 { break; }
                mi += 1;
            }
            // Each arm yields the proposed shared state, the operator's own logHR, and the prior
            // delta for the parameter it moved.  Everything else is shared below.
            let (prop_lam, prop_mu, prop_r, prop_q, prop_pi, prop_mix, prop_md, op_log_hr) = match movers[mi].0 {
                Mover::IndelAxis(axis) => {
                    let z = sample_normal(&mut g_rng);
                    // ⛔ The INITIAL σ, not an adapted one — ✔ MEASURED: the reference's coupled loop
                    //    never calls `op.adapt`, so the global operator's width stays where it started.
                    let sigma = cfg.resume_indel_sigma.map(|s| s[(axis - 2) as usize])
                        .unwrap_or(evolmoves::engine::SIGMA_INDEL);
                    let ([nl, nm, nr], hr) = indel_axis_step(axis, lam, mu, r, z, sigma);
                    (nl, nm, nr, cur_q.clone(), cur_pi.clone(), cur_mix.clone(), cur_md.clone(), hr)
                }
                Mover::GtrFreqSingle | Mover::GtrFreqPooled => {
                    let g = cfg.gtr.as_ref().expect("a GTR mover without a GTR model");
                    let pooled = movers[mi].0 == Mover::GtrFreqPooled;
                    // ⛔ A COLLECTION operator draws from a FORK of the global stream; a single one
                    //    draws from it directly.  The fork consumes one parent draw and then serves
                    //    the child — the engine's own `fork()` idiom.
                    let mut forked;
                    let rng: &mut MersenneTwister = if pooled {
                        forked = g_rng.fork();
                        &mut forked
                    } else {
                        &mut g_rng
                    };
                    // Single ⇒ family 0 ALONE (the reference's `families[0].history`); pooled ⇒ every
                    // family, whose E-step statistics are additive over independent data.
                    let hs: Vec<&evolmoves::engine::HistoryData> = if pooled {
                        histories.iter().collect()
                    } else {
                        vec![&histories[0]]
                    };
                    // ⚠ `MixtureCfg::trivial()` is CORRECT here and not a shortcut: a rate mixture is
                    //    refused in combination with a coupled `--gtr` run (the pooled E-step would need
                    //    the mixture's own linkage settled, and its values are PER-FAMILY state), so a
                    //    non-trivial mixture cannot reach this point.
                    let (pi_new, q_new, hr) = freq_block_gibbs_step_data(
                        &hs, &cur_q, &cur_pi, &cur_exch, g.normalize,
                        g.a_pi, g.freq_k, g.freq_s, &evolmoves::engine::MixtureCfg::trivial(), rng,
                    );
                    (lam, mu, r, q_new, pi_new, cur_mix.clone(), cur_md.clone(), hr)
                }
                // ★ BOTH mixfrag arms are TRANSCRIBED from engine ops 114/115 — same draw
                //   ORDER, same logit parameterisation, same Jacobian.  ⛔ The draw order is
                //   bit-critical: 114 is one `random()` then a Box-Muller pair; 115 is TWO
                //   `random()`s then the pair, and the `if j >= i { j += 1 }` bump is what makes
                //   the second pick uniform over the OTHER fragtypes.
                Mover::MixfragExt => {
                    let cur = cur_mix.clone().expect("a mixfrag mover without a sampled mixture");
                    let fc = cur.exts.len();
                    let f = ((g_rng.random() * fc as f64).floor() as usize).min(fc - 1);
                    let r_f = cur.exts[f];
                    let z = sample_normal(&mut g_rng);
                    let y = (r_f / (1.0 - r_f)).dln() + mf_sigma[0] * z;
                    let r_n = 1.0 / (1.0 + (-y).dexp());
                    let hr = { let l = ((r_n * (1.0 - r_n)) / (r_f * (1.0 - r_f))).dln();
                               if l.is_finite() { l } else { f64::NEG_INFINITY } };
                    let mut pm = cur; pm.exts[f] = r_n;
                    (lam, mu, r, cur_q.clone(), cur_pi.clone(), Some(pm), cur_md.clone(), hr)
                }
                // ★ All six MixDom arms call the SHARED seams, with the slice being EVERY family —
                //   so the four data-informed ones propose from the POOLED corpus statistics while
                //   the single-family chain passes one history to the same code.
                Mover::MixdomFreq | Mover::MixdomExch | Mover::MixdomNu | Mover::MixdomKappaMain => {
                    let w = cfg.mixdom_term.as_ref().expect("a mixdom mover without a mixdom term");
                    let cur = cur_md.clone().expect("a mixdom mover without shared parameters");
                    let res = w.clone().to_resident().expect("resident");
                    // ⛔⛔ FAMILY 0 ALONE, not the pooled corpus — and this is MEASURED, not assumed.
                    //    ✔ The reference registers SIX single-ChainState operators for the MixDom term
                    //    and NO collection operator (48 moves over 8 rounds = 6), so its proposals are
                    //    informed by `families[0]` exactly as `Mover::GtrFreqSingle` is.  Pooling here
                    //    instead gave a BETTER-informed proposal and a systematically HIGHER acceptance
                    //    — 41/48 vs 40/48, 41 vs 37, 42 vs 39 across three seeds — i.e. a different
                    //    chain.  ⚠ Both are DB-correct (the reverse-E-step firewall makes ANY occupancy
                    //    statistic valid, so the choice affects mixing and never the stationary law),
                    //    which is exactly why only a byte comparison could tell them apart.
                    //    ⇒ the SEAM still pools — the slice is the knob — and the coupled driver simply
                    //    passes one history, which is what the reference does.
                    let hs: Vec<&HistoryData> = vec![&histories[0]];
                    // FAITHFUL-NOT-OPTIMAL (R-1): the reference's proposal is worse-informed than ours
                    //   was, and we match it because byte-identity is the port's correctness instrument
                    //   while TypeScript is the executable spec.  Queued for the post-retirement reform
                    //   sweep — `doc/plans/post-retirement-reform-sweep.md`.
                    // ⛔⛔ ψ IS DELIBERATELY NOT PASSED, and this is MEASURED rather than assumed.
                    //    The reference proposes from `{ history: families[0].history, extra: currentGlobal }`
                    //    (`ts/multifamily-mcmc.ts:451`) — `currentGlobal` holds the five SHARED parameter
                    //    slots and NOT ψ, which `splitOverrideTerm` routes to a per-family LATENT term and
                    //    `localExtra` therefore keeps in `families[f].extra`.  So the proposal's E-step reads
                    //    no ordering and `makeTrainEStepCache` takes its `BuildMSA(h)` branch.
                    //    ✔ Passing `md_resume[0].psi` here instead diverged from the reference at the first
                    //    sweep move of ROUND 3 — `dPrior` and `logHR` off by ~1.7e-3 and nearly cancelling,
                    //    i.e. a different PROPOSAL — while rounds 0-2 agreed to the BIT and every family's
                    //    alignment stayed byte-identical.  The onset is late because ψ only separates from
                    //    the plain column order once `resampleOrdering` has drifted it in the blocks.
                    //    ⚠ The TARGET keeps the ψ order (`family_ll` above passes it); only the PROPOSAL
                    //    does not.  DB-correct either way — the reverse-E-step firewall — so it is a mixing
                    //    choice, and only a byte comparison can tell the two apart.
                    //    ★ FAITHFUL-NOT-OPTIMAL (R-2): the POOLED proposal is the better-informed one
                    //      (it over-accepts systematically — 41/48 vs 40/48 across three seeds); we take
                    //      family 0 for faithfulness.  Queued in the same sweep.
                    let psi_rows: Vec<&[(evolmoves::tree::Node, evolmoves::tree::Node, Vec<u8>)]> =
                        vec![empty_psi.as_slice()];
                    let name_rows: Vec<&[(evolmoves::tree::Node, String)]> = vec![leaf_names[0].as_slice()];
                    let mut pmd = cur.clone();
                    let hr_op = match movers[mi].0 {
                        Mover::MixdomFreq => {
                            let (d, pi_new, op) = evolmoves::engine::mixdom_freq_step_data(
                                &hs, &cur, &psi_rows, &name_rows,
                                res.prior.a_pi, res.adapt.freq_k, res.adapt.freq_s, &mut g_rng);
                            pmd.domains[d].freq = pi_new;
                            op
                        }
                        Mover::MixdomExch => {
                            let (_d, all_new, op) = evolmoves::engine::mixdom_exch_step_data(
                                &hs, &cur, &psi_rows, &name_rows,
                                res.prior.a_s, res.prior.b_s, res.adapt.exch_k, &mut g_rng);
                            for (dd, ex) in all_new.into_iter().enumerate() { pmd.domains[dd].exch = ex; }
                            op
                        }
                        Mover::MixdomNu => {
                            let (nu_new, op) = evolmoves::engine::mixdom_nu_step_data(
                                &hs, &cur, &psi_rows, &name_rows, res.prior.alpha_nu, &mut g_rng);
                            pmd.dom_dist = nu_new;
                            op
                        }
                        _ => {
                            let (kap, op) = evolmoves::engine::mixdom_kappa_main_step_data(
                                &hs, &cur, &psi_rows, &name_rows,
                                res.prior.a_kap, res.prior.b_kap, &mut g_rng);
                            pmd.kappa_main = kap;
                            op
                        }
                    };
                    (lam, mu, r, cur_q.clone(), cur_pi.clone(), cur_mix.clone(), Some(pmd), hr_op)
                }
                // ⚠ The two indel slides read NO data, so they need no seam and no pooling: a
                //   prior-Metropolis proposal is a function of the current parameters alone.
                Mover::MixdomIndelKappa | Mover::MixdomIndelRate => {
                    let w = cfg.mixdom_term.as_ref().expect("a mixdom mover without a mixdom term");
                    let res = w.clone().to_resident().expect("resident");
                    let cur = cur_md.clone().expect("a mixdom mover without shared parameters");
                    let is_kappa = movers[mi].0 == Mover::MixdomIndelKappa;
                    let sigma = if is_kappa { res.adapt.kappa_sigma } else { res.adapt.rate_sigma };
                    let ndom = cur.domains.len();
                    let d = ((g_rng.random() * ndom as f64).floor() as usize).min(ndom - 1);
                    let z = sample_normal(&mut g_rng);
                    let (li, mi_) = (cur.domains[d].ins_rate, cur.domains[d].del_rate);
                    let mut pmd = cur.clone();
                    let op = if is_kappa {
                        let kappa = li / mi_;
                        let kappa_n = 1.0 / (1.0 + (-((kappa / (1.0 - kappa)).dln() + sigma * z)).dexp());
                        pmd.domains[d].ins_rate = kappa_n * mi_;
                        evolmoves::numerics::math::kappa_logit_slide_log_hr(kappa, sigma * z)
                    } else {
                        let sc = (sigma * z).dexp();
                        pmd.domains[d].ins_rate = li * sc;
                        pmd.domains[d].del_rate = mi_ * sc;
                        2.0 * sc.dln()
                    };
                    (lam, mu, r, cur_q.clone(), cur_pi.clone(), cur_mix.clone(), Some(pmd), op)
                }
                Mover::MixfragWeight => {
                    let cur = cur_mix.clone().expect("a mixfrag mover without a sampled mixture");
                    let fc = cur.weights.len();
                    let i = ((g_rng.random() * fc as f64).floor() as usize).min(fc - 1);
                    let mut j = ((g_rng.random() * (fc - 1) as f64).floor() as usize).min(fc - 2);
                    if j >= i { j += 1; }
                    let (wi, wj) = (cur.weights[i], cur.weights[j]);
                    let sw = wi + wj;
                    let pr = wi / sw;
                    let z = sample_normal(&mut g_rng);
                    let y = (pr / (1.0 - pr)).dln() + mf_sigma[1] * z;
                    let p_n = 1.0 / (1.0 + (-y).dexp());
                    let hr = { let l = ((p_n * (1.0 - p_n)) / (pr * (1.0 - pr))).dln();
                               if l.is_finite() { l } else { f64::NEG_INFINITY } };
                    let mut pm = cur;
                    pm.weights[i] = sw * p_n;
                    pm.weights[j] = sw * (1.0 - p_n);
                    (lam, mu, r, cur_q.clone(), cur_pi.clone(), Some(pm), cur_md.clone(), hr)
                }
            };
            let prop_ll = family_ll(histories, &sub_mix, &prop_q, &prop_pi, prop_lam, prop_mu, prop_r, &prop_mix, &prop_md, &md_resume);
            let d_prior = global_log_prior(prop_lam, prop_mu, prop_r, &cur_exch, &prop_pi, &prop_mix, &prop_md)
                - global_log_prior(lam, mu, r, &cur_exch, &cur_pi, &cur_mix, &cur_md);
            let mut d_data = 0.0f64;
            for f in 0..n {
                d_data += prop_ll[f] - cur_ll[f];
            }
            let log_accept = d_data + d_prior + op_log_hr;
            // ⛔ The REFERENCE'S OWN behaviour, not an invention: `globalMetropolisStep` THROWS on a
            //    NaN logAccept.  Inline rather than via `kernel_accept` because a shared-parameter move
            //    touches no sequence, so there is no History/CapCfg to pass.  A NaN must be LOUD:  `x < NaN` is false,
            //    so without this a failed target evaluation is absorbed as an ordinary rejection and
            //    the sweep reports a plausible 0 % acceptance instead of a bug.
            assert!(
                !log_accept.is_nan(),
                "NaN logAccept in the shared-parameter sweep ({:?}): a NaN acceptance ratio does not \
                 reject reliably, so it would be absorbed as an ordinary rejection.",
                movers[mi].0
            );
            proposed += 1;
            if g_rng.random().dln() < log_accept {
                accepted += 1;
                lam = prop_lam; mu = prop_mu; r = prop_r;
                cur_q = prop_q; cur_pi = prop_pi; cur_mix = prop_mix; cur_md = prop_md;
                cur_ll = prop_ll;
            }
        }
    }
    (last.into_iter().map(|o| o.expect("every family ran a block")).collect(), (accepted, proposed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use evolmoves::engine::PairwiseData;

    /// ★★ THE MASTER REDUCTION, at the level the driver controls: family 0's seed IS the base seed,
    /// so a one-family collection runs the identical chain a plain `mcmc` run would.
    ///
    /// ⛔ Pinned as an IDENTITY on the seed rather than by running two chains and comparing bytes:
    /// the chain comparison is the CLI gate's job (`native-cli-families`), and a cargo test that
    /// re-ran a chain here would be slower and would prove the same one fact less directly.
    #[test]
    fn the_single_family_reduction_is_a_literal_pass_through() {
        for base in [0u32, 1, 42, 0x9e37_79b9, u32::MAX] {
            assert_eq!(family_seed(base, 0), base, "family 0 must keep the base seed");
        }
    }

    /// The strided seeds match TS's `(seed + f·STRIDE) >>> 0` — including PAST the u32 boundary,
    /// where the two spellings (f64-then-mod vs wrap-at-each-step) could have disagreed.
    #[test]
    fn the_strided_seeds_match_the_reference_modular_arithmetic() {
        let base = 42u32;
        for f in 1..6usize {
            let want = ((base as u64 + f as u64 * FAMILY_SEED_STRIDE as u64) % (1u64 << 32)) as u32;
            assert_eq!(family_seed(base, f), want, "family {f} seed");
        }
        // ⛔ NON-VACUITY: the stride must actually decorrelate — a stride that collapsed to 0 would
        //    make every family run the SAME chain, which is the failure this constant exists to avoid
        //    and which every assertion above would still pass.
        let seeds: std::collections::BTreeSet<u32> = (0..6).map(|f| family_seed(base, f)).collect();
        assert_eq!(seeds.len(), 6, "the per-family seeds must be distinct");
    }
}

// ============================================================================
// The global-slot registry's census (increment 2 of `doc/proposals/rust-slot-scope-for-families.md`).
//
// ⚠ These live in the `[[bin]]` crate, so `cargo test --lib` does NOT run them — the recorded trap.
// ============================================================================
#[cfg(test)]
mod global_slot_census {
    use super::*;
    use evolmoves::engine::PairwiseData;

    fn cfg_with_everything_live() -> NativeRunConfig {
        let mut c = NativeRunConfig::default();
        c.indel_prior_h = 100.0;
        c.w_indel_kappa = 1.0;
        c.w_indel_rate = 2.0;
        c.w_indel_r = 3.0;
        // Every OTHER sampling weight set non-zero, so an over-broad suppression is visible.
        c.w_align_subtree = 5.0;
        c.w_branch_slide = 7.0;
        c.w_tree_scale = 11.0;
        c.w_reattach_mtm = 13.0;
        c
    }

    /// **The suppression zeroes exactly the declared movers — no more, and no fewer.**
    ///
    /// ⛔ The "no more" half is as load-bearing as the "no fewer" half: an over-broad suppression
    /// would silently freeze the per-family TREE and ALIGNMENT, which is what the coupled path exists
    /// to sample, and the output would still be a plausible file at exit 0.
    #[test]
    fn the_suppression_zeroes_the_declared_movers_and_nothing_else() {
        let mut c = cfg_with_everything_live();
        suppress_global_movers(&mut c);
        assert_global_movers_suppressed(&c);
        assert_eq!(c.w_indel_kappa, 0.0);
        assert_eq!(c.w_indel_rate, 0.0);
        assert_eq!(c.w_indel_r, 0.0);
        // NOT touched — the per-family chain must still sample its own tree and alignment.
        assert_eq!(c.w_align_subtree, 5.0, "the suppression reached a PER-FAMILY mover");
        assert_eq!(c.w_branch_slide, 7.0, "the suppression reached a PER-FAMILY mover");
        assert_eq!(c.w_tree_scale, 11.0, "the suppression reached a PER-FAMILY mover");
        assert_eq!(c.w_reattach_mtm, 13.0, "the suppression reached a PER-FAMILY mover");
    }

    /// **PROVEN TO BITE: a live shared mover aborts, naming the field.**
    ///
    /// ⛔ This is the whole point of the increment. Before it, the five zeroings were a hand list with
    /// nothing relating them to the shared-slot set, so a sixth shared parameter would have sampled
    /// per-family in silence — targeting `globalPrior^F`.
    #[test]
    #[should_panic(expected = "w_indel_rate")]
    fn a_live_shared_mover_aborts_rather_than_sampling_per_family() {
        let mut c = cfg_with_everything_live();
        suppress_global_movers(&mut c);
        c.w_indel_rate = 0.5; // a later edit re-enables one
        assert_global_movers_suppressed(&c);
    }

    /// **`global_slots` and the `LinkageSpec` are the SAME answer** — `resolve_scope`'s first
    /// production tie.  A slot this run shares must resolve `Global`; one it does not must not.
    #[test]
    fn the_linkage_spec_resolves_exactly_the_slots_the_run_shares() {
        use evolmoves::engine::linkage::{resolve_scope, SlotScope};
        let c = cfg_with_everything_live();
        let spec = linkage_for(&c);
        let shared = global_slots(&c);
        assert!(shared.contains(&"indel.rates"), "a sampled-indel coupled run shares indel.rates");
        for s in &shared {
            assert_eq!(resolve_scope(s, None, &spec), SlotScope::Global, "{s} should resolve Global");
        }
        // A per-family slot, and one that is not shared on THIS config (no `--gtr` resident).
        for s in ["tree.branchLengths", "cat.profiles", "gtr.frequencies"] {
            assert_eq!(
                resolve_scope(s, None, &spec),
                SlotScope::PerFamily,
                "{s} is not shared by this run and must resolve PerFamily"
            );
        }
    }

    /// **The indel rates are shared only when they are SAMPLED.**
    ///
    /// ⚠ With no indel mover the families share the FIXED `-m` rates, which is the UNCOUPLED case and
    /// prints a different note.  Pinned because `shares_indel` is the predicate `coupled` is derived
    /// from, so getting it wrong silently changes which driver runs.
    #[test]
    fn fixed_indel_rates_are_not_a_shared_sampled_slot() {
        let mut c = cfg_with_everything_live();
        c.w_indel_kappa = 0.0;
        c.w_indel_rate = 0.0;
        c.w_indel_r = 0.0;
        assert!(!shares_indel(&c), "with no indel mover the rates are FIXED, not shared");
        assert!(global_slots(&c).is_empty(), "nothing is shared on this config");
    }

    /// **An empty `weight_fields` must be DELIBERATE, not an omission.**
    ///
    /// ★ Exactly one declared global slot legitimately has no mover: `gtr.normalize` is CONFIGURATION
    /// that rides the slot channel because the reference puts it in `stateSchema` "so the term reads
    /// it as a field rather than capturing it in a closure".  Any OTHER empty entry is a forgotten
    /// suppression, which is precisely the failure this registry exists to make impossible.
    #[test]
    fn the_only_moverless_global_slot_is_the_configuration_one() {
        let empties: Vec<&str> = GLOBAL_SLOTS_INDEL
            .iter()
            .chain(GLOBAL_SLOTS_GTR.iter())
            .filter(|g| g.weight_fields.is_empty())
            .map(|g| g.slot)
            .collect();
        assert_eq!(
            empties,
            vec!["gtr.normalize"],
            "a global slot with NO mover is either configuration (gtr.normalize) or a forgotten \
             suppression; declare the mover, or say here why the slot has none"
        );
    }
}

// ============================================================================
// The MASTER REDUCTION (port of `ts/__tests__/multifamily-n1-bit-identical.test.ts`).
//
// ⛔⛔ IT WAS CLAIMED IN TWO DOC COMMENTS AND ASSERTED BY NOTHING.  `run_families_uncoupled`'s own
// header says *"at N = 1 this is `run_mcmc_native(histories[0], cfg)` with the config UNTOUCHED —
// `family_seed(s, 0) == s` — so a one-family collection is BIT-IDENTICAL to a plain `mcmc` run"*, and
// `family_seed`'s says the same.  ✔ MEASURED: no test anywhere checked it (the only
// `one_family_is_bitwise` test in the crate is the pooled E-step's, a different claim).  That is the
// Pattern-8 shape — a doc asserting a property a reader cannot verify by reading.
//
// ★ It is also the gate `doc/proposals/rust-slot-scope-for-families.md` §6 names for increment 3:
// *"N=1 byte-identical to a plain `mcmc` run … it is what makes the scaffolding provably neutral"*.
// Without it, every `--families` run could differ from a single-family one for a reason nobody would
// look for, because the output of a one-family collection LOOKS exactly like a plain run.
// ============================================================================
#[cfg(test)]
mod master_reduction {
    use super::*;
    use evolmoves::engine::PairwiseData;

    fn h4() -> HistoryData {
        let ung = vec![[0usize, 0], [1, 1], [2, 2]];
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (2, 5, 0.3), (3, 5, 0.4), (4, 6, 0.2), (5, 6, 0.2)],
            seq_len: vec![(0, 3), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (6, 3)],
            seqs: vec![(0, vec![0, 1, 2]), (1, vec![0, 1, 3]), (2, vec![1, 1, 2]), (3, vec![0, 2, 2])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        }
    }
    /// A second family on the SAME tree but different residues — so an N=2 collection is genuinely
    /// two chains rather than the same one twice.
    fn h4b() -> HistoryData {
        let mut d = h4();
        d.seqs = vec![(0, vec![2, 0, 1]), (1, vec![3, 0, 1]), (2, vec![2, 1, 1]), (3, vec![1, 2, 0])];
        d
    }
    fn jc() -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0f64; 16];
        for (i, row) in q.chunks_mut(4).enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        (q, vec![0.25; 4])
    }
    /// ⛔ Built through SERDE, not `..Default::default()` — eight fields derive type-zeros that are
    /// wrong (`band_width` must be ∞, `max_internal_seq_len_ratio` 2.0, …) and a derive-Default config
    /// panics on the cap guard long before move selection.
    fn cfg(n: usize, seed: u32) -> NativeRunConfig {
        let mut c: NativeRunConfig = serde_json::from_str("{}").expect("serde defaults");
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = seed;
        c.n = n;
        // ⚠ The serde defaults give every move weight 0, which the engine refuses by name at
        //    selectMove.  A real mix is also what makes the identity worth asserting: it must hold
        //    across alignment, branch-length AND topology movers, not on a frozen chain.
        c.w_align_subtree = 5.0;
        c.w_align_branch = 3.0;
        c.w_align_node = 3.0;
        c.w_tree_scale = 1.0;
        c.w_branch_slide = 1.0;
        c.w_reattach_mtm = 4.0;
        c
    }

    /// The chain as a BITWISE fingerprint: every per-iteration likelihood, the acceptance table, and
    /// the final history.  ⚠ Compared by BITS, not by a tolerance — the claim is identity, and a
    /// tolerance would pass against a chain that merely stayed nearby.
    fn fingerprint(out: &MoveChainOut) -> (Vec<u64>, Vec<(String, [u32; 2])>, String) {
        let lls: Vec<u64> = out.log_likelihoods.iter().map(|v| v.to_bits()).collect();
        let mut acc: Vec<(String, [u32; 2])> =
            out.acceptance.builtin.iter().map(|(k, v)| (k.clone(), *v)).collect();
        acc.sort();
        let hd = out.final_history.to_history_data();
        let hist = format!("{:?}|{:?}|{:?}", hd.edges, hd.seq_len, hd.pairwise.len());
        (lls, acc, hist)
    }

    /// **A ONE-FAMILY COLLECTION IS BIT-IDENTICAL TO A PLAIN RUN.**
    #[test]
    fn one_family_is_bitwise_a_plain_single_family_chain() {
        let (q, pi) = jc();
        let c = cfg(300, 7);
        let plain = evolmoves::engine::run_mcmc_native(&h4(), &q, &pi, c.clone());
        let coll = run_families_uncoupled(&[h4()], &q, &pi, &c);
        assert_eq!(coll.len(), 1);
        // ⛔ NON-VACUITY FIRST: two chains that never moved would match trivially, and a 300-iteration
        //    run that froze is exactly the shape this estate has shipped before.
        let distinct: std::collections::BTreeSet<u64> =
            plain.log_likelihoods.iter().map(|v| v.to_bits()).collect();
        assert!(
            distinct.len() > 20,
            "the plain chain visited only {} distinct likelihoods in 300 iterations — a frozen chain \
             makes this identity vacuous",
            distinct.len()
        );
        assert_eq!(
            fingerprint(&coll[0]),
            fingerprint(&plain),
            "a 1-family collection is NOT the plain chain — `family_seed(s, 0) == s` and the config \
             pass-through are what the master reduction rests on"
        );
    }

    /// **FAMILY 0'S CHAIN DOES NOT DEPEND ON HOW MANY OTHER FAMILIES ARE PRESENT.**
    ///
    /// ★ This is what "INDEPENDENT families" MEANS in the uncoupled cut, and it is strictly stronger
    /// than the N=1 identity: N=1 could hold while a second family perturbed the first through a
    /// shared rng, a shared cache, or a carried config field.  ⚠ The second family must be genuinely
    /// different data, or the test would compare a chain to itself.
    #[test]
    fn a_second_family_does_not_perturb_the_first() {
        let (q, pi) = jc();
        let c = cfg(300, 7);
        let one = run_families_uncoupled(&[h4()], &q, &pi, &c);
        let two = run_families_uncoupled(&[h4(), h4b()], &q, &pi, &c);
        assert_eq!(two.len(), 2);
        assert_eq!(
            fingerprint(&two[0]),
            fingerprint(&one[0]),
            "adding a second family changed family 0's chain — the uncoupled cut is not independent"
        );
        // …and the second family really is a DIFFERENT chain, or the comparison above is vacuous.
        assert_ne!(
            fingerprint(&two[1]).0,
            fingerprint(&two[0]).0,
            "the two families produced the SAME likelihood trace — the fixture cannot see a coupling"
        );
    }
}

// ============================================================================
// BLOCK == SWEEP coherence (port of `ts/__tests__/multifamily-override-seam1.test.ts`).
//
// ⛔ THE MECHANISM DOES NOT TRANSLITERATE, and the census row says so: the reference probes the seam
// with a hand-built `LogTargetTerm` whose `likelihoodFactorOverrides` map holds an ASYNC CLOSURE over
// `extra` — precisely the architecture the no-closures HARD RULE forbids in new Rust.  ⇒ what ports
// is the PROPERTY, re-expressed: **the coupled driver and the per-family blocks must score ONE
// coherent joint target.**
//
// ★ Concretely: the global sweep accepts on `Σ_f [LL_f(proposed) − LL_f(current)]`, where `LL_f` is
// `FamilyLikelihood::of`.  The per-family BLOCKS sample under the ENGINE's own `cur_ll`.  If those two
// are not the same function of (history, params), the sweep differences a quantity the blocks are not
// sampling — a wrong stationary law, at exit 0, with every family's output file looking normal.
// ============================================================================
#[cfg(test)]
mod block_sweep_coherence {
    use super::*;
    use evolmoves::engine::PairwiseData;

    fn h4() -> HistoryData {
        let ung = vec![[0usize, 0], [1, 1], [2, 2]];
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (2, 5, 0.3), (3, 5, 0.4), (4, 6, 0.2), (5, 6, 0.2)],
            seq_len: vec![(0, 3), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (6, 3)],
            seqs: vec![(0, vec![0, 1, 2]), (1, vec![0, 1, 3]), (2, vec![1, 1, 2]), (3, vec![0, 2, 2])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        }
    }
    fn jc() -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0f64; 16];
        for (i, row) in q.chunks_mut(4).enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        (q, vec![0.25; 4])
    }
    fn cfg(n: usize, seed: u32) -> NativeRunConfig {
        let mut c: NativeRunConfig = serde_json::from_str("{}").expect("serde defaults");
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = seed;
        c.n = n;
        c.w_align_subtree = 5.0;
        c.w_align_branch = 3.0;
        c.w_tree_scale = 1.0;
        c.w_branch_slide = 1.0;
        c
    }

    /// **The sweep's evaluator IS the block's target — BITWISE, on the state the block ended in.**
    ///
    /// ★ The two are assembled by independent routes: the engine carries `cur_ll` forward through
    /// every accept, while `FamilyLikelihood::of` recomputes `logSub + logIndel` from scratch.  A
    /// carried-vs-recomputed seam is one this estate has paid for before, so it is pinned by BITS
    /// rather than a tolerance.
    ///
    /// ⚠ The ASSERTION IS ON THE FINAL STATE, not the initial one: the initial likelihood would hold
    /// even if the engine's carry drifted, and drift is the failure mode.
    #[test]
    fn the_sweeps_family_likelihood_is_bitwise_the_blocks_carried_target() {
        let (q, pi) = jc();
        let c = cfg(200, 19);
        let out = evolmoves::engine::run_mcmc_native(&h4(), &q, &pi, c.clone());
        let carried = *out.log_likelihoods.last().expect("200 iterations record a likelihood");
        let fl = FamilyLikelihood::new(&c);
        let recomputed = fl.of(
            &out.final_history.to_history_data(),
            out.final_sub_mix,
            &q, &pi, c.lambda, c.mu, c.r, None, None,
        );
        // NON-VACUITY: a frozen chain would make this identity trivial.
        let distinct: std::collections::BTreeSet<u64> =
            out.log_likelihoods.iter().map(|v| v.to_bits()).collect();
        assert!(distinct.len() > 10, "the chain visited {} distinct likelihoods", distinct.len());
        assert_eq!(
            carried.to_bits(),
            recomputed.to_bits(),
            "the coupled sweep's evaluator ({recomputed}) is not the block's carried target \
             ({carried}) — the sweep would difference a quantity the blocks do not sample"
        );
    }

    /// **The evaluator reads the PARAMETERS it is handed** — the half that makes the identity above a
    /// statement about the shared parameters rather than about one fixed model.
    ///
    /// ⛔ Without this the coherence test would pass against an evaluator that ignored `(λ, μ, r)`
    /// entirely, which is exactly the failure a coupled sweep cannot survive: every proposal would
    /// score the same and `d_data` would be identically 0.
    #[test]
    fn the_evaluator_is_not_blind_to_the_shared_parameters() {
        let (q, pi) = jc();
        let c = cfg(10, 19);
        let fl = FamilyLikelihood::new(&c);
        let h = h4();
        let base = fl.of(&h, [0.0, 1.0], &q, &pi, c.lambda, c.mu, c.r, None, None);
        for (lam, mu, r) in [(0.10, 0.12, 0.4), (0.05, 0.06, 0.8)] {
            let moved = fl.of(&h, [0.0, 1.0], &q, &pi, lam, mu, r, None, None);
            assert_ne!(
                base.to_bits(),
                moved.to_bits(),
                "the evaluator returned the same value at (lambda {lam}, mu {mu}, r {r}) — it is \
                 blind to the shared parameters the coupled sweep moves"
            );
        }
    }
}

// ============================================================================
// THE COUPLED MOVER ORDER (F-6).
// ============================================================================
#[cfg(test)]
mod coupled_mover_order {
    use super::*;

    fn cfg_with(gtr: bool, indel: bool, mixfrag: bool) -> NativeRunConfig {
        let mut c: NativeRunConfig = serde_json::from_str("{}").expect("serde defaults");
        if gtr {
            c.gtr = Some(evolmoves::engine::GtrModelWire {
                exch: vec![1.0; 190], freq: vec![0.05; 20], normalize: true,
                w_freq: 1.0, freq_k: 4, freq_s: 8.0, a_pi: 1.0,
                // ⚠ `w_exch` is 0 BY DEFAULT in the reference (protein exchangeabilities are weakly
                //    identified), which is why a plain --gtr run has TWO movers, not three.
                w_exch: 0.0, exch_k: 4, a_rho: 1.0, b_rho: 1.0,
            });
        }
        if indel {
            c.indel_prior_h = 100.0;
            c.w_indel_kappa = 1.0;
            c.w_indel_rate = 1.0;
            c.w_indel_r = 1.0;
        }
        if mixfrag {
            c.mixfrag = Some(evolmoves::engine::MixFragWire {
                exts: vec![0.3, 0.7], weights: vec![0.5, 0.5],
                sample: Some(evolmoves::engine::MixFragSampleCfg {
                    ext_weight: 1.0, weight_weight: 1.0, ext_sigma: 0.3, weight_sigma: 0.3,
                    weight_conc: 1.0,
                }),
            });
        }
        c
    }

    /// **The sweep's movers are in the reference's TERM ORDER, with COLLECTION operators last.**
    ///
    /// ⛔ Asserted STRUCTURALLY, and the reason is measured rather than stylistic: permuting the
    /// mixfrag block ahead of the indel block leaves a `--sample-mixfrag --sample-indel` collection
    /// BYTE-IDENTICAL with its shared-parameter tally unmoved at 37/40, so a behavioural gate would
    /// be VACUOUS on the fixtures to hand.  The order is load-bearing anyway — the weighted pick
    /// INDEXES this list — and F-5 measured a real divergence from exactly this class, where each
    /// owner ALONE was byte-identical and only the COMBINATION differed.
    #[test]
    fn the_mover_order_is_the_references_term_order_with_collection_operators_last() {
        let all = coupled_movers(&cfg_with(true, true, true));
        let kinds: Vec<Mover> = all.iter().map(|&(m, _)| m).collect();
        assert_eq!(
            kinds,
            vec![
                Mover::GtrFreqSingle,                                   // run-analysis.ts :650
                Mover::IndelAxis(2), Mover::IndelAxis(3), Mover::IndelAxis(4), // :685
                Mover::MixfragExt, Mover::MixfragWeight,                // :739
                Mover::GtrFreqPooled,                                   // collectionOps, last
            ],
            "the coupled mover order drifted from the reference's pushTerm order"
        );
    }

    /// **Each owner contributes exactly its own movers, and NONE when it is absent.**
    ///
    /// ⚠ The mixfrag half is the one worth pinning: `shares_mixfrag` is false for a FIXED `--mixfrag`
    /// mixture, which families share as CONFIGURATION — reading the flag instead of the `sample`
    /// field would couple a run that has nothing to sample, and `run_families_coupled` asserts its
    /// mover list is non-empty, so that would be a panic rather than a quiet wrong answer.
    #[test]
    fn an_owner_contributes_movers_only_when_its_parameters_are_sampled() {
        assert!(coupled_movers(&cfg_with(false, false, false)).is_empty(), "no owner, no movers");
        assert_eq!(coupled_movers(&cfg_with(false, false, true)).len(), 2, "mixfrag alone: ext + weight");
        assert_eq!(coupled_movers(&cfg_with(false, true, false)).len(), 3, "indel alone: three axes");

        // A FIXED mixture (no `sample`) is NOT a coupled owner.
        let mut fixed = cfg_with(false, false, true);
        fixed.mixfrag.as_mut().unwrap().sample = None;
        assert!(!shares_mixfrag(&fixed), "a FIXED --mixfrag mixture is configuration, not sampler state");
        assert!(coupled_movers(&fixed).is_empty(), "a fixed mixture contributed a mover");
        assert!(global_slots(&fixed).is_empty(), "a fixed mixture claimed a shared SLOT");

        // ⛔ The weight slide needs TWO fragtypes to move mass between — the engine's own rule.
        let mut one = cfg_with(false, false, true);
        {
            let w = one.mixfrag.as_mut().unwrap();
            w.exts = vec![0.4];
            w.weights = vec![1.0];
        }
        assert_eq!(coupled_movers(&one).len(), 1, "F=1 must contribute the ext slide ALONE");
    }

    /// **The registry, the note and the suppression agree — for mixfrag as for the other two.**
    #[test]
    fn the_mixfrag_slot_is_declared_and_its_movers_are_suppressed_in_the_block() {
        let c = cfg_with(false, false, true);
        assert!(global_slots(&c).contains(&"mixfrag.mixture"), "the shared slot is not declared");
        let mut block = c.clone();
        suppress_global_movers(&mut block);
        let sm = block.mixfrag.as_ref().unwrap().sample.as_ref().unwrap();
        assert_eq!((sm.ext_weight, sm.weight_weight), (0.0, 0.0), "a mixfrag mover survived into the block");
        // …and the invariant check agrees, which is what aborts a run that forgot one.
        assert_global_movers_suppressed(&block);
    }
}
