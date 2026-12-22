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
/// ★ The folded rate mixture's slots.  ⛔ TWO consts, not one, because the two axes are SEPARATE
/// REFERENCE TERMS pushed at different positions — `gammaIidRateMixture` at `run-analysis.ts:656`,
/// `invariableSites` at `:661` — and the weighted pick INDEXES the mover list, so collapsing them
/// would put `--invariable`'s mover at `--gamma`'s index whenever only one is active.
///
/// ⚠ `rates.gammaK` is the CATEGORY COUNT: configuration that rides the slot channel because the
/// reference puts it in the term's `stateSchema`, exactly as `gtr.normalize` does.  It therefore has
/// NO mover, and the moverless-slot census below names both rather than one.
pub(crate) const GLOBAL_SLOTS_GAMMA: &[GlobalSlot] = &[
    GlobalSlot { slot: "rates.gammaAlpha", weight_fields: &["w_gamma_alpha"] },
    GlobalSlot { slot: "rates.gammaK", weight_fields: &[] },
];
pub(crate) const GLOBAL_SLOTS_INVARIABLE: &[GlobalSlot] = &[GlobalSlot {
    slot: "rates.invariantFraction",
    weight_fields: &["w_pinv"],
}];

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
    if shares_gamma(cfg) {
        v.extend(GLOBAL_SLOTS_GAMMA.iter().map(|g| g.slot));
    }
    if shares_invariable(cfg) {
        v.extend(GLOBAL_SLOTS_INVARIABLE.iter().map(|g| g.slot));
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
/// Is the +Γ shape a SHARED slot?
///
/// ★★ KEYED ON THE FLAG, NOT THE WEIGHT — and that is MEASURED, against the reference's own pooling
/// line, not reasoned from the mixfrag precedent.  ✔ `--families --gamma 4 --weight-gamma-alpha 0`
/// still prints `Shared (global) parameters: rates.gammaAlpha, rates.gammaK` and THEN THROWS
/// *"every global/collection operator has weight 0 — nothing to sample the shared parameters"*.
/// ⇒ the reference decides SCOPE by slot and REFUSES a collection with no mover; it does not fall
/// back to a per-family fixed mixture.  ⚠ This is the OPPOSITE of `shares_mixfrag`, which reads the
/// `sample` field — there the fixed mixture is a different OBJECT (a configuration constant), here
/// the slot exists either way and only its mover goes away.
pub(crate) fn shares_gamma(cfg: &NativeRunConfig) -> bool {
    cfg.has_gamma
}

/// Is the +I invariant fraction a SHARED slot?  Same flag-not-weight rule, same measurement
/// (`--invariable` adds `rates.invariantFraction` to the reference's pooling line).
pub(crate) fn shares_invariable(cfg: &NativeRunConfig) -> bool {
    cfg.has_invariable
}

/// Either axis of the folded rate mixture is present ⇒ the mixture VALUE is ONE object across the
/// collection: seeded once, threaded as one, and suppressed in every per-family block.
///
/// ⛔ It is shared even when neither axis has a mover.  A fixed shared mixture is still SHARED — the
/// families must score under the same α — and letting each family seed its own from its own rng is
/// precisely the silent wrong answer this port exists to remove.
/// The collection's SHARED rate mixture as a `MixtureCfg`, for the sites that need the whole struct
/// rather than the `[p_inv, gamma_alpha]` pair.
///
/// ★ ONE expression covers both the shared and the absent case: with neither axis present the
/// placeholders are `p_inv = 0`, `gamma_alpha = 1`, `gamma_k = 1`, which IS `MixtureCfg::trivial()`,
/// so no branch is needed and there is no second spelling to drift.  ⚠ `gamma_k` follows `run.rs`'s
/// own construction (`if has_gamma { cfg.gamma_k } else { 1 }`) rather than being re-decided here.
/// ⚠ The two temperatures come from `trivial()`: `--families × --replica` is refused, so no rung
/// temperature can reach this driver.
pub(crate) fn shared_mixture_cfg(cfg: &NativeRunConfig, sm: [f64; 2]) -> evolmoves::engine::MixtureCfg {
    evolmoves::engine::MixtureCfg {
        p_inv: sm[0],
        gamma_alpha: sm[1],
        gamma_k: if cfg.has_gamma { cfg.gamma_k.max(1) } else { 1 },
        ..evolmoves::engine::MixtureCfg::trivial()
    }
}

pub(crate) fn shares_sub_mix(cfg: &NativeRunConfig) -> bool {
    shares_gamma(cfg) || shares_invariable(cfg)
}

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
    c.w_gamma_alpha = 0.0;
    c.w_pinv = 0.0;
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
        .chain(GLOBAL_SLOTS_GAMMA.iter())
        .chain(GLOBAL_SLOTS_INVARIABLE.iter())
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
    // ⚠ Top-level like the indel weights, so the `present` predicate's `else { true }` arm covers
    //   them; they are inspected unconditionally and simply read 0 when the mixture is absent.
    check("w_gamma_alpha", c.w_gamma_alpha);
    check("w_pinv", c.w_pinv);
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
    /// `alphaSlide` — the discretised-Γ shape, a MULTIPLICATIVE log-space random walk.
    /// ⚠ Its Jacobian is `ln(α'/α)`, which is NOT its sibling's: a copy-paste between the two
    ///   biases one axis, so each arm transcribes its own engine arm (13 and 12 respectively).
    SubMixAlpha,
    /// `pInvSlide` — the invariant-site fraction, a LOGIT-space random walk with Jacobian
    /// `ln[p'(1−p') / (p(1−p))]`.
    SubMixPinv,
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
    // ⛔⛔ BETWEEN gtr AND indel, and the position is MEASURED not chosen: `ts/run-analysis.ts` pushes
    //    `gtrBlockGibbs` at :650, `gammaIidRateMixture` at :656, `invariableSites` at :661 and
    //    `indelRates` at :685.  ✔ Independently confirmed against the reference's own acceptance
    //    tally at `-n 8` (= 8 rounds x one move per mover): `--gamma 4` reports 8 moves, adding
    //    `--invariable` reports 16, and `--gtr --gamma 4` reports 24 — i.e. gtr contributes TWO
    //    movers (the single-family freq + the pooled collection op) and γ one.
    if shares_gamma(cfg) && cfg.w_gamma_alpha > 0.0 {
        movers.push((Mover::SubMixAlpha, cfg.w_gamma_alpha));
    }
    if shares_invariable(cfg) && cfg.w_pinv > 0.0 {
        movers.push((Mover::SubMixPinv, cfg.w_pinv));
    }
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
    // ★ A NAMED REFUSAL, not a panic, and the wording is the REFERENCE'S — ✔ MEASURED:
    //   `--families --gamma 4 --weight-gamma-alpha 0` still POOLS the slot on the reference and then
    //   throws *"runMultiFamilyMCMC: every global/collection operator has weight 0 — nothing to
    //   sample the shared parameters."*  ⛔ It is reachable from the command line (zero every shared
    //   owner's weight), so a raw panic with a backtrace is the wrong tier of diagnosis for what is
    //   an ordinary argument mistake.
    if movers.is_empty() {
        crate::util::die("--families: every global/collection operator has weight 0 — nothing to sample \
            the shared parameters. The collection pools these slots but has no move that touches them; \
            give one of the shared owners a positive weight, or drop --families and run each family \
            separately.".to_string());
    }
    let total_w: f64 = movers.iter().map(|&(_, w)| w).sum();
    let moves_per_round = movers.len();
    let block_iters = (cfg.n / rounds).max(1);

    // The engine's own obs-table rule, not a guess.
    // ⚠ The per-family mixture values are PER-FAMILY state (the reference merges the global slots
    //    over each family's own extra), so they travel with the histories.
    let fl = FamilyLikelihood::new(cfg);
    let family_ll = |hs: &[HistoryData], sm: [f64; 2], q: &[f64], p: &[f64], lam: f64, mu: f64, r: f64,
                     mix: &Option<evolmoves::models::mixfrag::MixFragMixture>,
                     md: &Option<evolmoves::engine::MixDomParamsR>,
                     psis: &[Option<evolmoves::engine::MixDomResumeState>]| -> Vec<f64> {
        hs.iter().enumerate().map(|(f, h)| {
            // ⚠ Per-family ψ, from THIS family's last block; the PARAMETERS are the shared ones.
            let mdc = md.as_ref().map(|p| {
                let psi = psis[f].as_ref().map(|r| r.psi.as_slice()).unwrap_or(empty_psi.as_slice());
                (p, psi, leaf_names[f].as_slice())
            });
            fl.of(h, sm, q, p, lam, mu, r, mix.as_ref(), mdc)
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
                            md: &Option<evolmoves::engine::MixDomParamsR>,
                            sm: [f64; 2]| -> f64 {
        let mut lp = 0.0;
        // ⛔⛔ ONCE, not once per family.  The folded rate mixture is ONE object across the
        //    collection, so its Exp(α) and Beta(p_inv) priors enter the accept as a single
        //    difference — counting them F times targets `prior^F`, which is the silent wrong answer
        //    this whole coupled path exists to remove, reintroduced one level up.
        if cfg.has_gamma {
            lp += evolmoves::engine::log_alpha_prior_exp(sm[1], cfg.gamma_alpha_prior_rate);
        }
        if cfg.has_invariable {
            lp += evolmoves::engine::log_beta_density(sm[0], cfg.beta_a, cfg.beta_b);
        }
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

    // ★★ ONE SHARED `[p_inv, gamma_alpha]`, not one per family — this IS the coupling.
    //
    // ⛔⛔ The per-family `Vec` it replaces was the mechanism of a measured SILENT WRONG ANSWER:
    //    `--families --gamma 4` ran N INDEPENDENT families, each sampling its own `rates.gammaAlpha`
    //    from its own rng, which targets `prior^F` instead of `prior` — a DIFFERENT STATIONARY LAW
    //    rather than a slower chain, at exit 0 with a plausible output file.
    //
    // ★ SEEDED ONCE, on the DEDICATED stream, exactly as ψ is.  The engine would otherwise draw α and
    //   p_inv per block (`run.rs`: `if cfg.has_gamma && cfg.resume_sub_mix.is_none()`), giving every
    //   family a different mixture AND re-phasing its move stream.  Handing the value down through
    //   `resume_sub_mix` is CO-7's rule — a resume consumes NO rng for the mixture — which `run.rs`
    //   already implements and which the coupled driver simply needs to USE.
    // ⚠ ORDER: γ then +I, because the reference pushes `gammaIidRateMixture` at run-analysis.ts:656
    //   and `invariableSites` at :661, and each term's `sampleInitial` draws on the SAME seed stream.
    let mut cur_sub_mix: [f64; 2] = [0.0, 1.0];
    if shares_sub_mix(cfg) {
        let mut mix_seed_rng = MersenneTwister::new(cfg.seed ^ 0x0123_4567);
        if cfg.has_gamma {
            cur_sub_mix[1] =
                evolmoves::engine::draw_initial_gamma_alpha(&mut mix_seed_rng, cfg.gamma_alpha_prior_rate);
        }
        if cfg.has_invariable {
            cur_sub_mix[0] =
                evolmoves::engine::draw_initial_pinv(&mut mix_seed_rng, cfg.beta_a, cfg.beta_b);
        }
    }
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
                    #[cfg(test)]
                    BLOCK_THETA.with(|bt| {
                        if let Some(v) = bt.borrow_mut().as_mut() {
                            let mut dg: u64 = 0xcbf2_9ce4_8422_2325;
                            for (lo, hi, path) in &rs.psi {
                                for b in lo.to_le_bytes().iter().chain(hi.to_le_bytes().iter()).chain(path.iter()) {
                                    dg ^= *b as u64;
                                    dg = dg.wrapping_mul(0x100_0000_01b3);
                                }
                            }
                            v.push(BlockTheta {
                                round, family: f,
                                domains: rs.domains.clone(),
                                dom_dist: rs.dom_dist.clone(),
                                kappa_main: rs.kappa_main,
                                psi_len: rs.psi.len(),
                                psi_digest: dg,
                            });
                        }
                    });
                    c.resume_mixdom = Some(rs);
                }
                // ★ Round 0 is NOT a special case any more: ψ is pre-seeded above, so `md_resume[f]`
                //   is `Some` from the start and every block — round 0 included — receives its ψ
                //   through this same channel rather than drawing one from its own rng.
            }
            // ★ DERIVED, then RE-READ: the suppression and the check are separate so a later edit
            //   that re-enables a shared mover AFTER this line still aborts.
            // ★ The shared mixture travels on `resume_sub_mix`, which ALSO suppresses the engine's own
            //   per-block α/p_inv seeding draws (`run.rs` skips them when it is `Some`).  Without this
            //   each family would both score under a different α and consume rng the sweep does not
            //   expect — two defects, one channel.
            if shares_sub_mix(cfg) {
                c.resume_sub_mix = Some(cur_sub_mix);
            }
            suppress_global_movers(&mut c);
            assert_global_movers_suppressed(&c);
            let out = evolmoves::engine::run_mcmc_native(&histories[f], &cur_q, &cur_pi, c);
            histories[f] = out.final_history.to_history_data();
            // ⛔ CHECKED, not assumed: a shared mixture the block MOVED would be a family walking its
            //   own copy of a pooled parameter — the very defect this driver exists to remove — and it
            //   would be invisible in the output.  `suppress_global_movers` zeroes the two weights;
            //   this is the read-back that proves it reached the engine.
            if shares_sub_mix(cfg) {
                assert_eq!(
                    out.final_sub_mix[0].to_bits(), cur_sub_mix[0].to_bits(),
                    "family {f}'s block moved the SHARED p_inv ({} -> {}) — the suppression did not reach it",
                    cur_sub_mix[0], out.final_sub_mix[0]
                );
                assert_eq!(
                    out.final_sub_mix[1].to_bits(), cur_sub_mix[1].to_bits(),
                    "family {f}'s block moved the SHARED gamma_alpha ({} -> {}) — the suppression did not reach it",
                    cur_sub_mix[1], out.final_sub_mix[1]
                );
            } else {
                cur_sub_mix = out.final_sub_mix;
            }
            md_resume[f] = out.final_mixdom_resume.clone();
            last[f] = Some(out);
        }
        // ⛔ The per-family likelihoods are computed HERE, after the blocks and before the sweep that
        //    reads them — never carried across rounds.  ⚠ There used to be a seeding call before the
        //    loop as well; the compiler flagged its value as never read, and it was right: the block
        //    above always runs first and moves every history, so the seed was recomputed before any
        //    reader saw it.  Dropping it removes one whole N-family likelihood evaluation per run and
        //    is byte-neutral by construction — `family_ll` is pure and draws no rng.
        let mut cur_ll = family_ll(histories, cur_sub_mix, &cur_q, &cur_pi, lam, mu, r, &cur_mix, &cur_md, &md_resume);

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
            // ★ The proposed mixture rides ALONGSIDE the tuple rather than inside it: only two movers
            //   touch it, and widening a 8-wide tuple returned from ten arms to carry a value nine of
            //   them pass through unchanged would be churn with its own transcription risk.
            let mut prop_sub_mix = cur_sub_mix;
            let (prop_lam, prop_mu, prop_r, prop_q, prop_pi, prop_mix, prop_md, op_log_hr) = match movers[mi].0 {
                // ★ TRANSCRIBED from engine arm 13 (`alphaSlide`): a MULTIPLICATIVE log-space random
                //   walk, Jacobian `ln(α'/α)`.  ⚠ The engine adapts σ at iteration 99; the coupled sweep
                //   does NOT, exactly as the other coupled movers do not — the reference's `op.adapt`
                //   runs inside `runMCMC`, which the multi-family driver never calls for a global op.
                Mover::SubMixAlpha => {
                    let z = sample_normal(&mut g_rng);
                    let cur_alpha = cur_sub_mix[1];
                    let new_alpha = cur_alpha * (cfg.gamma_alpha_sigma * z).dexp();
                    prop_sub_mix[1] = new_alpha;
                    let hr = (new_alpha / cur_alpha).dln();
                    (lam, mu, r, cur_q.clone(), cur_pi.clone(), cur_mix.clone(), cur_md.clone(), hr)
                }
                // ★ TRANSCRIBED from engine arm 12 (`pInvSlide`): a LOGIT-space random walk whose
                //   Jacobian is `ln[p'(1−p')] − ln[p(1−p)]`.  ⛔ NOT the same as its sibling's — that
                //   is why these are two arms and not one parameterised by a field.
                Mover::SubMixPinv => {
                    let z = sample_normal(&mut g_rng);
                    let cur_p = cur_sub_mix[0];
                    let u = (cur_p / (1.0 - cur_p)).dln() + cfg.p_inv_sigma * z;
                    let new_p = 1.0 / (1.0 + (-u).dexp());
                    prop_sub_mix[0] = new_p;
                    let hr = new_p.dln() + (1.0 - new_p).dln() - cur_p.dln() - (1.0 - cur_p).dln();
                    (lam, mu, r, cur_q.clone(), cur_pi.clone(), cur_mix.clone(), cur_md.clone(), hr)
                }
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
                    // ⛔⛔ THE SHARED MIXTURE, NOT `MixtureCfg::trivial()`.  The comment that stood here
                    //    said trivial was CORRECT *"because a rate mixture is refused in combination
                    //    with a coupled --gtr run"* — true until 2026-12-22 and FALSE the moment the
                    //    mixture was coupled.  ✔ MEASURED: leaving it trivial made the native
                    //    OVER-ACCEPT on every `--gtr × mixture` cut (e.g. 22/24 against the
                    //    reference's 17/24, at an identical proposal count), because the block-Gibbs
                    //    proposal is DATA-INFORMED — its E-step under a trivial mixture is a different
                    //    conditional, so the Hastings ratio it returns is for a different move.
                    //    ★ A stale reason in a comment is how a correct line becomes a wrong one
                    //    without anybody editing it.
                    let (pi_new, q_new, hr) = freq_block_gibbs_step_data(
                        &hs, &cur_q, &cur_pi, &cur_exch, g.normalize,
                        g.a_pi, g.freq_k, g.freq_s, &shared_mixture_cfg(cfg, cur_sub_mix), rng,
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
            let prop_ll = family_ll(histories, prop_sub_mix, &prop_q, &prop_pi, prop_lam, prop_mu, prop_r, &prop_mix, &prop_md, &md_resume);
            let d_prior = global_log_prior(prop_lam, prop_mu, prop_r, &cur_exch, &prop_pi, &prop_mix, &prop_md, prop_sub_mix)
                - global_log_prior(lam, mu, r, &cur_exch, &cur_pi, &cur_mix, &cur_md, cur_sub_mix);
            let mut d_data = 0.0f64;
            for f in 0..n {
                d_data += prop_ll[f] - cur_ll[f];
            }
            #[cfg(test)]
            SWEEP_PROBE.with(|p| {
                if let Some(v) = p.borrow_mut().as_mut() {
                    if let (Some(t), Some(tp)) = (cur_md.as_ref(), prop_md.as_ref()) {
                        v.push(SweepProbe {
                            round,
                            family_count: n,
                            theta: t.clone(),
                            theta_prime: tp.clone(),
                            d_data,
                            d_prior,
                            hist: histories.to_vec(),
                            psis: (0..n).map(|f| md_resume[f].as_ref().map(|r| r.psi.clone()).unwrap_or_default()).collect(),
                            names: leaf_names.clone(),
                        });
                    }
                }
            });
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
                cur_sub_mix = prop_sub_mix;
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
        // ⚠ WIDENED 2026-12-22: this chained only INDEL and GTR, so its own message ("a global slot
        //    with NO mover is …") was broader than its population — a moverless slot declared in the
        //    MIXFRAG, MIXDOM, GAMMA or INVARIABLE family was simply not looked at.
        let empties: Vec<&str> = GLOBAL_SLOTS_INDEL
            .iter()
            .chain(GLOBAL_SLOTS_GTR.iter())
            .chain(GLOBAL_SLOTS_GAMMA.iter())
            .chain(GLOBAL_SLOTS_INVARIABLE.iter())
            .chain(GLOBAL_SLOTS_MIXFRAG.iter())
            .chain(GLOBAL_SLOTS_MIXDOM.iter())
            .filter(|g| g.weight_fields.is_empty())
            .map(|g| g.slot)
            .collect();
        assert_eq!(
            empties,
            vec!["gtr.normalize", "rates.gammaK"],
            "a global slot with NO mover is either CONFIGURATION that rides the slot channel because \
             the reference puts it in a term's stateSchema (gtr.normalize = whether to unit-rate \
             normalise; rates.gammaK = the discretised-Γ category count) or a forgotten suppression; \
             declare the mover, or say here why the slot has none"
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

// ⛔⛔ THE PROBE LIVES HERE, BELOW ALL PRODUCTION CODE, AND THAT PLACEMENT IS LOAD-BEARING.
//    It was first written just above `run_families_coupled`, and ✔ MEASURED: the source scrapers
//    truncate each file at its first `#[cfg(test)]` item, so a test-only item placed ABOVE
//    production code hides everything below it — here, every `die()` inside the coupled driver.
//    The refusal census caught it the moment a new refusal landed below the cut (`site count moved:
//    360 vs 361`), which is the third time in this estate that the production-only rule has hidden
//    exactly what the increment was adding.  ★ Rust does not care where a `#[cfg(test)]` item sits;
//    a census does.
/// ★★ THE COUPLED-TARGET PROBE — `#[cfg(test)]` only, so production compiles it out entirely
/// (the `LENGTH_CAP_REJ` shape).  It records, per shared-parameter move, the two halves of the
/// accept assembly ALONGSIDE everything needed to re-derive them INDEPENDENTLY.
///
/// ⛔ It exists because the coupled target is the one claim byte-identity to the reference does NOT
/// establish on its own merits: a port that reproduced the reference exactly would still be wrong if
/// the REFERENCE counted the shared prior F times.  The gate below asserts the structure
/// `Δ[prior ONCE] + Δ[Σ over ALL families]` directly, and it survives the reference's retirement.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct SweepProbe {
    pub(crate) round: usize,
    pub(crate) family_count: usize,
    pub(crate) theta: evolmoves::engine::MixDomParamsR,
    pub(crate) theta_prime: evolmoves::engine::MixDomParamsR,
    pub(crate) d_data: f64,
    pub(crate) d_prior: f64,
    pub(crate) hist: Vec<HistoryData>,
    pub(crate) psis: Vec<Vec<(evolmoves::tree::Node, evolmoves::tree::Node, Vec<u8>)>>,
    pub(crate) names: Vec<Vec<(evolmoves::tree::Node, String)>>,
}

#[cfg(test)]
thread_local! {
    pub(crate) static SWEEP_PROBE: std::cell::RefCell<Option<Vec<SweepProbe>>> =
        const { std::cell::RefCell::new(None) };
}

/// What each family's BLOCK was handed — the transport half of coupling.  ⛔ The suppression census
/// proves no block can MOVE a shared slot; it says nothing about every block RECEIVING the same
/// value, and a wiring slip there would let the collection drift apart while the sweep went on
/// pretending the parameters were shared.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct BlockTheta {
    pub(crate) round: usize,
    pub(crate) family: usize,
    pub(crate) domains: Vec<(Vec<f64>, Vec<f64>, f64, f64)>,
    pub(crate) dom_dist: Vec<f64>,
    pub(crate) kappa_main: f64,
    pub(crate) psi_len: usize,
    pub(crate) psi_digest: u64,
}

#[cfg(test)]
thread_local! {
    pub(crate) static BLOCK_THETA: std::cell::RefCell<Option<Vec<BlockTheta>>> =
        const { std::cell::RefCell::new(None) };
}

/// Arm the probe for the current thread and clear anything a previous run left.
#[cfg(test)]
pub(crate) fn arm_sweep_probe() {
    SWEEP_PROBE.with(|p| *p.borrow_mut() = Some(Vec::new()));
    BLOCK_THETA.with(|p| *p.borrow_mut() = Some(Vec::new()));
}

/// Disarm and take what was recorded.  ⚠ Disarms as well as drains, so a later production-shaped
/// call in the same test thread cannot silently keep appending.
#[cfg(test)]
pub(crate) fn take_sweep_probe() -> Vec<SweepProbe> {
    SWEEP_PROBE.with(|p| p.borrow_mut().take().unwrap_or_default())
}

#[cfg(test)]
pub(crate) fn take_block_theta() -> Vec<BlockTheta> {
    BLOCK_THETA.with(|p| p.borrow_mut().take().unwrap_or_default())
}

// ============================================================================
// The COUPLED TARGET's assembly — the one claim byte-identity does not establish on its own merits.
//
// ⛔⛔ WHY THIS EXISTS.  The F-7 cross-tier gate proves the native reproduces the REFERENCE.  It says
// nothing about whether the reference's coupled target is the RIGHT one — a port that matched a
// reference which counted the shared prior F times would be green on every byte cell.  And when the
// TypeScript is attic'd that comparison disappears entirely, leaving the coupled sampler with no
// instrument at all.  ⇒ these cells assert the STRUCTURE of the target directly:
//
//     log π(θ) = log prior(θ) counted ONCE  +  Σ_f log L_f(θ) summed over EVERY family
//
// which is exactly what `--families` coupling exists to deliver, and exactly what the `prior^F`
// silent wrong answer (the defect the whole GLOBAL_SLOTS_* programme was built to prevent) violates.
//
// ⚠ WHAT THESE CELLS ARE NOT.  They are DETERMINISTIC, not statistical: they check the accept
// ASSEMBLY, not that a chain with that assembly equilibrates to it.  That second claim is the
// MOVERS', and it is already carried reference-free — ✔ VERIFIED, not assumed:
//
//   • `engine::mixdom::the_mixdom_training_operators_sample_their_own_posterior`  (arms 89-94 vs an
//     independent importance sampler on the same target — the W5-34 port of `_stat_mixdom_train_db`)
//   • `engine::mixdom::the_mixdom_chain_samples_the_subtracted_target_not_the_double_counted_one`
//     (which of two candidate laws the chain occupies — the W5-35 port of `_stat_mixdom_joint_db`)
//
// and the coupled sweep reaches the SAME code: its `mixdom_*_step_data` entries are thin wrappers
// that re-borrow and call `mixdom_*_step`, which is what the engine arms call.  ⇒ the only surface
// coupling ADDS over a single-family `--sample-mixdom` run is the target assembly plus the transport
// of θ to each family's block — which is what these three cells gate.
//
// ★ SCOPE — WIDER THAN MixDom, and narrower than it looks.  `global_log_prior` is ONE closure
// summing a per-owner addend (indel · gtr · mixfrag · mixdom) and `d_prior` is ONE difference of it,
// so the OUTER assembly these cells gate — prior once, data summed over every family — is the SAME
// two lines every coupled owner runs through.  ⚠ What they do NOT gate is a defect INSIDE one
// owner's addend; a MixDom collection is simply the vehicle that makes the outer shape observable.
//
// ✔ PROVEN TO BITE, four perturbations, each restored byte-exact.  The separation is the point:
//
//   perturbation                            cell 1   cell 2   cell 3
//   P1  prior counted once per family        FAIL     FAIL      ok     d_prior 4.2446 vs ONE 1.4149
//   P2  data summed over family 0 alone      FAIL     FAIL*     ok     d_data  0.7838 vs Σ 1.5777
//   P3  every family handed family 0's ψ     FAIL     FAIL     FAIL
//   P4  only family 0 gets the shared κ       ok       ok      FAIL
//                                                    (* cell 2 fails at its CONTROL, not its claim)
//
// ⇒ P4 is what makes cell 3 worth having: a transport slip is INVISIBLE to the two assembly cells,
// because the sweep still scores every family under one θ while the blocks have drifted apart.
//
// ⚠ ONE HALF IS STILL OWED and is named rather than implied: `_stat_mixdom_train_sbc` — the
// GENERATIVE check that the movers recover parameters a forward simulator drew — is NOT ported
// (it needs `simulateMixDom`, and `grep -rn "simulate_mixdom" rust/src` is empty).  So the movers
// have a reference-free DB gate and no reference-free SBC gate, coupled or otherwise.
// ============================================================================
#[cfg(test)]
mod coupled_target_assembly {
    use super::*;
    use evolmoves::engine::PairwiseData;

    const AA: usize = 20;

    /// One 3-leaf protein family.
    ///
    /// ⛔⛔ GAPPED, AND THAT IS LOAD-BEARING.  ψ is a WITHIN-GAP ordering, so on a GAPLESS alignment
    /// it has no freedom at all: every family draws the only ordering there is, every ψ coincides, and
    /// the per-family-ψ control below passes or fails for a reason that has nothing to do with the
    /// code.  ✔ MEASURED — the first version of this fixture was ungapped and the control fired
    /// immediately ("3 of 3 families were handed the SAME ψ"), reproducing exactly the blindness the
    /// F-7 cross-tier gate had to be rebuilt around.  ⇒ each family carries its OWN gap pattern, so
    /// the ψ rows differ in SHAPE and the control is deterministic rather than probabilistic.
    ///
    /// ⚠ The residues differ too, so each family contributes its own likelihood surface — with
    /// identical families `Π_f L_f ∝ L_0^F` and the "summed over every family" half would be
    /// unfalsifiable.
    fn family(anc_len: usize, skips: [&[usize]; 3], res: [&[u32]; 3], bl: [f64; 3]) -> HistoryData {
        let mut pairwise = Vec::new();
        let mut seq_len: Vec<(u32, usize)> = vec![(3u32, anc_len)];
        let mut seqs = Vec::new();
        for leaf in 0..3usize {
            let kept: Vec<usize> = (0..anc_len).filter(|j| !skips[leaf].contains(j)).collect();
            assert_eq!(kept.len(), res[leaf].len(), "family fixture: leaf {leaf} residue count");
            pairwise.push(PairwiseData {
                lo: leaf as u32,
                hi: 3,
                pairs: kept.iter().enumerate().map(|(k, j)| [k, *j]).collect(),
            });
            seq_len.push((leaf as u32, kept.len()));
            seqs.push((leaf as u32, res[leaf].to_vec()));
        }
        seq_len.sort_by_key(|(n, _)| *n);
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, bl[0]), (1, 3, bl[1]), (2, 3, bl[2])],
            seq_len,
            seqs,
            pairwise,
        }
    }

    /// Three families that differ in RESIDUES, in GAP PATTERN and in BRANCH LENGTHS.
    fn collection() -> (Vec<HistoryData>, Vec<Vec<String>>) {
        let h = vec![
            family(7, [&[2], &[5], &[]],
                   [&[0, 1, 3, 4, 5, 2], &[0, 1, 2, 3, 4, 6], &[0, 1, 7, 3, 4, 5, 2]],
                   [0.31, 0.42, 0.53]),
            family(7, [&[1, 4], &[3], &[6]],
                   [&[8, 10, 11, 13, 9], &[8, 9, 10, 12, 13, 14], &[8, 15, 10, 11, 12, 13]],
                   [0.27, 0.49, 0.38]),
            family(8, [&[0], &[2, 6], &[4]],
                   [&[16, 17, 18, 19, 0, 1, 3], &[16, 17, 19, 0, 1, 2], &[16, 17, 18, 19, 0, 1, 3]],
                   [0.44, 0.35, 0.61]),
        ];
        let n: Vec<Vec<String>> = (0..3)
            .map(|f| (0..3).map(|i| format!("f{f}t{i}")).collect())
            .collect();
        (h, n)
    }

    fn jc20() -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0f64; AA * AA];
        for (i, row) in q.chunks_mut(AA).enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = if i == j { -1.0 } else { 1.0 / (AA as f64 - 1.0) };
            }
        }
        (q, vec![1.0 / AA as f64; AA])
    }

    /// A `--sample-mixdom --families` config.  ⚠ NO other shared owner is switched on, deliberately:
    /// `global_log_prior` then reduces to the MixDom parameter prior alone, so a `d_prior` mismatch
    /// localises to the MixDom term rather than to one of three co-active addends.
    fn cfg_for(names: &[Vec<String>], seed: u32, n_iter: usize) -> NativeRunConfig {
        let wire = evolmoves::models::mixdom_d3f1::mixdom_d3f1_term_wire(
            names[0].iter().enumerate().map(|(i, s)| (i as i64, s.clone())).collect(),
            true,
        );
        let mut c: NativeRunConfig = serde_json::from_str("{}").expect("serde defaults");
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = seed;
        c.n = n_iter;
        c.w_align_branch = 1.0;
        c.mixdom_term = Some(wire);
        c
    }

    fn drive(hists: &mut Vec<HistoryData>, names: &[Vec<String>], seed: u32, rounds: usize)
        -> Vec<SweepProbe>
    {
        drive_both(hists, names, seed, rounds).0
    }

    fn drive_both(hists: &mut Vec<HistoryData>, names: &[Vec<String>], seed: u32, rounds: usize)
        -> (Vec<SweepProbe>, Vec<BlockTheta>)
    {
        let (q, pi) = jc20();
        let cfg = cfg_for(names, seed, 24);
        arm_sweep_probe();
        let _ = run_families_coupled(hists, names, &q, &pi, &cfg, rounds);
        (take_sweep_probe(), take_block_theta())
    }

    /// ★★ **THE TARGET IS `Δ[prior ONCE] + Δ[Σ over EVERY family]`, re-derived independently.**
    ///
    /// For every shared-parameter move the gate recomputes both halves from the MODEL — the prior as
    /// a SINGLE difference, the data as a sum over ALL `n` families, each scored against its OWN
    /// history, ψ and leaf names — and requires the driver's own `d_prior`/`d_data` to match TO THE
    /// BIT.  ⚠ Bitwise, not a tolerance: the test accumulates in the same family order the driver
    /// does, so any difference is a structural one rather than rounding, and a tolerance would let a
    /// genuinely different composition hide inside it.
    ///
    /// ⛔ What makes this independent is not the FORMULA (shared, unavoidably) but the STRUCTURE:
    /// a driver counting the prior F times fails the first assertion, and one summing the data over
    /// family 0 alone fails the second, whatever the formula says.
    #[test]
    fn the_coupled_accept_is_the_prior_once_plus_the_data_over_every_family() {
        let (mut hists, names) = collection();
        let probes = drive(&mut hists, &names, 23, 4);
        assert!(!probes.is_empty(), "the sweep recorded no shared-parameter move");

        let cfg = cfg_for(&names, 23, 24);
        let mut data_nonzero = 0usize;
        for (i, p) in probes.iter().enumerate() {
            assert_eq!(p.family_count, 3, "move {i} saw {} families", p.family_count);

            // (1) THE PRIOR, as ONE difference — not n of them.
            let want_prior = mixdom_param_prior_of(&cfg, &p.theta_prime)
                - mixdom_param_prior_of(&cfg, &p.theta);
            assert_eq!(
                p.d_prior.to_bits(), want_prior.to_bits(),
                "move {i} (round {}): the shared prior entered the accept as {} where ONE difference \
                 is {want_prior} — a prior counted once per family targets prior^F, a DIFFERENT \
                 stationary law rather than a slower chain",
                p.round, p.d_prior
            );

            // (2) THE DATA, summed over EVERY family under its OWN history/ψ/names.
            let mut want_data = 0.0f64;
            for f in 0..p.family_count {
                let lp = evolmoves::engine::mixdom_forward_logz_ordered_from_data(
                    &p.hist[f], &p.theta_prime, &p.psis[f], &p.names[f]);
                let lc = evolmoves::engine::mixdom_forward_logz_ordered_from_data(
                    &p.hist[f], &p.theta, &p.psis[f], &p.names[f]);
                want_data += lp - lc;
            }
            assert_eq!(
                p.d_data.to_bits(), want_data.to_bits(),
                "move {i} (round {}): the data term was {} where the sum over all {} families is \
                 {want_data} — scoring a subset leaves the other families' evidence out of the \
                 shared parameters' posterior",
                p.round, p.d_data, p.family_count
            );
            if p.d_data != 0.0 { data_nonzero += 1; }
        }

        // ⛔ NON-VACUITY: an identity between two quantities that are both zero holds trivially.
        assert!(
            data_nonzero * 2 >= probes.len(),
            "only {data_nonzero} of {} moves moved the data term — the fixture is not exercising \
             the likelihood, so the sum-over-families half asserts nothing",
            probes.len()
        );
    }

    /// ★★ **THE FORMULA-FREE HALF: the prior does not grow with the collection, and the data does.**
    ///
    /// ⛔ The cell above shares the prior FORMULA with the driver.  This one needs no formula at all.
    /// ✔ At ROUND 0 the block seed is `seed + (round·n + f + 1)·STRIDE`, which at `round = 0, f = 0`
    /// is `seed + STRIDE` for EVERY collection size; ψ is seeded per family on a dedicated stream
    /// whose family-0 draw is the second either way; the sweep's own stream is `MT(seed ^ STRIDE)`;
    /// and the data-informed proposals read family 0 alone with no ψ.  ⇒ a 1-family and a 3-family
    /// run see the IDENTICAL (θ, θ′) pairs for round 0's six moves.
    ///
    /// So `d_prior` must be BIT-IDENTICAL across collection sizes (it is one object's prior) while
    /// `d_data` must NOT be (it sums over more families).  Together those two are the claim, stated
    /// without reference to how either quantity is computed.
    #[test]
    fn the_shared_prior_does_not_scale_with_the_collection_but_the_data_does() {
        let (all, names3) = collection();
        let mut one = vec![all[0].clone()];
        let names1 = vec![names3[0].clone()];
        let p1 = drive(&mut one, &names1, 23, 1);

        let (mut three, names3b) = collection();
        let p3 = drive(&mut three, &names3b, 23, 1);

        let r0_1: Vec<&SweepProbe> = p1.iter().filter(|p| p.round == 0).collect();
        let r0_3: Vec<&SweepProbe> = p3.iter().filter(|p| p.round == 0).collect();
        assert!(!r0_1.is_empty() && r0_1.len() == r0_3.len(),
            "round 0 recorded {} moves at F=1 and {} at F=3 — the two runs are not comparable",
            r0_1.len(), r0_3.len());

        // ⚠ THE COMPARISON IS BOUNDED BY ITS OWN PREMISE, and that bound is not a convenience.
        //    The two runs share (θ, θ′) only while their ACCEPTS agree — and the accepts are exactly
        //    what the extra families' evidence is entitled to change, since `d_data` differs.  So the
        //    cell compares moves while the premise holds and stops at the first divergence, with a
        //    floor below so a run that diverged immediately cannot pass by comparing nothing.
        //    ★ Move 0 is guaranteed: both runs enter it with the wire's θ and the same proposal.
        let mut data_differed = 0usize;
        let mut compared = 0usize;
        for (i, (a, b)) in r0_1.iter().zip(r0_3.iter()).enumerate() {
            if a.theta.kappa_main.to_bits() != b.theta.kappa_main.to_bits()
                || a.theta_prime.kappa_main.to_bits() != b.theta_prime.kappa_main.to_bits()
            {
                break; // the accepts have diverged; past here the two runs are at different states
            }
            compared += 1;
            assert_eq!(
                a.d_prior.to_bits(), b.d_prior.to_bits(),
                "round-0 move {i}: the shared prior contributed {} to a 1-family accept and {} to a \
                 3-family one — it is ONE object and must enter ONCE however many families share it",
                a.d_prior, b.d_prior
            );
            if a.d_data.to_bits() != b.d_data.to_bits() { data_differed += 1; }
        }
        assert!(compared > 0, "the two runs shared no move, so nothing was compared");

        // ⛔ The CONTROL, and it is what stops the assertion above being satisfiable by a driver
        //    that ignores the collection entirely: the DATA half must grow with it.
        assert!(
            data_differed > 0,
            "none of the {compared} comparable round-0 moves scored differently at F=1 vs F=3 — a \
             target insensitive to the collection would satisfy the prior assertion vacuously"
        );
    }

    /// ★★ **COUPLING IS TRANSPORT, NOT ONLY SUPPRESSION: every family's block is handed the SAME θ.**
    ///
    /// ⛔ The `global_slots` suppression census proves no per-family block can MOVE a shared slot.
    /// That is half the invariant.  The other half — that every block RECEIVES the shared value — is
    /// what makes the five slots shared at all, and nothing asserted it: a family whose
    /// `resume_mixdom` write was missed would run its block under STALE parameters, drifting away
    /// from the collection while the sweep went on scoring it as though it had not.  Both halves
    /// fail quietly (exit 0, a plausible output file), which is why both are now checked.
    ///
    /// Three legs, and the last two are what stop the first being satisfiable by a degenerate run:
    ///  1. within a round, the θ handed to every family is EQUAL, field for field — and the RECORD
    ///     COUNT is `rounds × n`, so a family that received nothing is caught by absence, not value;
    ///  2. θ MOVES between rounds (a frozen θ makes "all equal" hold trivially);
    ///  3. ψ DIFFERS between families — the control that distinguishes "θ is shared" from "everything
    ///     is shared", which is exactly the world the retired refusal's false root cause described.
    #[test]
    fn every_family_block_is_handed_the_same_shared_theta_but_its_own_psi() {
        let (mut hists, names) = collection();
        let rounds = 4usize;
        let (_sw, blocks) = drive_both(&mut hists, &names, 23, rounds);

        assert_eq!(
            blocks.len(), rounds * 3,
            "the shared parameters reached {} of the {} (round, family) blocks — a family whose              transport is missed runs under stale parameters and silently leaves the collection",
            blocks.len(), rounds * 3
        );

        let key = |b: &BlockTheta| {
            let mut v: Vec<u64> = vec![b.kappa_main.to_bits()];
            v.extend(b.dom_dist.iter().map(|x| x.to_bits()));
            for (f, e, i, d) in &b.domains {
                v.extend(f.iter().map(|x| x.to_bits()));
                v.extend(e.iter().map(|x| x.to_bits()));
                v.push(i.to_bits());
                v.push(d.to_bits());
            }
            v
        };

        let mut per_round: Vec<Vec<u64>> = Vec::new();
        for r in 0..rounds {
            let got: Vec<&BlockTheta> = blocks.iter().filter(|b| b.round == r).collect();
            assert_eq!(got.len(), 3, "round {r} recorded {} families", got.len());
            let k0 = key(got[0]);
            for b in &got[1..] {
                assert_eq!(
                    key(b), k0,
                    "round {r}: family {} was handed different shared parameters from family {} —                      the five MixDom slots are ONE object across the collection",
                    b.family, got[0].family
                );
            }
            // LEG 3 — ψ is per-family and must NOT be shared.
            let psis: std::collections::BTreeSet<(usize, u64)> =
                got.iter().map(|b| (b.psi_len, b.psi_digest)).collect();
            assert_eq!(
                psis.len(), got.len(),
                "round {r}: {} of {} families were handed the SAME ψ — the within-gap ordering is                  per-family latent state, and sharing it is the exact claim the lifted refusal's                  root cause got wrong",
                got.len() - psis.len() + 1, got.len()
            );
            per_round.push(k0);
        }

        // LEG 2 — θ must actually move, or leg 1 is a statement about a constant.
        let distinct: std::collections::BTreeSet<&Vec<u64>> = per_round.iter().collect();
        assert!(
            distinct.len() > 1,
            "the shared parameters were identical in all {rounds} rounds — the sweep accepted              nothing, so 'every family got the same θ' is a statement about the wire's defaults"
        );
    }
}
