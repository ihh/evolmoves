//! The SAMPLED-STATE SLOT vocabulary — the Rust counterpart of `ts/priors.ts`'s
//! `ChainState.extra: Map<string, StateSlot>`.
//!
//! ⛔ WHY THIS EXISTS, stated plainly because the port's shape argues against it.
//! TypeScript keeps every sampled parameter in ONE name-keyed map, so its kernel
//! (`ts/mcmc-runner.ts`, `ts/mcmc.ts`, `ts/priors.ts`) names no plugin at all — ✔ MEASURED,
//! 0 occurrences of `raser-persite` in any of the three.  The port instead gave each plugin
//! its own fields on `EngineState` (96 fields), its own `NativeRunConfig` fields (64), its own
//! `run_move` arms (104 of them), and its own hand-written mirror types.  ✔ MEASURED: one
//! plugin, `site_nu`, appears in 92 places across 7 files.
//!
//! That is the ROOT CAUSE of this estate's dominant bug class, not a tidiness complaint.  Every
//! cross-cutting fact — ownership, resume, trace, linkage, the prior fold position — has to be
//! RE-STATED per plugin by hand in N places, and then a census is written to catch the drift the
//! restatement creates.  The recorded tally is 7 of 7 active audit bugs; this week added the
//! `*Fixed*` tree-prior variants (12 omissions), the trace writer (6 of 15 residents), the resume
//! mirrors (2 of 12) and the checkpoint fingerprint (121 of 382 fields).
//!
//! ★ THE SHARPEST CASE IS THE PRIOR FOLD ORDER, which is bit-critical.  In TypeScript it is the
//! order terms are PUSHED into `priorTerms` — one list, one place.  Here it is hardcoded in
//! `target.rs::full_prior_from_param`'s body, whose own doc then says callers must fold the
//! substitution-owner term and the MixDom prior AFTER it and the dated terms LAST — so a
//! plugin's fold POSITION is distributed over that body, its ✔ 172 call sites, and a second
//! function.  That is why the §A5 trait term was folded in the wrong place and needed three
//! separate fixes to reach 0.00e+0.
//!
//! ⛔ THE VALUE SPACE IS NOT INVENTED — it is the reference's registered codec set, exactly.  TS
//! registers NO scalar codec, so a scalar slot is a LENGTH-1 `RealArray` there and is one here too.
//! Keeping the two value spaces identical is what makes a cross-tier slot census possible at all;
//! adding a `Real` variant "for convenience" would quietly end that.
//!
//! ⛔⛔ AND THE REGISTRY IS NOT `ts/priors.ts`'S — IT IS EXTENSIBLE, AND THE REFERENCE EXTENDS IT
//! TWICE.  An earlier version of this paragraph said the set was *"`ts/priors.ts`'s registered codec
//! set, exactly: `RealArray`, `IntegerArray`, `StringMap`, `RealMap`"*.  ✔ MEASURED by scraping
//! every `registerSlotCodec(` call in `ts/`: there are **SIX kinds across THREE files**, and the
//! other two are registered by PLUGINS, not by the core —
//! `ts/ancestral-sampling.ts` registers `AncestralSeqs` and `ts/indel-ordering.ts` registers
//! `BranchPaths`.  ⇒ the claim was not merely imprecise: it scoped the registry to one file, and so
//! described the port as COMPLETE against a set that is two kinds short.  That is this programme's
//! recurring Pattern-8 shape — a comment asserting a fact about the other tier that nothing checks —
//! inside the module whose whole job is to speak the other tier's vocabulary.
//!
//! ★ The two plugin kinds share ONE wire shape and are still TWO variants here, deliberately.  Both
//! serialise to `{ [integerKeyString]: number[] }` — `AncestralSeqs` is node → residue indices,
//! `BranchPaths` is packed `BranchKey` → SMIDE state path — so one variant with a tag field would
//! carry them equally well.  They are kept apart because the cross-tier census is a SET EQUALITY
//! over `kind()` against those six `registerSlotCodec` calls, and a 1:1 correspondence is what makes
//! that comparison mean anything: a tagged union would let the Rust side claim a kind it cannot
//! actually distinguish.
//!
//! ⚠ SCOPE OF THIS INCREMENT: additive and READ-ONLY.  Nothing in the chain reads a slot yet, so
//! this moves no float and cannot change a trajectory.  What it establishes is the ONE place each
//! resident declares which of its fields are SAMPLED STATE (as opposed to fixed configuration) —
//! the judgement that `*ResumeState`, the scalar-trace writer and a future linkage spec each make
//! separately today, and therefore each make differently.

use rustc_hash::FxHashMap;

/// One sampled-state value.  ⛔ The variant set IS `ts/priors.ts`'s `SLOT_CODECS` registration
/// list; do not extend it without extending that registry too, or the two tiers' state spaces
/// stop being comparable.
#[derive(Clone, Debug, PartialEq)]
pub enum SlotValue {
    /// `registerSlotCodec('RealArray', …)`.  ★ A SCALAR slot is this, with one element — TS has
    /// no scalar codec, so `indel.lambda` is `[0.01]` on both tiers.
    RealArray(Vec<f64>),
    /// `registerSlotCodec('IntegerArray', …)`.
    IntegerArray(Vec<i64>),
    /// `registerSlotCodec('StringMap', …)` — the coord-key → class-id latents (CAT, site-ω, …).
    /// ⚠ Carried as a SORTED `Vec` of pairs, not a hash map: the ledger-reproducibility rule is
    /// that a non-canonical iteration order feeding a float sum or an rng draw is a defect
    /// ([[canonical-enumeration-ledger-reproducibility]]), and a serialised slot is exactly that.
    StringMap(Vec<(String, String)>),
    /// `registerSlotCodec('RealMap', …)`.  Sorted, for the same reason.
    RealMap(Vec<(String, f64)>),
    /// `ts/ancestral-sampling.ts`'s `registerSlotCodec(ANCESTRAL_SEQS_KIND, …)` — the
    /// `ancestral.sequences` slot: INTERNAL node → its explicit residue indices.  ⚠ A PLUGIN-
    /// registered kind, not a core one; see the module doc for why the port was two kinds short.
    /// Sorted by node id, for the canonical-enumeration reason the maps above are sorted.
    AncestralSeqs(Vec<(i64, Vec<i64>)>),
    /// `ts/indel-ordering.ts`'s `registerSlotCodec(BRANCH_PATHS_KIND, …)` — the `indel.ordering`
    /// slot ψ: packed canonical `BranchKey` → that branch's SMIDE state path.  ⚠ The SAME wire
    /// shape as [`SlotValue::AncestralSeqs`] and a separate variant on purpose — the module doc
    /// says why.  Sorted by key.
    BranchPaths(Vec<(i64, Vec<i64>)>),
}

impl SlotValue {
    /// The scalar convenience constructor.  ⚠ Deliberately NOT a `Real` variant — see the module doc.
    pub fn scalar(x: f64) -> Self {
        SlotValue::RealArray(vec![x])
    }
    /// A `StringMap` in the reference's own emission order — see [`sort_js_object_keys`].
    pub fn string_map(mut pairs: Vec<(String, String)>) -> Self {
        sort_js_object_keys(&mut pairs);
        SlotValue::StringMap(pairs)
    }
    /// A `RealMap` in the reference's own emission order — see [`sort_js_object_keys`].
    /// ⚠ Its keys are `Node`s and packed `BranchKey`s, i.e. exactly the integer-like case where
    /// a lexicographic sort disagrees with the reference.
    pub fn real_map(mut pairs: Vec<(String, f64)>) -> Self {
        sort_js_object_keys(&mut pairs);
        SlotValue::RealMap(pairs)
    }
    /// The TS codec `kind` tag this value serialises under.  A cross-tier census compares THESE.
    pub fn kind(&self) -> &'static str {
        match self {
            SlotValue::RealArray(_) => "RealArray",
            SlotValue::IntegerArray(_) => "IntegerArray",
            SlotValue::StringMap(_) => "StringMap",
            SlotValue::RealMap(_) => "RealMap",
            SlotValue::AncestralSeqs(_) => "AncestralSeqs",
            SlotValue::BranchPaths(_) => "BranchPaths",
        }
    }

    /// Every kind this build can emit.  ⛔ Exists so the cross-tier census can compare SETS rather
    /// than spot-check: the jest half scrapes `registerSlotCodec(` out of `ts/` and compares against
    /// this, both directions, so a kind the reference registers and the port lacks is a RED test and
    /// not a sentence in a comment that nobody re-measures.
    pub const KINDS: &'static [&'static str] =
        &["AncestralSeqs", "BranchPaths", "IntegerArray", "RealArray", "RealMap", "StringMap"];
}

/// An ORDERED name→value list.  ⛔ Ordered, not a hash map: the order is the scalar-trace column
/// order and (once the fold is migrated) the prior fold order, both of which are observable.
/// `ts/priors.ts` makes the same choice for the same reason, and says so: *"`extra` is a `Map`
/// (not an object) so iteration order is insertion order — useful for deterministic serialization."*
pub type SlotList = Vec<(String, SlotValue)>;

/// The reference's CLOSED per-draw parameter list for `mcmc --samples`
/// (`ts/postproc/sample-params.ts SAMPLED_PARAM_SLOTS`) — the canonical model-parameter slots
/// `tkf92ParamsFromState` folds into `TKF92Params`, emitted on every Stockholm record as
/// `#=GF param.<slot> <v1> <v2> …` so `posterior-predictive` can simulate each replicate from ITS
/// draw rather than from the starting `-m` model.
///
/// ★★ THE ORDER IS THE WIRE, not a convenience: the reference iterates this list and pushes a
/// field for each slot PRESENT, so the GF lines come out in THIS sequence.  Sorting it, or adding a
/// name, changes the bytes of every `--samples` file.
///
/// ⚠ ALL TWELVE ARE `RealArray` and the reference SKIPS any slot of another kind, so a resident
/// that ever exposed one of these names with a different codec would silently drop its line on both
/// tiers.  The filter below mirrors that exactly rather than assuming the kind.
///
/// ⚠ `indel.multiplier` IS UNREACHABLE FROM EITHER CLI and is carried anyway, because the list is
/// the reference's and trimming it would make the ORDER ours.  ✔ MEASURED: the only thing in `ts/`
/// that registers that slot is a TOY TERM in `priors-sampled-params.test.ts`; no production term
/// owns it, so no `--samples` file on either tier can contain the line.  It costs one `find` miss
/// per draw.
///
/// ⛔ THIS LIST IS WHY THE `--samples` REFUSAL WAS 21 FLAGS AND SHOULD HAVE BEEN 5: an owner whose
/// latent is NOT here contributes NO param line at all, which is what made sixteen of those flags
/// byte-identical without any of this machinery.  Certified against the live TS export by
/// `ts/__tests__/native-cli-samples-owner-scope.test.ts` for as long as the reference exists.
pub const SAMPLED_PARAM_SLOTS: &[&str] = &[
    "indel.multiplier",
    "indel.rates",
    "gtr.exchangeabilities",
    "gtr.frequencies",
    "gtr.normalize",
    "mix.weights",
    "mix.frequencies",
    "mix.exchangeabilities",
    "mix.normalize",
    "rates.gammaAlpha",
    "rates.gammaK",
    "rates.invariantFraction",
];

// ───────────────────────────────────────── the CHANNEL: `serialize_extra` / `deserialize_extra`
//
// ⛔ THE WIRE SHAPE IS THE REFERENCE'S, not a convenient Rust one: `{slotName: {kind, value}}` with
// the slot names SORTED.  `ts/priors.ts serializeExtra` says why it sorts, and the reason is the
// one this estate keeps paying for: *"the serialized snapshot/checkpoint JSON — and any block
// content-address or digest over it — must be a pure function of CONTENT, not of slot INSERTION
// order (build-history-dependent).  Two nodes serializing the same state would otherwise emit
// byte-different (hence hash-different) checkpoints."*
//
// ⚠ **IT MATCHES THE REFERENCE'S CONTENT AND KEY ORDER, AND CANNOT MATCH ITS BYTES.** ✔ MEASURED:
// JS emits `2` where `serde_json` emits `2.0`; both agree on `-1.5`, `0.1` and `1e-300` (both use
// the shortest round-trip form).  ⇒ a gate here asserts content + order and DECLARES the formatting
// difference with its measurement, rather than claiming a byte-identity it does not have.  That is
// not a new limitation — cross-tier checkpoint interop is already a named deferral — but a gate
// that CLAIMED byte-identity and passed because nothing compared the bytes would be.

/// Serialise a slot list to the reference's `{slotName: {kind, value}}` form.
///
/// ⛔ Slot names SORTED, and the per-slot value in the reference's own emission order (map kinds go
/// through [`sort_js_object_keys`]).  ⚠ A DUPLICATE slot name is a hard error rather than a
/// last-one-wins overwrite: two residents claiming one name is a collision the declaration censuses
/// exist to prevent, and silently dropping one at the wire would hide it at the worst moment.
///
/// ⛔⛔ **THE EMITTED ORDER RESTS ON `serde_json`'s `preserve_order` FEATURE, which this crate
/// enables** (`Cargo.toml`; it is already load-bearing for the wasm boundary, alongside
/// `float_roundtrip`).  With it, `serde_json::Map` is an insertion-ordered `IndexMap` and the
/// sorted inserts below survive; WITHOUT it `Map` is a `BTreeMap` that re-sorts every key
/// **lexicographically**, which is exactly the convention JS does NOT use for integer-like keys:
/// `tree.nodeTimes` would silently emit `10,2,9` where the reference emits `2,9,10`.
/// ✔ That is not merely noted — `the_channel_matches_the_live_reference_shape_and_key_order` reads
/// the key order out of the emitted object, so dropping the feature fails it by name.
pub fn serialize_extra(slots: &SlotList) -> Result<serde_json::Value, String> {
    use serde_json::{json, Map, Value};
    let mut names: Vec<&str> = slots.iter().map(|(n, _)| n.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    if names.len() != slots.len() {
        let mut seen = std::collections::BTreeSet::new();
        let dup: Vec<&str> =
            slots.iter().map(|(n, _)| n.as_str()).filter(|n| !seen.insert(*n)).collect();
        return Err(format!("duplicate slot name(s) {dup:?} in one payload"));
    }
    let mut out = Map::new();
    for name in names {
        let v = &slots.iter().find(|(n, _)| n == name).expect("sorted from the same list").1;
        let value: Value = match v {
            SlotValue::RealArray(a) => json!(a),
            SlotValue::IntegerArray(a) => json!(a),
            SlotValue::StringMap(m) => {
                let mut o = Map::new();
                for (k, val) in m {
                    o.insert(k.clone(), Value::String(val.clone()));
                }
                Value::Object(o)
            }
            SlotValue::RealMap(m) => {
                let mut o = Map::new();
                for (k, val) in m {
                    o.insert(k.clone(), json!(val));
                }
                Value::Object(o)
            }
            SlotValue::AncestralSeqs(rows) | SlotValue::BranchPaths(rows) => {
                let mut o = Map::new();
                for (k, seq) in rows {
                    o.insert(k.to_string(), json!(seq));
                }
                Value::Object(o)
            }
        };
        out.insert(name.to_string(), json!({ "kind": v.kind(), "value": value }));
    }
    Ok(Value::Object(out))
}

/// The inverse.  ⛔ Every failure is NAMED — an unknown kind, a malformed entry, a value whose shape
/// does not match its declared kind.  A payload that half-parsed and silently dropped the rest is a
/// resume that continues from a state it never had.
pub fn deserialize_extra(v: &serde_json::Value) -> Result<SlotList, String> {
    let obj = v.as_object().ok_or_else(|| "extra payload is not an object".to_string())?;
    let mut out: SlotList = Vec::with_capacity(obj.len());
    for (name, entry) in obj {
        let e = entry.as_object().ok_or_else(|| format!("slot '{name}' is not an object"))?;
        let kind = e
            .get("kind")
            .and_then(|k| k.as_str())
            .ok_or_else(|| format!("slot '{name}' has no 'kind'"))?;
        let value = e.get("value").ok_or_else(|| format!("slot '{name}' has no 'value'"))?;
        let bad = |what: &str| format!("slot '{name}' ({kind}): {what}");
        let sv = match kind {
            "RealArray" => SlotValue::RealArray(
                value
                    .as_array()
                    .ok_or_else(|| bad("value is not an array"))?
                    .iter()
                    .map(|x| x.as_f64().ok_or_else(|| bad("a member is not a number")))
                    .collect::<Result<_, _>>()?,
            ),
            "IntegerArray" => SlotValue::IntegerArray(
                value
                    .as_array()
                    .ok_or_else(|| bad("value is not an array"))?
                    .iter()
                    .map(|x| x.as_i64().ok_or_else(|| bad("a member is not an integer")))
                    .collect::<Result<_, _>>()?,
            ),
            "StringMap" => {
                let o = value.as_object().ok_or_else(|| bad("value is not an object"))?;
                let mut rows: Vec<(String, String)> = Vec::with_capacity(o.len());
                for (k, x) in o {
                    rows.push((
                        k.clone(),
                        x.as_str().ok_or_else(|| bad("a value is not a string"))?.to_string(),
                    ));
                }
                SlotValue::string_map(rows)
            }
            "RealMap" => {
                let o = value.as_object().ok_or_else(|| bad("value is not an object"))?;
                let mut rows: Vec<(String, f64)> = Vec::with_capacity(o.len());
                for (k, x) in o {
                    rows.push((k.clone(), x.as_f64().ok_or_else(|| bad("a value is not a number"))?));
                }
                SlotValue::real_map(rows)
            }
            "AncestralSeqs" | "BranchPaths" => {
                let o = value.as_object().ok_or_else(|| bad("value is not an object"))?;
                let mut rows: Vec<(i64, Vec<i64>)> = Vec::with_capacity(o.len());
                for (k, x) in o {
                    let key: i64 = k.parse().map_err(|_| bad("a key is not an integer"))?;
                    let seq: Vec<i64> = x
                        .as_array()
                        .ok_or_else(|| bad("a value is not an array"))?
                        .iter()
                        .map(|y| y.as_i64().ok_or_else(|| bad("a member is not an integer")))
                        .collect::<Result<_, _>>()?;
                    rows.push((key, seq));
                }
                rows.sort_by_key(|(k, _)| *k);
                if kind == "AncestralSeqs" {
                    SlotValue::AncestralSeqs(rows)
                } else {
                    SlotValue::BranchPaths(rows)
                }
            }
            // ⛔ NOT a skip: an unknown kind means this build cannot represent the payload, and
            // carrying on without it is the silent-reset defect the channel exists to avoid.
            other => {
                return Err(format!(
                    "slot '{name}' declares kind '{other}', which this build has no codec for \
                     (known: {:?})",
                    SlotValue::KINDS
                ))
            }
        };
        out.push((name.clone(), sv));
    }
    // ⚠ serde_json preserves insertion order with `preserve_order` (this crate enables it), so the
    // list comes back in the file's order; sorting makes the round trip an identity regardless.
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// ⛔⛔ **JS OBJECT KEY ORDER — the rule a map-valued slot must emit in, MEASURED not assumed.**
///
/// Every map-valued slot (`StringMap`, `RealMap`) serialises to a JSON OBJECT, and ECMAScript
/// orders an object's own keys by a rule that is NOT lexicographic: **canonical non-negative
/// decimal keys come FIRST, in ascending NUMERIC order; everything else follows** (in insertion
/// order, which for a codec that sorts before inserting means lexicographic).
///
/// ✔ MEASURED against V8, including the cases a naive predicate gets wrong:
/// ```text
///   ['9','10','2','b','a','03','-1','1.5']  ->  ["2","9","10","b","a","03","-1","1.5"]
///   ['0','b','00']                          ->  ["0","b","00"]
///   ['134217732','2','201326596']           ->  ["2","134217732","201326596"]
///   ['18446744073709551615','5','b']        ->  ["5","18446744073709551615","b"]
/// ```
/// ⇒ `"03"`, `"-1"`, `"1.5"` and `"00"` are NOT numeric keys (a leading zero, a sign or a point
/// makes the string non-canonical), and there is no practical upper bound — V8 orders an arbitrarily
/// long run of digits numerically, so a `u64` parse is the wrong predicate at the top end and the
/// comparison is done on the DIGITS.
///
/// ⚠ **IT IS A NO-OP FOR EVERY PRODUCER THAT EXISTS TODAY, and that is why it is safe to introduce
/// now.** ✔ MEASURED: the five `StringMap` slots are keyed by `column_coords_key`, which starts with
/// a literal `K` (`K2,0.3,1.5`), so their numeric bucket is EMPTY and this reproduces their current
/// `sort()` exactly. What it changes is the first NODE-keyed or BRANCHKEY-keyed map — which is what
/// `tree.nodeTimes` and `tree.clockRates` are, and where a lexicographic sort would put 10 before 2.
pub fn is_js_numeric_key(k: &str) -> bool {
    if k.is_empty() || !k.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    // canonical: no leading zero unless the key IS "0"
    k == "0" || !k.starts_with('0')
}

/// Sort `pairs` into the order [`is_js_numeric_key`] describes.
pub fn sort_js_object_keys<T>(pairs: &mut [(String, T)]) {
    pairs.sort_by(|a, b| {
        match (is_js_numeric_key(&a.0), is_js_numeric_key(&b.0)) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            // both numeric: compare as NUMBERS — shorter digit string first, then lexicographic,
            // which is numeric order for canonical decimals of any length.
            (true, true) => a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)),
            (false, false) => a.0.cmp(&b.0),
        }
    });
}

// ───────────────────────────────────────── the extractors `restore_slots` is written against
//
// ⛔ WHY THESE EXIST RATHER THAN EACH IMPL MATCHING INLINE.  `restore_slots` is the INVERSE of
// `sampled_slots`, and the inverse is where a port silently loses state: a `match` arm that falls
// through, a name typo that finds nothing, a flattened array re-chunked at the wrong width.  Every
// one of those is a resume that SUCCEEDS with the state wrong — the failure mode
// `declare_checkpoint_residents!` exists to prevent, arriving through the mechanism meant to close
// it.  ⇒ lookup and type-check happen in ONE place, every failure is a NAMED error rather than a
// skip, and an impl that forgets a slot cannot compile its way past it.

/// The slot `name`, or a named error.  ⛔ Never `Option`: a missing slot on a restore path is a
/// checkpoint that does not fit this run, which must be REFUSED rather than defaulted.
pub fn slot<'a>(slots: &'a SlotList, name: &str) -> Result<&'a SlotValue, String> {
    slots
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v)
        .ok_or_else(|| format!("slot '{name}' is absent from the restore payload"))
}

/// The slot `name` if present — for a slot whose ABSENCE is meaningful (`mutsel.kappa` when κ is
/// not sampled, `trait.indicators` when BSSVS is off).  ⚠ Absence and emptiness are different: an
/// empty `trait.indicators` would restore as "every indicator off", i.e. a trait model with no
/// reachable transitions, which is why the emitting side omits the slot instead.
pub fn opt_slot<'a>(slots: &'a SlotList, name: &str) -> Option<&'a SlotValue> {
    slots.iter().find(|(n, _)| n == name).map(|(_, v)| v)
}

fn wrong_kind(name: &str, want: &str, got: &SlotValue) -> String {
    format!("slot '{name}' is a {} where a {want} was expected", got.kind())
}

/// A `RealArray` slot.
pub fn reals<'a>(slots: &'a SlotList, name: &str) -> Result<&'a [f64], String> {
    match slot(slots, name)? {
        SlotValue::RealArray(v) => Ok(v),
        other => Err(wrong_kind(name, "RealArray", other)),
    }
}

/// A LENGTH-1 `RealArray`, i.e. the reference's scalar convention.  ⚠ The length is CHECKED: TS has
/// no scalar codec, so a scalar really is a one-element array, and a longer one here means the
/// emitting side changed shape without the restoring side being told.
pub fn scalar(slots: &SlotList, name: &str) -> Result<f64, String> {
    let v = reals(slots, name)?;
    match v {
        [x] => Ok(*x),
        _ => Err(format!("slot '{name}' has {} element(s) where a scalar (length 1) was expected", v.len())),
    }
}

/// An `IntegerArray` slot.
pub fn ints<'a>(slots: &'a SlotList, name: &str) -> Result<&'a [i64], String> {
    match slot(slots, name)? {
        SlotValue::IntegerArray(v) => Ok(v),
        other => Err(wrong_kind(name, "IntegerArray", other)),
    }
}

/// A `StringMap` slot (the coord-key → class-id latents).
pub fn string_map<'a>(slots: &'a SlotList, name: &str) -> Result<&'a [(String, String)], String> {
    match slot(slots, name)? {
        SlotValue::StringMap(v) => Ok(v),
        other => Err(wrong_kind(name, "StringMap", other)),
    }
}

/// An `AncestralSeqs` slot.
pub fn ancestral_seqs<'a>(slots: &'a SlotList, name: &str) -> Result<&'a [(i64, Vec<i64>)], String> {
    match slot(slots, name)? {
        SlotValue::AncestralSeqs(v) => Ok(v),
        other => Err(wrong_kind(name, "AncestralSeqs", other)),
    }
}

/// A `BranchPaths` slot.
pub fn branch_paths<'a>(slots: &'a SlotList, name: &str) -> Result<&'a [(i64, Vec<i64>)], String> {
    match slot(slots, name)? {
        SlotValue::BranchPaths(v) => Ok(v),
        other => Err(wrong_kind(name, "BranchPaths", other)),
    }
}

/// A `StringMap` slot whose VALUES are class ids — the coord-key → class latents.
///
/// ⚠ The round trip is through DECIMAL TEXT, because that is the reference's type: its `StringMap`
/// codec is `Map<string, string>`, so `sampled_slots` stringifies and this parses back.  A
/// non-numeric value is a NAMED error rather than a silent 0 — a class id that failed to parse and
/// defaulted would re-seat that column on a resume.
pub fn class_map(slots: &SlotList, name: &str) -> Result<FxHashMap<String, usize>, String> {
    let mut out = FxHashMap::default();
    for (k, v) in string_map(slots, name)? {
        let id: usize = v
            .parse()
            .map_err(|_| format!("slot '{name}' maps '{k}' to '{v}', which is not a class id"))?;
        out.insert(k.clone(), id);
    }
    Ok(out)
}

/// Re-chunk a FLATTENED per-class slot (`cat.profiles`, `mix.frequencies`, `partition.freqs`, …)
/// at `width`.
///
/// ⛔ THE WIDTH COMES FROM THE RESIDENT, NOT FROM THE PAYLOAD, and the COUNT comes from the payload.
/// That asymmetry is the whole point: the width is the alphabet size, fixed by the run's own
/// configuration, while the class COUNT is GROWABLE (the CAT DP adds classes as the chain runs), so
/// a restore that derived the count from the resident would silently truncate a checkpoint written
/// by a longer chain.  ⚠ A resident with no current class has no width to re-chunk at; that is an
/// ERROR here rather than a silent skip, because a silently skipped restore is the defect.
pub fn chunked(flat: &[f64], width: usize, name: &str) -> Result<Vec<Vec<f64>>, String> {
    if width == 0 {
        // ⛔ An EMPTY payload at width 0 is ZERO ROWS, which is well defined — the width is only
        //    unknowable for a NON-empty one.  ✔ MEASURED: refusing both made `--partition` PANIC on
        //    resume the moment its refusal was lifted, because the DEFAULT `--partition-model
        //    linked-rate` carries rates only, so `freqs`/`exch` are legitimately empty on both
        //    sides and the width is read off the resident's own (empty) state.  The restore has
        //    nothing to re-chunk there and nothing to guess.
        if flat.is_empty() {
            return Ok(Vec::new());
        }
        return Err(format!(
            "slot '{name}' has {} element(s) but this resident has no class to take the row width \
             from — the restore cannot know how to re-chunk it",
            flat.len()
        ));
    }
    if !flat.len().is_multiple_of(width) {
        return Err(format!(
            "slot '{name}' has {} element(s), which is not a whole number of rows of width {width}",
            flat.len()
        ));
    }
    Ok(flat.chunks(width).map(|c| c.to_vec()).collect())
}

/// A CONFIGURATION slot: VERIFY, never adopt.
///
/// ⛔ `gtr.normalize` is the measured case, and the reference registers it in `stateSchema`
/// deliberately — *"so the term reads it as a field rather than capturing it in a closure"* — so a
/// checkpoint carries it.  It is NOT sampler state: it comes from the command line every run.
/// Restoring it would let a checkpoint silently OVERRIDE the user's flags, which is the run-identity
/// fingerprint's job to REFUSE.
///
/// ⚠ **Unreachable today, and that is why it is a backstop rather than a behaviour change.** The
/// fingerprint covers every chain-defining flag (`gtrNormalize` is `manifestRole: binding`) and is
/// compared BEFORE any restore runs, so a disagreement cannot get this far.  This is the same shape
/// as `run.rs`'s `!(summed_out && resume_rng_hex)` assert: a lib-level guard for a direct-engine or
/// wasm caller that does not go through the CLI's fingerprint.
pub fn verify_config_flag(slots: &SlotList, name: &str, current: bool) -> Result<(), String> {
    let got = scalar(slots, name)? != 0.0;
    if got == current {
        return Ok(());
    }
    Err(format!(
        "slot '{name}' is CONFIGURATION, not sampler state: the payload says {got} and this run is \
         configured {current}.  A checkpoint must not override the command line — re-run with the \
         flags the checkpoint was written under."
    ))
}

/// What a resident declares about ITSELF: which of its fields are sampled state.
///
/// ⛔ The one judgement this trait exists to make ONCE: a resident's fields split into SAMPLED
/// STATE (drifts as the chain runs; must resume, must trace, may be shared across families) and
/// FIXED CONFIGURATION (priors, proposal widths, move weights, alphabet data; comes from the
/// command line every run).  ✔ MEASURED on `CatResident`: 4 of its 22 fields are sampled, and its
/// `CatResumeState` mirror captures exactly those 4 — so the split is real and already known,
/// just re-derived separately by each consumer.
pub trait SampledSlots {
    /// The slot NAMES this resident owns, in canonical order.  ⚠ These are the TypeScript slot
    /// names (`codon.omega`, `raser.gammaAlpha`), NOT the Rust field names — the point is to
    /// speak the reference's vocabulary, since that is what a linkage spec, a checkpoint and a
    /// cross-tier census all key on.
    fn slot_names(&self) -> Vec<String>;
    /// Current values, in the SAME order as `slot_names`.
    fn sampled_slots(&self) -> SlotList;

    /// The scalar-trace ENTRIES this resident contributes: `(column name, value)` pairs, in the
    /// writer's order.
    ///
    /// ⛔ WHY PAIRS, AND WHY THIS REPLACED A `TraceRendering` ENUM.  The enum tried to make the
    /// rendering declarative — `NotTraced` / `SameName` / `Indexed(prefix)` / `Renamed(name)` — with
    /// the column COUNT derived so it could not be mis-declared.  ✔ MEASURED against the whole
    /// writer, four variants cannot express what is actually there: nested two-level indexing
    /// (`mixdom.freq{d}_{a}`, `partition.freq{k}_{a}`, `cat.p{c}_{a}`), SUBSET indexing (`mutsel.f{i}`
    /// iterates `free_indices`, not `0..n`), a column conditional on a flag (`mutsel.kappa` only when
    /// `sample_kappa`), and pair-keyed names (`bl.{lo}_{hi}`).  A closed enum of shapes would keep
    /// growing — it was the wrong primitive.
    ///
    /// ★ Returning PAIRS is strictly stronger than returning names.  The count is still derived (one
    /// loop produces both), and it additionally closes a hole the enum left open and that this
    /// module previously recorded as NOT covered: a name cannot desynchronise from its value,
    /// because the same iteration emits both.  Under the old split the writer's column/value
    /// correspondence was only positional and nothing checked it.
    ///
    /// ⚠ This is a trait METHOD reading `self`, not a stored closure over captured parameters — the
    /// shape the HARD RULE explicitly permits ("a class method reading `this.params` ... is also
    /// fine — the state is a readable field, not buried").
    fn trace_entries(&self) -> Vec<(String, f64)>;

    /// Put the state back — the INVERSE of [`SampledSlots::sampled_slots`].
    ///
    /// ⛔ THIS IS THE HALF THAT MAKES THE DECLARATION WORTH ANYTHING.  `sampled_slots` says what a
    /// resident holds; without an inverse the generic checkpoint channel can WRITE a file and not
    /// read it back, so every resume stays on its bespoke `resume_*` field.  The plan names this
    /// explicitly: *"`SampledSlots` grows a `restore_slots` half, the trait gains the round-trip
    /// property a census can assert over every implementor"*.
    ///
    /// ⛔ **EVERY FAILURE IS A NAMED ERROR, NEVER A SKIP.** A payload missing a slot, carrying the
    /// wrong kind, or carrying a flattened array that is not a whole number of rows is a checkpoint
    /// that does not fit this run — and the one thing that must never happen is for the restore to
    /// quietly do nothing and let the chain continue from a state it never had.
    ///
    /// ⚠ **THE RESIDENT MUST ALREADY BE CONSTRUCTED.** This fills VALUES into an existing resident;
    /// it does not build one.  That is the resume path's actual shape — `EngineState::new` builds
    /// every resident from the run's own argv and the restore then overwrites the sampled values —
    /// and it is what lets a flattened slot be re-chunked at a width the resident already knows
    /// ([`chunked`]).
    ///
    /// ⚠ **A CONFIGURATION slot is VERIFIED, not adopted** — see [`verify_config_flag`].  The slot
    /// map is a SERIALISATION surface, not a resume payload: the reference registers `gtr.normalize`
    /// in its `stateSchema` so the term can read it as a field, and restoring it would let a
    /// checkpoint override the user's command line.
    fn restore_slots(&mut self, slots: &SlotList) -> Result<(), String>;
}


/// Collect a resident's slots into an accumulating map, erroring loudly on a duplicate name.
/// ⛔ A silent overwrite is how two plugins would quietly share a slot name and corrupt each
/// other's state; this estate's rule is that a collision is a named refusal, never a last-writer-wins.
pub fn extend_slots(into: &mut SlotList, seen: &mut FxHashMap<String, ()>, from: SlotList) {
    for (name, v) in from {
        if seen.insert(name.clone(), ()).is_some() {
            panic!("duplicate sampled-state slot name '{name}': two residents claim the same slot");
        }
        into.push((name, v));
    }
}

// ============================================================================
// ★ THE CENSUS: the declared slot vocabulary and the scalar-trace writer must agree.
//
// ⛔ WHY A SOURCE-TEXT GUARD rather than a value comparison: the trace writer
// (`engine/run.rs`, the `push("name", value, &mut row)` sequence) is INLINE inside the runner's
// recording block and cannot be called from a test.  This estate's existing answer to that shape
// is the `factor_source_guards` idiom — read the production source as text and assert over what
// it literally contains — so that is what this is.
//
// ⛔ WHAT IT IS FOR: today there are two independent hand-written statements of "which of this
// resident's fields are sampled" (the writer, and the `*ResumeState` mirrors), and a third is
// wanted for linkage.  ✔ MEASURED, the writer covers 6 of 15 residents and the mirrors 2 of 12,
// i.e. they have ALREADY drifted apart.  This gate holds the NEW declaration against the writer
// for every prefix that has been migrated, so the two cannot diverge while both exist; when the
// writer is finally derived FROM the trait, the gate converts to a derived-vs-derived check and
// the hand list is gone.
#[cfg(test)]
mod slot_census {
    use super::*;
    use crate::engine::{CMixtureResident, GtrModel, Gy94Model, RaserModel, TkfDpResident};

    /// Every TRACE COLUMN name the scalar-trace writer literally pushes, harvested from the source.
    ///
    /// ⛔ A TRACE COLUMN IS NOT A SLOT.  ✔ MEASURED 2026-12-15, there are THREE vocabularies for the
    /// same parameters and they do not agree:
    ///   * the TS SLOT names — `gtr.exchangeabilities`, `cluster.alphaZ` (`ts/.../gtr-blockgibbs.ts`,
    ///     `ts/cluster/column-crp.ts`).  AUTHORITATIVE: what resume, a linkage spec and any
    ///     cross-tier comparison key on.
    ///   * the Rust TRACE COLUMNS — `gtr.exch{i}`, `tkfdp.alphaZ`.  A RENDERING: a `RealArray` slot is
    ///     flattened to indexed columns, sometimes under an ABBREVIATED prefix, and TKF-DP's columns
    ///     rename `cluster.*` to `tkfdp.*` outright.
    ///   * the `*Wire` / `*ResumeState` field names — a third.
    ///
    /// They COINCIDE only for a scalar slot whose prefix was not abbreviated — which is exactly the two
    /// residents piloted here, so the first version of this census asserted set equality and would have
    /// gone red on the very next resident (GTR or TKF-DP) for a reason that is not a defect.  The
    /// assertion below states the relation that is actually true.
    fn writer_slot_names() -> Vec<String> {
        let src = include_str!("run.rs");
        // ⛔ REGION-SCOPED, not line-shaped.  ✔ MEASURED: the writer spells a column name THREE ways
        // in one block — a literal on the `push(` line (`push("tkfdp.alphaZ", ...)`), a `format!`
        // inline (`push(&format!("partition.q{k}"), ...)`), and a name built on the PRECEDING line
        // (`let nm = format!("tkfdp.potts{i}"); push(&nm, ...)`).  A scraper keyed on `push(` lines
        // sees only two of the three and silently under-reports, which is how this harvester reported
        // TKF-DP as emitting `tkfdp.alphaZ` alone.
        //
        // ⚠ That is the THIRD failure of this scraper in three attempts (the first ate `*cur_ll` as a
        // comment continuation; the second compared a `format!` template to its own expansion), and
        // they share a cause: a text scraper depends on how the code happens to be FORMATTED, which
        // is not a property anyone maintains.  It is a stopgap.  The real fix is to DERIVE the writer
        // from these declarations, after which there is one list and no harvester at all; this gate
        // exists to hold the two in agreement until that lands.
        let begin = src.find("scalar_param_names.push(name.to_string());").expect("writer region start");
        let end = src.find("sampled_scalar_params.push(row);").expect("writer region end");
        assert!(begin < end, "writer region markers are out of order");
        let mut out = Vec::new();
        for line in src[begin..end].lines() {
            let t = line.trim_start();
            if t.starts_with("//") || t.starts_with("///") || t.starts_with('*') {
                continue; // prose naming a column must not satisfy a gate about code
            }
            if !(t.contains("push(") || t.contains("format!(")) {
                continue;
            }
            let mut rest = t;
            while let Some(q) = rest.find('"') {
                rest = &rest[q + 1..];
                let close = match rest.find('"') {
                    Some(c) => c,
                    None => break,
                };
                let lit = &rest[..close];
                rest = &rest[close + 1..];
                // slot-name shape: `prefix.name`, no whitespace; `{ident}` placeholders allowed.
                if lit.contains('.') && !lit.contains(char::is_whitespace) && !lit.contains('%') {
                    out.push(lit.to_string());
                }
            }
        }
        out
    }

    /// Does a rendered column name match one of the writer's literal strings?
    ///
    /// ⛔ THE WRITER EMITS TWO KINDS OF STRING and the first version of this census conflated them.
    /// A scalar column is a literal (`push("codon.omega", …)`), but an ARRAY column is a TEMPLATE
    /// (`push(&format!("gtr.exch{i}"), …)`), so harvesting the source text yields `gtr.exch{i}` — a
    /// pattern, not a name.  Comparing a resident's RENDERED columns (`gtr.exch0..5`) against that as
    /// sets is comparing a template to its own expansion, which can never agree.
    ///
    /// ⚠ Deliberately NOT fixed by having `trace_columns()` return templates: the declaration must be
    /// CONCRETE, because its whole purpose is to say which columns this resident's CURRENT state
    /// produces — `gtr.exch{i}` carries no length, and the length (A(A−1)/2 for exchangeabilities) is
    /// exactly what a reader needs.  So the TEMPLATE is lowered to a matcher instead.
    fn column_matches(rendered: &str, writer_literal: &str) -> bool {
        // `{ident}` stands for a non-negative integer index; everything else is literal text.
        let mut rest = rendered;
        let mut lit = writer_literal;
        while let Some(open) = lit.find('{') {
            let (pre, after) = lit.split_at(open);
            if !rest.starts_with(pre) {
                return false;
            }
            rest = &rest[pre.len()..];
            let close = match after.find('}') {
                Some(c) => c,
                None => return false,
            };
            lit = &after[close + 1..];
            let digits = rest.chars().take_while(|c| c.is_ascii_digit()).count();
            if digits == 0 {
                return false; // a placeholder must consume at least one digit
            }
            rest = &rest[digits..];
        }
        rest == lit
    }

    fn gy94() -> Gy94Model {
        Gy94Model {
            sampled: crate::engine::Gy94Sampled { omega: 0.3, kappa: 2.0 },
            adapt: crate::engine::Gy94Adapt { sigma: 0.3 },
            prior: crate::engine::Gy94Prior { omega_shape: 1.0, omega_rate: 1.0, kappa_shape: 1.0, kappa_rate: 1.0 },
            cfg: crate::engine::Gy94Cfg { codon_freqs: vec![1.0 / 61.0; 61], normalize: true, w_omega: 1.0, w_kappa: 1.0, sample_kappa: true },
        }
    }
    /// A=4 (DNA): 6 exchangeabilities, 4 frequencies — so the flattening is observable.
    fn gtr() -> GtrModel {
        GtrModel {
            sampled: crate::engine::GtrSampled { exch: vec![1.0; 6], freq: vec![0.25; 4] },
            adapt: crate::engine::GtrAdapt {
                freq_k: 2, freq_s: 8.0, freq_n_adapt: 0, freq_last_tput: 0.0,
                freq_k_dir: 1, freq_win: (0, 0), exch_k: 1, exch_win: (0, 0),
            },
            prior: crate::engine::GtrPrior { a_pi: 1.0, a_rho: 1.0, b_rho: 1.0 },
            cfg: crate::engine::GtrCfg { normalize: true, w_freq: 1.0, w_exch: 1.0 },
        }
    }
    /// A minimal C-mixture, needed only because TKF-DP embeds one as its profile VOCABULARY.
    fn cmix_stub() -> CMixtureResident {
        CMixtureResident {
            sampled: crate::engine::CMixtureSampled { weights: vec![0.5, 0.5], frequencies: vec![vec![0.25; 4]; 2], exchangeabilities: vec![1.0; 6] },
            adapt: crate::engine::CMixtureAdapt { profile_k: 2, profile_s: 8.0, profile_n_adapt: 0, profile_last_tput: 0.0, profile_k_dir: 1, exch_k: 1, profile_win: (0, 0), exch_win: (0, 0) },
            prior: crate::engine::CMixturePrior { alpha_w: 1.0, a_pi: 1.0, a_rho: 1.0, b_rho: 1.0 },
            cfg: crate::engine::CMixtureCfg { normalize: true, a: 4, w_weight: 1.0, w_profile: 1.0, w_exch: 1.0, class_q_raw: Vec::new() },
        }
    }

    /// ⛔ The RENAME case: slots are `cluster.*` / `column.*`, columns are `tkfdp.*`.
    fn tkfdp() -> TkfDpResident {
        TkfDpResident {
            cmix: cmix_stub(),
            sampled: crate::engine::TkfDpSampled { partition: Default::default(), potts_slot: vec![0.0; 4], alpha_z: 1.0 },
            adapt: crate::engine::TkfDpAdapt { potts_sigma: 0.3, potts_win: (0, 0) },
            prior: crate::engine::TkfDpPrior { alphaz_shape: 1.0, alphaz_rate: 1.0 },
            cfg: crate::engine::TkfDpCfg { pinned_realign: false, leaf_names: None, sigma_h: 1.0, alphaz_weight: 1.0, w_reassign: 1.0, w_potts: 1.0, w_alphaz: 1.0, subsample_fraction: 1.0, alphaz_slice_width: 1.0 },
        }
    }
    fn raser() -> RaserModel {
        RaserModel {
            sampled: crate::engine::RaserSampled { nu: 0.5, alpha: 1.0 },
            adapt: crate::engine::RaserAdapt { sigma: 0.3 },
            prior: crate::engine::RaserPrior { nu_shape: 1.0, nu_rate: 1.0, alpha_shape: 2.0, alpha_rate: 1.0 },
            cfg: crate::engine::RaserCfg { base_q: vec![0.0; 16], base_pi: vec![0.25; 4], m: 2, sample_alpha: true, w_nu: 1.0, w_alpha: 1.0 },
        }
    }

    /// ★★ **THE CHANNEL AGAINST THE LIVE REFERENCE — content and KEY ORDER, both directions.**
    ///
    /// The fixture below is `ts/priors.ts serializeExtra`'s own output, generated by running it on a
    /// map built deliberately OUT of sorted order with its inner maps out of key order. ⛔ That
    /// construction is the point: a fixture built in sorted order cannot tell a SORTING serialiser
    /// from one that merely preserves insertion order.
    ///
    /// ⚠ **CONTENT AND ORDER, NOT BYTES, and the difference is measured rather than waved at.**
    /// ✔ JS emits `1` where `serde_json` emits `1.0` (and `2` for `2.0`); both agree on `-1.5`,
    /// `0.1` and `1e-300`, since both use the shortest round-trip form. ⇒ the port can match the
    /// reference's CONTENT and its KEY ORDER exactly and cannot match its BYTES without a
    /// JS-compatible float printer. A gate that claimed byte-identity would pass only because
    /// nothing compared the bytes.
    #[test]
    fn the_channel_matches_the_live_reference_shape_and_key_order() {
        use super::{serialize_extra, SlotValue};
        // ✔ `npx tsx` over `serializeExtra`, 2026-12-18 — the reference's own output, verbatim.
        const TS: &str = r#"{"alpha.ints":{"kind":"IntegerArray","value":[3,1,2]},"ancestral.sequences":{"kind":"AncestralSeqs","value":{"2":[3],"10":[1,2]}},"beta.realmap":{"kind":"RealMap","value":{"2":0.2,"9":0.9,"10":1}},"indel.ordering":{"kind":"BranchPaths","value":{"2":[0],"134217732":[1,2]}},"mid.strmap":{"kind":"StringMap","value":{"a":"1","b":"10","c":"2"}},"zeta.scalar":{"kind":"RealArray","value":[2,-1.5,0.1,1e-300]}}"#;

        // the SAME payload, built in the SAME deliberately-unsorted order
        let slots: super::SlotList = vec![
            ("zeta.scalar".into(), SlotValue::RealArray(vec![2.0, -1.5, 0.1, 1e-300])),
            ("alpha.ints".into(), SlotValue::IntegerArray(vec![3, 1, 2])),
            ("mid.strmap".into(), SlotValue::string_map(vec![
                ("c".into(), "2".into()), ("a".into(), "1".into()), ("b".into(), "10".into())])),
            ("beta.realmap".into(), SlotValue::real_map(vec![
                ("9".into(), 0.9), ("10".into(), 1.0), ("2".into(), 0.2)])),
            ("ancestral.sequences".into(), SlotValue::AncestralSeqs(vec![(2, vec![3]), (10, vec![1, 2])])),
            ("indel.ordering".into(), SlotValue::BranchPaths(vec![(2, vec![0]), (134217732, vec![1, 2])])),
        ];
        let got = serialize_extra(&slots).expect("serialise");
        let want: serde_json::Value = serde_json::from_str(TS).expect("the TS fixture parses");

        // (1) the SLOT NAMES, in order
        let keys = |v: &serde_json::Value| -> Vec<String> {
            v.as_object().unwrap().keys().cloned().collect()
        };
        assert_eq!(keys(&got), keys(&want), "slot-name order must match the reference's");
        assert_eq!(
            keys(&got),
            ["alpha.ints", "ancestral.sequences", "beta.realmap", "indel.ordering", "mid.strmap", "zeta.scalar"],
            "and it must be SORTED — the fixture was built unsorted on purpose"
        );

        // (2) each slot's kind, and its map keys IN ORDER — the half a lexicographic sort fails
        for name in keys(&want) {
            let (g, w) = (&got[&name], &want[&name]);
            assert_eq!(g["kind"], w["kind"], "{name}: kind");
            if let Some(wo) = w["value"].as_object() {
                let go = g["value"].as_object().unwrap_or_else(|| panic!("{name}: not an object"));
                let gk: Vec<&String> = go.keys().collect();
                let wk: Vec<&String> = wo.keys().collect();
                assert_eq!(gk, wk, "{name}: map KEY ORDER must match the reference's emission");
            }
        }
        // ⛔ the decisive one, stated separately so it cannot be lost in the loop: a RealMap over
        //    integer-like keys emits 2,9,10 — a lexicographic sort would give 10,2,9.
        let rm: Vec<&String> = got["beta.realmap"]["value"].as_object().unwrap().keys().collect();
        assert_eq!(rm, ["2", "9", "10"]);
        // and a StringMap over NON-integer keys is lexicographic, so the rule is not "always numeric"
        let sm: Vec<&String> = got["mid.strmap"]["value"].as_object().unwrap().keys().collect();
        assert_eq!(sm, ["a", "b", "c"]);

        // (3) the DECLARED formatting difference, asserted so it cannot quietly become false
        let ts_txt = TS;
        let rs_txt = serde_json::to_string(&got).unwrap();
        assert!(ts_txt.contains(r#""10":1,"#) || ts_txt.contains(r#""10":1}"#),
                "the reference writes 1, not 1.0");
        assert!(rs_txt.contains(r#""10":1.0"#), "serde_json writes 1.0 — if this ever changes, the \
                bytes may now be comparable and this test should say so");
        assert_ne!(ts_txt, rs_txt, "bytes are NOT expected to match; content and order are");
    }

    /// The round trip is an identity over every kind, including the two plugin-registered ones.
    #[test]
    fn the_channel_round_trips_every_kind() {
        use super::{deserialize_extra, serialize_extra, SlotValue};
        let slots: super::SlotList = vec![
            ("a.reals".into(), SlotValue::RealArray(vec![1.5, -0.25, 1e-300])),
            ("b.ints".into(), SlotValue::IntegerArray(vec![-3, 0, 7])),
            ("c.smap".into(), SlotValue::string_map(vec![("k2".into(), "v".into()), ("k1".into(), "w".into())])),
            ("d.rmap".into(), SlotValue::real_map(vec![("10".into(), 1.0), ("2".into(), 0.5)])),
            ("e.anc".into(), SlotValue::AncestralSeqs(vec![(2, vec![0, 1]), (10, vec![])])),
            ("f.psi".into(), SlotValue::BranchPaths(vec![(7, vec![1])])),
        ];
        let back = deserialize_extra(&serialize_extra(&slots).unwrap()).unwrap();
        let mut want = slots.clone();
        want.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(back, want);
    }

    /// ⛔ Every refusal is NAMED.  A payload that half-parsed and silently dropped the rest is a
    /// resume continuing from a state it never had — the defect the whole channel exists to avoid.
    #[test]
    fn the_channel_refuses_rather_than_dropping() {
        use super::{deserialize_extra, serialize_extra, SlotValue};
        // a duplicate slot name is a collision, not a last-one-wins
        let dup: super::SlotList = vec![
            ("x.y".into(), SlotValue::scalar(1.0)),
            ("x.y".into(), SlotValue::scalar(2.0)),
        ];
        let e = serialize_extra(&dup).expect_err("a duplicate name must be refused");
        assert!(e.contains("x.y"), "{e}");

        // an unknown kind names itself AND the kinds this build has
        let v: serde_json::Value =
            serde_json::from_str(r#"{"q.r":{"kind":"Quaternion","value":[1]}}"#).unwrap();
        let e = deserialize_extra(&v).expect_err("an unknown kind must be refused");
        assert!(e.contains("Quaternion") && e.contains("RealArray"), "{e}");

        // a value whose SHAPE contradicts its kind
        let v: serde_json::Value =
            serde_json::from_str(r#"{"q.r":{"kind":"RealArray","value":{"a":1}}}"#).unwrap();
        assert!(deserialize_extra(&v).expect_err("shape mismatch").contains("not an array"));

        // a missing 'kind' / 'value'
        let v: serde_json::Value = serde_json::from_str(r#"{"q.r":{"value":[1]}}"#).unwrap();
        assert!(deserialize_extra(&v).expect_err("no kind").contains("no 'kind'"));
    }

    /// ⛔⛔ **THE JS OBJECT KEY ORDER, pinned against the MEASURED V8 output.**
    ///
    /// A map-valued slot serialises to a JSON object, and ECMAScript's own key order is not
    /// lexicographic.  These cases were taken from `node -e` runs, not from the spec text, because
    /// the spec's wording ("integer index", ≤ 2^53−1) does NOT describe what V8 does at the top end
    /// — ✔ MEASURED, a 20-digit key still sorts numerically.  ⇒ the predicate is CANONICAL DECIMAL,
    /// with no upper bound, and the comparison is on the digits.
    #[test]
    fn map_slots_emit_the_reference_key_order() {
        use super::{is_js_numeric_key, sort_js_object_keys};
        // the canonical-decimal predicate, including every case a naive parse gets wrong
        for k in ["0", "2", "10", "134217732", "18446744073709551615"] {
            assert!(is_js_numeric_key(k), "{k} IS a canonical decimal");
        }
        for k in ["", "03", "00", "-1", "1.5", "b", "K2,0.3", "1e3", " 1"] {
            assert!(!is_js_numeric_key(k), "{k} is NOT a canonical decimal");
        }
        fn order(keys: &[&str]) -> Vec<String> {
            let mut v: Vec<(String, u8)> = keys.iter().map(|k| (k.to_string(), 0u8)).collect();
            sort_js_object_keys(&mut v);
            v.into_iter().map(|(k, _)| k).collect()
        }
        // ✔ node: {9,10,2,b,a,03,-1,1.5} -> ["2","9","10","b","a","03","-1","1.5"]
        //   (the non-numeric tail is INSERTION order in JS; a codec that sorts before inserting
        //    makes it lexicographic, which is what this reproduces)
        assert_eq!(
            order(&["9", "10", "2", "b", "a", "03", "-1", "1.5"]),
            ["2", "9", "10", "-1", "03", "1.5", "a", "b"]
        );
        // ✔ node: {134217732,2,201326596} -> ["2","134217732","201326596"] — packed BranchKeys,
        //   where a lexicographic sort would give 134217732 < 2.
        assert_eq!(order(&["134217732", "2", "201326596"]), ["2", "134217732", "201326596"]);
        assert_eq!(order(&["0", "b", "00"]), ["0", "00", "b"]);
    }

    /// ⚠ **AND IT IS A NO-OP FOR EVERY PRODUCER THAT EXISTS TODAY** — which is why introducing it
    /// alongside the first node-keyed map is safe.  ✔ The five `StringMap` slots are keyed by
    /// `column_coords_key`, which begins with a literal `K`, so their numeric bucket is EMPTY and
    /// the new order reproduces the plain `sort()` they used.  A future coord-key format that
    /// started with a digit would change that silently, so the property is asserted rather than
    /// left to the comment.
    #[test]
    fn the_coord_key_format_keeps_the_new_order_a_no_op() {
        use super::{is_js_numeric_key, sort_js_object_keys};
        let keys = ["K0", "K2,0.3,1.5", "K1,10.0", "K10,2.7"];
        for k in keys {
            assert!(!is_js_numeric_key(k), "coord key {k} must not be a numeric key");
        }
        let mut a: Vec<(String, u8)> = keys.iter().map(|k| (k.to_string(), 0u8)).collect();
        let mut b = a.clone();
        sort_js_object_keys(&mut a);
        b.sort();
        assert_eq!(a, b, "on coord keys the JS order and a plain sort() must agree");
    }

    /// ★★ **THE ROUND TRIP — capture, PERTURB, restore, compare.**
    ///
    /// ⛔ The non-vacuity is the perturbation, and it is the whole test.  `restore_slots(x)` followed
    /// by `sampled_slots() == x` passes trivially for an inverse that does NOTHING, provided the
    /// resident already held `x`.  ⇒ the payload is taken from resident A and restored into a
    /// resident B holding DIFFERENT values, so an inverse that silently skips a field leaves B's own
    /// value in place and the comparison fails naming the slot.
    ///
    /// ⚠ Scoped to the residents that are CHEAP TO CONSTRUCT.  Most need an alphabet, a model file
    /// and a tree, so the estate-wide property is carried by the SOURCE census
    /// (`every_impl_restores_every_slot_it_declares`), which needs no instance at all.  This is the
    /// end-to-end evidence that the two halves really are inverses on the cases it can reach.
    #[test]
    fn capture_then_restore_reproduces_the_payload() {
        use super::SampledSlots;
        fn round_trip<T: SampledSlots>(name: &str, a: &T, b: &mut T) {
            let payload = a.sampled_slots();
            assert_ne!(
                payload,
                b.sampled_slots(),
                "{name}: the two fixtures hold the SAME state, so this round trip could not tell a \
                 working inverse from one that does nothing — perturb the second fixture"
            );
            b.restore_slots(&payload)
                .unwrap_or_else(|e| panic!("{name}: restore_slots refused its own payload: {e}"));
            assert_eq!(payload, b.sampled_slots(), "{name}: the round trip did not reproduce the payload");
        }

        let a = gtr();
        let mut b = gtr();
        b.sampled.exch = vec![2.5; 6];
        b.sampled.freq = vec![0.1, 0.2, 0.3, 0.4];
        round_trip("GtrModel", &a, &mut b);

        let a = raser();
        let mut b = raser();
        b.sampled.nu = 9.0;
        b.sampled.alpha = 7.0;
        round_trip("RaserModel", &a, &mut b);

        let a = cmix_stub();
        let mut b = cmix_stub();
        b.sampled.weights = vec![0.25, 0.75];
        b.sampled.frequencies = vec![vec![0.4, 0.3, 0.2, 0.1], vec![0.1, 0.2, 0.3, 0.4]];
        b.sampled.exchangeabilities = vec![3.0; 6];
        round_trip("CMixtureResident", &a, &mut b);

        let mut a = tkfdp();
        a.sampled.partition.insert("c0".to_string(), "k1".to_string());
        a.sampled.partition.insert("c1".to_string(), "k0".to_string());
        let mut b = tkfdp();
        b.sampled.potts_slot = vec![1.0, 2.0, 3.0, 4.0];
        b.sampled.alpha_z = 5.0;
        round_trip("TkfDpResident", &a, &mut b);
    }

    /// ⛔ A CONFIGURATION slot is VERIFIED, not adopted — the one asymmetry in the inverse, and the
    /// one a reader is most likely to "fix" into an assignment.
    ///
    /// ✔ `gtr.normalize` is registered in the reference's own `stateSchema` (*"so the term reads it
    /// as a field rather than capturing it in a closure"*), so a checkpoint carries it — and it is
    /// not sampler state: it comes from the command line every run.  Adopting it would let a
    /// checkpoint override the user's flags, which is the run-identity fingerprint's job to refuse.
    #[test]
    fn a_configuration_slot_is_refused_rather_than_adopted() {
        use super::SampledSlots;
        let a = gtr(); // cfg.normalize = true
        let mut b = gtr();
        b.cfg.normalize = false;
        let err = b.restore_slots(&a.sampled_slots()).expect_err(
            "a payload whose gtr.normalize disagrees with this run must be REFUSED, not adopted",
        );
        assert!(err.contains("gtr.normalize"), "the refusal must name the slot, got: {err}");
        assert!(!b.cfg.normalize, "the refused restore must not have mutated the configuration");
    }

    /// ⛔ The load-bearing direction: for every prefix whose resident has been MIGRATED, the
    /// declared names and the writer's names must be EQUAL as sets, BOTH WAYS.  A one-directional
    /// subset check would miss the defect that actually occurs here — the writer emitting a slot
    /// the declaration forgot, which is precisely how `--gtr`'s parameters went untraced until a
    /// later increment noticed (`run.rs`'s own comment records it).
    /// ⛔ THE WRITER IS DERIVED — asserted by its ABSENCE of hand-written resident blocks.
    ///
    /// Until the flip this module held two hand-written lists in agreement: each resident's declared
    /// columns, and the `push("...")` strings in `engine/run.rs`.  That census is now obsolete BY
    /// SUCCESS — the writer emits residents through one `trace_entries()` loop and has no per-resident
    /// strings left to harvest, so there is nothing to compare against.
    ///
    /// ⚠ A census that goes vacuous and is quietly deleted is the silent-coverage-loss shape this
    /// file exists to fight, so it is REPLACED rather than dropped: the property worth keeping is that
    /// the derivation cannot be partially undone.  If someone re-adds a hand-written
    /// `push("codon.omega", ...)` beside the loop, that resident's entries would be emitted twice and
    /// no name comparison would notice — this does.
    ///
    /// ⚠ `indel.*`, `rates.*` and `bl.*` are legitimately still hand-written: they are not residents
    /// (they read `EngineState`'s own scalars and branch-length map), so they are the allowed set and
    /// are named here rather than pattern-matched, so a new inline push cannot hide among them.
    #[test]
    fn the_trace_writer_emits_residents_only_through_the_derivation() {
        let src = include_str!("run.rs");
        let begin = src.find("scalar_param_names.push(name.to_string());").expect("writer region start");
        let end = src.find("sampled_scalar_params.push(row);").expect("writer region end");
        assert!(begin < end);

        const ALLOWED_INLINE: [&str; 6] =
            ["indel.lambda", "indel.mu", "indel.r", "rates.gammaAlpha", "rates.pInv", "bl."];

        let mut inline: Vec<String> = Vec::new();
        for line in src[begin..end].lines() {
            let t = line.trim_start();
            if t.starts_with("//") || t.starts_with("///") || t.starts_with('*') {
                continue;
            }
            if !(t.contains("push(") || t.contains("format!(")) {
                continue;
            }
            let mut rest = t;
            while let Some(q) = rest.find('"') {
                rest = &rest[q + 1..];
                let close = match rest.find('"') {
                    Some(c) => c,
                    None => break,
                };
                let lit = &rest[..close];
                rest = &rest[close + 1..];
                if lit.contains('.') && !lit.contains(char::is_whitespace) {
                    inline.push(lit.to_string());
                }
            }
        }
        // non-vacuity: the allowed inline pushes must STILL be found, or the scraper is broken again
        // (it has under-reported three times in this module's history, always silently).
        assert!(
            inline.len() >= ALLOWED_INLINE.len(),
            "harvested only {} inline column(s) from the writer region — the scraper is broken, not \
             the code; the {} allowed non-resident pushes must be visible.",
            inline.len(),
            ALLOWED_INLINE.len()
        );
        let unexpected: Vec<&String> = inline
            .iter()
            .filter(|c| !ALLOWED_INLINE.iter().any(|a| c.starts_with(a)))
            .collect();
        assert!(
            unexpected.is_empty(),
            "the trace writer hand-writes column(s) {unexpected:?}.  Residents must emit through \
             `trace_entries()`; a hand-written push beside the loop emits that resident TWICE and no \
             name comparison would catch it.  If this is a genuinely non-resident scalar, add it to \
             ALLOWED_INLINE in the same commit."
        );
    }

    /// ★ The declared names are the TYPESCRIPT SLOT NAMES, pinned verbatim — not the Rust field
    /// names and not the trace columns.  ✔ Verified against the reference: `goldman-yang.ts` defines
    /// `OMEGA_SLOT = 'codon.omega'` / `KAPPA_SLOT = 'codon.kappa'`, `raser.ts` `NU_SLOT = 'raser.nu'`
    /// / `GAMMA_ALPHA_SLOT = 'raser.gammaAlpha'`, `gtr-blockgibbs.ts` the three `gtr.*`, and
    /// `column-crp.ts` the `cluster.*` / `column.*` trio — all `kind: 'RealArray'`, which is why a
    /// scalar is a length-1 `RealArray` here rather than a `Real` variant.
    /// ⚠ A tidier Rust-side name would silently break every cross-tier comparison keyed on these.
    ///
    /// ⛔⛔ **THIS TEST IS FOUR NAMED CASES, NOT THE POPULATION CHECK — and reading it as the latter
    /// is how nine wrong names were written.**  ✔ MEASURED 2026-12-18: it asserts over 4 of the 11
    /// implementors, exactly the four whose names already agreed, while 9 of the 24 declared names
    /// existed NOWHERE in the reference.  The population property is
    /// `slot_vocabulary_census::every_declared_slot_name_is_one_the_reference_declares`, which
    /// scans every `fn slot_names` body in the engine tree.
    ///
    /// ★ It is KEPT rather than replaced because it carries something the census does not: the
    /// proof that slot names and TRACE COLUMNS are different vocabularies (the `assert_ne!` below),
    /// which is exactly the distinction that makes the census's per-method scoping necessary.
    #[test]
    fn the_declared_names_are_the_typescript_slot_names() {
        assert_eq!(gy94().slot_names(), vec!["codon.omega", "codon.kappa"]);
        assert_eq!(raser().slot_names(), vec!["raser.nu", "raser.gammaAlpha"]);
        assert_eq!(
            gtr().slot_names(),
            vec!["gtr.exchangeabilities", "gtr.frequencies", "gtr.normalize"]
        );
        assert_eq!(
            tkfdp().slot_names(),
            vec!["column.partition", "cluster.pottsMatrix", "cluster.alphaZ"]
        );
        // ★ GTR and TKF-DP are the cases proving slots and columns are DIFFERENT vocabularies.
        let gtr_cols: Vec<String> = gtr().trace_entries().into_iter().map(|(n, _)| n).collect();
        assert_ne!(gtr().slot_names(), gtr_cols);
        assert!(tkfdp().trace_entries().iter().all(|(c, _)| c.starts_with("tkfdp.")));
    }

    /// A scalar slot is a LENGTH-1 `RealArray` — the TS codec set registers no scalar kind, and
    /// matching it is what keeps a cross-tier census possible at all.
    #[test]
    fn scalars_are_length_one_real_arrays_and_values_track_the_live_fields() {
        for (name, v) in gy94().sampled_slots().into_iter().chain(raser().sampled_slots()) {
            assert_eq!(v.kind(), "RealArray", "scalar slot '{name}' must use the RealArray codec");
            match v {
                SlotValue::RealArray(a) => assert_eq!(a.len(), 1, "scalar slot '{name}' holds ONE element"),
                _ => unreachable!(),
            }
        }
        // the declared values are the residents' LIVE fields, not constants
        let g = gy94();
        assert_eq!(g.sampled_slots()[0].1, SlotValue::scalar(g.sampled.omega));
        assert_eq!(g.trace_entries()[0].1, g.sampled.omega);
    }

    /// ⛔ A STATED TEST COUNT.  ✔ MEASURED: refactoring this module once deleted two tests — the
    /// cross-tier vocabulary pin among them — by a text slice that spanned them, and the suite still
    /// reported `ok`, because a test that no longer exists cannot fail.  Silent coverage loss is the
    /// defect class this whole file exists to fight; the count makes it a red test instead.
    ///
    /// ⚠ **IT COUNTS THE WHOLE FILE, not this module** — `include_str!("slots.rs")` is the file —
    /// and until 2026-12-18 its failure message said *"slot_census has N tests"*, which is a claim
    /// about a scope it does not have.  ✔ The whole-file scan is the STRONGER property and is kept
    /// (a slice spanning either module's tests is caught); what changed is that the message now says
    /// what it measures.  The two modules are `slot_census` (6) and `slot_vocabulary_census` (5 —
    /// two census tests plus the two scrapers' own synthetic-input tests, which exist because an
    /// unchecked scraper deciding a census population is how the old trace predicate stood).
    #[test]
    fn the_census_still_has_every_test_it_is_supposed_to() {
        // ⚠ 11 -> 10 -> 11.  DOWN when `the_sixth_checkpoint_resident_is_declared_outstanding` was
        // deleted (its own message told the next reader to do exactly that, once `SummedOutResident`
        // got an impl); back UP when `every_impl_restores_every_slot_it_declares` landed with the
        // inverse half of the trait; on to 13 with the round trip and the configuration-slot
        // refusal; 15 with the JS object key order and its no-op proof; 18 with the CHANNEL
        // (`serialize_extra`/`deserialize_extra`) and its live-reference pin.
        const EXPECTED: usize = 19;
        let src = include_str!("slots.rs");
        // ⛔ The needle is ASSEMBLED, not written literally.  ✔ MEASURED: a literal `"#[test]"` here
        // matches ITSELF in the harvested source, so the first run reported 7 for 6 tests — the
        // self-match this estate has already been bitten by once (a source guard tripping on its own
        // comment).  `concat!` keeps the two halves apart in the file and joins them at compile time.
        let needle = concat!("#[", "test]");
        // ⛔ ...and COMMENT LINES are skipped, because the paragraph above — which explains the
        // self-match — contains the needle itself and was counted as a seventh test on the next run.
        // Prose naming a thing must not satisfy a gate about code; the writer harvester in this same
        // module already applies that rule, and this guard needed it for the same reason.
        let n = src
            .lines()
            .filter(|l| {
                let t = l.trim_start();
                !(t.starts_with("//") || t.starts_with("///") || t.starts_with('*'))
            })
            .filter(|l| l.contains(needle))
            .count();
        assert_eq!(
            n, EXPECTED,
            "slots.rs has {n} tests across its two census modules, expected {EXPECTED}.  If a test \
             was deliberately added or removed, change EXPECTED in the SAME commit — do not let the \
             count drift silently."
        );
    }

    /// ⛔ The matcher is the gate's INSTRUMENT, so it is tested rather than trusted: a scalar literal
    /// must match only itself, a template must match its own expansions and reject a foreign prefix,
    /// and a placeholder must require at least one digit (else `gtr.exch` would match `gtr.exch{i}`
    /// and the array/scalar distinction would silently collapse).
    #[test]
    fn the_column_matcher_distinguishes_a_template_from_a_literal() {
        assert!(column_matches("codon.omega", "codon.omega"));
        assert!(!column_matches("codon.omegaX", "codon.omega"));
        assert!(column_matches("gtr.exch0", "gtr.exch{i}"));
        assert!(column_matches("gtr.exch12", "gtr.exch{i}"));
        assert!(!column_matches("gtr.exch", "gtr.exch{i}"), "a placeholder must consume >=1 digit");
        assert!(!column_matches("gtr.freq0", "gtr.exch{i}"));
        // multi-placeholder templates occur too (mixdom / partition)
        assert!(column_matches("mixdom.exch1_7", "mixdom.exch{d}_{i}"));
        assert!(!column_matches("mixdom.exch1_", "mixdom.exch{d}_{i}"));
    }

    /// A duplicate slot name is a NAMED refusal, never a silent overwrite.
    #[test]
    #[should_panic(expected = "duplicate sampled-state slot name")]
    fn two_residents_claiming_one_slot_name_is_refused() {
        let mut acc: SlotList = Vec::new();
        let mut seen = FxHashMap::default();
        extend_slots(&mut acc, &mut seen, gy94().sampled_slots());
        extend_slots(&mut acc, &mut seen, gy94().sampled_slots());
    }
}

/// ★★ **THE SLOT-VOCABULARY CENSUS — every declared name, not a sample of four.**
///
/// ⛔⛔ **WHAT THIS REPLACES, and why the replacement is part of the rename rather than a
/// follow-up.**  `the_declared_names_are_the_typescript_slot_names` asserts over **4 of 11**
/// implementors — exactly the four whose names already agreed — while its own doc states the
/// property for all of them (*"⚠ A tidier Rust-side name would silently break every cross-tier
/// comparison keyed on these"*).  ✔ MEASURED 2026-12-18, before the rename: **9 of 24** declared
/// names existed NOWHERE in the reference, and every one of the nine was in the 7 implementors the
/// guard does not reach.  A guard that names a property and checks a subset is how they were
/// written in the first place.
///
/// ⚠ **THE POPULATION IS WALKED FROM THE TREE, not read from a file list.**  `residents.rs`'s
/// sibling census was blind to two residents because `sources()` was a hand-written list that had
/// drifted — the [[hand-maintained-list-drift-class]] inside the census built to close it.  Here a
/// new engine file is in the population the moment it exists.
#[cfg(test)]
mod slot_vocabulary_census {
    use std::collections::BTreeSet;

    /// The reference's slot names, transcribed 2026-12-18 from every `*_SLOT… = '…'` constant and
    /// every dotted `slotName: '…'` literal under `ts/`.
    ///
    /// ⛔ FROZEN rather than read at test time, deliberately: the reference is being retired, and a
    /// census that reads `ts/` dies with it.  ⚠ The transcription itself is checked against the LIVE
    /// reference by `ts/__tests__/slot-vocabulary-parity.test.ts` for as long as `ts/` exists — the
    /// W2-5 shape, where the durable half is the frozen list and the cross-tier half is what proves
    /// the freeze was faithful on the day it was taken.
    const REFERENCE_SLOT_NAMES: &[&str] = &[
    "ancestral.sequences",
    "bd.diversification",
    "bdmm.delta",
    "bdmm.migration",
    "bdmm.originFreq",
    "bdmm.Re",
    "bdmm.s",
    "bdsir.delta",
    "bdsir.N",
    "bdsir.R0",
    "bdsir.s",
    "bdsky.delta",
    "bdsky.Re",
    "bdsky.s",
    "bd.turnover",
    "branchSite.omegas",
    "branchSite.siteClass",
    "branchSite.weights",
    "branchSub.classParams",
    "cat.alphaZ",
    "cat.profiles",
    "cat.rho",
    "cluster.alphaZ",
    "cluster.pottsMatrix",
    "cluster.toReassign",
    "coalescent.Ne",
    "codon.kappa",
    "codon.omega",
    "column.catClass",
    "column.partition",
    "column.siteClass",
    "dynfield.alphaArch",
    "dynfield.archAssign",
    "dynfield.eta",
    "dynfield.fieldRate",
    "dynfield.piArch",
    "dynfield.piClass",
    "dynfield.rhoArch",
    "dynfield.rhoBetas",
    "dynfield.rhoChain",
    "dynfield.S",
    "dynfield.siteRate",
    "epiinf.delta",
    "epiinf.Re",
    "epiinf.s",
    "family.rateMultiplier",
    "fbd.sampledAncestors",
    "fbd.serialRate",
    "growth.growthRate",
    "growth.K",
    "growth.N0",
    "growth.Ne0",
    "gtr.exch",
    "gtr.exchangeabilities",
    "gtr.freq",
    "gtr.frequencies",
    "gtr.normalize",
    "indel.multiplier",
    "indel.ordering",
    "indel.rates",
    "legacy.slot",
    "mascot.migration",
    "mascot.Ne",
    "mixdom.indel",
    "mixdom.sub.exchangeabilities",
    "mixdom.sub.frequencies",
    "mixdom.top.kappa",
    "mixdom.top.nu",
    "mix.exchangeabilities",
    "mixfrag.mixture",
    "mix.frequencies",
    "mix.normalize",
    "mix.weights",
    "mutsel.fitness",
    "mutsel.kappa",
    "nt.kappa",
    "ovr.scale",
    "partition.exch",
    "partition.freqs",
    "partition.rates",
    "phydyn.gamma",
    "phydyn.N",
    "phydyn.origin",
    "phydyn.R0",
    "private.shared",
    "raser.gammaAlpha",
    "raser.nu",
    "rates.gammaAlpha",
    "rates.gammaK",
    // ⛔ THE FOUR THE TRANSCRIPTION MISSED, and they share one cause: a SYSTEM-OWNED slot is set by
    // a MOVE with a bare literal (`extra.set('tree.nodeTimes', …)`) rather than registered in a
    // term's `stateSchema` or named by a `*_SLOT` constant — the two idioms the original scrape
    // looked for.  ⇒ the cross-tier census passed over them because BOTH halves were blind in the
    // same way, which is the one shape a two-sided set comparison cannot catch.
    // ⚠ Three of the four are the DATED TREE'S CORE STATE — node ages, per-branch clock rates and
    // the explicit root — i.e. exactly what `Mode2State` holds and could not have declared, because
    // the names were not in the vocabulary a declaration is checked against.
    "rates.invariantFraction",
    "seirphydyn.gamma",
    "seirphydyn.migration",
    "seirphydyn.N",
    "seirphydyn.origin",
    "seirphydyn.R0",
    "site.mutselClass",
    "siteMutsel.fitness",
    "siteMutsel.weights",
    "site.nuClass",
    "siteNu.weights",
    "site.omegaClass",
    "siteOmega.weights",
    "test.subScale",
    "time.gridMode",
    "time.gridPoints",
    "toy.counter",
    "trait.exchangeabilities",
    "trait.frequencies",
    "trait.indicators",
    "trait.rate",
    "tree.branchLengths",
    "tree.clockRates",
    "tree.nodeTimes",
    "tree.root",
    "yule.lambda",
    ];

    /// Every `.rs` file under `src/engine`, walked from the tree.
    /// Every production engine source, from the SHARED walk ([`crate::engine::source_census`]).
    ///
    /// ⛔ This function used to own BOTH the walk and the truncation, under a comment calling itself
    /// *"the shared reader … the only place it cannot be forgotten by the next scraper"*.  ✔ Three
    /// later scrapers then COPIED it instead of calling it — the drift class it names, applied to
    /// itself — and two of them hand-listed their files as well.  It is shared in fact now.
    fn engine_sources() -> &'static [(String, String)] {
        crate::engine::source_census::census::engine_sources()
    }

    /// The string literals inside every `fn slot_names` body.  ⛔ Scoped to that method: the SAME
    /// strings appear in `trace_entries` as TRACE COLUMN names, which are a different, user-visible
    /// vocabulary — the two must not be conflated, which is the point the guard this replaces makes
    /// about GTR and TKF-DP.
    fn declared_slot_names() -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for (_f, src) in engine_sources() {
            let mut from = 0usize;
            while let Some(i) = src[from..].find("fn slot_names(&self)") {
                let a = from + i;
                let b = src[a..].find("\n    fn ").map(|k| a + k).unwrap_or(src.len());
                let mut rest = &src[a..b];
                while let Some(q) = rest.find('"') {
                    rest = &rest[q + 1..];
                    let Some(e) = rest.find('"') else { break };
                    let lit = &rest[..e];
                    if lit.contains('.') && !lit.contains(' ') {
                        out.insert(lit.to_string());
                    }
                    rest = &rest[e + 1..];
                }
                from = b;
            }
        }
        out
    }

    #[test]
    fn every_declared_slot_name_is_one_the_reference_declares() {
        let rust = declared_slot_names();
        // ⛔ NON-VACUITY: a scan that found nothing would make the comparison pass while asserting
        //    nothing. ✔ Measured 24 declared names across 11 implementors.
        assert!(rust.len() >= 20,
            "the slot-name scan found only {} names — the extraction broke, and an empty population \
             makes this gate vacuous", rust.len());
        let reference: BTreeSet<&str> = REFERENCE_SLOT_NAMES.iter().copied().collect();
        let invented: Vec<&String> = rust.iter().filter(|n| !reference.contains(n.as_str())).collect();
        assert!(invented.is_empty(),
            "{} slot name(s) exist in the Rust port and NOWHERE in the reference:\n  {}\n\
             A slot name is the key a checkpoint, a linkage spec and a cross-tier census all use, so \
             a Rust-local name makes that state unreachable from the other tier. Rename it to the \
             reference's name — the `SampledSlots` doc already says these ARE the reference's names.",
            invented.len(),
            invented.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n  "));
    }

    /// **The `--families` GLOBAL-slot names are the REFERENCE's, not local inventions.**
    ///
    /// ★ `bin/evolmoves/families.rs::GLOBAL_SLOTS_*` names the slots a coupled collection SHARES; the
    /// name is what the user-visible note prints and what a `LinkageSpec` is keyed by, because
    /// `\secref{linkage}` makes scope a runtime configuration over slot NAMES rather than over term
    /// identity.  ⛔ A Rust-local name there would make the shared state unaddressable from the other
    /// tier — and the `[[bin]]` crate cannot see this frozen list, so the tie has to be asserted from
    /// THIS side.  ⚠ If a slot is added there, add it here; the duplication is four strings and the
    /// alternative is a cross-crate export of a test-only constant.
    #[test]
    fn the_families_global_slot_names_are_reference_names() {
        let reference: BTreeSet<&str> = REFERENCE_SLOT_NAMES.iter().copied().collect();
        for name in ["indel.rates", "gtr.exchangeabilities", "gtr.frequencies", "gtr.normalize"] {
            assert!(
                reference.contains(name),
                "`{name}` is declared GLOBAL by the --families coupled path but is NOT a reference \
                 slot name; a coupled run would print, and link on, a name the other tier cannot \
                 resolve"
            );
        }
    }

    /// The reverse direction, COUNTED rather than failed: the reference declares slots this engine
    /// has no resident for (plugins the port has not reached, plus a handful of test-only slots).
    /// ⚠ A hard failure here would be wrong — the port is incomplete BY PLAN — but an uncounted gap
    /// is how it grows without anyone deciding. The literal moves only in a deliberate edit.
    /// ⛔⛔ `slot_names()` and the KEYS of `sampled_slots()` must be the SAME LIST, and until now
    /// nothing checked it for any resident.  A name declared but never emitted is the defect that
    /// matters: a consumer walking `slot_names` to decide what to read back finds a slot the writer
    /// never wrote, and the honest outcomes are "silently absent" or "restored as a default" — the
    /// second being a chain continuing from a state it never had.  The reverse (emitted but not
    /// declared) is the mirror: a slot that round-trips but that no census can see.
    ///
    /// ⚠ This is a DECLARATION-CONSISTENCY census, NOT a round trip.  It cannot be a round trip yet:
    /// there is no `restore_slots`, so there is nothing to compare a restored resident against. It
    /// checks the one property that IS available — and it covers EVERY implementor by reading source,
    /// where the sibling name census asserts over four hand-written instances.
    #[test]
    fn every_impl_declares_exactly_the_slots_it_emits() {
        let mut checked = 0usize;
        for (file, src) in engine_sources() {
            for (ty, names_body, slots_body) in impl_bodies(src) {
                let declared = string_literals(&names_body);
                let emitted = string_literals(&slots_body);
                assert!(
                    !declared.is_empty(),
                    "{file}: `{ty}`'s slot_names body names no slot at all"
                );
                assert_eq!(
                    declared, emitted,
                    "{file}: `{ty}` declares {declared:?} but emits {emitted:?}.  The two lists are \
                     the same list; a name in one and not the other is a slot that either cannot be \
                     read back or cannot be seen by a census."
                );
                checked += 1;
            }
        }
        // a floor, because a scraper that matched nothing would pass every assertion above
        assert!(checked >= 14, "only {checked} impl(s) found — the scraper is broken");
    }

    /// ⛔⛔ EVERY IMPL'S **INVERSE** MUST MENTION EVERY SLOT IT DECLARES.
    ///
    /// `restore_slots` is where a port silently loses state: an inverse that reads three of a
    /// resident's four slots compiles, type-checks, round-trips the three it knows about, and
    /// resumes a chain from a state it never had.  Nothing about that is visible at the call site.
    ///
    /// ★ **THIS CENSUS IS CHEAP ONLY BECAUSE THE SLOT NAME IS A LITERAL IN BOTH BODIES.** The
    /// declaration names the slot and so must the restore, so a set comparison over the two bodies'
    /// string literals catches the omission without constructing a single resident — which matters,
    /// because most of these residents need an alphabet, a model file and a tree to build.
    ///
    /// ⚠ It is a NECESSARY condition, not the round trip. It says the inverse MENTIONS the slot,
    /// not that it writes it to the right field. The round trip is asserted separately, on the
    /// residents that are cheap to construct.
    #[test]
    fn every_impl_restores_every_slot_it_declares() {
        let mut checked = 0usize;
        for (file, src) in engine_sources() {
            for (ty, names_body, _) in impl_bodies(src) {
                let declared: Vec<String> = string_literals(&names_body);
                let at = src.find(&format!("SampledSlots for {ty}")).expect("impl start");
                let restore = fn_body(&src[at..], "fn restore_slots").unwrap_or_else(|| {
                    panic!(
                        "{file}: `{ty}` implements `SampledSlots` but has no `restore_slots` body — \
                         the generic channel could capture its state and never put it back"
                    )
                });
                let missing: Vec<&String> = declared.iter().filter(|n| !restore.contains(*n)).collect();
                assert!(
                    missing.is_empty(),
                    "{file}: `{ty}` declares {declared:?} but its `restore_slots` never mentions \
                     {missing:?}.  A slot captured and not restored is a resume that SUCCEEDS with \
                     that state reset."
                );
                checked += 1;
            }
        }
        assert!(checked >= 14, "only {checked} impl(s) found — the scraper is broken");
    }

    /// `(type, slot_names body, sampled_slots body)` for every `SampledSlots` impl in `src`.
    /// PURE, so it is driven over synthetic input below.
    fn impl_bodies(src: &str) -> Vec<(String, String, String)> {
        let mut out = Vec::new();
        let mut from = 0usize;
        while let Some(i) = src[from..].find("SampledSlots for ") {
            let at = from + i + "SampledSlots for ".len();
            let ty: String = src[at..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            from = at + ty.len();
            if ty.is_empty() {
                continue;
            }
            let rest = &src[at..];
            let (Some(n), Some(s)) = (fn_body(rest, "fn slot_names"), fn_body(rest, "fn sampled_slots")) else {
                continue;
            };
            out.push((ty, n, s));
        }
        out
    }

    /// The brace-matched body of the named fn, starting the search at `src`.
    fn fn_body(src: &str, sig: &str) -> Option<String> {
        let after = &src[src.find(sig)?..];
        let open = after.find('{')?;
        let mut depth = 0usize;
        for (k, c) in after[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(after[open + 1..open + k].to_string());
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// The SLOT-NAME literals in a body, sorted and deduped.  ⛔ A slot name always contains a `.`
    /// (`cat.profiles`, `site.omegaClass`), which is what separates it from the incidental string
    /// literals these bodies also carry — a `format!` template, a panic message. ⚠ The templates are
    /// excluded by the same rule only because none of them is dotted; a dotted template would need
    /// excluding explicitly, so `{` is rejected outright rather than relied on not to appear.
    fn string_literals(body: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let b: Vec<char> = body.chars().collect();
        let mut i = 0usize;
        while i < b.len() {
            if b[i] == '"' {
                let start = i + 1;
                let mut j = start;
                while j < b.len() && b[j] != '"' {
                    j += 1;
                }
                let lit: String = b[start..j.min(b.len())].iter().collect();
                if lit.contains('.') && !lit.contains('{') {
                    out.push(lit);
                }
                i = j + 1;
            } else {
                i += 1;
            }
        }
        out.sort();
        out.dedup();
        out
    }

    /// ⛔ THE SCRAPER'S OWN TEST, over synthetic source where a violation is DATA.
    #[test]
    fn the_declaration_consistency_scraper_sees_a_mismatch() {
        const GOOD: &str = r#"
impl crate::engine::slots::SampledSlots for Ok1 {
    fn slot_names(&self) -> Vec<String> { vec!["a.b".to_string(), "c.d".to_string()] }
    fn sampled_slots(&self) -> SlotList {
        vec![("c.d".to_string(), x), ("a.b".to_string(), y)]
    }
    fn trace_entries(&self) -> Vec<(String, f64)> { Vec::new() }
}
"#;
        const BAD: &str = r#"
impl crate::engine::slots::SampledSlots for Bad1 {
    fn slot_names(&self) -> Vec<String> { vec!["a.b".to_string(), "c.d".to_string()] }
    fn sampled_slots(&self) -> SlotList {
        vec![("a.b".to_string(), format!("p{c}_{a}"))]
    }
    fn trace_entries(&self) -> Vec<(String, f64)> { Vec::new() }
}
"#;
        let g = impl_bodies(GOOD);
        assert_eq!(g.len(), 1);
        // ★ ORDER-INSENSITIVE on purpose: the two bodies legitimately list slots in different orders
        // (`Ok1` does), so comparing sorted sets is the property, not the literal sequence.
        assert_eq!(string_literals(&g[0].1), string_literals(&g[0].2));

        let bad = impl_bodies(BAD);
        assert_eq!(bad.len(), 1);
        assert_ne!(
            string_literals(&bad[0].1),
            string_literals(&bad[0].2),
            "a declared-but-unemitted slot must be visible to the scraper"
        );
        // and the `format!` template must NOT be mistaken for a slot name
        assert_eq!(string_literals(&bad[0].2), vec!["a.b".to_string()]);
    }

    /// ⚠ THE LITERAL MOVED 85 -> 71 on 2026-12-18, and that is the mechanism working rather than a
    /// threshold being relaxed: five residents adopted exactly fourteen reference slots
    /// (`site.omegaClass`/`siteOmega.weights`, `site.nuClass`/`siteNu.weights`, the three
    /// `branchSite.*`, the three site-MutSel, the four `trait.*`), and 85 - 14 = 71 EXACTLY.  An
    /// arithmetic that did not come out even would mean a name was adopted that the reference does
    /// not declare, which the sibling test catches from the other side.
    /// ✔ **AND THE BIGGEST MOVE OF ALL, 69 -> 31, when `Mode2State` declared its state.**  It
    /// adopted the three system-owned `tree.*` slots and the 35 tree-prior slots across its 13
    /// `TreePriorKind` variants — **69 - 38 = 31 EXACTLY**, and the arithmetic coming out even is
    /// the check that no name was invented (the sibling census confirms each is one the reference
    /// declares).  ⚠ Of the 31 that remain, **11 are the `dynfield.*` family, omitted from the port
    /// by standing owner directive**, and ten are the reference's own test and legacy slots — so the
    /// genuinely-owed residue is about ten, not thirty-one.
    ///
    /// ⚠ **AND UP, 65 -> 69, which is the one direction that is NOT a slot being adopted.**  Four
    /// production reference slots were missing from `REFERENCE_SLOT_NAMES` itself
    /// (`tree.nodeTimes`, `tree.clockRates`, `tree.root`, `rates.invariantFraction`) because the
    /// transcription and the live extractor were blind the SAME way — see the list's own note.
    /// Adding them makes the unowned count go UP, correctly: they are reference slots this engine
    /// has no resident for, and pretending otherwise was the previous state.
    ///
    /// ✔ **AND AGAIN, 66 -> 65: `mix.normalize`**, the C-mixture's configuration slot, found by the
    /// same per-term comparison one row further down the table.
    ///
    /// ✔ **AND AGAIN, 69 -> 66, when CAT's declaration was COMPLETED.**  Writing the inverse
    /// exposed that `CatResident` declared ONE slot and holds FOUR — the reference registers
    /// `column.catClass`, `cat.profiles`, `cat.alphaZ` and (under CAT-GTR) `cat.rho`, and
    /// `CatResumeState` carries all four.  69 - 3 = 66 EXACTLY.
    ///
    /// ✔ **AND IT MOVED, 71 -> 69, when the last two declarations landed.**
    /// `SummedOutResident` adopted `ancestral.sequences` and `MixDomResident` adopted
    /// `indel.ordering` — 71 - 2 = 69 EXACTLY.  The self-disposing test that declared
    /// `SummedOutResident` OUTSTANDING is DELETED in the same change, as its own failure message
    /// instructed, and the two questions it told the next reader to answer are answered where the
    /// work is: the variant carrying `ancestral.sequences` is [`SlotValue::AncestralSeqs`] (see
    /// that module doc for why it was missing — the codec registry is extensible and the port had
    /// read it as one file's four), and the construction-time draw is **still not skipped**, so
    /// `summed-out` keeps its `SNAPSHOT_REFUSED` row and the `run.rs` backstop stands.
        #[test]
    fn the_reference_slots_with_no_rust_owner_are_counted() {
        let rust = declared_slot_names();
        let unowned = REFERENCE_SLOT_NAMES.iter().filter(|n| !rust.contains(**n)).count();
        // ★ 31 → 30 on 2026-12-26: `MixFragResident` adopted `mixfrag.mixture` — 31 - 1 = 30 EXACTLY.
        //   It is declared only when the mixture is SAMPLED (`--sample-mixfrag`); a FIXED `--mixfrag`
        //   run registers no slot, which is the reference's own shape (`mixfragIndelTarget` owns none).
        assert_eq!(unowned, 30,
            "the reference declares {unowned} slots this engine has no resident for (stated 30). Moving this literal is the deliberate edit that records a slot being \
             adopted — or a new one appearing in the reference's vocabulary.");
    }
}
