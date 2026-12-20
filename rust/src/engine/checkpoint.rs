//! ⛔⛔ **WHAT A CHECKPOINT CARRIES, and the one way it is allowed to write a hash map.**
//!
//! The rule is stated and checked in [`crate::engine::residents`]:
//!
//! > a checkpoint carries `sampled` + `adapt`; `prior` and `cfg` come from the command line.
//!
//! This module is the MECHANISM for carrying those two groups, and it exists for ONE reason the
//! rule alone does not supply: **eight of the fields in those groups are `FxHashMap`s, whose
//! iteration order is non-deterministic, and a checkpoint whose BYTES depend on hash order is not
//! reproducible.**  That is this estate's standing canonical-enumeration rule applied to a file
//! rather than to a float sum.
//!
//! ⇒ [`canonical_map`] serializes a map as a **SORTED `Vec` of pairs**.  ★ It is not a new
//! decision: `SlotValue::StringMap` already carries its map that way, for the same reason, and
//! `CatResumeState` already hand-rolls a sorted `z_map` with the reason written beside it
//! (*"its `FxHashMap` iteration order is non-deterministic, so the checkpoint bytes are stable"*).
//! What is new is that the convention is now a FUNCTION instead of a thing each resume state
//! remembers to do.

use rustc_hash::FxHashMap;
use serde::de::{Deserialize, Deserializer};
use serde::ser::{Serialize, Serializer};
use std::hash::Hash;

/// ⛔ Serialize an `FxHashMap` as a SORTED `Vec<(K, V)>`, so the checkpoint bytes do not depend on
/// hash iteration order.
///
/// ⚠ Sorting is on the KEY and the key type must be `Ord` — which every map in a resident's
/// `sampled` group is (`String`, `Node` = `u32`, `BranchKey` = `u64`).  A key type that is only
/// `Hash` would not compile here, which is the intended refusal: there would be no canonical order
/// to write it in.
pub mod canonical_map {
    use super::*;

    pub fn serialize<S, K, V>(m: &FxHashMap<K, V>, s: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        K: Serialize + Ord + Eq + Hash,
        V: Serialize,
    {
        let mut pairs: Vec<(&K, &V)> = m.iter().collect();
        pairs.sort_by(|a, b| a.0.cmp(b.0));
        pairs.serialize(s)
    }

    pub fn deserialize<'de, D, K, V>(d: D) -> Result<FxHashMap<K, V>, D::Error>
    where
        D: Deserializer<'de>,
        K: Deserialize<'de> + Ord + Eq + Hash,
        V: Deserialize<'de>,
    {
        let pairs: Vec<(K, V)> = Vec::deserialize(d)?;
        Ok(pairs.into_iter().collect())
    }
}

/// A resident's checkpointable state: the chain's POSITION and the kernel's TUNING, and nothing
/// else.
///
/// ⛔⛔ The two fields ARE the rule — `prior` and `cfg` have no home here BY CONSTRUCTION, so a
/// checkpoint cannot carry a prior hyperparameter and silently override the user's flags even if
/// someone wanted it to.  Before the per-resident split this type could not have been written:
/// there was no `sampled` to name.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct ResidentCheckpoint {
    pub sampled: serde_json::Value,
    /// ⚠ `None` for a resident with a DECLARED no-adapt exception (its moves are Gibbs draws from
    /// the exact conditional, which carry no tunable proposal width) — see `SHAPE_EXCEPTIONS` in
    /// [`crate::engine::residents`].  An absent `adapt` and an EMPTY one are different statements
    /// and are kept different.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapt: Option<serde_json::Value>,
}

/// The capture/restore pair, over the two groups the rule names.
///
/// ⚠ This is NOT `SampledSlots::sampled_slots()`, and the difference is the load-bearing one
/// recorded at `GtrModel`'s `SampledSlots` impl: the slot MAP mirrors `ts/priors.ts`'s registration
/// list and includes CONFIGURATION (`gtr.normalize`) that is writable at SEED time and must not be
/// restorable as sampler state mid-chain.  A checkpoint restores `sampled` + `adapt`, which is a
/// different question from "what does the cross-tier census key on".
pub trait ResidentState {
    fn checkpoint_state(&self) -> Result<ResidentCheckpoint, serde_json::Error>;
    fn restore_checkpoint_state(&mut self, c: &ResidentCheckpoint) -> Result<(), serde_json::Error>;

    /// ★★ Restore ONLY the `adapt` group — the half the SLOT channel deliberately does not carry.
    ///
    /// ⛔ The two halves travel on DIFFERENT channels, mirroring the reference, and this method is
    /// what keeps them from fighting: the reference carries sampler state in `serializeExtra`
    /// (slot-named) and adaptation in `Operator.serializeState()` (operator-named), and the port's
    /// slot channel (`SampledSlots`) owns `sampled` while this owns `adapt`.  Restoring `sampled`
    /// here as well would make two mechanisms write one fact — the drift class this estate keeps
    /// paying for — so a resident with no `adapt` group is a NO-OP rather than an error.
    ///
    /// ⚠ MEASURED, and it is why this exists at all: the per-resident adapt groups are NOT
    /// burn-in gated.  `potts_sigma`'s adapt site says so in its own comment — *"fired at the
    /// hundred-boundary (iter 99 even burnIn=0)"* — so they genuinely drift in any run of ≥100
    /// iterations, and a resume that drops them silently restarts the kernel's tuning.
    fn restore_adapt_only(&mut self, _adapt: &serde_json::Value) -> Result<(), serde_json::Error> {
        Ok(())
    }
}

/// Implement [`ResidentState`] for a resident from its two group FIELDS.
///
/// ★ The point of the macro is that the capture and the restore are generated from ONE field list,
/// so they cannot disagree about which groups travel — the drift class this whole workstream exists
/// to close, applied to the pair that would be easiest to let drift.
#[macro_export]
macro_rules! impl_resident_state {
    ($ty:ty, sampled) => {
        impl $crate::engine::checkpoint::ResidentState for $ty {
            fn checkpoint_state(
                &self,
            ) -> Result<$crate::engine::checkpoint::ResidentCheckpoint, serde_json::Error> {
                Ok($crate::engine::checkpoint::ResidentCheckpoint {
                    sampled: serde_json::to_value(&self.sampled)?,
                    adapt: None,
                })
            }
            fn restore_checkpoint_state(
                &mut self,
                c: &$crate::engine::checkpoint::ResidentCheckpoint,
            ) -> Result<(), serde_json::Error> {
                self.sampled = serde_json::from_value(c.sampled.clone())?;
                Ok(())
            }
        }
    };
    ($ty:ty, sampled, adapt) => {
        impl $crate::engine::checkpoint::ResidentState for $ty {
            fn checkpoint_state(
                &self,
            ) -> Result<$crate::engine::checkpoint::ResidentCheckpoint, serde_json::Error> {
                Ok($crate::engine::checkpoint::ResidentCheckpoint {
                    sampled: serde_json::to_value(&self.sampled)?,
                    adapt: Some(serde_json::to_value(&self.adapt)?),
                })
            }
            fn restore_checkpoint_state(
                &mut self,
                c: &$crate::engine::checkpoint::ResidentCheckpoint,
            ) -> Result<(), serde_json::Error> {
                self.sampled = serde_json::from_value(c.sampled.clone())?;
                if let Some(a) = c.adapt.as_ref() {
                    self.adapt = serde_json::from_value(a.clone())?;
                }
                Ok(())
            }
            fn restore_adapt_only(
                &mut self,
                adapt: &serde_json::Value,
            ) -> Result<(), serde_json::Error> {
                self.adapt = serde_json::from_value(adapt.clone())?;
                Ok(())
            }
        }
    };
}

#[cfg(test)]
mod checkpoint_tests {
    use super::*;

    #[derive(serde::Serialize, serde::Deserialize, PartialEq, Debug, Clone)]
    struct StrMap {
        #[serde(with = "canonical_map")]
        m: FxHashMap<String, usize>,
    }
    #[derive(serde::Serialize, serde::Deserialize, PartialEq, Debug, Clone)]
    struct IntMap {
        #[serde(with = "canonical_map")]
        m: FxHashMap<u64, Vec<u8>>,
    }

    /// ⛔⛔ THE PROPERTY THIS MODULE EXISTS FOR: a checkpoint's BYTES must not depend on hash
    /// iteration order.  ✔ Asserted as sortedness of the emitted pairs, which is checkable without
    /// relying on a particular hasher happening to iterate two ways on this machine.
    ///
    /// ⚠ Proven to bite BY TYPE: drop the `with = "canonical_map"` and serde emits a JSON OBJECT
    /// instead of an array of pairs, so the parse below fails outright rather than silently
    /// comparing a differently-ordered object.
    #[test]
    fn a_map_field_serialises_in_sorted_key_order() {
        let mut a = FxHashMap::default();
        for k in ["zeta", "alpha", "mu", "beta", "omega", "gamma"] {
            a.insert(k.to_string(), k.len());
        }
        let v = serde_json::to_value(StrMap { m: a.clone() }).unwrap();
        let pairs = v.get("m").and_then(|x| x.as_array()).expect(
            "a canonical map must serialise as an ARRAY of pairs; an object means the \
             `with = \"canonical_map\"` attribute was dropped and hash order is back",
        );
        let keys: Vec<&str> = pairs.iter().map(|p| p[0].as_str().unwrap()).collect();
        let mut sorted = keys.clone();
        sorted.sort_unstable();
        assert_eq!(keys, sorted, "map keys are not in sorted order: {keys:?}");
        assert_eq!(keys.len(), 6, "a key was lost in the round trip");

        // The same map built by inserting in the OPPOSITE order must give the same bytes.
        let mut b = FxHashMap::default();
        for k in ["gamma", "omega", "beta", "mu", "alpha", "zeta"] {
            b.insert(k.to_string(), k.len());
        }
        assert_eq!(
            serde_json::to_string(&StrMap { m: a }).unwrap(),
            serde_json::to_string(&StrMap { m: b }).unwrap(),
            "two maps with the same CONTENT serialised to different bytes"
        );
    }

    /// Round-trip, over the three key types a resident's `sampled` group actually uses:
    /// `String`, `BranchKey` (= `u64`) and `Node` (= `u32`).
    #[test]
    fn a_map_field_round_trips_through_the_canonical_form() {
        let mut m = FxHashMap::default();
        m.insert("col:3".to_string(), 7usize);
        m.insert("col:1".to_string(), 2usize);
        let s = StrMap { m };
        assert_eq!(serde_json::from_value::<StrMap>(serde_json::to_value(&s).unwrap()).unwrap(), s);

        let mut n = FxHashMap::default();
        n.insert(9_000_000_000u64, vec![1u8, 2, 3]);
        n.insert(17u64, vec![]);
        let i = IntMap { m: n };
        assert_eq!(serde_json::from_value::<IntMap>(serde_json::to_value(&i).unwrap()).unwrap(), i);
    }

    /// ⛔ An absent `adapt` and an EMPTY one are different statements — a resident with a DECLARED
    /// no-adapt exception has NO adaptation state, which is not the same as having one that
    /// happens to be empty.  Pinned because `skip_serializing_if` makes the distinction easy to
    /// lose in a later tidy.
    #[test]
    fn an_absent_adapt_is_not_an_empty_one() {
        let no_adapt = ResidentCheckpoint { sampled: serde_json::json!({"x": 1}), adapt: None };
        let txt = serde_json::to_string(&no_adapt).unwrap();
        assert!(!txt.contains("adapt"), "an absent `adapt` must not be written at all: {txt}");
        assert_eq!(serde_json::from_str::<ResidentCheckpoint>(&txt).unwrap(), no_adapt);

        let empty_adapt =
            ResidentCheckpoint { sampled: serde_json::json!({"x": 1}), adapt: Some(serde_json::json!({})) };
        assert!(serde_json::to_string(&empty_adapt).unwrap().contains("adapt"));
        assert_ne!(no_adapt, empty_adapt, "absent and empty must not compare equal");
    }
}
