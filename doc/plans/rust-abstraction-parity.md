# Plan — abstraction parity between the Rust port and the TypeScript

**Status:** DRAFT. Parts 1-2 (TypeScript comprehension + independent review) in progress; parts 3-5
(gap analysis, plan, execution) follow. Catalogue:
`doc/findings/typescript-abstraction-catalog-2026-12-17.md`.

---

## 0. The binding rule — NO SUNK COSTS

**Owner, 2026-12-17:** *"there should be no sunk costs fallacy here. Just because you spent a long
time implementing things the wrong way in Rust does not let you off the hook for doing it the right
way now. That goes for part 5 too."*

⛔ This rule binds the PLAN and the EXECUTION equally. Concretely, and to be re-read before every
increment:

1. **Existing Rust structure is not evidence that the structure is right.** "Rust already has X" is
   only an argument if X is the abstraction TypeScript has. If X is a Rust-local invention that
   covers the same ground differently, it is a GAP, and the plan says so.
2. **Size is not a reason to decline.** A correct port that is a large refactor is still the port.
   Declining it because it touches many call sites is the shortcut this rule exists to forbid.
   If an item is genuinely too large for one increment, it is SPLIT and every piece is named — it is
   never silently narrowed.
3. **Work already done in this programme is in scope for replacement.** Named explicitly so there is
   no ambiguity later: the per-resident `sampled`/`adapt`/`prior`/`cfg` field-group split
   (increments 1-4 of `doc/proposals/rust-term-abstraction.md`) is a Rust-local invention with NO
   TypeScript counterpart. TypeScript carries term state as NAMED SLOTS owned by terms and
   adaptation state as per-OPERATOR serialised state, through two generic channels. If the parity
   answer is slots + operator-owned adaptation, the field-group split is REPLACED, and survives only
   where it independently earns its place.
4. **Three local commits are unpushed on purpose** (`8058f4ee`, `3d219b23`, `3ad02b9c`). `8058f4ee`
   adds a fourth state-serialisation vocabulary keyed on Rust field names; it is wrong-direction and
   is a candidate for revert, not for extension. The census/guard work inside those commits is
   mechanism-independent and may survive on its own merits — that is a judgement to make per piece,
   not a reason to keep the mechanism.
5. **Byte-identity is a constraint, not a goal.** Every existing gate must stay green, but a green
   gate says nothing about whether the structure is right. The outputs being locked down is what
   makes a structural rewrite SAFE to attempt — it is not a reason to avoid one.

⚠ The failure mode this rule is written against is specific and I have already exhibited it: when
scoping checkpoint/resume I argued AGAINST `set_slot` — the abstraction TypeScript actually has —
on the grounds that it would add "a third naming vocabulary", and built a new mechanism instead.
The reasoning that produces a shortcut will look like engineering judgement at the time.

---

## 1b. The baseline measurement — same volume, a fraction of the structure

Taken before any per-abstraction comparison, as the context every gap sits in.

| | TypeScript | Rust |
|---|---|---|
| source lines (excluding tests) | **126,979** (437 files) | **126,786** (157 files) |
| traits / interfaces with implementors | **~25** | **7** total trait definitions |

⇒ **The port is essentially complete by VOLUME and thin by STRUCTURE.** The line counts differ by
0.15 %; the polymorphic spine differs by roughly a factor of four, and that understates it.

Every trait Rust defines: `DetMath`, `Envelope`, `FsaRng`, `HistoryRead`, `RateMatrix`,
`ResidentState`, `SampledSlots`. ⚠ One of those seven — `ResidentState` — is work from THIS
programme that section 0 clause 3 already marks as a candidate for replacement, so the inherited
spine is six.

Two measurements that make the shape concrete:

- **`RateMatrix` has ONE implementor in Rust and THREE in TypeScript** (dense, blocky, tabulated).
  The polymorphism that lets a mixture *be* a matrix is not there.
- ★★ **There is no Rust trait for a move or an operator at all.** TypeScript's single largest
  abstraction — `Move`/`Operator`, **87 implementors**, each carrying its own `propose`, `adapt`,
  `serializeState`, `descriptor` and `effectClass` — is in Rust a **93-arm `match` inside one
  function** (`engine/state.rs::run_move`), with 104 op-code arms in that file overall.

⇒ the gap is not a handful of missing types. It is that the port expressed as DATA AND CONTROL FLOW
what the original expressed as ABSTRACTIONS, and then grew to the same size.

---

## 1. Method

Parity is established by COMPARISON, not by reading. For every abstraction in the catalogue:
TypeScript marker -> the Rust counterpart or its absence -> a verdict with evidence.

⛔ A verdict of "Rust already covers this" requires a named Rust construct and a measurement. This
estate has recorded that 17 of 17 such claims in a previous audit were overstated, four covering
nothing at all.

(Sections 2-5 to follow: the gap table, the increments, the gates, the sequencing.)
