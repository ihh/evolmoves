# Cross-engine determinism measurement for the verifiable ledger (2026-07-05)

**Question.** The trustless crowdsourcing ledger (`doc/archive/evolbrew-roadmap.md` "Verifiable crowdsourcing
ledger") needs `f(X, M, n, S) → (X′, S′)` to be **bit-reproducible across platforms** so any auditor can
re-run a signed block and check it. RNG determinism is already given (integer Mersenne Twister). The open
question is **floating-point**: does the current kernel reproduce bit-for-bit across JS engines?

## Method
Playwright drove the *production build* of EvolBrew (Globins example, seed 42) in two engines and logged the
raw 64-bit hex of `logL`/`logPrior` + structural state (MSA width, tree length) per thinned sample
(temporary probe in `sampler.worker.ts`, since reverted). Chromium = V8; WebKit = JSC (≈ iOS Safari).

## Result — decisive
- **CONTROL (same engine twice): bit-IDENTICAL.** Chromium#1 == Chromium#2 across all samples ⇒ the kernel
  is perfectly deterministic *per engine* (no `Date.now`/`Math.random`/Map-order/other hidden
  nondeterminism).
- **CROSS (V8 vs JSC): diverges at sample 0 (iter ~9).** `logL` differs immediately — and not by a last
  ULP: `c0a3b840a03c4f06` (V8) vs `c0a3e485341cb9fc` (JSC). By sample 1 the **MSA width differs (159 vs
  160)** — i.e. completely different trajectories within ~10 iterations.

**Diagnosis.** Pure cross-engine **libm** nondeterminism: `exp`/`log`/`pow` differ in the last ULP between
V8 and JSC; an early near-boundary Metropolis decision (`log u < logHR`) flips, and MCMC's chaotic
sensitivity cascades it into a totally different trajectory within a handful of iterations.

## Implications for the ledger
1. **Exact bit-determinism is mandatory for verification, and the current TS kernel does not have it.** You
   cannot "re-run and compare within ε" across engines — the trajectories diverge *chaotically* (grossly,
   not ε-close), so the error-tolerance relief valve helps the aggregate **posterior** but does NOT rescue
   per-block **verifiability**. Cross-engine verification is impossible without pinning the numerical code.
2. **The fix surface is large, and it is not just `Math.*`.** ~1025 `Math.log` + 495 `Math.exp` + 32
   `Math.pow` + `log1p`/`expm1` across dozens of files (tkf, hmm, mcmc-runner, timetree/*, cluster/*,
   substmodels/*), **plus mathjs** — the substitution transition matrices `exp(Qt)` go through mathjs
   eigendecomposition (`submat.ts`), an iterative QR that is itself cross-engine nondeterministic and is
   almost certainly the *first* divergence source (the initial likelihood already differs). A piecemeal
   `Math.*`→`detmath.*` swap is necessary but **not sufficient** — mathjs linalg must be made deterministic
   too. (`sqrt` is exact/IEEE-deterministic; not a concern.)

## Recommended strategy (revises the roadmap's requirement #1)
The economical route to a canonical signing engine is **not** to make the TS kernel cross-engine
deterministic (1500 call sites + mathjs QR is a losing battle). Two viable paths:
- **(A) Pin the WASM kernel as the canonical signing engine.** WASM FP is deterministic by spec and
  transcendentals compile into the binary, so *one* wasm binary run by everyone is bit-identical. This
  points at **completing the Rust/WASM kernel** so the WHOLE state transition (not just the SMIDE/
  Felsenstein hot paths) runs in wasm — the deferred full-kernel port becomes the ledger's determinism
  substrate. Signed runs use the pinned wasm (hash in M); the TS kernel stays the readable reference/oracle
  but is not canonical for signing.
- **(B) Error-tolerant ledger (no bit-determinism).** Accept that per-block re-execution can't verify across
  machines; lean on N-fold redundancy on the SAME pinned engine + statistical/reputation checks. Weaker
  anti-cheat, but unblocks crowdsourcing before the port lands.

Most likely: ship **(B)** as the interim (corroboration among identical-wasm runners, per the wire
protocol's N-fold policy), and pursue **(A)** — the full wasm transition — as the durable substrate that
enables cheap exact fraud proofs.

## Reusable artifact
The Playwright V8-vs-JSC harness (per-engine control + cross-engine diff) is exactly the **browser-parity
CI** on the roadmap. Productionise it: it caught both the iOS "used before init" bug AND this determinism
divergence. (Session scratch: `repro-webkit.mjs` / `_measure.mjs`.)

---

## WebGPU-vs-WASM bit-determinism verdict + the DECISION (2026-07-06)

Follow-up question: can WebGPU be made bit-identical to WASM f64, so we keep GPU (Apple Metal) acceleration
AND bit-exact verifiability? A sourced verification workflow (W3C WGSL spec, Apple Metal Shading Language
spec, NVIDIA FP whitepaper, df64 literature) settled it.

**Answer: NO — genuinely impossible for a single computation. Three independently fatal barriers:**
1. **No f64 on the hardware.** Metal Shading Language forbids `double` ("Metal does not support double…");
   Apple GPUs have zero f64 hardware; WGSL is f32-only (f16 optional); WebGPU f64 is an unimplemented
   proposal (gpuweb #2805). 24-bit vs 53-bit mantissa — different number sets.
2. **Transcendentals implementation-defined.** WGSL guarantees only loose per-function tolerances (`exp`
   3+2·|x| ULP; `sin`/`cos` only within [−π,π], no guarantee outside). "Different math libraries cannot be
   expected to compute exactly the same result" (NVIDIA). One `exp()` inner-loop call kills bit-identity.
3. **FMA contraction + reassociation + parallel-reduction order** (WGSL §15.7.5 explicitly permits;
   float atomics nondeterministic run-to-run).

**df64 emulation does NOT rescue it:** ~48 mantissa bits (not 53) + f32's 8-bit exponent (narrower range),
not correctly rounded, ~2.5× slower — fails on accuracy AND performance.

**DECISION — tiered verifiability (the standard BOINC/Folding@home shape, which the project's tier
discipline already mirrors):**
- **Mass tier — WebGPU/f32, keep every Apple GPU.** No bit-claims. Anti-cheat = redundant assignment +
  quorum-within-tolerance + reputation + known-answer canaries, PLUS MCMC's own convergence diagnostics
  (ESS/ASDSF — already computed by the runner) as a natural fraud detector. Validating a *distribution*,
  not a number, so tolerance acceptance is scientifically correct here.
- **Audit tier — WASM-f64, opt-in, sampled.** Bit-exact, portable, permanent fraud proofs; spot-checks +
  adjudicates. **Key simplification:** WASM f64 add/sub/mul/div/sqrt are ALREADY spec-deterministic
  (round-to-nearest, no implicit FMA) on every machine — the ONLY nondeterministic piece is transcendentals
  (not WASM instructions), so **ship our own libm compiled into the wasm** (Rust's `libm` crate does this
  for free) + pin reduction order. So the anchor is the **Rust/WASM kernel** (the deferred full-kernel
  port), NOT a painful JS `fdlibm` hand-port across ~1500 `Math.*` sites. (My "2000 Math.* calls" concern
  was about the *JS* path; the anchor should just be wasm.)
- **Record the tier on every block** so a statistical claim is never silently swapped for a bit-exact one.

**Net:** keep the Metal GPUs AND keep meaningful (tiered) verifiability — never a global choice. Ship the
mass-tier ledger now (identity + block format + redundancy); the WASM-f64 audit anchor rides on completing
the Rust kernel and is added when statistical anti-cheat needs a bit-exact backstop.
