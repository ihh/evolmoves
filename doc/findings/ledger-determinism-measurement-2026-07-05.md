# Cross-engine determinism measurement for the verifiable ledger (2026-07-05)

**Question.** The trustless crowdsourcing ledger (`doc/plans/evolbrew-roadmap.md` "Verifiable crowdsourcing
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
