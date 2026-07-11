# EvolBrew roadmap / backlog

The living backlog for the **EvolBrew** web UI (the EvolMoves.org config builder, `web/`) and the
CLI/kernel work it depends on. This is the durable, repo-tracked home for pending + future items —
agent task lists are ephemeral; this file is the record.

Companion docs: `evolbrew-execution-plan.md` (the phased plan), `evolbrew-dashboard.md` (plugin-discovery
design), `evolbrew-kickoff.md`, `evolbrew-ledger-server.md` (the crowdsourcing ledger server design).
The overall platform roadmap is `competitive-platform-roadmap.md`.

_Last updated 2026-07-05._

---

## Recently shipped (this stream)
- Generic multi-group **`exclusiveGroups`** conflict mechanism (retired per-category custom logic;
  clock/phylogeography single-select, MixDom↔MixFrag, MASCO↔Lemey/↔Yule all fall out of one rule).
- MASCO cross-panel "selected under Trees" note. Auto-detect alphabet default + proposal note.
- **K80** preset. Substitution **promote-to-parametric** (empirical→GTR seeded, codon→GY; warning for
  non-promotable). **`proposalMoveKeys`** (archetype split-merge → Sampler pane) + TKF-DP hyperparameters.
- Stockholm `#=GF` extra-annotation fix; the **`#=GC`/`#=GS`/`#=GR` codec** (`ts/io/stockholm-annotations.ts`).
- **strict-clock** wired (`--strict-clock`) — CLI+kernel v1 (DB-validation in progress).

## Near-term UI (App.tsx — mostly blocked on the Trees-restructure merge, same file)
1. **Indel back in Parameters.** Remove the separate "Indel rates" compositional panel; the TKF92 base
   indel sampling appears automatically in **Parameters — what to sample** alongside "Substitution model
   (base)", with the all-unchecked warning. (Correcting an earlier dedupe that kept the wrong one.)
2. **Substitution radio subdivided by alphabet** (DNA / protein / codon groupings), mirroring the Trees
   pop-gen/phylodynamic split.
3. **Value-flag plugin input labels** — `trait-ctmc` (`<states>`), `exponential-branch-length`
   (`<rate>`), `branch-omega`/`branch-site-omega` (`<taxa>`) need human labels ("Foreground taxa", …)
   instead of the raw flag; MixFrag's optional `[file]` should read as optional. (task #26)
4. **Strict-clock UI toggle** — enable the Strict radio in the Trees clock sub-region once strict-clock
   is DB-validated (currently rendered disabled "coming soon").
5. **`-m` model-file semantics UX** — make clear in the UI that "Model JSON" is the fixed *base/proposal*
   (substitution matrix + TKF92 indel + alphabet), promoted to sample its params, and that plugin
   targets (CAT/TKF-DP/MixFrag/…) are chosen separately and override a factor. (See the FAQ note below.)
6. **Sub-param collapse transition.** When a radio's sub-params disappear (selecting a sibling), the
   radios shift and the user loses sight of the option they just clicked. Give the sub-param containers a
   max-height/opacity collapse transition (contraction delay) so the shift is gradual and the eye can
   follow — i.e. keep the container mounted and toggle a `.collapsed` class rather than instant-unmount.

## Round-2 UI feedback (Ian, 2026-07-03) — to action
- **"Empirical model (from -m)" label** is unclear — clarify (it's the fixed matrix from the `-m` file,
  or the auto-picked built-in when none). Say what it actually is.
- **Add Jukes-Cantor, F81, GTR as models for ANY alphabet** (incl. custom). F81 + HKY85 should
  **warm-init their frequencies from the input data** (empirical π). Likely needs a custom plugin per
  model + wiring so they're offered for every alphabet kind.
- **"Sample GTR substitution parameters"** needs the all-unchecked warning (like "Sample the indel
  parameters") when both sub-options (π, exchangeabilities) are off.
- **"No MCMC sampling moves…" warning** should be a FALLBACK only (a newly-authored plugin that failed
  to expose a promotion scheme). Our plugins shouldn't trigger it. Jukes-Cantor is the one legitimate
  case → give it a custom message: **"The Jukes-Cantor model has no free parameters that can be sampled."**
- **Manifest.json pane still shows manifest-builder errors for some options** — many from empty required
  text inputs. Action: **drive a browser + systematically sweep** every option for build errors; and
  when the cause is an empty required input, **error-style that input** (same color as the error text),
  not just the manifest pane.
- **"Summed-out MSA" is mis-categorised** — it's an INDEL scoring scheme, not a substitution model. Move
  it to the Indel-model group; rename to something like **"Marginalize indels; sample ancestral sequences"**.
- **Branch-site ω** — is "Branch-**SITE**" caps intentional/standard? (No — lowercase it: "branch-site".)
- **coupling-matrix output for TKF-DP** should be available even when param-sampling is off (the Potts
  coupling structure exists regardless) — investigate why it's greyed.
- **Alphabet dropdown**: drop the "(ACGT)"/"(ACGU)" spell-outs and the "(20 aa)" reminder.
- **"Free branch lengths" submenu collapses instantly** — the collapse transition isn't applied there;
  make the collapse styling uniform across ALL sub-param containers.
- **General mechanism #1 — cross-group decorative text.** A plugin located in one group should be able to
  declare hint text in ANOTHER group (e.g. Phylogeography shows "structured-coalescent phylogeography
  (MASCO) is under Trees" as a wayfinding hint, distinct from the existing conflict "selected elsewhere" note).
- **General mechanism #2 — aligned option grids.** Any group of options presented together (e.g. the MCMC
  panel: label / input / default) should align in a grid/table, not ragged. Make it a shared style.
- **Then: naive-user QA.** Delegate an adversarial "naive user" agent to poke around the live page
  cluelessly and file a usage report.

## Refactors (grown-monolith cleanups)
- **Extract components from `App.tsx`** — the Trees / Parameters / Sampler / Files panels + the promote
  control into their own files before the SPA grows further.
- **Restructure `cli/evolmoves.ts`** — the `mcmc` handler is a very large monolith; split by concern
  (model loading, Mode-2 setup, move registration, output).
- **Scrub "Mode 1" / "Mode 2" from user-facing messages** (see guideline below) — many `--time-tree`
  stderr lines say "Mode-2 (time-tree): …"; reword to plain language.

## Deployment + browser-parity CI
- **RESOLVED — production build + GitHub Pages deploy.** The vite/rollup build (blocked by
  `ts/webgpu/host.ts` statically importing the Node-only `webgpu` package) is fixed with a browser
  alias/stub (`web/stubs/webgpu-node.ts` via `resolve.alias`). EvolBrew now builds + deploys to
  **GitHub Pages** via `.github/workflows/deploy-pages.yml` — **LIVE (no-index prerelease) at
  https://ihh.github.io/evolmoves/** (2026-07-05, deployed from `evolbrew-param-sampling`; see the
  `evolbrew-github-pages-deploy` memory for the enable-Pages + environment-branch-policy gotchas). Remove
  the `noindex` meta (`web/index.html`) + `web/public/robots.txt` when going public.
- **RESOLVED — iOS Safari "WASM kernel used before initialisation".** `ts/wasm/wasm-loader.ts` kept the
  initialised browser module in module-LOCAL `let`s; WebKit instantiated the loader twice across
  worker/chunk boundaries (Chromium shared one instance, so it never showed on desktop) ⇒ `initBrowserWasm`
  set one copy while the first MCMC-step shim read the other's `undefined`. Fix: store the module + init
  promise on a single **`globalThis`** slot. Copyable on-screen diagnostics (`DiagnosticsBox` + worker
  breadcrumbs + error stack + a WASM-asset fetch probe) were added to pin it and stay for future device
  debugging.
- **★ Browser-parity CI (build + run smoke, WebKit AND Chromium).** The iOS bug was invisible in dev and in
  Chromium — a **Playwright WebKit** headless run of the *production build* caught it in seconds (Chromium
  passed the same build). Productionise the throwaway repro (`node _repro.mjs`, now in the session
  scratchpad) into CI: build `web/`, `vite preview`, then Playwright launches **both `webkit` and
  `chromium`**, loads the app, runs the Globins example, and asserts the run reaches `running` /
  `first onSampleState` with **no error** and the expected diag breadcrumbs. This is the "CI that tests the
  browser environment" (Ian, 2026-07-03) — WebKit coverage is essential since it is the only engine on iOS.

## Kernel / CLI
- **strict-clock DB validation** (in progress) — confirm the shared rate + node times sample the correct
  posterior; add a permanent regression test; decide whether a dedicated shared-rate move is needed
  beyond `upDownOp`.
- **CLI reframe** (older items): Model(target)-vs-Sampler(proposal) help groups (#16);
  `--subst-model`/`--indel-model` structure selectors (#18).
- **Data-fit proposal π** — call `warm-init.resolveProposalQ` in the CLI init pass so the modelless
  proposal's frequencies come from the alignment, not uniform.

## Downstream / future deliverables
- **Auto-generate an MCP server from the plugin registry.** Emit an MCP tool/resource file directly
  from the `PluginDescriptor` registry (the same source that drives the CLI + EvolBrew UI), so the
  EvolMoves models/moves are callable as MCP tools without hand-maintaining a separate schema.
  (Ian, 2026-07-04.)
- **EvolBrew input UX** — multiple input formats + autodetection; paste-in trees/alignments in the web
  form (not just file paths); baked-in worked examples for every alphabet + several models; drag-and-drop
  upload with highlighting hints. (task #29)
- **Stockholm codec → trace outputs.** The `#=GC/#=GS/#=GR` codec exists; connect it to plugin trace
  outputs (trace-averaging) via the `OutputType`→renderer plumbing, closing the deferred per-site/per-node
  reports for codon-site-ω, RASER, branch-ω, branch-site-ω. Add a `site-node-*` `OutputType` cell for the
  per-(site,branch) `#=GR` grain (RASER's shift report is latently this).
- **★ Integrated viewer → rate-colored structure pipeline.** [react-msaview](https://github.com/GMOD/react-msaview)
  (JBrowse MSA) is the intended alignment+tree viewer and consumes Stockholm `#=Gx` metadata directly.
  Stockholm tags can carry **PDB IDs** (and/or react-msaview can resolve **UniProt IDs → the AlphaFold
  structure database**); react-msaview renders protein **structures** linked to the alignment by mouseover.
  ⇒ a fully-integrated front end taking a user from **sequences → alignment+tree → a rate-colored 3-D
  structure**. The `#=Gx` codec + the per-site/per-node `OutputType` reports are the data-side groundwork.

---

## ★ Verifiable crowdsourcing ledger — signed state transitions (design, Ian 2026-07-05)

The **cryptographic + verification + game-theory layer** on top of the dead-simple wire protocol in
`evolbrew-execution-plan.md` ("The contribution protocol — dead-simple, stateless"). That protocol is the
*transport* (checkout a seed's frontier → run a fixed increment in-browser → submit the next frontier →
server stores + dedups + optional N-fold corroboration). This section makes each increment a **publicly
verifiable, permanently attributable claim** — turning EvolBrew crowdsourcing into a **trustless
proof-of-*useful*-work ledger** (the useful work *is* the MCMC sampling; no artificial PoW).

### The signed-transition block
A contribution is a digital signature by an ephemeral public key `K` over the assertion that running the
MCMC deterministically carries one block to the next:

```
block_b = {
  chainId,          // = the seed (each seed is an independent parallel chain — see the wire protocol)
  height: b,
  manifestHash,     // H(M)  — and M PINS THE KERNEL BINARY HASH (see determinism below)
  prevStateHash,    // H(X_b)     — must equal block_{b-1}.nextStateHash (chain linkage)
  seedIn,           // S_b        — RNG state at block start
  n,                // block size (iterations run)
  nextStateHash,    // H(X_{b+1})
  seedOut,          // S_{b+1}    — RNG state after n iterations
  signer: K,        // Ed25519 public key
  sig,              // Ed25519 sig over H(chainId ‖ b ‖ manifestHash ‖ prevStateHash ‖ seedIn ‖ n ‖
                    //                    nextStateHash ‖ seedOut)
}
```
The full states `X_b`, `X_{b+1}` (History + params + extra + rng) are stored content-addressed by their
hash; the block signs the **hashes** for compactness. `H(state)` reuses the **hex-encoded-f64 canonical
serialization** already used by the branch-length migration bit-identicality regression tests
(`project_f32_branch_length_migration_pattern`; deterministic BuildMSA, sorted maps).

**Why the signature is not a trust primitive.** `f(X_b, M, n, S_b) → (X_{b+1}, S_{b+1})` is a *pure
deterministic function* (the RNG-replay property in `ts/rng.ts` — same state + rng ⇒ same next frontier).
So anyone can re-run and check the claim byte-for-byte; the signature only adds **attribution +
non-repudiation** (K said this, provably, forever), which is what enables rank, reputation, slashing, and
fraud proofs. The server is a public bulletin board (availability), **not** a trust anchor — the log could
live on IPFS / an append-only log / a chain with nothing lost.

### Load-bearing requirement #1 — kernel-hash-in-manifest (cross-platform bit-determinism)
The whole scheme rests on an auditor reproducing `X_{b+1}` **bit-for-bit**. IEEE-754 `+ − × ÷ sqrt` are
deterministic, but **transcendentals (`exp/log/pow`) are NOT bit-identical across libm / JS-engine
implementations** — and the MCMC lives in log-space. Fix: **`M` must pin the kernel binary hash** so "run
under M" means *this exact compiled Rust→WASM kernel*; everyone audits with the identical wasm ⇒
transcendentals match. Corollary: **only the deterministic WASM-f64 (or TS-reference) tier may sign** — the
**GPU f32 tier is forbidden for signed blocks** (not bit-reproducible across GPUs; would falsely "fork"
honest contributors). This is the single most important engineering constraint; needs a manifest-schema
field for the kernel hash.

**RNG vs FP split (Ian, 2026-07-05).** These two determinism needs are very different in difficulty:
- **RNG — already solved.** `ts/rng.ts` is a Mersenne Twister — pure `u32` integer arithmetic — plus the
  RNG-replay call-count discipline (`withCallCount`/`fastForwardRNG`). Integer PRNGs are bit-identical
  across platforms by construction; the float draw is an exact `int / 2³²`. Only the *decision* it feeds
  (`log u < logHR`) pulls in FP.
- **FP — the real work; the current hybrid kernel leaks.** WebAssembly FP is deterministic by spec
  (round-to-nearest, no x87 80-bit intermediates, no implicit FMA in the MVP) and transcendentals
  (`exp/log/pow`) are *compiled into the binary*, so a **pinned wasm binary run by everyone is bit-identical
  including transcendentals**. But EvolBrew's kernel is HYBRID: Forward/Felsenstein are wasm, yet much
  state-affecting FP (priors, tree-prior densities, the acceptance-ratio glue) runs in **JS**, where
  `Math.exp/log/pow` use the platform libm and differ in the last ULP across engines (V8 vs JSC vs Node).
  So today it is **not** cross-platform bit-deterministic. Fix (cheaper than a full Rust port): **route
  every state-affecting `exp/log/pow` through ONE implementation** — export the wasm's, or vendor a
  MUSL/fdlibm-style softfloat libm (`ts/detmath.ts`) that matches the Rust `libm` crate the wasm compiles —
  so JS and wasm agree bit-for-bit. Golden-pinned so any platform reproduces the exact bits.

**Error tolerance is the relief valve (Ian, 2026-07-05) — deeper than it looks.** MCMC is *ergodic /
self-correcting*: continuing a chain from an ε-perturbed state does NOT bias the stationary distribution
(perturbations wash out), and the posterior is a statistical aggregate over millions of samples, robust to
a bounded *fraction* of bad blocks. Consequences: (a) a *correct posterior* needs only the transition
kernel right + the bad fraction bounded — not perfect determinism; (b) ε-tolerance is **self-limiting
against cheating** — a cheat within ε does bounded harm, one exceeding ε is caught, so the damage ceiling
equals the ε tolerated for honest FP noise. The dial: **exact bit-determinism buys the cheapest, exact,
permanent fraud proofs** (fork = fraud, chain on `H(X′)`); relaxing to ε keeps the science valid but
downgrades detection to redundancy/statistical checks + reputation (chain on block metadata + approximate
continuity, fine for ergodic MCMC). So pursue bit-determinism as the DEFAULT (shared libm + pinned wasm)
because it makes anti-cheat trivial — but the program is **not blocked on perfection**; it degrades
gracefully.

**MEASURED (2026-07-05) — see `doc/findings/ledger-determinism-measurement-2026-07-05.md`.** Playwright
drove the production build in V8 (Chromium) and JSC (WebKit). **Control:** same engine twice =
bit-IDENTICAL (per-engine deterministic ✓). **Cross-engine:** V8 vs JSC **diverges at iter ~9** — `logL`
differs immediately (not a last ULP), MSA width differs by sample 1 ⇒ completely different trajectories
within ~10 iterations. Two consequences that revise the plan: (1) **error-tolerance does NOT rescue
verifiability** — the divergence is chaotic/gross, not ε-close, so you can't "re-run within ε" across
engines (it only helps the aggregate posterior); (2) **the fix surface is large and not just `Math.*`** —
~1025 `Math.log` + 495 `Math.exp` across dozens of files **plus mathjs** (the `exp(Qt)` transition matrices
go through mathjs eigendecomposition in `submat.ts`, itself cross-engine-nondeterministic and likely the
*first* divergence). So the economical canonical signing engine is **not** a hardened TS kernel but the
**pinned WASM** one: this points at completing the **full Rust/WASM kernel** (the deferred tier) so the
WHOLE state transition runs in one deterministic binary. Interim: an **error-tolerant / N-fold-redundant**
ledger among identical-wasm runners unblocks crowdsourcing before that port lands.

### Load-bearing requirement #2 — the bisection dispute game (cheap fraud proofs)
Re-running a whole `n`-iteration block costs as much as producing it. Honest fast-path = accept
optimistically + randomly spot-check a fraction. For a *contested* block, don't re-run all `n`: **binary-
search the first diverging iteration** (challenger and signer each supply `H(state at i)` for probed
`i ∈ [0,n]`; the first `i` where they disagree is the single contested step), then re-run **that one step**
from the agreed state at `i−1` to adjudicate. `O(log n)` messages, `O(1)` re-execution — the optimistic-
rollup fraud-proof structure, valid here because every intermediate step is deterministic + reproducible.
A determined fork (two different `X_{b+1}` from the same `X_b, M, n, S_b`) is a **cryptographic fraud proof**
by construction: publish `{the signed wrong block, the honest recomputation}` and anyone confirms with one
re-run.

### Keypairs — throwaway Ed25519, correctness ⟂ rank
- A key is **32 random bytes** (`crypto.getRandomValues`); use **`@noble/ed25519`** (~4 KB, audited, **pure
  JS** — no WASM/native API, so iOS-WebKit-safe, unlike the pitfall we just fixed). Surface is 3 calls
  (getPublicKey / sign / verify). Store `hex(priv)` in localStorage. Generate throwaways offline, instantly,
  as many as wanted. No PKI (no CA, trust root, or revocation) — you're labelling already-verifiable claims,
  not authenticating against a root.
- **Correctness needs no persistent identity** — an anonymous throwaway key's block is just as verifiable.
  Only **rank** wants continuity, and it's **opt-in**: a persistent "home" key claims its throwaways by
  **cross-signing** (`K_home` signs "K_a,K_b,… are mine"; each counter-signs once), so their contributions
  sum under one rank, provably, without keeping a long-lived signing key hot. This is the "merged easily".

### Self-policing game theory + permanent auditability
- Rank is **zero-sum**, so **auditing is a private good, not a public good** — catching a cheater deletes
  their accepted work *and* raises your relative rank. The prosecution bounty is baked into the leaderboard.
- The public log is **append-only** and the verifier is a **pure function** (M + the open-source kernel), so
  **any block is checkable forever, retroactively** — reputation becomes a durable asset, cheating a latent
  liability that can detonate at any future date. Effective audit rate is high ⇒ detection probability → 1 ⇒
  honesty is the equilibrium (cheating EV negative once detection × permanent penalty > gain).

### Sybil + merge properties
- **Science is Sybil-proof:** invalid blocks are always rejected on audit; a cheater cannot get a wrong
  `X_{b+1}` accepted. Sybil only lets them *abandon a burned key* to dodge reputation loss ⇒ rank must be
  **forfeited-on-burn** (tied to accrued *verified* work under a key, not identity count), plus a small
  **submission cost / stake** so invalid-block spam is a self-limiting DoS, not free.
- **The ledger merges for free (CRDT-like):** each block is content-addressed + self-verifying, so a peer's
  ledger is a **grow-only set** — merge = union + dedup by hash, no conflict resolution. A genuine "conflict"
  can't be two valid blocks; it's a detected fork = a fraud proof. Cross-device sync = concatenate + dedup.

### DECISION (2026-07-06) — tiered verifiability (keep the GPUs)
WebGPU cannot be bit-identical to WASM f64 (no f64 on Apple GPUs; implementation-defined transcendentals;
FMA/reassociation/reduction reorder — sourced verdict in `doc/findings/ledger-determinism-measurement-2026-07-05.md`).
So verifiability is a **per-contribution tier, not a global mode**: a **mass tier** (WebGPU/f32, keep every
Metal GPU; anti-cheat by redundancy + quorum-within-tolerance + reputation + canaries + MCMC convergence
diagnostics) and an opt-in **audit tier** (WASM-f64 with a bundled libm + pinned reductions ⇒ bit-exact
fraud proofs; = the Rust/WASM kernel, added later). **Ship the mass tier first.** Every block records its
tier.

### To build (mass tier first)
1. **Canonical `H(state)` — SHIPPED (2026-07-06).** `ts/ledger/state-digest.ts`: `hashChainState(state,
   alphabet)` sha256s a canonical, **bit-exact** serialization (`canonicalStateString` — object keys
   sorted, every double hex-encoded via `f64hex`, so NaN/±Inf/±0/last-ULP all distinguished; free of
   `JSON.stringify`'s NaN→null lossiness + key-order dependence) of `historyToCigarTree(history)` (the same
   bit-exact resume serialization) + `serializeExtra(extra)`. `rngStateId(seed, callCount)` is the
   block's `seedIn`/`seedOut`. Tests `ts/__tests__/ledger-state-digest.test.ts` (14 total across the two
   ledger suites): stable for equal states, changes on a **1-ULP** branch length (bit-exact end-to-end),
   extra-map slot-order invariant but value-sensitive.
2. **Kernel-hash field in the manifest schema** (+ enforce the deterministic tier for signed runs; refuse
   GPU-f32 signing).
3. **Ed25519 identity + signed block format — SHIPPED (2026-07-06).** `ts/ledger/identity.ts`
   (`@noble/curves` Ed25519; 32-byte throwaway keys; `generateIdentity`/`identityFromSecret`/`signBytes`/
   `verifyBytes`; pure-JS ⇒ browser+worker+node+iOS-WebKit safe) + `ts/ledger/block.ts` (`BlockClaim` with
   the **`tier: 'gpu-f32'|'wasm-f64'`** discipline, length-prefixed `blockDigest`/`blockId`, `signBlock`/
   `verifyBlock`, `linksTo` chain-linkage, opt-in `signKeyClaim`/`verifyKeyClaim` cross-sign rank-merge).
   Tests: `ts/__tests__/ledger.test.ts` (roundtrip, per-field tamper detection, content-address stability,
   chain linkage, key-claim). Jest transforms the ESM-only `@noble` via a `.js` SWC rule.
   **`ts/ledger/transition.ts` (buildBlock bridge) — SHIPPED (2026-07-06):** `buildBlock(identity, meta,
   prev, next, alphabet)` computes `H(prev)`/`H(next)` (via #1) + `seedIn`/`seedOut` and signs a
   chain-linked block from an actual transition (the wire protocol's submit step); `manifestDigest(M)` =
   `H(M)`. Tested (`ledger-transition.test.ts`): verifiable + `linksTo`-linked consecutive blocks, seed
   carriage, manifest digest stability. **The client crypto + state-hash + block foundation is complete
   (16 ledger tests).**
   **Browser contributor identity — SHIPPED (2026-07-06):** `web/src/ledger/contributor-key.ts`
   (localStorage-persisted throwaway key: `loadOrCreateContributorKey` / `contributorPublicKeyHex` /
   `resetContributorKey` / `shortKey`; in-memory fallback for private mode) + a `ContributorKey` footer
   badge (short key + copy + two-click regenerate), tested (`web/src/__tests__/contributor-key.test.ts`).
   Still TODO: **wire `buildBlock` into `sampler.worker`'s submit** (needs a server L0 endpoint to POST
   to) and **build the server** (`evolbrew-ledger-server.md`: L0 thin record → L1 frontier assignment).
4. **Challenge/bisection protocol** — the fraud-proof exchange + who runs adjudication (any peer;
   server-brokered or gossiped).
5. **Rank formula** — verified useful work, forfeit-on-burn, discounted by any fraud found.
6. **Anti-spam on submission** — PoW-lite or stake to bound invalid-block flooding.
7. **Log substrate** — server bulletin board first; optionally an append-only/censorship-resistant store.

---

## Guidelines (repo conventions, applied to EvolBrew + kernel messaging)
- **No "Mode 1" / "Mode 2" in user-facing text.** These are internal jargon for the branch-length-vs-
  time-tree parameterisations. In UI copy, CLI help, and CLI stderr, use plain language ("free branch
  lengths" / "dated time-tree") instead. (Ian, 2026-07-03.)

## FAQ / clarifications
- **What is "Model JSON" (`-m`)?** The fixed **base model = proposal**: an alphabet + a substitution
  matrix (single or a profile mixture) + TKF92 indel rates (λ, μ, r). It is *not* auto-promoted to
  sample-able — you **promote** it explicitly (substitution → GTR/Goldman-Yang in *Parameters — what to
  sample*; indel → the indel-sampling group). It does **not** itself contain TKF-DP / CAT / MixFrag /
  MixDom params — those are separate plugin **targets** selected in the Substitution/Indel menus that
  *override* the base factor they own (some also *read* the `-m`, e.g. TKF-DP takes its column classes
  from an `-m` profile mixture; Goldman-Yang reuses the `-m` codon alphabet). So `-m` = the proposal +
  alphabet + seed; promotion and plugins are the sampled targets.

## ★ EvolBrew page suite — three pages, organized by intent (Ian 2026-07-08)

EvolBrew is three surfaces. Each has (or now has) a design doc; build from those.

1. **Config / runner page** (exists; being polished):
   - **Sampler panel reorganized around intent** — `doc/archive/proposals/sampler-intent-redesign.md`: the goals/moves/
     tuning taxonomy, the class×move weight product model (+ presets + per-class ESS guidance), the global-policy
     registration mechanism, and "preserve alignments when DB-safe". The move-UI refactor lives here.
   - **Import manifest** — load an existing manifest to reproduce/continue a run (the reverse of the manifest
     builder; also the ledger "continue this chain" entry). Round-trips the manifest the builder emits.
   - **Drag-and-drop input + model/param files** — drop sequence/tree/alignment files AND model JSON / param
     files onto the page (extends the existing direct-entry; auto-detect format, wire into `resolveRunInputs`).
2. **Ledger admin page** (new) — `doc/proposals/ledger-admin-page.md`: create chain(s), scheduling policy +
   finished-threshold, progress tracking, signer allowlist (restrict contributions), close/reopen. Owner-
   authenticated; NOT the solo-runner page, NOT the public leaderboard.
3. **Results analysis page** (new) — `doc/proposals/results-analysis-page.md`: consensus alignment/tree with
   per-column/per-branch confidence, param/popgen/phylodynamic posterior visualizations (via the `OutputType`
   renderer grid), and trace export (BEAST/RevBayes/Tracer/NEXUS). The "post-run analysis view" the handoff notes.

## Ledger admin options (future — likely NOT in the manifest, Ian 2026-07-08)

Fleshed out in `doc/proposals/ledger-admin-page.md`. A separate *admin* surface (not the solo-runner config
page, and probably not the signed manifest):
- **Seed a new chain, or N new chains** for a manifest.
- **Max-iteration "finished" threshold** — when a chain reaches it, the scheduler stops presenting it as
  available work (the chain is officially complete).
- **Per-chain allow-GPU as an admin policy** — the open question: a chain could *declare* whether it accepts
  GPU-computed blocks, which would let a GPU chain be compared against a CPU reference chain. For now the
  allow-GPU / tier choice is exposed as a **solo-mode control on the Model pane** (it governs all likelihood
  evaluation, so it lives with the model/likelihood config, not the Sampler/Moves panel), and there is **no
  dedicated ledger panel** on the EvolBrew page — a whole panel for one option is premature. Revisit if/when
  the admin options above accumulate. (Decision + rationale: `project-reproducibility-firewall` memory /
  `doc/archive/ledger-server.md §10`.)
