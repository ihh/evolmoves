//! Native `--replica` serial MC³ driver + tree relabelling.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion).

#[allow(unused_imports)]
use crate::*;

/// ★ **W6.B `--replica` × READOUTS (2026-12-21)** — what the COLD rung produced, not just where it
/// ended.
///
/// ⛔ `run_replica_native` used to return `HistoryData` alone, so every readout flag was REFUSED BY
/// NAME: *"C2b v1 outputs the cold-rung FINAL HISTORY only — run_replica_native does not surface a
/// per-rung thinned trace, so these readouts have no data to render."*  ✔ MEASURED against the
/// reference, which HONOURS them under `--replica`: `--trace` writes 20 records at `-n 40 --thinning
/// 2`, `--samples` writes 40 lines.  So this was a real D-C capability gap, not a native extension.
///
/// ★ WHICH RUNG, and why it is not a choice: rung 0 has `tsub[0] = hot^0 = 1.0`, i.e. β = 1, and an
/// accepted swap does `chains.swap(c, c+1)` — so rung 0 always HOLDS the β = 1 chain's current state
/// even though the identity moves between rungs.  That is the standard MC³ reading and it is what the
/// reference reports.
pub(crate) struct ReplicaOut {
    pub(crate) final_history: HistoryData,
    /// Thinned records accumulated across blocks, with each block's iteration indices OFFSET by the
    /// block start — otherwise every block would restart at 0 and the trace would report the same
    /// handful of iteration numbers `num_iterations / swap_interval` times.
    pub(crate) thinned_iters: Vec<usize>,
    pub(crate) log_likelihood_thinned: Vec<f64>,
    pub(crate) thinned_tree_height: Vec<f64>,
    pub(crate) thinned_total_tree_length: Vec<f64>,
    pub(crate) thinned_alignment_length: Vec<usize>,
    pub(crate) sampled_histories: Vec<evolmoves::engine::HistoryRecord>,
    /// `--samples` v2 — the cold rung's per-draw reference parameter slots, parallel to
    /// [`Self::sampled_histories`].  Accumulated across blocks exactly as the histories are.
    pub(crate) sampled_param_slots: Vec<Vec<(String, Vec<f64>)>>,
}

/// C2b replica MC³ serial swap loop (base-TKF92; fixed geometric ladder) — port of the SERIAL path of
/// `ts/replica-mcmc.ts runReplicaMCMC`.  K rungs at `Tsub[c] = hot^(c/(K-1))` (cold rung c=0 ⇒ 1),
/// `Tind[c] = dampIndel(Tsub[c])` (= Tsub[c] when `indel_temper_fraction == 1`).  Each inter-swap block is a
/// FRESH `run_mcmc_native` on the rung's carried history with the POSITIONAL seed `seed + c·1_000_003 +
/// totalIterDone·31` (resets per block, exactly as TS `buildRungSubConfig` — making the schedule
/// completion-order-independent), at the rung's `(T_sub, T_indel)`.  After each block, adjacent pairs swap
/// via `swapRng = MersenneTwister(seed + 0x99999)` (TS `seededRNG = mersenneTwisterRNG`) on the two-axis
/// UNtempered criterion `logHR = (1/Tind[c]−1/Tind[c+1])(fInd[c+1]−fInd[c]) + (1/Tsub[c]−1/Tsub[c+1])
/// (fSub[c+1]−fSub[c])` with `fSub`/`fInd` = the rung's untempered (logSub, logIndel).  The cold rung (c=0)
/// after the last block + swaps is the output.  DEFERRED-BY-NAME (refused upstream): sampled-param rungs
/// (resume-param carry), Mode-2, the per-column OWNER models, adaptive ladder, worker-pool concurrency,
/// targetESS cold-stop, the coupling axis, and the accumulated cold-rung thinned trace (v1 outputs the final
/// cold history only, matching the native single-chain `-o`).
/// CO-7 per-rung FOLDED sampled-param carry — the native analogue of TS `chainExtras[c]` (replica-mcmc.ts:915).
/// Holds a rung's drifted Folded substitution/indel state; captured from `MoveChainOut.final_*` after each
/// block, threaded into the next block's `cfg` (block 0 uses the default-empty carry ⇒ the template's init,
/// matching TS's `resumeExtra: undefined` on the first block), and swapped in lockstep with the history + the
/// swap-energy components on an accepted swap.  Only the FOLDED families that draw NO sampleInitial rng are
/// carried here (indel λ/μ/r + the slide σ/window, GTR exch/freq+adapt, GY94 ω/κ, RASER ν/α, MutSel
/// fitness/κ); +Γ/+I + Mode-2 (which DO draw sampleInitial rng ⇒ need the skip-on-resume guard) stay
/// deferred-by-name in the --replica gate.
/// W6.B `--replica` x `--target-ess` — the COLD-rung ESS auto-stop's configuration, a port of the
/// `targetESS` / `essMetric` / `essCheckIntervalSamples` / `essMinSamples` fields of TS
/// `ReplicaMCMCAsyncConfig`.  `None` => no stop => the driver is byte-identical to before.
///
/// ** THE REGISTER ROW'S STATED BLOCKER WAS FALSE, and the reference says so in its own stderr.**  It
/// read: *"the ESS stop has to interrupt a run mid-flight, but the replica driver advances in
/// `--swap-interval` blocks, so stopping inside one leaves the rungs un-swapped"*.  The reference does
/// NOT stop mid-flight: `ts/replica-mcmc.ts` puts the check in the OUTER swap loop, AFTER the swap
/// attempts and after the ladder adapt, and its own comment reads *"Checked after each swap block on a
/// coarse cold-sample cadence"* -- which the CLI then prints to the user verbatim as
/// *"(checked after each swap block; still capped by -n / --max-seconds)"*.  MEASURED: a
/// `--replica --rungs 3 --swap-interval 10 --target-ess 20` reference run stops at iteration **60**, i.e.
/// 6 x swap_interval -- a BLOCK BOUNDARY.  So there is no half-finished block to decide the meaning of,
/// and the port is the check in the one place the reference puts it.
#[derive(Clone)]
pub(crate) struct ReplicaEssStop {
    pub(crate) target: f64,
    /// TS `config.essMetric ?? 'alignment'` -- the CLI default, NOT the `trace_stop_ess` logL fallback.
    pub(crate) metric: String,
    /// TS `config.essCheckIntervalSamples ?? 50` (the CLI passes `--diagnostic-interval`).
    pub(crate) check_interval: usize,
    /// TS `config.essMinSamples ?? 50`.
    pub(crate) min_samples: usize,
}

#[derive(Clone, Default)]
pub(crate) struct RungCarry {
    pub(crate) indel: Option<([f64; 3], [f64; 3], [(u32, u32); 3])>, // (λ/μ/r, slide σ, slide window) — --sample-indel only
    pub(crate) sub_mix: Option<[f64; 2]>,                            // (p_inv, gamma_alpha) — +Γ/+I (the sampleInitial-skip guard)
    pub(crate) gtr: Option<evolmoves::engine::GtrResumeState>,
    /// ★★ THE GENERIC SLOT CHANNEL, carrying the rung's SAMPLED resident state across blocks —
    /// the serialised `{slotName: {kind, value}}` payload, exactly as the checkpoint uses it.
    ///
    /// ⛔ **This REPLACED the bespoke `gy94` / `raser` / `mutsel` tuples**, which is the same
    /// retirement the checkpoint took, applied to the carry's SECOND consumer.  ⚠ Discovering that
    /// second consumer is why `resume_*` could not simply be deleted: the wire is shared, and the
    /// snapshot is only one of the two things that writes it.
    ///
    /// ⚠ **This channel's reach was LATENT until 2026-12-26 and is now LOAD-BEARING.**  Its doc
    /// used to argue that carrying ALL residents was "NOT a widening", because an owner absent from
    /// `OwnerCaps::carried_across_replica_blocks` was REFUSED upstream and so could never be
    /// resident in a rung.  ✔ That premise is GONE: eleven owners were measured byte-identical to
    /// the reference across four swap blocks and had their carry bits lifted, so this payload now
    /// carries real per-rung state for `cat` / `partition` / `cmixture` / `site-nu` / `site-omega` /
    /// `branch-omega` / `branch-site-omega` (± moving) / `mutsel-sites` as well as the three folded
    /// owners it was written for.  ⛔ It is therefore no longer safe to reason about this field as
    /// "carries nothing that matters"; a defect here is a wrong chain for eleven owners.
    /// `gtr` keeps its bespoke field above because its carry includes the K/S block-Gibbs
    /// ADAPTATION, which the slot channel does not reach.
    pub(crate) extra: Option<String>,
    /// ★★ THE ADAPTATION channel, the sibling of `extra` above — the SECOND consumer of the generic
    /// per-resident `adapt` groups phase 3 built for the checkpoint (`EngineState::capture_adapt_state`
    /// / `restore_adapt_state`).
    ///
    /// ⛔ It is SEPARATE from `extra` for the reason phase 3 recorded at the `SampledSlots` impl: the
    /// reference carries adaptation on its own channel (`Operator.serializeState()`), and conflating
    /// the two is what would make a shared-parameter decision silently wrong.  Carrying the SAMPLED
    /// half alone would reset every adapted step size at each swap-block boundary — a chain that
    /// continues and looks plausible, which is strictly worse than refusing.
    ///
    /// ⚠ `gtr` keeps its bespoke field above: its K/S block-Gibbs adaptation is not in the generic
    /// `adapt` groups, so this does not subsume it.
    pub(crate) adapt: Option<String>,
    /// ★★ THE MODE-2 DATED CARRY — node ages + clock rates + root + sampled tree-prior params +
    /// their adaptation, as one `Mode2ResumeState`.
    ///
    /// ⛔ It CANNOT ride the generic `extra` channel: `capture_sampled_slots()` walks the
    /// CHECKPOINT RESIDENTS, and `Mode2State` is not one — `declare_checkpoint_residents!` names
    /// FIELD GROUPS and `Mode2State` is a flat 216-field struct with no `sampled` group (I7d gave it
    /// 38 slot DECLARATIONS, which is a different thing).  ⇒ this mirrors what the SNAPSHOT already
    /// does with its own bespoke `Snapshot.mode2` field, which is the same channel one consumer over.
    ///
    /// ✔ The restore is the one `run.rs` already runs for `--resume`: `apply_to` replaces the whole
    /// resident, `derive_branch_lengths_into` re-derives the Mode-2 DERIVED branch lengths from the
    /// restored (ages, rates), and `recompute_cur_ll()` re-scores.  So the POST-RESTORE RE-SCORE the
    /// `--mixdom` and `--summed-out-msa` carries each had to build was already here.
    pub(crate) mode2: Option<evolmoves::engine::Mode2ResumeState>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_replica_native(
    init: &HistoryData, q: &[f64], pi: &[f64], template: &NativeRunConfig,
    k: usize, hot: f64, swap_interval: usize, indel_temper_fraction: f64,
    num_iterations: usize, seed: u32, adapt_ladder: bool,
    ess_stop: Option<ReplicaEssStop>,
) -> ReplicaOut {
    let mut cold = ReplicaOut {
        final_history: init.clone(),
        thinned_iters: Vec::new(),
        log_likelihood_thinned: Vec::new(),
        thinned_tree_height: Vec::new(),
        thinned_total_tree_length: Vec::new(),
        thinned_alignment_length: Vec::new(),
        sampled_histories: Vec::new(),
        sampled_param_slots: Vec::new(),
    };
    let carry_indel = template.indel_prior_h != 0.0; // --sample-indel ⇒ the drifted rates must carry
    let carry_sub_mix = template.has_gamma || template.has_invariable; // +Γ/+I ⇒ carry [p_inv, gamma_alpha]
    let tsub: Vec<f64> = (0..k)
        // #133 TRAP 1: DetMath::dpowf (→ libm/fdlibm on BOTH targets), NOT bare f64::powf — native glibc pow
        // vs wasm fdlibm pow differ ~1 ULP, and a ladder-temperature ULP near a swap boundary flips which
        // history lands on the cold rung (the ledger-reproduced output).  Matches TS `Util.pow`→`det_powf`.
        .map(|c| if k == 1 { 1.0 } else { evolmoves::numerics::detm::DetMath::dpowf(hot, c as f64 / (k as f64 - 1.0)) })
        .collect();
    let mut tsub = tsub;
    let tind: Vec<f64> = tsub
        .iter()
        .map(|&t| if indel_temper_fraction == 1.0 { t } else { 1.0 + (t - 1.0) * indel_temper_fraction })
        .collect();
    let mut tind = tind;
    // ★ W6.B `--adapt-ladder` — the reference's windowed per-PAIR swap counts, reset at each adapt.
    let mut win_acc = vec![0usize; k.saturating_sub(1)];
    let mut win_prop = vec![0usize; k.saturating_sub(1)];
    let mut blocks_since_adapt = 0usize;
    let mut ladder_adapt_count = 0usize;
    // TS `lastColdEssCheck` (replica-mcmc.ts) -- the cold-SAMPLE count at the previous ESS check.
    let mut last_cold_ess_check = 0usize;
    // TS `config.ladderAdaptInterval ?? 4` / `ladderAdaptGain ?? 1.2` / `ladderAdaptGainFloor ?? 0`.
    const LADDER_ADAPT_INTERVAL: usize = 4;
    const LADDER_ADAPT_GAIN0: f64 = 1.2;
    const LADDER_ADAPT_GAIN_FLOOR: f64 = 0.0;
    let damp_indel = |t: f64| 1.0 + (t - 1.0) * indel_temper_fraction;
    let mut chains: Vec<HistoryData> = (0..k).map(|_| init.clone()).collect();
    // CO-7: per-rung FOLDED sampled-param carry (TS chainExtras[c]).  Empty on block 0 ⇒ template init.
    let mut carries: Vec<RungCarry> = vec![RungCarry::default(); k];
    let mut f_sub = vec![0.0f64; k];
    let mut f_ind = vec![0.0f64; k];
    let mut swap_rng = evolmoves::numerics::rng::MersenneTwister::new(seed.wrapping_add(0x99999));
    let mut total = 0usize;
    while total < num_iterations {
        let block = swap_interval.min(num_iterations - total);
        for c in 0..k {
            let mut cfg = template.clone();
            cfg.seed = seed
                .wrapping_add((c as u32).wrapping_mul(1_000_003))
                .wrapping_add((total as u32).wrapping_mul(31));
            cfg.n = block;
            cfg.temperature_sub = tsub[c];
            cfg.temperature_indel = tind[c];
            // CO-7: thread the rung's carried FOLDED param state (block 0 ⇒ default-empty ⇒ template init,
            // matching TS resumeExtra:undefined on the first block).  No rng/iter resume (fresh cfg.seed +
            // iter 0 per block, exactly as TS buildRungSubConfig) — only the param residents are restored.
            let cc = &carries[c];
            if let Some((rates, sigma, window)) = &cc.indel {
                cfg.lambda = rates[0];
                cfg.mu = rates[1];
                cfg.r = rates[2];
                cfg.resume_indel_sigma = Some(*sigma);
                cfg.resume_indel_window = Some(*window);
            }
            cfg.resume_sub_mix = cc.sub_mix; // +Γ/+I: present ⇒ the sampleInitial α/p_inv draw is skipped (TS parity)
            cfg.resume_gtr = cc.gtr.clone();
            cfg.resume_extra = cc.extra.clone();
            cfg.resume_adapt = cc.adapt.clone();
            cfg.resume_mode2 = cc.mode2.clone();
            let mut out = run_mcmc_native(&chains[c], q, pi, cfg);
            // ★ The COLD rung's readouts, accumulated across blocks.  `total` is this block's first
            //   iteration, so the per-block thinned indices are shifted into run coordinates.
            if c == 0 {
                cold.thinned_iters.extend(out.thinned_iters.iter().map(|i| i + total));
                cold.log_likelihood_thinned.extend_from_slice(&out.log_likelihood_thinned);
                cold.thinned_tree_height.extend_from_slice(&out.thinned_tree_height);
                cold.thinned_total_tree_length.extend_from_slice(&out.thinned_total_tree_length);
                cold.thinned_alignment_length.extend_from_slice(&out.thinned_alignment_length);
                // ⛔ MOVED, not cloned: `HistoryRecord` is deliberately not `Clone` (it owns the
                //   per-record pairwise blocks), and this block is the only consumer of the cold
                //   rung's samples, so appending leaves nothing behind to go stale.
                cold.sampled_histories.append(&mut out.sampled_histories);
                cold.sampled_param_slots.append(&mut out.sampled_param_slots);
            }
            chains[c] = out.final_history.to_history_data();
            f_sub[c] = out.final_log_sub_untempered;
            f_ind[c] = out.final_log_indel_untempered;
            // Capture the drifted FOLDED param state for this rung's NEXT block.
            carries[c] = RungCarry {
                indel: if carry_indel { Some((out.final_indel_rates, out.final_indel_sigma, out.final_indel_window)) } else { None },
                sub_mix: if carry_sub_mix { Some(out.final_sub_mix) } else { None },
                gtr: out.final_gtr_resume.clone(),
                extra: out.final_extra.as_ref().map(|v| v.to_string()),
                adapt: out.final_adapt.clone(),
                mode2: out.final_mode2.clone(),
            };
        }
        total += block;
        for c in 0..k.saturating_sub(1) {
            let log_hr = (1.0 / tind[c] - 1.0 / tind[c + 1]) * (f_ind[c + 1] - f_ind[c])
                + (1.0 / tsub[c] - 1.0 / tsub[c + 1]) * (f_sub[c + 1] - f_sub[c]);
            // det-math `dln` (libm/fdlibm), NOT std `f64::ln` (native glibc) — TS `Util.log(swapRng())` binds to
            // the SAME fdlibm; a ULP difference flips a boundary swap (DNA-4 K=4 n=60 caught exactly this).
            win_prop[c] += 1;
            if evolmoves::numerics::detm::DetMath::dln(swap_rng.random()) < log_hr {
                win_acc[c] += 1;
                chains.swap(c, c + 1);
                carries.swap(c, c + 1); // CO-7: the rung's FOLDED param state rides along on an accepted swap
                f_sub.swap(c, c + 1);
                f_ind.swap(c, c + 1);
            }
        }

        // ★★ W6.B **`--adapt-ladder`** — re-space the INTERIOR temperatures every
        // `LADDER_ADAPT_INTERVAL` blocks so the adjacent-pair swap acceptances converge on a common
        // value: a pair that swaps too often (rungs too close) gets its spacing WIDENED, too rarely
        // NARROWED.  Port of `ts/replica-mcmc.ts`'s block, term for term.
        //
        // ⛔ The ENDPOINTS ARE PINNED and the spacings renormalised to preserve `[1, T_hot]`, which is
        //    what keeps the whole thing legitimate: `T_0 = 1` never moves, so the COLD chain's target
        //    is unchanged and its samples stay valid throughout an adapting run.  Adapting a ladder
        //    that moved the cold target would be sampling a drifting law.
        // ⚠ The gain DECAYS (`g0 / (1 + 0.15·count)`) so the ladder settles — diminishing adaptation,
        //    the same argument every adaptive operator here rests on — and each spacing is clamped to
        //    ±40 % so one noisy window cannot run a spacing away into a degenerate ladder.
        if adapt_ladder && k >= 3 {
            blocks_since_adapt += 1;
            if blocks_since_adapt >= LADDER_ADAPT_INTERVAL {
                blocks_since_adapt = 0;
                // −1 marks a pair with NO proposals in this window: it must not enter the mean, or an
                // unvisited spacing would drag every other one toward it.
                let a: Vec<f64> = (0..k - 1)
                    .map(|i| if win_prop[i] > 0 { win_acc[i] as f64 / win_prop[i] as f64 } else { -1.0 })
                    .collect();
                let obs: Vec<f64> = a.iter().copied().filter(|&x| x >= 0.0).collect();
                if !obs.is_empty() {
                    let mean_a = obs.iter().sum::<f64>() / obs.len() as f64;
                    let gain = LADDER_ADAPT_GAIN_FLOOR
                        .max(LADDER_ADAPT_GAIN0 / (1.0 + 0.15 * ladder_adapt_count as f64));
                    // det-math `dln`/`dexp`, NOT bare `ln`/`exp`: a ULP in a ladder temperature flips a
                    // boundary swap, which is what decides WHICH history lands on the cold rung.
                    let l: Vec<f64> = tsub.iter().map(|&t| evolmoves::numerics::detm::DetMath::dln(t)).collect();
                    let mut sp: Vec<f64> = (0..k - 1).map(|i| l[i + 1] - l[i]).collect();
                    for i in 0..k - 1 {
                        if a[i] >= 0.0 {
                            let f = evolmoves::numerics::detm::DetMath::dexp(gain * (a[i] - mean_a));
                            sp[i] *= f.clamp(0.7, 1.4);
                        }
                        if !(sp[i] > 1e-9) { sp[i] = 1e-9; } // keep the ladder strictly increasing
                    }
                    let log_hot = evolmoves::numerics::detm::DetMath::dln(hot);
                    let scale = log_hot / sp.iter().sum::<f64>();
                    let mut acc_log = 0.0f64;
                    for i in 1..k - 1 {
                        acc_log += sp[i - 1] * scale;
                        let t = evolmoves::numerics::detm::DetMath::dexp(acc_log);
                        tsub[i] = t;
                        tind[i] = damp_indel(t);
                    }
                    let hot_t = evolmoves::numerics::detm::DetMath::dexp(log_hot);
                    tsub[k - 1] = hot_t;
                    tind[k - 1] = damp_indel(hot_t); // pin the hot end
                    ladder_adapt_count += 1;
                }
                win_acc.iter_mut().for_each(|x| *x = 0);
                win_prop.iter_mut().for_each(|x| *x = 0);
            }
        }
        // W6.B `--replica` x `--target-ess` -- the hands-free COLD (T=1) ESS auto-stop, port of
        // `ts/replica-mcmc.ts`'s block, term for term.
        //
        // ** POSITION IS THE WHOLE POINT.**  This sits AFTER the swap attempts and AFTER the ladder
        // adapt, at the END of a block -- exactly where the reference puts it -- so the rungs are
        // always fully swapped when the loop breaks.  The register row claimed the stop "has to
        // interrupt a run mid-flight"; it does not, on either tier (see `ReplicaEssStop`'s doc for the
        // measurement).  Stopping here is DB-neutral: the cold rung's target is T=1 at every block, so
        // its accumulated trace is a valid posterior sample however many blocks ran, and the stop READS
        // that trace without steering it.
        //
        // ** THE CADENCE RULE IS NOT THE SINGLE-CHAIN ONE, and copying that one is a silent no-op.**
        // `engine/run.rs`'s single-chain stop fires at `nthin % ess_check_interval == 0`, which is sound
        // there because the thinned count advances by ONE per recorded sample.  Here it advances by a
        // whole BLOCK's worth (`block / thinning`) at a time, so an exact multiple can be stepped clean
        // over and the stop would simply never fire.  TS uses `coldN - lastColdEssCheck >= cadence`, and
        // so does this.
        if let Some(es) = &ess_stop {
            let cold_n = cold.log_likelihood_thinned.len();
            if cold_n >= es.min_samples && cold_n - last_cold_ess_check >= es.check_interval {
                last_cold_ess_check = cold_n;
                // TS passes the cold rung's `sampledHistories`; the native accumulates the same records.
                // The sigs are rebuilt per check rather than carried, which is what TS does too (its
                // `traceStopESS` takes the whole array) -- at a 50-sample minimum and a coarse cadence
                // this is a handful of rebuilds per run, not a per-iteration cost.
                let sigs: Vec<evolmoves::analysis::trace_diag::HistSig> = cold
                    .sampled_histories
                    .iter()
                    .map(evolmoves::analysis::trace_diag::history_record_signature)
                    .collect();
                // `also_compute_alignment` = TS `!!config.onColdEss`, which only forces `essAlignment`
                // to be COMPUTED for the per-check stderr line.  MEASURED against `trace_stop_ess`:
                // `ess_target` is a `match` on the METRIC alone and never reads `ess_alignment` unless
                // the metric already asks for it, so the flag cannot move the stop.  The native prints
                // nothing under `--replica` (its stderr is 0 bytes there, cross-tier-gated), so `false`.
                let (_, _, _, _, ess_target, _, _) = evolmoves::analysis::trace_diag::trace_stop_ess(
                    &cold.log_likelihood_thinned, &sigs, &es.metric, false, 200,
                );
                // TS: `Number.isFinite(ess.essTarget) && ess.essTarget >= config.targetESS`.
                if ess_target.is_finite() && ess_target >= es.target {
                    break;
                }
            }
        }
    }
    cold.final_history = chains.into_iter().next().expect("replica: at least one rung");
    cold
}

/// CO-10 re-port of origin/main #38 (ts/fsa/pipeline.ts `relabelTreeToInputOrder`): renumber a parsed Newick
/// so the leaf NAMED `names[i]` becomes node `i` (internal nodes follow after the leaves; the root — the max
/// old id — stays the max new id), mapping input sequences to tree leaves BY NAME, not parse-order position.
/// `parse_newick` numbers nodes in parse order, so a tree that closes an internal node before its last leaf
/// silently put sequences on the wrong taxa; this fixes it.  Rejects duplicate input names, missing/extra leaf
/// names, and unary nodes.  Returns the renumbered (tree, branch_length, node_names[by-new-id]).
pub(crate) fn relabel_tree_to_input_order(
    tree: &evolmoves::tree::Tree,
    branch_lengths: &rustc_hash::FxHashMap<u64, f64>,
    node_names: &[String],
    names: &[String],
) -> Result<(evolmoves::tree::Tree, rustc_hash::FxHashMap<u64, f64>, Vec<String>), String> {
    use evolmoves::tree::{make_branch_key, parse_branch, Node};
    use std::collections::HashSet;
    let mut seen: HashSet<&str> = HashSet::new();
    let mut dup: Vec<String> = Vec::new();
    for nm in names {
        if !seen.insert(nm.as_str()) { dup.push(nm.clone()); }
    }
    if !dup.is_empty() {
        return Err(format!("Duplicate sequence name(s) in input: {}", dup.join(", ")));
    }
    let mut degree: rustc_hash::FxHashMap<Node, usize> = rustc_hash::FxHashMap::default();
    for b in tree.iter() {
        let (i, j) = parse_branch(*b);
        *degree.entry(i).or_insert(0) += 1;
        *degree.entry(j).or_insert(0) += 1;
    }
    let mut old_nodes: Vec<Node> = degree.keys().copied().collect();
    old_nodes.sort_unstable();
    let root = *old_nodes.last().ok_or_else(|| "empty tree".to_string())?;
    let name_of = |n: Node| node_names.get(n as usize).cloned().unwrap_or_default();
    let mut leaf_name: rustc_hash::FxHashMap<Node, String> = rustc_hash::FxHashMap::default();
    for &n in &old_nodes {
        let d = degree[&n];
        if n != root && d == 1 {
            leaf_name.insert(n, name_of(n));
        } else if (n == root && d < 2) || (n != root && d < 3) {
            return Err(format!(
                "Tree node \"{}\" has a single child; the tree must not contain unary nodes (a duplicated leaf name in the Newick produces one).",
                name_of(n)
            ));
        }
    }
    let leaf_names_set: HashSet<&String> = leaf_name.values().collect();
    let missing: Vec<String> = names.iter().filter(|nm| !leaf_names_set.contains(nm)).cloned().collect();
    let extra: Vec<String> = leaf_name.values().filter(|nm| !seen.contains(nm.as_str())).cloned().collect();
    if !missing.is_empty() || !extra.is_empty() {
        let mut parts: Vec<String> = Vec::new();
        if !missing.is_empty() { parts.push(format!("input sequence(s) not tree leaves: {}", missing.join(", "))); }
        if !extra.is_empty() { parts.push(format!("tree leaves with no input sequence: {}", extra.join(", "))); }
        return Err(format!("Tree leaf names do not match the input sequence names ({})", parts.join("; ")));
    }
    let name_index: rustc_hash::FxHashMap<&str, usize> =
        names.iter().enumerate().map(|(i, nm)| (nm.as_str(), i)).collect();
    let mut new_id: rustc_hash::FxHashMap<Node, Node> = rustc_hash::FxHashMap::default();
    let mut next = names.len() as Node;
    for &n in &old_nodes {
        let id = match leaf_name.get(&n) {
            Some(nm) => name_index[nm.as_str()] as Node,
            None => { let id = next; next += 1; id }
        };
        new_id.insert(n, id);
    }
    let mut new_tree: evolmoves::tree::Tree = evolmoves::tree::Tree::default();
    let mut new_bl: rustc_hash::FxHashMap<u64, f64> = rustc_hash::FxHashMap::default();
    for b in tree.iter() {
        let (i, j) = parse_branch(*b);
        let nb = make_branch_key(new_id[&i], new_id[&j]);
        new_tree.insert(nb);
        if let Some(len) = branch_lengths.get(b) { new_bl.insert(nb, *len); }
    }
    let max_new = new_id.values().copied().max().unwrap_or(0);
    let mut new_names = vec![String::new(); (max_new as usize) + 1];
    for &n in &old_nodes {
        new_names[new_id[&n] as usize] = name_of(n);
    }
    Ok((new_tree, new_bl, new_names))
}
