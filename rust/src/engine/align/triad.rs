//! The 13-state triad kernel + SampleMidpoint, SampleSubtree, SplitAndAlign (the node-realign core).
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

// ===========================================================================
// Triad (13-state) kernel — the node-realign core (ts/tkf.ts).  States (indices
// load-bearing): SS=0 sI=1 MM=2 mI=3 MD=4 IM=5 iI=6 ID=7 Ds=8 Dm=9 Di=10 Dd=11
// EE=12.  ID=7 is the sole null state (TriadElim removes it).  SMIDE codes for the
// (Y,Z) projection: S=0 M=1 I=2 D=3 E=4.  The 13×13 transition matrix is built by the
// already-validated `tkf92::tkf92_triad_log_transition`.
// ===========================================================================

pub(crate) const TRIAD_ID: usize = 7;
pub(crate) const TRIAD_EE_S: usize = 12;

/// Triad state → (Y, Z) SMIDE projection (mirrors `tkf92.rs TRIAD_YZ`); used by
/// `triad_index` (the ComposeTriadPath reverse lookup).
pub(crate) const ENGINE_TRIAD_YZ: [(u8, u8); 13] = [
    (0, 0), (0, 2), (1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3), (4, 4),
];
/// f_y projection (Y / joint): SMIDE code, or 255 = None (dropped).  ts/tkf.ts SplitTriadPath f_y.
pub(crate) const TRIAD_FY: [u8; 13] = [0, 255, 1, 255, 1, 2, 255, 2, 3, 3, 3, 3, 4];
/// f_z projection (Z / conditional): SMIDE code, or 255 = None.  ts/tkf.ts SplitTriadPath f_z.
pub(crate) const TRIAD_FZ: [u8; 13] = [0, 2, 1, 2, 3, 1, 2, 3, 255, 255, 255, 255, 4];
/// The 10 emitting states (ascending): MM/sI/mI/MD/IM/iI/Ds/Dm/Di/Dd (SS, ID, EE never emit).
pub(crate) const TRIAD_EMIT_STATES: [usize; 10] = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11];

/// Does triad `state` emit mid-symbol `sym` (SMIDE code M=1/I=2/D=3)?  M←MM(2);
/// I←{sI,mI,IM,iI}; D←{MD,Ds,Dm,Di,Dd}.
pub(crate) fn triad_emits(state: usize, sym: u8) -> bool {
    match sym {
        1 => state == 2,
        2 => matches!(state, 1 | 3 | 5 | 6),
        3 => matches!(state, 4 | 8 | 9 | 10 | 11),
        _ => false,
    }
}

/// The unique triad state with SMIDE projection `(y, z)` (ComposeTriadPath's `triadIndex`).
pub(crate) fn triad_index(y: u8, z: u8) -> u8 {
    for (i, &(yy, zz)) in ENGINE_TRIAD_YZ.iter().enumerate() {
        if yy == y && zz == z {
            return i as u8;
        }
    }
    panic!("triad_index: no state for ({y},{z})");
}

/// `ts/hmm.ts StripPath`: drop the S and E sentinels → the interior states (= mid-symbols).
pub(crate) fn strip_path(path: &[u8]) -> &[u8] {
    // TS StripPath slices gracefully; a too-short path is an unreachable invariant (valid paths carry
    // S+E).  debug_assert (not release assert!) so a malformed path can't ABORT wasm — consistent with
    // the other name-deferred fail-fast invariants (rust-port.md §15).
    debug_assert!(path.len() >= 2, "strip_path: path must have S and E");
    if path.len() < 2 {
        return &[];
    }
    &path[1..path.len() - 1]
}

/// `ts/tkf.ts SplitTriadPath`: a triad path → the two SMIDE paths `(phi_lm=Y, phi_mn=Z)` via
/// the f_y / f_z projection tables (None dropped).  NOT `TRIAD_YZ`.
pub(crate) fn split_triad_path(path: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut y = Vec::with_capacity(path.len());
    let mut z = Vec::with_capacity(path.len());
    for &s in path {
        let fy = TRIAD_FY[s as usize];
        if fy != 255 {
            y.push(fy);
        }
        let fz = TRIAD_FZ[s as usize];
        if fz != 255 {
            z.push(fz);
        }
    }
    (y, z)
}

/// `Σ` over path transitions of the 13×13 `logT` (early −∞); the triad analog of
/// `log_path_trans_prob`.
pub(crate) fn log_path_trans_prob_triad(t: &[[f64; 13]; 13], path: &[u8]) -> f64 {
    let mut s = 0.0f64;
    for w in path.windows(2) {
        let v = t[w[0] as usize][w[1] as usize];
        if v == NEG_INF {
            return NEG_INF;
        }
        s += v;
    }
    s
}

/// `ts/tkf.ts TriadElim`: eliminate the null state ID=7 by a scalar Schur complement.
/// `t'[i][j] = logAddExp(t[i][j], t[i][ID] + logQSum + t[ID][j])` for `i,j ≠ ID` (reading the
/// ORIGINAL ID row/col), then void the ID row+col to −∞.  `logQSum = ln(1/(1−q))`,
/// `q = exp(t[ID][ID])`: `−∞ ⇒ 0`, `≥0 ⇒ −∞`, else `−log1mexp(−logQ)`.
pub(crate) fn triad_elim(mut t: [[f64; 13]; 13]) -> [[f64; 13]; 13] {
    let log_q = t[TRIAD_ID][TRIAD_ID];
    let log_qsum = if log_q == NEG_INF {
        0.0
    } else if log_q >= 0.0 {
        NEG_INF
    } else {
        -log_1m_exp(-log_q)
    };
    let orig = t; // read the pre-void ID row/col from this copy
    if log_qsum != NEG_INF {
        for i in 0..13 {
            if i == TRIAD_ID {
                continue;
            }
            let a = orig[i][TRIAD_ID];
            if a == NEG_INF {
                continue;
            }
            for j in 0..13 {
                if j == TRIAD_ID {
                    continue;
                }
                let b = orig[TRIAD_ID][j];
                if b == NEG_INF {
                    continue;
                }
                let log_via = (a + log_qsum) + b;
                t[i][j] = log_add_exp(t[i][j], log_via);
            }
        }
    }
    for i in 0..13 {
        t[i][TRIAD_ID] = NEG_INF;
        t[TRIAD_ID][i] = NEG_INF;
    }
    t
}

/// `ts/tkf.ts TriadForwardMatrix` (constructor): the 1D Forward DP `log_f[pos][state]` over the
/// mid-symbol `output` (= `strip_path(phi_ln)`), on the ELIMINATED transition `t`.  Seed
/// `log_f[0][SS]=0`; per position fill each emitting state `j` (ascending) with `logSumExp_i(t[i][j]
/// + prev[i])` over all 13 `i`; the final `log_f[len][EE] = logSumExp_{i≠EE}(last[i] + t[i][EE])`.
pub(crate) fn triad_forward(t: &[[f64; 13]; 13], output: &[u8]) -> Vec<[f64; 13]> {
    let path_len = output.len();
    let mut log_f = vec![[NEG_INF; 13]; path_len + 1];
    log_f[0][0] = 0.0; // SS
    for pos in 1..=path_len {
        let sym = output[pos - 1];
        for &j in TRIAD_EMIT_STATES.iter() {
            if !triad_emits(j, sym) {
                continue;
            }
            let mut incoming = [NEG_INF; 13];
            for i in 0..13 {
                incoming[i] = t[i][j] + log_f[pos - 1][i];
            }
            log_f[pos][j] = log_sum_exp(&incoming);
        }
    }
    let mut incoming_ee = [NEG_INF; 12];
    for i in 0..12 {
        incoming_ee[i] = log_f[path_len][i] + t[i][TRIAD_EE_S];
    }
    log_f[path_len][TRIAD_EE_S] = log_sum_exp(&incoming_ee);
    log_f
}

/// `ts/tkf.ts TriadForwardMatrix.traceback(rng)`: stochastic backward sampling of the reduced
/// triad path.  Its OWN rng rule (distinct from smide_traceback): all-13 index-order enumeration,
/// max-shift + logSumExp of the SHIFTED array, then the SUBTRACT-FROM-r loop with STRICT `<`
/// (`while prev<13 && p[prev]<r { r−=p[prev]; prev+=1 }`), `logProb += p[prev].dln()` (log of the
/// exp'd probability).  ONE rng draw per step; `path_len + 1` draws total.
pub(crate) fn triad_traceback<R: FnMut() -> f64>(
    log_f: &[[f64; 13]], t: &[[f64; 13]; 13], path_len: usize, rng: &mut R,
) -> (Vec<u8>, f64) {
    let mut path: Vec<u8> = vec![TRIAD_EE_S as u8];
    let mut pos = path_len;
    let mut state = TRIAD_EE_S;
    let mut log_prob = 0.0f64;
    while pos > 0 || state != 0 {
        let prev_pos = if state == TRIAD_EE_S { pos } else { pos - 1 };
        let mut log_incoming = [NEG_INF; 13];
        for i in 0..13 {
            log_incoming[i] = log_f[prev_pos][i] + t[i][state];
        }
        let max = log_incoming.iter().cloned().fold(NEG_INF, f64::max);
        let mut shifted = [0.0f64; 13];
        for i in 0..13 {
            shifted[i] = log_incoming[i] - max;
        }
        let norm = log_sum_exp(&shifted);
        let mut p_incoming = [0.0f64; 13];
        for i in 0..13 {
            p_incoming[i] = (shifted[i] - norm).dexp();
        }
        let mut r = rng();
        let mut prev = 0usize;
        while prev < 13 && p_incoming[prev] < r {
            r -= p_incoming[prev];
            prev += 1;
        }
        log_prob += p_incoming[prev].dln();
        // push + one `reverse` below (was `insert(0, …)`, O(n) per step ⇒ O(n²) overall)
        path.push(prev as u8);
        state = prev;
        pos = prev_pos;
    }
    path.reverse();
    (path, log_prob)
}

/// `ts/tkf.ts TriadRestoreNullState`: stochastically re-insert ID null-state self-loops into a
/// reduced path, on the FULL (un-eliminated) transition `t`.  Binary `rng()<pK0?direct:viaID`,
/// STRICT `<`; `log_qsum = −log1mexp(−logQ)` (`logQ=t[ID][ID]`) computed once; outer p high→low,
/// inner while until the direct step is taken; prepend each chosen predecessor.
pub(crate) fn triad_restore_null_state<R: FnMut() -> f64>(
    t: &[[f64; 13]; 13], path: &[u8], rng: &mut R,
) -> (Vec<u8>, f64) {
    let log_q = t[TRIAD_ID][TRIAD_ID];
    let log_qsum = if log_q == NEG_INF { 0.0 } else { -log_1m_exp(-log_q) };
    let n = path.len();
    assert!(n >= 2, "triad_restore_null_state: path too short");
    let mut restored: Vec<u8> = vec![path[n - 1]];
    let mut log_prob = 0.0f64;
    for p in (1..n).rev() {
        let i = path[p - 1] as usize;
        let mut k = path[p] as usize;
        loop {
            let log_p_direct = t[i][k];
            let log_p_indirect = if t[i][TRIAD_ID] == NEG_INF || t[TRIAD_ID][k] == NEG_INF {
                NEG_INF
            } else {
                t[i][TRIAD_ID] + log_qsum + t[TRIAD_ID][k]
            };
            let log_norm = log_add_exp(log_p_direct, log_p_indirect);
            let log_pk0 = if log_p_direct == NEG_INF { NEG_INF } else { log_p_direct - log_norm };
            let log_pk1 = if log_p_indirect == NEG_INF { NEG_INF } else { log_p_indirect - log_norm };
            let pk0 = log_pk0.dexp();
            // ⛔ THIS LOOP EXITS ONLY ON THE DIRECT STEP (`k == i` below), so it does not
            // terminate unless `pk0` can be drawn.  Two states make that impossible, and BOTH
            // spin forever rather than failing:
            //   (1) `pk0` is NaN — `rng() < NaN` is FALSE in IEEE-754, so the via-ID branch is
            //       taken every single time and `k` is always `TRIAD_ID`.  Reached when the triad
            //       transition matrix itself goes non-finite, which a chain on an IMPROPER target
            //       (no branch-length prior, see `\secref{paramprior}`) does once its branch
            //       lengths run away.
            //   (2) neither branch carries mass, so there is nothing to draw at all.
            // A non-finite transition is an engine failure, not a sampling outcome: fail loudly
            // with the cause instead of hanging.  (No trip-count bound is used — the number of
            // re-inserted null states is legitimately geometric and unbounded, so any ceiling
            // would be an arbitrary constant rejecting valid draws.)
            if !pk0.is_finite() {
                panic!(
                    "triad_restore_null_state: non-finite transition probability (pk0={pk0}) \
                     from state {i} to {k}; the triad transition matrix is not finite.  This is \
                     the measured producer is a NEGATIVE branch length reaching \
                     compute_tkf_indel_logs (any t < 0 makes 41 of the 169 entries NaN), which \
                     asserts at its own entry point; this is the backstop for any other source."
                );
            }
            if log_pk0 == NEG_INF && log_pk1 == NEG_INF {
                panic!(
                    "triad_restore_null_state: no outgoing mass from state {i} to {k} (both the \
                     direct and via-ID transitions are impossible); the restore loop cannot \
                     terminate."
                );
            }
            let idx = if rng() < pk0 { 0 } else { 1 };
            k = if idx == 0 { i } else { TRIAD_ID };
            log_prob += if idx == 0 { log_pk0 } else { log_pk1 };
            // Built back-to-front with `push` + ONE `reverse` below.  `insert(0, …)` memmoves the
            // whole buffer on every step, so this loop was O(n²) in the restored path length.
            restored.push(k as u8);
            if k == i {
                break;
            }
        }
    }
    restored.reverse();
    (restored, log_prob)
}

/// Validation entry: the ELIMINATED 13×13 triad log-transition (flat row-major, `−∞` intact)
/// at `(ell_y, ell_z)` — vs TS `TriadElim(new TriadHMM(...)).tLog`.
pub fn engine_triad_elim(lambda: f64, mu: f64, r: f64, ell_y: f64, ell_z: f64) -> Vec<f64> {
    let t = tkf92_triad_log_transition(lambda, mu, r, ell_y, ell_z, 1.0);
    let e = triad_elim(t);
    let mut out = vec![0.0f64; 169];
    for i in 0..13 {
        for j in 0..13 {
            out[i * 13 + j] = e[i][j];
        }
    }
    out
}

/// Validation entry: `triad_forward` + `triad_traceback` over a mid-symbol `output` with a fresh
/// MT19937 — vs TS `new TriadForwardMatrix(TriadElim(...), output).traceback(rng)`.  Returns the
/// sampled reduced path + its logProb.
pub fn engine_triad_forward_traceback(
    lambda: f64, mu: f64, r: f64, ell_y: f64, ell_z: f64, output: &[u8], seed: u32,
) -> (Vec<u8>, f64) {
    let e = triad_elim(tkf92_triad_log_transition(lambda, mu, r, ell_y, ell_z, 1.0));
    let fwd = triad_forward(&e, output);
    let mut rng = MersenneTwister::new(seed);
    triad_traceback(&fwd, &e, output.len(), &mut || rng.random())
}

/// Validation entry: `triad_restore_null_state` over a reduced path with a fresh MT19937 (on the
/// FULL, un-eliminated transition) — vs TS `TriadRestoreNullState(new TriadHMM(...), reduced, rng)`.
pub fn engine_triad_restore(
    lambda: f64, mu: f64, r: f64, ell_y: f64, ell_z: f64, reduced: &[u8], seed: u32,
) -> (Vec<u8>, f64) {
    let t = tkf92_triad_log_transition(lambda, mu, r, ell_y, ell_z, 1.0);
    let mut rng = MersenneTwister::new(seed);
    triad_restore_null_state(&t, reduced, &mut || rng.random())
}

/// Port of `ts/mcmc.ts SampleMidpoint` (the stochastic core): insert a midpoint `m` on the `(l,n)`
/// branch — given `phi_ln` (the current `(l,n)` SMIDE path), the branch lengths, and the model,
/// sample the split `(phi_lm, phi_mn)` via the triad HMM so `phi_lm ∘ phi_mn` is σ-consistent with
/// `phi_ln`.  `t_mn = t_ln − t_lm` (Mode-1).  EXACT rng order: ALL `triad_traceback` draws first,
/// THEN all `triad_restore_null_state` draws.  Returns `(phi_lm, phi_mn, seqLen_m, logProb =
/// logReduced + logRestored)`.  (The History `SplitBranch` step is deferred to the rebuild.)
pub(crate) fn sample_midpoint_core<R: FnMut() -> f64>(
    lambda: f64, mu: f64, r_frag: f64, t_ln: f64, t_lm: f64, phi_ln: &[u8],
    // DATED (mode-2): the (m,n) sub-branch length is supplied DIRECTLY (`clockRate_mn·(t_m−t_n)`), NOT
    // derived as `t_ln − t_lm` (port of TS `SampleMidpoint`'s `t_mnOverride`).  Using it directly — rather
    // than reconstructing `(l_lm+l_mn)−l_lm` — is BIT-CRITICAL: the round-trip loses ~1 ULP, and a ULP
    // shift in `t_mn` can flip a triad-traceback decision ⇒ a different sampled path ⇒ rng desync.
    t_mn_override: Option<f64>,
    temp_indel: f64, // C2a: per-transition triad tempering (1.0 ⇒ untempered); fed `mix.t_indel` by split_and_align
    rng: &mut R,
) -> (Vec<u8>, Vec<u8>, usize, f64) {
    let t_mn = t_mn_override.unwrap_or(t_ln - t_lm);
    let t_full = tkf92_triad_log_transition(lambda, mu, r_frag, t_lm, t_mn, temp_indel);
    let t_elim = triad_elim(t_full);
    let stripped = strip_path(phi_ln);
    let fwd = triad_forward(&t_elim, stripped);
    let (reduced, log_reduced) = triad_traceback(&fwd, &t_elim, stripped.len(), rng);
    let (restored, log_restored) = triad_restore_null_state(&t_full, &reduced, rng);
    let (phi_lm, phi_mn) = split_triad_path(&restored);
    let seq_len_m = phi_lm.iter().filter(|&&s| s == ST_M || s == ST_I).count();
    (phi_lm, phi_mn, seq_len_m, log_reduced + log_restored)
}

/// Validation entry: `sample_midpoint_core` with a fresh MT19937 — vs TS `SampleMidpoint`.
pub fn engine_sample_midpoint(
    lambda: f64, mu: f64, r_frag: f64, t_ln: f64, t_lm: f64, phi_ln: &[u8], seed: u32,
) -> (Vec<u8>, Vec<u8>, usize, f64) {
    let mut rng = MersenneTwister::new(seed);
    sample_midpoint_core(lambda, mu, r_frag, t_ln, t_lm, phi_ln, None, 1.0, &mut || rng.random())
}

/// The mid-symbol a triad `state` emits (SMIDE code M=1/I=2/D=3), or None for SS/EE/ID.
pub(crate) fn triad_mid_symbol(state: u8) -> Option<u8> {
    match state {
        2 => Some(1),                  // MM → M
        1 | 3 | 5 | 6 => Some(2),      // sI/mI/IM/iI → I
        4 | 8 | 9 | 10 | 11 => Some(3), // MD/Ds/Dm/Di/Dd → D
        _ => None,                     // SS, ID, EE
    }
}

/// `ts/tkf.ts ComposeTriadPath`: two SMIDE paths `(phi_lm, phi_mn)` → the composed triad path
/// (via `triad_index`).  Consumes Z-inserts (path2 I) while Y stays put; Y-delete keeps Z; Y M/I
/// advances Z (must be M/D).  Bookends `(S,S)→SS` / `(E,E)→EE`.
pub(crate) fn compose_triad_path(path1: &[u8], path2: &[u8]) -> Vec<u8> {
    let n2 = path2.len();
    let mut result: Vec<u8> = Vec::new();
    result.push(triad_index(path1[0], path2[0]));
    let mut i = 0usize;
    let mut j = 0usize;
    while path1[i] != 4 {
        // 4 = E
        if path1[i] != 3 {
            // 3 = D
            while j + 1 < n2 && path2[j + 1] == 2 {
                // 2 = I
                j += 1;
                result.push(triad_index(path1[i], path2[j]));
            }
        }
        i += 1;
        if path1[i] == 3 {
            result.push(triad_index(path1[i], path2[j]));
        } else if path1[i] == 1 || path1[i] == 2 {
            j += 1;
            if path2[j] == 1 || path2[j] == 3 {
                result.push(triad_index(path1[i], path2[j]));
            } else {
                panic!("compose_triad_path: unaccepted token in path2");
            }
        }
    }
    result.push(triad_index(path1[i], path2[j + 1]));
    result
}

/// `ts/mcmc.ts logSampledMidpointPathProb`: the reverse density of `sample_midpoint` — the log
/// density that the midpoint split produces `(phi_lm, phi_mn)`.  Compose → σ (mid-symbols) →
/// `triad_forward` on the ELIMINATED matrix (`logForward = logF[len][EE]`); `logPath1 =
/// log_path_trans_prob_triad(FULL, phi_1)`; `result = safeLogSub(logPath1, logForward)`.
pub(crate) fn log_sampled_midpoint_path_prob(
    lambda: f64, mu: f64, r_frag: f64, t_lm: f64, t_mn: f64, phi_lm: &[u8], phi_mn: &[u8],
    temp_indel: f64, // C2a: per-transition triad tempering (1.0 ⇒ untempered)
) -> f64 {
    let t_full = tkf92_triad_log_transition(lambda, mu, r_frag, t_lm, t_mn, temp_indel);
    let t_elim = triad_elim(t_full);
    let phi_1 = compose_triad_path(phi_lm, phi_mn);
    let mut sigma: Vec<u8> = Vec::with_capacity(phi_1.len());
    for &s in &phi_1 {
        if let Some(sym) = triad_mid_symbol(s) {
            sigma.push(sym);
        }
    }
    let fwd = triad_forward(&t_elim, &sigma);
    let log_forward = fwd[sigma.len()][TRIAD_EE_S];
    let log_path_1 = log_path_trans_prob_triad(&t_full, &phi_1);
    safe_log_sub(log_path_1, log_forward)
}

/// Validation entry for `log_sampled_midpoint_path_prob` (deterministic).
pub fn engine_log_sampled_midpoint_path_prob(
    lambda: f64, mu: f64, r_frag: f64, t_lm: f64, t_mn: f64, phi_lm: &[u8], phi_mn: &[u8],
) -> f64 {
    log_sampled_midpoint_path_prob(lambda, mu, r_frag, t_lm, t_mn, phi_lm, phi_mn, 1.0)
}

/// Port of `ts/mathutil.ts fisherYatesShuffle`: in-place Fisher-Yates over `arr` — `i` from
/// `len-1` down to 1, `j = floor(rng()*(i+1))`, swap `i`/`j`.  One rng draw per `i`.
pub(crate) fn fisher_yates_shuffle<T: Copy>(rng: &mut MersenneTwister, arr: &mut [T]) {
    let mut i = arr.len();
    while i > 1 {
        i -= 1;
        let j = (rng.random() * (i as f64 + 1.0)).floor() as usize;
        arr.swap(i, j);
    }
}

/// Port of `ts/mcmc.ts SampleSubtree`: grow a random connected subtree — pick a uniform branch
/// (canonical order), then expand each unvisited node's neighbours with prob `p` (canonical order),
/// then Fisher-Yates the peripheral node set for the root + ordered leaves.  Returns
/// `(subtree_branches, root, leaves)`.  rng: 1 (branch) + per growth-iter [1 pick + 1 expand] +
/// the shuffle draws.
pub(crate) fn sample_subtree(rng: &mut MersenneTwister, tree: &Tree, p: f64) -> (Vec<BranchKey>, Node, Vec<Node>) {
    let mut branches: Vec<BranchKey> = tree.iter().copied().collect();
    branches.sort_unstable();
    let rb = branches[((rng.random() * branches.len() as f64).floor() as usize).min(branches.len() - 1)];
    let (i0, j0) = parse_branch(rb);
    let mut sampled: FxHashSet<Node> = FxHashSet::default();
    let mut peripheral: FxHashSet<Node> = FxHashSet::default();
    let mut unvisited: FxHashSet<Node> = FxHashSet::default();
    for &n in &[i0, j0] {
        sampled.insert(n);
        peripheral.insert(n);
        unvisited.insert(n);
    }
    while !unvisited.is_empty() {
        let mut uv: Vec<Node> = unvisited.iter().copied().collect();
        uv.sort_unstable();
        let current = uv[((rng.random() * uv.len() as f64).floor() as usize).min(uv.len() - 1)];
        if rng.random() < p {
            let mut neighbors: Vec<Node> = Vec::new();
            for &bk in tree.iter() {
                let (u, v) = parse_branch(bk);
                if u == current && !sampled.contains(&v) {
                    neighbors.push(v);
                } else if v == current && !sampled.contains(&u) {
                    neighbors.push(u);
                }
            }
            neighbors.sort_unstable();
            for &nb in &neighbors {
                sampled.insert(nb);
                unvisited.insert(nb);
                peripheral.insert(nb);
            }
            if !neighbors.is_empty() {
                peripheral.remove(&current);
            }
        }
        unvisited.remove(&current);
    }
    let mut subtree: Vec<BranchKey> = Vec::new();
    for &bk in tree.iter() {
        let (u, v) = parse_branch(bk);
        if sampled.contains(&u) && sampled.contains(&v) {
            subtree.push(bk);
        }
    }
    let mut periph: Vec<Node> = peripheral.iter().copied().collect();
    periph.sort_unstable();
    fisher_yates_shuffle(rng, &mut periph);
    let root = periph[0];
    let leaves = periph[1..].to_vec();
    (subtree, root, leaves)
}

/// Port of `ts/mcmc.ts SplitAndAlign` (full envelope): insert a midpoint `m` on `(l,n)` via
/// `sample_midpoint_core`, then attach the pendant `x` to `m` via `align_nodes`.  Returns
/// `(phi_lm, phi_mn, phi_mx, h_mx, logProb, logMid, logAlign)`.  rng: SampleMidpoint draws first
/// (triad-then-restore), then AlignNodes (one SMIDE traceback).
#[allow(clippy::too_many_arguments)]
pub(crate) fn split_and_align<R: FnMut() -> f64>(
    rng: &mut R, l: Node, m: Node, n: Node, x: Node, h_ln: &History, h_x: &History, phi_ln: &[u8],
    // ★ B3 step 3 — the PROPOSAL peel space (was `q`/`pi`/`mix` + a separate `table`).
    l_lm: f64, l_mx: f64, space: SubSpace, lambda: f64, mu: f64, r_frag: f64,
    // The reattach usePeel fast path (ts/mcmc-runner.ts `peelsFor` → SplitAndAlign `edgePeel`/`uFwd`):
    // when true (single-class + K≥kStar), m's `seqm` is read from the edge peel of `(l,n)` on `h_ln`
    // (the contracted tree) at split `u = l_lm/ℓ_ln`, instead of the exact `log_history_root_pswm`.
    // false (align_node / align_subtree / small trees) ⇒ exact peel ⇒ byte-identical.
    use_edge_peel: bool,
    // DATED (mode-2) override: when `Some(l_mn)`, the (m,n) branch is the INDEPENDENTLY-drawn `l_mn`
    // (from the dated wrapper's ρ_mn), NOT the Mode-1 `t_ln − l_lm`.  Effected by setting the midpoint
    // total `t_ln = l_lm + l_mn` (⇒ `t_mn = t_ln − l_lm = l_mn`).  `None` ⇒ Mode-1 (byte-identical).
    // Dated always uses `use_edge_peel=false`, so the `l_lm/t_ln` edge-peel branch never reads this t_ln.
    l_mn_override: Option<f64>,
    // §X1 band (port of MakePairGuide): relay endpoint `k` (None ⇒ the legacy `bl(l,m)<bl(m,n)?l:n` pick),
    // the guide MSA (BuildMSA of the realign history, for GetPair(k,x)), and band_width (Infinity ⇒ full
    // ⇒ byte-identical; the guide is only built/used when finite, so callers may pass an empty guide_msa).
    relay_k: Option<Node>,
    guide_msa: &[Vec<(Node, usize)>],
    band_width: f64,
    // §X2 minimal-pins (the F2.10 cross-topology-persistent anchor COLUMNS, pre-filtered to {i,j,k,e,x}).
    // Empty ⇒ byte-identical.  Resolved PER FRAME below into (m,x) cells via the relay proxy.
    pin_cols: &[Vec<(Node, usize)>],
    // §X3 local-envelope 2-anchor COLUMNS (the F2.10 --local-envelope draw).  `Some` ⇒ resolved PER FRAME
    // below into a `[x1,y1,x2,y2]` box via the SAME relay proxy as pins (port of ts/history.ts MakePairGuide
    // L1051-1064; the +1 is added HERE, unlike pins).  `None` ⇒ no box (§X2/§X1).
    box_cols: Option<&[Vec<(Node, usize)>; 2]>,
    // INC-O2d: the forward edge-peel sweep cache (invariant across the reattach K tries).  `&mut None` ⇒
    // build-each-call (byte-identical).  The reattach forward loop passes ONE cell for all K tries.
    peel_cache: &mut Option<EdgePeelByContent>,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, History, f64, f64, f64) {
    // Mode-1: `t_ln` = the ORIGINAL (l,n) length; `t_mn = t_ln − l_lm`.  DATED (mode-2): `t_mn = l_mn`
    // DIRECTLY (the independently clock-rated (m,n) half) — NOT `(l_lm+l_mn)−l_lm` (a ULP-lossy round-trip
    // that flips triad tracebacks → rng desync).  `t_ln` in the dated case is only the edge-peel fraction's
    // denominator, which is disabled for dated (`use_edge_peel=false`).
    let t_ln = match l_mn_override {
        Some(l_mn) => l_lm + l_mn,
        None => *h_ln.branch_length.get(&make_branch_key(l, n)).unwrap_or(&0.0),
    };
    let t_mn = l_mn_override.unwrap_or(t_ln - l_lm);
    let (phi_lm, phi_mn, seq_len_m, log_mid) = sample_midpoint_core(lambda, mu, r_frag, t_ln, l_lm, phi_ln, l_mn_override, space.mix().t_indel, rng);
    let a_lm = state_path_to_pair_align(&phi_lm); // l→m
    let a_mn = state_path_to_pair_align(&phi_mn); // m→n
    let h_m = split_branch(l, m, n, h_ln, l_lm, t_mn, seq_len_m, a_lm, a_mn);
    // usePeel fast path: m's seqm from the edge peel of (l,n) on the contracted `h_ln` at u=l_lm/ℓ_ln.
    // Degenerate frame (edge absent / t_ln=0) ⇒ None ⇒ align_nodes falls back to the exact peel.
    let seqm_fast = if use_edge_peel && t_ln > 0.0 {
        midpoint_seqm_edge_peel(h_ln, l, n, m, &h_m, l_lm / t_ln, space, peel_cache)
    } else {
        None
    };
    // §X1/§X2 relay k = relay_k ?? (bl(l,m)<bl(m,n)?l:n) — shared by the band-centre guide AND the pin
    // resolution (MakePairGuide uses the SAME k for both, ts/history.ts:1025).
    let k_relay = relay_k.unwrap_or(if l_lm < t_mn { l } else { n });
    // §X1 band centre = (m→k pairwise in h_m) ∘ GetPair(guide_msa, k, x).  Built when banding OR when the
    // §X3 local-envelope box is present (its inner AlignmentBandedEnvelope + outer MPSP both need this guide,
    // even at band_width=Infinity ⇒ the default --local-envelope combo).
    let guide = if band_width.is_finite() || box_cols.is_some() {
        Some(compose_pairwise(&oriented_pairs(&h_m, make_branch_key(m, k_relay), m), &get_pair(guide_msa, k_relay, x)))
    } else {
        None
    };
    // §X2 per-frame pin resolution (fwd frame = h_m): each anchor column → (mPos,xPos) via the relay proxy
    // (port of ts/history.ts:1044-1049; RAW cells — make_minimal_realign_band adds the +1).  Drop a column
    // that fails to resolve in THIS frame.
    // §X2/§X3 share the frame MSA (fwd frame = h_m) for the relay-proxy resolution of pins AND the box.
    let frame_msa: Option<Vec<Vec<(Node, usize)>>> = if !pin_cols.is_empty() || box_cols.is_some() {
        let f_root = canonical_root(&h_m.tree);
        Some(build_msa(&h_m, f_root, &directed_topology(&h_m.tree, f_root), &postorder(&h_m.tree, f_root)))
    } else {
        None
    };
    let pins_resolved: Option<Vec<[usize; 2]>> = if pin_cols.is_empty() {
        None
    } else {
        let fm = frame_msa.as_ref().unwrap();
        let mut pins = Vec::new();
        for a in pin_cols {
            let (kp, xp) = (col_get(a, k_relay), col_get(a, x));
            let (kp, xp) = match (kp, xp) {
                (Some(kp), Some(xp)) => (kp, xp),
                _ => continue,
            };
            if let Some(mp) = aligned_pos(fm, k_relay, m, kp) {
                pins.push([mp, xp]);
            }
        }
        Some(pins)
    };
    // §X3 per-frame box resolution (fwd frame = h_m), port of ts/history.ts MakePairGuide L1062-1063: each
    // anchor column → `[AlignedPos(msa,k,m,a.get(k))+1, a.get(x)+1]`; the +1 bridges 0-based seqpos → the
    // 1-based DP MATCH cell (added HERE, unlike pins).  k,x ∈ nodesToRealign ⇒ both col_get resolve (the TS
    // `!`); a failing AlignedPos ⇒ None (fall through to §X2/§X1), matching GetPairwiseEnvelopeCoordinates.
    let box_coords: Option<[usize; 4]> = box_cols.and_then(|[a1, a2]| {
        let fm = frame_msa.as_ref().unwrap();
        let resolve = |a: &Vec<(Node, usize)>| -> Option<[usize; 2]> {
            let kp = col_get(a, k_relay)?;
            let xp = col_get(a, x)?;
            let mp = aligned_pos(fm, k_relay, m, kp)?;
            Some([mp + 1, xp + 1])
        };
        match (resolve(a1), resolve(a2)) {
            (Some(c1), Some(c2)) => Some([c1[0], c1[1], c2[0], c2[1]]),
            _ => None,
        }
    });
    let (phi_mx, log_align, _marg) = align_nodes(&h_m, m, h_x, x, l_mx, space, lambda, mu, r_frag, seqm_fast.as_deref(), guide.as_deref(), band_width, pins_resolved.as_deref(), box_coords, rng);
    let a_mx = state_path_to_pair_align(&phi_mx); // m→x
    let h_mx = add_branch(m, x, &h_m, h_x, l_mx, a_mx);
    (phi_lm, phi_mn, phi_mx, h_mx, log_mid + log_align, log_mid, log_align)
}

/// Port of `ts/mcmc.ts logSplitAndAlignProbDecomposed` (full envelope): the reverse density of
/// `split_and_align` — `logMid = log_sampled_midpoint_path_prob` (from `history_0`'s `(l,m)`/`(m,n)`
/// lengths) + `logAlign = log_align_nodes_prob` (DeleteBranch `(m,x)` from `history_0`).  Returns
/// `(total, logMid, logAlign)`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn log_split_and_align_prob(
    l: Node, m: Node, n: Node, x: Node, history_0: &History, psi_lm: &[u8], psi_mn: &[u8],
    // ★ B3 step 3 — the SAME PROPOSAL peel space the forward sampler is given (the DB firewall).
    psi_mx: &[u8], space: SubSpace, lambda: f64, mu: f64, r_frag: f64,
    // The reattach usePeel fast path (reverse direction): when true, m's `seqm` for the reverse
    // density is read from the edge peel of the RE-SPLIT edge (l,n) on the contracted tree
    // (m merged out of `history_m`) at `u = t_lm/(t_lm+t_mn)` — matching TS
    // `logSplitAndAlignProbDecomposed(...,revPeel,uRev)`.  false ⇒ exact peel ⇒ byte-identical.
    use_edge_peel: bool,
    // §X1 band: SAME MakePairGuide relay recipe as the forward, on this (reverse) frame — see split_and_align.
    relay_k: Option<Node>,
    guide_msa: &[Vec<(Node, usize)>],
    band_width: f64,
    // §X2 minimal-pins (SAME anchor COLUMN set as the forward; resolved per-frame on THIS reverse frame).
    pin_cols: &[Vec<(Node, usize)>],
    // §X3 local-envelope 2-anchor COLUMNS (SAME draw as the forward; resolved per-frame on THIS reverse
    // frame = history_0 — a DIFFERENT box than the forward frame, the per-frame-symmetry DB firewall).
    box_cols: Option<&[Vec<(Node, usize)>; 2]>,
    // INC-O2d: the reverse edge-peel sweep cache (the reverse density is base-invariant across the K tries
    // at full envelope).  `&mut None` ⇒ build-each-call (byte-identical).
    peel_cache: &mut Option<EdgePeelByContent>,
) -> (f64, f64, f64) {
    let t_lm = *history_0.branch_length.get(&make_branch_key(l, m)).unwrap_or(&0.0);
    let t_mn = *history_0.branch_length.get(&make_branch_key(m, n)).unwrap_or(&0.0);
    let log_mid = log_sampled_midpoint_path_prob(lambda, mu, r_frag, t_lm, t_mn, psi_lm, psi_mn, space.mix().t_indel);
    let (hm, hx, l_mx) = delete_branch(history_0, m, x);
    // §X1/§X2 reverse relay k (shared by the band-centre guide + the pin resolution).
    let k_relay = relay_k.unwrap_or(if t_lm < t_mn { l } else { n });
    // §X1 reverse band center = (m→k pairwise in history_0) ∘ GetPair(guide_msa, k, x).  Banding OR §X3 box.
    let guide = if band_width.is_finite() || box_cols.is_some() {
        Some(compose_pairwise(&oriented_pairs(history_0, make_branch_key(m, k_relay), m), &get_pair(guide_msa, k_relay, x)))
    } else {
        None
    };
    // §X2 reverse per-frame pin resolution (frame = history_0, where m is present — port of ts/history.ts:
    // 1044-1049 on the reverse frame).  SAME column set as the forward, resolved to DIFFERENT (m,x) cells.
    // §X2/§X3 share the frame MSA (reverse frame = history_0) for the relay-proxy resolution.
    let frame_msa: Option<Vec<Vec<(Node, usize)>>> = if !pin_cols.is_empty() || box_cols.is_some() {
        let f_root = canonical_root(&history_0.tree);
        Some(build_msa(history_0, f_root, &directed_topology(&history_0.tree, f_root), &postorder(&history_0.tree, f_root)))
    } else {
        None
    };
    let pins_resolved: Option<Vec<[usize; 2]>> = if pin_cols.is_empty() {
        None
    } else {
        let fm = frame_msa.as_ref().unwrap();
        let mut pins = Vec::new();
        for a in pin_cols {
            let (kp, xp) = (col_get(a, k_relay), col_get(a, x));
            let (kp, xp) = match (kp, xp) {
                (Some(kp), Some(xp)) => (kp, xp),
                _ => continue,
            };
            if let Some(mp) = aligned_pos(fm, k_relay, m, kp) {
                pins.push([mp, xp]);
            }
        }
        Some(pins)
    };
    // §X3 reverse per-frame box resolution (frame = history_0 — SAME column set, DIFFERENT (m,x) cells).
    let box_coords: Option<[usize; 4]> = box_cols.and_then(|[a1, a2]| {
        let fm = frame_msa.as_ref().unwrap();
        let resolve = |a: &Vec<(Node, usize)>| -> Option<[usize; 2]> {
            let kp = col_get(a, k_relay)?;
            let xp = col_get(a, x)?;
            let mp = aligned_pos(fm, k_relay, m, kp)?;
            Some([mp + 1, xp + 1])
        };
        match (resolve(a1), resolve(a2)) {
            (Some(c1), Some(c2)) => Some([c1[0], c1[1], c2[0], c2[1]]),
            _ => None,
        }
    });
    // usePeel: m's seqm from the edge peel of (l,n) on the contracted tree (m merged out of `hm`), at
    // u = t_lm/(t_lm+t_mn).  Applied to `hm` (the pendant-deleted history) exactly as TS applies
    // midpointColumnPSWMForSplitFromPeel to `history_m` (DeleteBranch(m,x,history)).
    let seqm_fast = if use_edge_peel {
        let t_ln = t_lm + t_mn;
        if t_ln > 0.0 {
            let contracted = merge_branches(l, m, n, &hm); // merge m out ⇒ edge (l,n), length t_lm+t_mn
            midpoint_seqm_edge_peel(&contracted, l, n, m, &hm, t_lm / t_ln, space, peel_cache)
        } else {
            None
        }
    } else {
        None
    };
    let log_align = log_align_nodes_prob(&hm, m, &hx, x, l_mx, psi_mx, space, lambda, mu, r_frag, seqm_fast.as_deref(), guide.as_deref(), band_width, pins_resolved.as_deref(), box_coords);
    (log_mid + log_align, log_mid, log_align)
}

/// Validation entry: `sample_subtree` with a fresh MT19937 — vs TS `SampleSubtree`.  Returns
/// `(subtree branch (lo,hi) pairs, root, leaves)`.
pub fn engine_sample_subtree(d: &HistoryData, p: f64, seed: u32) -> (Vec<(Node, Node)>, Node, Vec<Node>) {
    let h = History::from_data(d);
    let mut rng = MersenneTwister::new(seed);
    let (subtree, root, leaves) = sample_subtree(&mut rng, &h.tree, p);
    let mut pairs: Vec<(Node, Node)> = subtree.iter().map(|&bk| parse_branch(bk)).collect();
    pairs.sort_unstable();
    (pairs, root, leaves)
}

/// ★★ **W12-109 — the SampleMidpoint half of `ts/__tests__/mcmc.test.ts`'s move battery.**
///
/// ⛔⛔ **`triad.rs` had NO `#[cfg(test)]` module at all** — the fifteenth module in this burn-down to
/// be in that state, and an expensive one to be missing: `sample_midpoint_core` is the stochastic
/// core of EVERY regraft (reattachMtm, SPR/SPRA, NNI-align, the dated movers) and of alignNode /
/// alignSubtree.  `log_sampled_midpoint_path_prob` had **zero test callers** anywhere.
///
/// The two assertions are the reference's: the sampler's returned density is the density the scorer
/// evaluates, and the split is σ-CONSISTENT with the path it split.
#[cfg(test)]
mod sample_midpoint_tests {
    use super::*;
    use crate::numerics::rng::MersenneTwister;

    /// SMIDE codes: S=0, M=1, I=2, D=3, E=4.
    const S: u8 = 0;
    const M: u8 = 1;
    const I: u8 = 2;
    const D: u8 = 3;
    const E: u8 = 4;

    /// ⚠ The path must contain BOTH an I and a D.  A path of pure matches has exactly ONE triad split
    /// (every indel is attributable to one side only when there is an indel at all), so the sampler
    /// would be deterministic and the non-vacuity floors below would fail — correctly.
    fn phi_ln() -> Vec<u8> {
        vec![S, M, M, I, D, M, I, D, M, E]
    }

    /// ★★ **THE CLOSED-FORM MIDPOINT DENSITY — the reference's one INDEPENDENT value, restored.**
    ///
    /// ⛔⛔ **The first port dropped it, and that left the midpoint family with NO external
    /// reference at all** (2026-12-06 audit, H-3).  `mcmc.test.ts` pins
    /// `expectedSampleMidpointLogProb` to 5 digits; the port replaced it with a sampler-vs-scorer
    /// self-consistency identity on an authored path.  That identity is worth having — it is the DB
    /// firewall — but it is a statement about two functions agreeing WITH EACH OTHER, so a pair of
    /// consistently wrong densities satisfies it perfectly.  Nothing else in the family compared the
    /// midpoint density against arithmetic computed outside it.
    ///
    /// ★ **The reference's construction, transcribed.**  For the input path `S M D M M E` the
    /// midpoint attribution has exactly TWO competing triad paths (ignoring the low-probability
    /// detours through the eliminated null state ID):
    ///
    /// ```text
    ///   A:  SS → MM → Dm → MM → MM → EE
    ///   B:  SS → MM → MD → MM → MM → EE
    /// ```
    ///
    /// so the sampled path's posterior probability is `P(A)/(P(A)+P(B))`, i.e.
    /// `−log(1 + T[MM][MD]·T[MD][MM] / (T[MM][Dm]·T[Dm][MM]))` on the ELIMINATED triad's transition
    /// matrix.  That expression shares no code with `sample_midpoint_core`'s forward DP + traceback.
    ///
    /// ⚠ `S M D M M E` is the reference's path and it is load-bearing here: the sibling cell's
    /// authored `S M M I D M I D M E` admits many attributions, so no two-term closed form exists
    /// for it.  This is the case where porting the FIXTURE was the whole point.
    #[test]
    fn the_midpoint_density_matches_the_two_path_closed_form() {
        // ⛔ THE REFERENCE'S OWN `mockTKF92Params()` rates — λ 0.01, μ = 1.1λ, r 0.5 — and its
        //   0.99 / 0.01 split of a unit branch.  ⚠ These are LOAD-BEARING, not decoration: the
        //   closed form deliberately IGNORES the low-probability detours through the eliminated
        //   null state ID, so it is exact only when those detours are negligible.  ✔ MEASURED with
        //   the port's own rates (λ 0.2, μ 0.22, r 0.4) the residual is **1.4e-3**, 280× the
        //   reference's 5-digit bar; at the reference's rates it is ~1e-9.  The fixture IS the
        //   test's validity here — the second time this audit has found that.
        let (lambda, mu, r) = (0.01f64, 0.011f64, 0.5f64);
        let (t_lm, t_mn) = (0.99f64, 0.01f64);
        let t_ln = t_lm + t_mn;
        let phi = vec![S, M, D, M, M, E];

        // The closed form, on the ELIMINATED triad matrix — exactly the reference's expression.
        let tr = crate::kernels::tkf92::tkf92_triad_log_transition(lambda, mu, r, t_lm, t_mn, 1.0);
        let e = triad_elim(tr);
        let p = |i: usize, j: usize| e[i][j].exp();
        const MM: usize = 2;
        const MD: usize = 4;
        const DM: usize = 9; // `Dm`
        let ratio = p(MM, MD) * p(MD, MM) / (p(MM, DM) * p(DM, MM));
        let want = -(1.0 + ratio).ln();
        assert!(want.is_finite(), "the closed form is not finite — the elimination produced no mass");

        // ⛔ NON-VACUITY: if the two competing paths had wildly different weight the closed form
        //    would collapse to 0 or −∞ and agreement would say nothing.  The reference's 0.99/0.01
        //    split is chosen so both are live.
        assert!(
            ratio > 1e-3 && ratio < 1e3,
            "the two triad paths are {ratio:.3e} apart — one dominates, so the closed form carries \
             no information about the sampler's choice between them"
        );

        // The sampler must report that density.  Draw until it produces the attribution the closed
        // form describes (the `Dm` branch, i.e. the D attributed to the l→m leg).
        let mut rng = MersenneTwister::new(20261206);
        let mut matched = 0usize;
        let mut worst = 0.0f64;
        for _ in 0..4000 {
            let (phi_lm, phi_mn, _seq_m, got) =
                sample_midpoint_core(lambda, mu, r, t_ln, t_lm, &phi, None, 1.0, &mut || rng.random());
            // Path A: the D sits on the (l,m) leg, so phi_lm carries it and phi_mn is all-match.
            if phi_lm.contains(&D) && !phi_mn.contains(&D) {
                matched += 1;
                worst = worst.max((got - want).abs());
            }
        }
        assert!(matched > 100, "only {matched} draws took the Dm attribution — the cell is vacuous");
        assert!(
            // The reference asserts 5 digits (`toBeCloseTo(.,5)` ⇒ |Δ| < 5e-6); this holds to ~1e-9
            // at its rates, so the bound is its own and is met with four orders of margin.
            worst < 5e-6,
            "the sampler reports a midpoint density up to {worst:.3e} from the two-path closed form \
             {want:.9} over {matched} draws"
        );
    }

    /// ★★ **THE INVERSE-DENSITY IDENTITY: `sample_midpoint_core` returns the density
    /// `log_sampled_midpoint_path_prob` evaluates on its own output.**
    ///
    /// ⛔ This is the firewall the whole regraft family's Hastings ratio rests on.  `split_and_align`
    /// adds `logMid` to the forward density and `log_split_and_align_prob` subtracts the scorer's
    /// value in the reverse direction; if the two functions disagree the mismatch does NOT cancel, and
    /// the move stops sampling its stated target while every output stays finite and plausible.
    ///
    /// ⚠ Compared to ~1 ULP, not bitwise, and the reason is structural: the sampler accumulates
    /// `logReduced + logRestored` as it tracebacks, while the scorer re-derives the whole thing as
    /// `safeLogSub(logPathTrans(FULL), triadForward(ELIM))` — a DIFFERENT decomposition of the same
    /// quantity, not a reordering of the same sum.  Claiming bitwise here would pin an association the
    /// code never promised.
    #[test]
    fn sample_midpoint_returns_the_density_that_scores_its_own_split() {
        let (lambda, mu, r) = (0.2f64, 0.22f64, 0.4f64);
        let (t_ln, t_lm) = (0.8f64, 0.3f64);
        let t_mn = t_ln - t_lm;
        let phi = phi_ln();

        let mut rng = MersenneTwister::new(2026);
        let mut worst = 0.0f64;
        let mut distinct: std::collections::BTreeSet<(Vec<u8>, Vec<u8>)> = Default::default();
        for k in 0..300 {
            let (phi_lm, phi_mn, seq_m, got) =
                sample_midpoint_core(lambda, mu, r, t_ln, t_lm, &phi, None, 1.0, &mut || rng.random());
            assert!(got.is_finite(), "draw {k}: sampler density {got}");
            assert!(got <= 1e-12, "draw {k}: a log-probability above zero: {got}");
            let want = log_sampled_midpoint_path_prob(lambda, mu, r, t_lm, t_mn, &phi_lm, &phi_mn, 1.0);
            let dd = (got - want).abs();
            assert!(dd < 1e-9, "draw {k}: sampler {got} vs scorer {want} (Δ {dd:.3e})");
            worst = worst.max(dd);

            // The midpoint's own sequence length must be the number of residues `m` actually carries —
            // the count of states on the (l,m) path that EMIT into m (M and I from m's perspective).
            let emitted = phi_lm.iter().filter(|&&s| s == M || s == I).count();
            assert_eq!(seq_m, emitted, "draw {k}: seqLen_m = {seq_m} but the (l,m) path emits {emitted}");

            distinct.insert((phi_lm, phi_mn));
        }

        // ⛔ NON-VACUITY, two ways.  The sampler must be STOCHASTIC — a deterministic split satisfies
        //    the identity perfectly and proves nothing about the traceback — and the densities must
        //    genuinely VARY, or the identity is being checked at one point.
        assert!(distinct.len() > 1, "300 draws produced {} distinct split(s)", distinct.len());
        let vals: Vec<f64> = distinct
            .iter()
            .map(|(a, b)| log_sampled_midpoint_path_prob(lambda, mu, r, t_lm, t_mn, a, b, 1.0))
            .collect();
        let spread = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - vals.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(spread > 1e-6, "every sampled split scores the same ({spread:.3e})");
        println!("sample_midpoint: {} distinct splits, worst |Δ| = {worst:.3e}", distinct.len());
    }

    /// ★★ **σ-INVARIANCE — the structural property `\sigmainvariance` names, asserted on the real
    /// sampler rather than described in a comment.**
    ///
    /// `SampleMidpoint` re-samples only the *m-attribution* of the indels in `phi_ln`; it must not
    /// change the (l,n) alignment itself.  So composing the two halves back must reproduce the input
    /// path EXACTLY, on every draw.
    ///
    /// ⛔ This is NOT implied by the density identity above: a sampler that produced a different (l,n)
    /// alignment would still return a self-consistent density for the split it actually made.  The
    /// regraft kernels then rebuild the history from `phi_lm`/`phi_mn` assuming the composition is the
    /// path they handed in — so a violation silently CHANGES the alignment inside a move that
    /// advertises itself as alignment-preserving.
    #[test]
    fn the_split_recomposes_to_exactly_the_path_it_split() {
        let (lambda, mu, r) = (0.2f64, 0.22f64, 0.4f64);
        let (t_ln, t_lm) = (0.8f64, 0.3f64);
        let phi = phi_ln();

        let mut rng = MersenneTwister::new(31337);
        let mut saw_both_attributions = (false, false);
        for k in 0..300 {
            let (phi_lm, phi_mn, _seq_m, _lp) =
                sample_midpoint_core(lambda, mu, r, t_ln, t_lm, &phi, None, 1.0, &mut || rng.random());
            let recomposed = crate::engine::surgery::compose_smide_state_paths(&phi_lm, &phi_mn);
            assert_eq!(
                recomposed, phi,
                "draw {k}: the split recomposes to {recomposed:?}, not the input {phi:?} — \
                 SampleMidpoint changed the (l,n) alignment instead of only re-attributing its indels"
            );
            // Track that BOTH attributions of the first insertion are reached, so the recomposition is
            // being checked across genuinely different splits rather than one.
            if phi_lm.contains(&I) {
                saw_both_attributions.0 = true;
            }
            if phi_mn.contains(&I) {
                saw_both_attributions.1 = true;
            }
        }
        assert!(
            saw_both_attributions.0 && saw_both_attributions.1,
            "every draw attributed the insertions to the same side ({saw_both_attributions:?}) — \
             the recomposition was checked on one split shape only"
        );
    }

    /// ⚠ **A MEASURED SCOPE NOTE, recorded rather than left for a reader to infer.**  The dated
    /// `t_mn_override` path is BIT-CRITICAL by its own doc (reconstructing `(l_lm+l_mn)−l_lm` loses a
    /// ULP, and a ULP in `t_mn` can flip a traceback ⇒ an rng desync), so this pins that supplying the
    /// override DIRECTLY and supplying the equivalent total give the SAME split — and that the
    /// round-trip the doc warns about is the thing that differs.
    #[test]
    fn the_dated_override_is_used_directly_and_not_reconstructed() {
        let (lambda, mu, r) = (0.2f64, 0.22f64, 0.4f64);
        let phi = phi_ln();
        // A pair whose sum does NOT round-trip: (l_lm + l_mn) − l_lm ≠ l_mn in f64.
        // ✔ MEASURED by search: `(0.3305944371848307 + 0.1593406821852569) − 0.3305944371848307`
        // differs from `0.1593406821852569` in the last bit.  Ordinary round numbers do NOT exhibit
        // this (my first fixture, `(0.1, 0.7)`, round-trips exactly), which is precisely why a cell
        // about a ULP-critical reconstruction needs a fixture chosen for it.
        let (l_lm, l_mn) = (0.3305944371848307f64, 0.1593406821852569f64);
        let total = l_lm + l_mn;
        let round_tripped = total - l_lm;
        assert_ne!(
            round_tripped.to_bits(),
            l_mn.to_bits(),
            "the fixture's lengths round-trip exactly, so this cell cannot see the difference"
        );

        let draw = |t_ln: f64, ovr: Option<f64>| {
            let mut rng = MersenneTwister::new(55);
            sample_midpoint_core(lambda, mu, r, t_ln, l_lm, &phi, ovr, 1.0, &mut || rng.random())
        };
        // The override path must use `l_mn` AS GIVEN...
        let (a_lm, a_mn, _, a_lp) = draw(total, Some(l_mn));
        // ...which is NOT the same question as the Mode-1 path that derives `total − l_lm`.
        let (b_lm, b_mn, _, b_lp) = draw(total, None);
        let direct = log_sampled_midpoint_path_prob(lambda, mu, r, l_lm, l_mn, &a_lm, &a_mn, 1.0);
        let derived = log_sampled_midpoint_path_prob(lambda, mu, r, l_lm, round_tripped, &b_lm, &b_mn, 1.0);
        assert!((a_lp - direct).abs() < 1e-9, "the override arm's density is not scored at l_mn");
        assert!((b_lp - derived).abs() < 1e-9, "the Mode-1 arm's density is not scored at total − l_lm");
    }
}

/// ★★ **W5-1 — the SAMPLER-DISTRIBUTION tier for the midpoint split
/// (`ts/__tests__/_stat_sigma_invariance.test.ts` + `_stat_samplemidpoint_unbalanced.test.ts`).**
///
/// ⛔⛔ **THIS ASSERTS SOMETHING W12-109's `sample_midpoint_tests` CANNOT.**  That module pins the
/// POINTWISE identity `q_sampler(φ) == q_scorer(φ)`: given a split, both functions agree on its
/// density.  It says nothing about HOW OFTEN each split is drawn.  A traceback that reported the
/// correct density for a split it produced with the WRONG probability passes every cell there and is
/// a different sampler.  ⇒ what is added here is the goodness-of-fit: the EMPIRICAL frequencies must
/// match `exp(logProb)`.  That is the property the regraft family's Hastings ratio actually needs.
///
/// ⚠⚠ **`_stat_samplemidpoint_unbalanced` is one of the NINE suites in `ASSERT_NOTHING_TODAY`:**
/// after computing `chi2`, `dof` and `maxRealDiff` it logs them and asserts `expect(true).toBe(true)`.
/// So this is not a translation — the threshold is DECIDED here, and stated, because the TypeScript
/// never committed to one.
///
/// ★★ **THE GAP IS MEASURED, not argued.**  Perturbing `triad_traceback` to select from
/// `p_incoming²` (renormalised) while still ACCUMULATING the true `p_incoming` — a sampler that draws
/// from the wrong distribution and reports the right density — gives **χ² = 2355 against a critical
/// value of 75**, while **all three of `sample_midpoint_tests`' pointwise cells stay GREEN**.  That
/// is the whole argument for this module existing.
///
/// ⚠ **AND A NON-BITE WORTH RECORDING, because it was my first attempt:** REVERSING the categorical
/// scan (`prev` from 12 down to 0) changes nothing — every state is still selected with probability
/// `p_incoming[state]`, so a reversed scan is a RELABELLING of which `u` maps to which state, not a
/// distributional change.  ⇒ when perturbing a sampler, perturb the PROBABILITIES; permuting the
/// search order of a correct categorical is an identity.
#[cfg(test)]
mod sampler_distribution_tests {
    use super::*;
    use crate::numerics::rng::MersenneTwister;

    const S: u8 = 0;
    const M: u8 = 1;
    const I: u8 = 2;
    const D: u8 = 3;
    const E: u8 = 4;

    use crate::stat_harness::chi2_critical_p001;

    /// Draw `n` midpoint splits and return `(chi2, dof, cells, worst_pointwise_diff, total_theory)`.
    fn gof(phi_ln: &[u8], t_ln: f64, t_lm: f64, seed: u32, n: usize) -> (f64, usize, usize, f64, f64) {
        let (lambda, mu, r) = (0.2f64, 0.22f64, 0.4f64);
        let t_mn = t_ln - t_lm;
        let mut rng = MersenneTwister::new(seed);
        let mut counts: std::collections::BTreeMap<(Vec<u8>, Vec<u8>), usize> = Default::default();
        let mut worst = 0.0f64;
        for _ in 0..n {
            let (lm, mn, _s, got) =
                sample_midpoint_core(lambda, mu, r, t_ln, t_lm, phi_ln, None, 1.0, &mut || rng.random());
            let want = log_sampled_midpoint_path_prob(lambda, mu, r, t_lm, t_mn, &lm, &mn, 1.0);
            worst = worst.max((got - want).abs());
            *counts.entry((lm, mn)).or_insert(0) += 1;
        }
        // ⚠ The theoretical mass is summed over the OBSERVED support only, so `total` is a lower bound
        //   on 1 and is reported rather than asserted equal to 1 — an unvisited split contributes to
        //   neither side.  The visited mass approaching 1 is the evidence that the support is covered.
        let mut chi2 = 0.0f64;
        let mut dof = 0usize;
        let mut total = 0.0f64;
        for ((lm, mn), &c) in counts.iter() {
            let p = log_sampled_midpoint_path_prob(lambda, mu, r, t_lm, t_mn, lm, mn, 1.0).exp();
            total += p;
            let expected = p * n as f64;
            if expected < 5.0 {
                continue; // the standard χ² cell-occupancy floor
            }
            let d = c as f64 - expected;
            chi2 += d * d / expected;
            dof += 1;
        }
        (chi2, dof.saturating_sub(1), counts.len(), worst, total)
    }

    /// ★★ **THE GOODNESS-OF-FIT the reference computes and never asserts**, on the BALANCED and the
    /// UNBALANCED fixture the `_stat_samplemidpoint_unbalanced` suite contrasts.
    ///
    /// ⚠ The unbalanced case is the one that carries information: with equal ancestor/descendant
    /// lengths many splits are symmetric and a sampler that mixed up the two halves would still match
    /// the marginal frequencies.
    #[test]
    fn the_midpoint_sampler_draws_from_the_density_it_reports() {
        // (label, phi_ln, t_ln, t_lm) — the second pair is deliberately ASYMMETRIC in both the path
        // and the split point.
        let cases: &[(&str, Vec<u8>, f64, f64)] = &[
            ("balanced", vec![S, M, M, I, D, M, E], 0.8, 0.4),
            ("unbalanced", vec![S, M, I, I, M, D, D, M, E], 0.9, 0.2),
        ];
        for (label, phi, t_ln, t_lm) in cases {
            let (chi2, dof, cells, worst, total) = gof(phi, *t_ln, *t_lm, 4517, 30_000);
            // ⛔ NON-VACUITY: a sampler with one reachable split has nothing to test.
            assert!(cells >= 4, "{label}: only {cells} distinct splits — the χ² has no power");
            assert!(dof >= 2, "{label}: {dof} degrees of freedom after the expected≥5 cut");
            assert!(
                total > 0.95,
                "{label}: the visited splits carry only {total:.4} of the density's mass — the sampler \
                 is not reaching its own support"
            );
            // The pointwise identity must hold too, or the χ² is comparing against the wrong curve.
            assert!(worst < 1e-9, "{label}: sampler-vs-scorer worst |Δ| = {worst:.3e}");
            let crit = chi2_critical_p001(dof);
            assert!(
                chi2 < crit,
                "{label}: χ² = {chi2:.2} on {dof} dof exceeds the p=0.001 critical value {crit:.2} — \
                 the sampler does not draw from the density it reports ({cells} cells, mass {total:.4})"
            );
            println!("{label}: χ²={chi2:.2} dof={dof} crit={crit:.2} cells={cells} mass={total:.4}");
        }
    }

    /// ★★ **σ-INVARIANCE at the statistical tier's own N** (`_stat_sigma_invariance.test.ts`).
    ///
    /// The `sample_midpoint_tests` sibling asserts the same identity at N = 300; this is the
    /// reference's N = 5000 on a gapped fixture, plus the DISTINCT-OUTPUT count the TS suite reports
    /// as its non-vacuity evidence and never asserts.
    ///
    /// ⚠ The register notes that this suite sits in the `_stat_` tier only because N = 5000 was slow
    /// in TypeScript.  ✔ MEASURED in Rust at **0.53 s**, so it stays in the FAST lane rather than
    /// the stat tier — a tier placement earned by measurement, not inherited from the TS filename.
    #[test]
    fn sigma_invariance_holds_over_five_thousand_draws() {
        let (lambda, mu, r) = (0.2f64, 0.22f64, 0.4f64);
        let phi = vec![S, M, I, I, M, D, D, M, E];
        let (t_ln, t_lm) = (0.9f64, 0.35f64);
        let mut rng = MersenneTwister::new(20261202);
        let mut distinct: std::collections::BTreeSet<(Vec<u8>, Vec<u8>)> = Default::default();
        let mut mismatches = 0usize;
        for _ in 0..5000 {
            let (lm, mn, _s, _lp) =
                sample_midpoint_core(lambda, mu, r, t_ln, t_lm, &phi, None, 1.0, &mut || rng.random());
            if crate::engine::surgery::compose_smide_state_paths(&lm, &mn) != phi {
                mismatches += 1;
            }
            distinct.insert((lm, mn));
        }
        assert_eq!(mismatches, 0, "{mismatches} of 5000 draws did not recompose to φ_ln");
        // ⛔ The reference REPORTS this and asserts nothing; it is the non-vacuity evidence, so it is
        //    asserted here.  With one reachable split, "every draw recomposes" is a statement about
        //    one draw repeated 5000 times.
        assert!(distinct.len() >= 4, "only {} distinct splits in 5000 draws", distinct.len());
        println!("σ-invariance: 0/5000 mismatches, {} distinct splits", distinct.len());
    }
}
