// Triad gap-block 2D Forward DP, cooperative kernel (Pattern B variant
// per doc/plans/webgpu-port.md §2.4).
//
// One workgroup per d-row.  Threads in the workgroup are indexed by k
// (state, 0 ≤ k < K_PADDED).  Within the workgroup we iterate s from 0
// to S_MAX sequentially; D-type and I-type and E updates happen
// PARALLEL across k inside each s-step.
//
// Pattern B-lite vs the SMIDE row-scan kernel: SMIDE has a constant
// v = log_trans[I→I] scalar, so the within-row I-recurrence solves as
// a scalar Hillis-Steele scan in O(log L_y) parallel depth.  For the
// triad gap-block, the I-recurrence reads F[d, s-1, ALL_states] —
// composing this via parallel scan would require K×K log-semiring
// matrix-matrix multiplies per step.  K is small (9-11), and most gap
// blocks have s ≲ 16, so the within-row scan stays sequential.  K-way
// parallelism across states is preserved.
//
// Per-cell update at (d, s):
//   D-type k:  F[d, s, k] = logaddexp_{kp} (F[d-1, s, kp] + log_t[kp, k])   for d > 0
//   I-type k:  F[d, s, k] = logaddexp_{kp} (F[d,   s-1, kp] + log_t[kp, k]) for s > 0
//   E-type k:  F[d, s, k] = logaddexp_{kp} (F[d,   s,   kp] + log_t[kp, k])
//
// State-type encoding (matches `wasm_api.rs::triad_gap_block_log_probs`):
//   0 = Start, 1 = End, 2 = D, 3 = I, 4 = M, 5 = N.

override K: u32;
override K_PADDED: u32;   // next pow2 ≥ K, capped at 32 (small)
override S_MAX_PLUS_1: u32;
override D_INIT: u32;     // = 1 if d > 0 (recurrence active), 0 = trivial init

const NEG_INF: f32 = -3.402823466e+38f;
const TYPE_START: u32 = 0u;
const TYPE_END:   u32 = 1u;
const TYPE_D:     u32 = 2u;
const TYPE_I:     u32 = 3u;

fn logaddexp(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}

struct GapParams { d: u32 }

@group(0) @binding(0) var<uniform> params: GapParams;
@group(0) @binding(1) var<storage, read>       log_t: array<f32>;       // K * K
@group(0) @binding(2) var<storage, read>       state_types: array<u32>; // K
@group(0) @binding(3) var<storage, read_write> dp: array<f32>;          // (D_max+1) * S_MAX_PLUS_1 * K

fn dp_idx(d: u32, s: u32, k: u32) -> u32 {
    return (d * S_MAX_PLUS_1 + s) * K + k;
}

@compute @workgroup_size(32)
fn main(@builtin(local_invocation_id) lid: vec3u) {
    let k = lid.x;
    let d = params.d;
    // No early return: workgroupBarrier requires uniform control flow.
    // We gate all per-state work on `k < K` inside the loop.
    let in_range: bool = k < K;
    let t: u32 = select(0u, state_types[min(k, K - 1u)], in_range);

    for (var s: u32 = 0u; s < S_MAX_PLUS_1; s = s + 1u) {
        // Phase 1: D-type update at (d, s, k_D) — read row d-1.
        if (in_range && d > 0u && t == TYPE_D) {
            var acc: f32 = NEG_INF;
            for (var kp: u32 = 0u; kp < K; kp = kp + 1u) {
                let v = dp[dp_idx(d - 1u, s, kp)] + log_t[kp * K + k];
                acc = logaddexp(acc, v);
            }
            dp[dp_idx(d, s, k)] = acc;
        }
        // Phase 2: I-type update at (d, s, k_I) — read same row, s-1.
        if (in_range && s > 0u && t == TYPE_I) {
            var acc: f32 = NEG_INF;
            for (var kp: u32 = 0u; kp < K; kp = kp + 1u) {
                let v = dp[dp_idx(d, s - 1u, kp)] + log_t[kp * K + k];
                acc = logaddexp(acc, v);
            }
            dp[dp_idx(d, s, k)] = acc;
        }
        workgroupBarrier();
        // Phase 3: E (silent collector at same (d, s)) — read all
        // states at (d, s).  Only the End state (typically k = K-1)
        // does this.
        if (in_range && t == TYPE_END) {
            var acc: f32 = NEG_INF;
            for (var kp: u32 = 0u; kp < K; kp = kp + 1u) {
                let v = dp[dp_idx(d, s, kp)] + log_t[kp * K + k];
                acc = logaddexp(acc, v);
            }
            dp[dp_idx(d, s, k)] = acc;
        }
        workgroupBarrier();
    }
}
