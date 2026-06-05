// Triad gap-block 2D Forward — anti-diagonal wavefront (Pattern A
// per doc/plans/webgpu-port.md §2.4).
//
// Same DP shape as `smide_forward_wavefront.wgsl` but specialised to:
//   - smaller state set (N ∈ {9, 11} for EvolMoves's anchor sets),
//   - dummy alphabet (no PSWM lookups, no per-cell match emission),
//   - no M-type emitter (MM is always an anchor under the algorithms
//     in mcmc.ts, so the per-cell update has only D-from-(d-1, s) and
//     I-from-(d, s-1) plus an E^gap collector at the same (d, s)).
//
// State convention (host responsibility):
//   - state 0 = S^gap (initial mass log_f[0, 0, 0] = 0).
//   - state N-1 = E^gap (silent collector at every (d, s) cell).
//   - states 1..N-2 are gap states; their per-state type is passed
//     via the `state_type_code` buffer (0 = Start, 1 = End, 2 = D,
//     3 = I, 4 = M, 5 = N; M and N silently no-op).
//
// Dispatch protocol:
//   1. Host fills `dp` with NEG_INF and sets `dp[0, 0, 0] = 0`.
//   2. For each anti-diagonal `e = d + s ∈ [0, d_max + s_max]`, dispatch
//      with `params.e = e` and `ceil(min(d_max, s_max) + 1)` threads.
//   3. Read `dp[d, s, N-1]` for any `(d, s)` query.
//
// f32 precision; pair with the f64 Rust+WASM path for DB-sensitive
// proposal sites (see webgpu-port.md §5).

override N: u32;        // number of states
override D_MAX: u32;
override S_MAX: u32;

const NEG_INF: f32 = -3.402823466e+38f;

fn logaddexp(a: f32, b: f32) -> f32 {
  if (a <= NEG_INF) { return b; }
  if (b <= NEG_INF) { return a; }
  let m = max(a, b);
  return m + log(exp(a - m) + exp(b - m));
}

struct DiagParams {
    e: u32,
}

@group(0) @binding(0) var<uniform> diag_params: DiagParams;
@group(0) @binding(1) var<storage, read>       log_t: array<f32>;            // N*N
@group(0) @binding(2) var<storage, read>       state_type_code: array<u32>;  // N
@group(0) @binding(3) var<storage, read_write> dp: array<f32>;               // (D_MAX+1)*(S_MAX+1)*N

fn idx(d: u32, s: u32, k: u32) -> u32 {
    return (d * (S_MAX + 1u) + s) * N + k;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let e = diag_params.e;
    let d_min = select(0u, e - S_MAX, e > S_MAX);
    let d = d_min + gid.x;
    let s = e - d;
    if (d > D_MAX || s > S_MAX) { return; }

    let e_state = N - 1u;

    // D-type states: from (d-1, s).
    if (d > 0u) {
        for (var k = 1u; k < N - 1u; k = k + 1u) {
            if (state_type_code[k] != 2u) { continue; } // 2 = D
            var acc: f32 = NEG_INF;
            for (var kp = 0u; kp < N; kp = kp + 1u) {
                acc = logaddexp(acc, dp[idx(d - 1u, s, kp)] + log_t[kp * N + k]);
            }
            dp[idx(d, s, k)] = acc;
        }
    }
    // I-type states: from (d, s-1).
    if (s > 0u) {
        for (var k = 1u; k < N - 1u; k = k + 1u) {
            if (state_type_code[k] != 3u) { continue; } // 3 = I
            var acc: f32 = NEG_INF;
            for (var kp = 0u; kp < N; kp = kp + 1u) {
                acc = logaddexp(acc, dp[idx(d, s - 1u, kp)] + log_t[kp * N + k]);
            }
            dp[idx(d, s, k)] = acc;
        }
    }
    // E^gap: silent collector at same (d, s).
    var e_acc: f32 = NEG_INF;
    for (var kp = 0u; kp < N; kp = kp + 1u) {
        e_acc = logaddexp(e_acc, dp[idx(d, s, kp)] + log_t[kp * N + e_state]);
    }
    dp[idx(d, s, e_state)] = e_acc;
}
