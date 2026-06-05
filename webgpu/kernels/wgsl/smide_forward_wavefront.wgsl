// SMIDE 5-state Pair-HMM Forward DP, anti-diagonal wavefront (Pattern A
// per doc/plans/webgpu-port.md §2.2).
//
// Adapted from ~/machineboss/js/webgpu/shaders/wavefront-forward.wgsl,
// specialised to SMIDE's fixed 5-state structure (S=0, M=1, I=2, D=3,
// E=4).  Implements the **odds-ratio emission convention** documented
// in ts/smide.ts:300-360 and in the Rust port at rust/src/smide.rs:
//
//   - Insert and delete states have NO per-cell emission (those
//     factors are added once as `log_del_total + log_ins_total` after
//     the DP completes).
//   - Match cells use `log_match[i-1, j-1] = log Σ_k x_odds[i-1, k] +
//     y[j-1, k]`, where `x_odds` is precomputed on the host.
//   - The E-state at (Lx, Ly) is computed on the host after the
//     wavefront completes.
//
// Dispatch protocol:
//   1. Host clears `dp` to NEG_INF (separate dispatch or memset).
//   2. Set `dp[0, 0, *] = ...` initial cell (S state, all zero).
//   3. For each diagonal d ∈ [1, Lx + Ly], dispatch with `params.d = d`
//      and `ceil(min(Lx, Ly) + 1)` threads.
//   4. After the loop, read `dp[Lx, Ly, *]` and combine with the
//      `M→E`, `I→E`, `D→E` log-transitions on the host.

override LX: u32;
override LY: u32;

const NEG_INF: f32 = -3.402823466e+38f;

fn logaddexp(a: f32, b: f32) -> f32 {
  if (a <= NEG_INF) { return b; }
  if (b <= NEG_INF) { return a; }
  let m = max(a, b);
  return m + log(exp(a - m) + exp(b - m));
}

fn logaddexp4(a: f32, b: f32, c: f32, d: f32) -> f32 {
  return logaddexp(logaddexp(a, b), logaddexp(c, d));
}

struct DiagParams {
    d: u32,
}

@group(0) @binding(0) var<uniform> diag_params: DiagParams;
@group(0) @binding(1) var<storage, read>       log_trans: array<f32>; // 5*5
@group(0) @binding(2) var<storage, read>       log_match: array<f32>; // Lx*Ly
@group(0) @binding(3) var<storage, read_write> dp: array<f32>;        // (Lx+1)*(Ly+1)*3

fn dp_idx(i: u32, j: u32, s: u32) -> u32 {
    return (i * (LY + 1u) + j) * 3u + s;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let d = diag_params.d;

    // (i, j) on diagonal d.  i ∈ [max(0, d - Ly), min(Lx, d)].
    let i_min = select(0u, d - LY, d > LY);
    let i = i_min + gid.x;
    let j = d - i;
    if (i > LX || j > LY) { return; }
    if (i == 0u && j == 0u) { return; }

    // Match cell: depends on (i-1, j-1) and log_match[i-1, j-1].
    if (i > 0u && j > 0u) {
        var log_prev_s: f32 = NEG_INF;
        if (i == 1u && j == 1u) {
            log_prev_s = log_trans[0u * 5u + 1u]; // S → M
        }
        let log_prev_m = dp[dp_idx(i - 1u, j - 1u, 0u)] + log_trans[1u * 5u + 1u]; // M → M
        let log_prev_i = dp[dp_idx(i - 1u, j - 1u, 1u)] + log_trans[2u * 5u + 1u]; // I → M
        let log_prev_d = dp[dp_idx(i - 1u, j - 1u, 2u)] + log_trans[3u * 5u + 1u]; // D → M
        let lm = log_match[(i - 1u) * LY + (j - 1u)];
        dp[dp_idx(i, j, 0u)] = logaddexp4(log_prev_s, log_prev_m, log_prev_i, log_prev_d) + lm;
    }

    // Insert cell: depends on (i, j-1).  No per-cell emission.
    if (j > 0u) {
        var log_prev_s: f32 = NEG_INF;
        if (i == 0u && j == 1u) {
            log_prev_s = log_trans[0u * 5u + 2u]; // S → I
        }
        let log_prev_m = dp[dp_idx(i, j - 1u, 0u)] + log_trans[1u * 5u + 2u]; // M → I
        let log_prev_i = dp[dp_idx(i, j - 1u, 1u)] + log_trans[2u * 5u + 2u]; // I → I
        let log_prev_d = dp[dp_idx(i, j - 1u, 2u)] + log_trans[3u * 5u + 2u]; // D → I
        dp[dp_idx(i, j, 1u)] = logaddexp4(log_prev_s, log_prev_m, log_prev_i, log_prev_d);
    }

    // Delete cell: depends on (i-1, j).  No per-cell emission.
    if (i > 0u) {
        var log_prev_s: f32 = NEG_INF;
        if (i == 1u && j == 0u) {
            log_prev_s = log_trans[0u * 5u + 3u]; // S → D
        }
        let log_prev_m = dp[dp_idx(i - 1u, j, 0u)] + log_trans[1u * 5u + 3u]; // M → D
        let log_prev_i = dp[dp_idx(i - 1u, j, 1u)] + log_trans[2u * 5u + 3u]; // I → D
        let log_prev_d = dp[dp_idx(i - 1u, j, 2u)] + log_trans[3u * 5u + 3u]; // D → D
        dp[dp_idx(i, j, 2u)] = logaddexp4(log_prev_s, log_prev_m, log_prev_i, log_prev_d);
    }
}
