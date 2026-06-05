// SMIDE 5-state Pair-HMM Forward DP, cooperative row-scan (Pattern B
// per doc/plans/webgpu-port.md §2.2).
//
// One workgroup per row i ∈ [1, LX].  Threads in the workgroup are
// indexed by j ∈ [0, LY_PADDED).  The kernel runs in three phases:
//
//   Phase 1.  Parallel across j: compute F[i, j, M] (diagonal-from-i-1
//             read) and F[i, j, D] (column-from-i-1 read).  Both read
//             ONLY row i-1.
//   Phase 2.  Parallel across j: compute u_j = "non-I contributions to
//             F[i, j, I]" using the just-written F[i, j-1, M] and
//             F[i, j-1, D].  workgroupBarrier between phases 1 and 2.
//   Phase 3.  Hillis-Steele scan in shared (u, v)-pair memory to solve
//             the affine I-recurrence
//                 F[i, j, I] = u_j ⊕ v ⊗ F[i, j-1, I]
//             where v = log_trans[I→I] is constant.  Compose binop:
//                 (U_ab, V_ab) = (logaddexp(u_b, v_b + u_a), v_b + v_a)
//             O(log₂ LY_PADDED) parallel passes.
//   Phase 4.  Parallel across j: write F[i, j, I] = U_j.
//
// The host dispatches this kernel LX times (one per row), with
// `workgroup_size = LY_PADDED` (capped at maxComputeInvocationsPerWorkgroup,
// typically 256).  Inter-row ordering is enforced by the dispatch
// boundary.
//
// Implements the **odds-ratio emission convention**: insert and delete
// states have no per-cell emission; match cells use a precomputed
// `log_match[i-1, j-1]`; the `logDelTotal + logInsTotal` boundary term
// is added once on the host after the DP completes.

override LX: u32;
override LY: u32;
override LY_PADDED: u32; // next power of 2 ≥ LY + 1; capped at 256 (single-workgroup scan, see #161 follow-up for Ly > 255)

const NEG_INF: f32 = -3.402823466e+38f;

fn logaddexp(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}

fn logaddexp3(a: f32, b: f32, c: f32) -> f32 {
    return logaddexp(logaddexp(a, b), c);
}

fn logaddexp4(a: f32, b: f32, c: f32, d: f32) -> f32 {
    return logaddexp(logaddexp(a, b), logaddexp(c, d));
}

struct RowParams { i: u32 }

@group(0) @binding(0) var<uniform> params: RowParams;
@group(0) @binding(1) var<storage, read>       log_trans: array<f32>;  // 5*5
@group(0) @binding(2) var<storage, read>       log_match: array<f32>;  // Lx*Ly
@group(0) @binding(3) var<storage, read_write> dp: array<f32>;         // (Lx+1)*(Ly+1)*3

fn dp_idx(i: u32, j: u32, s: u32) -> u32 {
    return (i * (LY + 1u) + j) * 3u + s;
}

// Shared (u_j, v_j) pairs for the Hillis-Steele scan.  After the scan,
// `u_scan[j]` = F[i, j, I].  Buffers are double-array for ping-pong to
// avoid races during the scan.  Single-workgroup-bound: LY_PADDED ≤
// 256.  Larger Ly requires multi-workgroup scan (deferred — see #161).
var<workgroup> u_scan_a: array<f32, 256>;
var<workgroup> v_scan_a: array<f32, 256>;
var<workgroup> u_scan_b: array<f32, 256>;
var<workgroup> v_scan_b: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u) {
    let j = lid.x;
    let i = params.i;
    if (i > LX) { return; }

    // ---- Phase 1: M and D for cell (i, j) ----
    //
    // Both require i >= 1 (they read row i-1).  Row 0 only has its
    // I states populated, via Phase 2 below.

    // M cell at (i, j), for j ∈ [1, LY], i >= 1.
    if (i > 0u && j > 0u && j <= LY) {
        var log_prev_s: f32 = NEG_INF;
        if (i == 1u && j == 1u) {
            log_prev_s = log_trans[0u * 5u + 1u]; // S → M
        }
        let lpm = dp[dp_idx(i - 1u, j - 1u, 0u)] + log_trans[1u * 5u + 1u]; // M → M
        let lpi = dp[dp_idx(i - 1u, j - 1u, 1u)] + log_trans[2u * 5u + 1u]; // I → M
        let lpd = dp[dp_idx(i - 1u, j - 1u, 2u)] + log_trans[3u * 5u + 1u]; // D → M
        let lm = log_match[(i - 1u) * LY + (j - 1u)];
        dp[dp_idx(i, j, 0u)] = logaddexp4(log_prev_s, lpm, lpi, lpd) + lm;
    }

    // D cell at (i, j), for j ∈ [0, LY], i >= 1.
    if (i > 0u && j <= LY) {
        var log_prev_s: f32 = NEG_INF;
        if (i == 1u && j == 0u) {
            log_prev_s = log_trans[0u * 5u + 3u]; // S → D
        }
        let lpm = dp[dp_idx(i - 1u, j, 0u)] + log_trans[1u * 5u + 3u]; // M → D
        let lpi = dp[dp_idx(i - 1u, j, 1u)] + log_trans[2u * 5u + 3u]; // I → D
        let lpd = dp[dp_idx(i - 1u, j, 2u)] + log_trans[3u * 5u + 3u]; // D → D
        dp[dp_idx(i, j, 2u)] = logaddexp4(log_prev_s, lpm, lpi, lpd);
    }

    workgroupBarrier(); // wait for all phase-1 writes to dp[i, *, M/D]

    // ---- Phase 2: u_j = non-I contributions to F[i, j, I] ----
    //
    // F[i, j, I] = ⊕( F[i, j-1, M] + log_trans[M→I],
    //               F[i, j-1, I] + log_trans[I→I],
    //               F[i, j-1, D] + log_trans[D→I],
    //               (S contribution if i == 0 && j == 1) )
    //
    // Split as: u_j = non-I terms, v = log_trans[I→I] (constant).

    var u_j: f32 = NEG_INF;
    if (j > 0u && j <= LY) {
        var log_prev_s: f32 = NEG_INF;
        if (i == 0u && j == 1u) {
            log_prev_s = log_trans[0u * 5u + 2u]; // S → I
        }
        let lpm = dp[dp_idx(i, j - 1u, 0u)] + log_trans[1u * 5u + 2u]; // M → I
        let lpd = dp[dp_idx(i, j - 1u, 2u)] + log_trans[3u * 5u + 2u]; // D → I
        u_j = logaddexp3(log_prev_s, lpm, lpd);
    }
    let v: f32 = log_trans[2u * 5u + 2u]; // I → I (constant per row)

    // Initialise scan: (u_buf[j], v_buf[j]) = (u_j, v).
    // The "compose with previous F[i, j-1, I]" needs the j-1 element
    // EXISTENT in the scan; since F[i, 0, I] = NEG_INF, we initialise
    // u_scan[0] = NEG_INF, v_scan[0] = 0 so that compose(prev_NEG_INF,
    // (u_j, v)) = ((u_j, v).U = logaddexp(u_j, v + NEG_INF) = u_j,
    // (u_j, v).V = v).  Identity.
    if (j == 0u) {
        u_scan_a[0u] = NEG_INF;
        v_scan_a[0u] = 0.0;
    } else if (j < LY_PADDED) {
        u_scan_a[j] = u_j;
        v_scan_a[j] = v;
    }

    workgroupBarrier();

    // ---- Phase 3: Hillis-Steele scan ----
    //
    // After pass k with stride s = 2^k, scan[j] = compose(scan[j-s],
    // scan[j]).  Double-buffered to avoid races.  We ping-pong between
    // (u_scan_a, v_scan_a) and (u_scan_b, v_scan_b).

    var stride: u32 = 1u;
    var src_a: bool = true; // if true: read A, write B; else swap
    loop {
        if (stride >= LY_PADDED) { break; }
        if (src_a) {
            if (j >= stride && j < LY_PADDED) {
                let u_a = u_scan_a[j - stride];
                let v_a = v_scan_a[j - stride];
                let u_b = u_scan_a[j];
                let v_b = v_scan_a[j];
                u_scan_b[j] = logaddexp(u_b, v_b + u_a);
                v_scan_b[j] = v_b + v_a;
            } else if (j < LY_PADDED) {
                u_scan_b[j] = u_scan_a[j];
                v_scan_b[j] = v_scan_a[j];
            }
        } else {
            if (j >= stride && j < LY_PADDED) {
                let u_a = u_scan_b[j - stride];
                let v_a = v_scan_b[j - stride];
                let u_b = u_scan_b[j];
                let v_b = v_scan_b[j];
                u_scan_a[j] = logaddexp(u_b, v_b + u_a);
                v_scan_a[j] = v_b + v_a;
            } else if (j < LY_PADDED) {
                u_scan_a[j] = u_scan_b[j];
                v_scan_a[j] = v_scan_b[j];
            }
        }
        workgroupBarrier();
        src_a = !src_a;
        stride = stride * 2u;
    }

    // ---- Phase 4: write F[i, j, I] = U_j ----
    if (j > 0u && j <= LY) {
        let u_final = select(u_scan_b[j], u_scan_a[j], src_a);
        dp[dp_idx(i, j, 1u)] = u_final;
    }
}
