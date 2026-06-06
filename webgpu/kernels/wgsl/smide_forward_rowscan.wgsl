// SMIDE 5-state Pair-HMM Forward DP, cooperative row-scan (Pattern B
// per doc/plans/webgpu-port.md §2.2), multi-block over columns.
//
// ONE workgroup of 256 threads sweeps ALL rows i ∈ [0, LX] in a SINGLE
// dispatch (one queue.submit).  Inter-row ordering (row i reads row i-1)
// is enforced by an end-of-row workgroupBarrier — replacing the former
// per-row dispatch boundary (which cost one submit per row, ~0.06 ms each
// → tens of ms for protein-length forwards; that overhead dominated DNA).
// Within a row the column sweep is unchanged: 256-column CHUNKS with the
// I-recurrence carry threaded across chunks in shared memory, so Ly is
// unbounded.
//
// Per row i, per chunk:
//   Phase 1.  M and D for cell (i, jg) — both read ONLY row i-1.
//   Phase 2.  u_jl = "non-I contributions to F[i, jg, I]" from the just-
//             written F[i, jg-1, M] and F[i, jg-1, D].  workgroupBarrier.
//   Phase 3.  Hillis-Steele inclusive scan over the chunk's 256 affine
//             elements (u_jl, v) solving F[jg,I] = u_jl ⊕ v ⊗ F[jg-1,I].
//             Compose binop: (U_ab,V_ab) = (logaddexp(u_b,v_b+u_a), v_b+v_a).
//   Phase 4.  Apply the cross-chunk carry: F[i,jg,I] = logaddexp(localU,
//             localV + carryF), where carryF = F[i, c*256-1, I].
//
// The j=0 boundary and the jg>LY padding of the final chunk use the scan
// identity (NEG_INF, 0), so they neither emit dp writes nor perturb the
// carry.
//
// Implements the **odds-ratio emission convention**: insert and delete
// states have no per-cell emission; match cells use a precomputed
// `log_match[i-1, j-1]`; the `logDelTotal + logInsTotal` boundary term is
// added once on the host after the DP completes.

override LX: u32;
override LY: u32;

const NEG_INF: f32 = -3.402823466e+38f;
const CHUNK: u32 = 256u; // columns processed per workgroup pass == workgroup_size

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

struct RowParams { use_mask: u32 }

@group(0) @binding(0) var<uniform> params: RowParams;
@group(0) @binding(1) var<storage, read>       log_trans: array<f32>;  // 5*5
@group(0) @binding(2) var<storage, read>       log_match: array<f32>;  // Lx*Ly
@group(0) @binding(3) var<storage, read_write> dp: array<f32>;         // (Lx+1)*(Ly+1)*3
// #158 envelope mask: one u32 (0/1) per (i, j, k), k = state-1 ∈ {M=0, I=1, D=2},
// built host-side from MakeEnvelope(...).visits().  When params.use_mask==0
// (full envelope) it is a dummy buffer that is never read.
@group(0) @binding(4) var<storage, read>       envmask: array<u32>;    // (Lx+1)*(Ly+1)*3

fn dp_idx(i: u32, j: u32, s: u32) -> u32 {
    return (i * (LY + 1u) + j) * 3u + s;
}

// Envelope membership for emitting state k = state-1 (M=0, I=1, D=2).
// use_mask==0 ⇒ full envelope: every in-bounds cell is visited.
fn visits(i: u32, j: u32, k: u32) -> bool {
    if (params.use_mask == 0u) { return true; }
    return envmask[(i * (LY + 1u) + j) * 3u + k] != 0u;
}

// Shared (u, v) pairs for the Hillis-Steele scan over one chunk; double-
// buffered (ping-pong) to avoid races.  `carry_f` holds F[i, c*256-1, I],
// the I-recurrence carry threaded across chunks.
var<workgroup> u_scan_a: array<f32, 256>;
var<workgroup> v_scan_a: array<f32, 256>;
var<workgroup> u_scan_b: array<f32, 256>;
var<workgroup> v_scan_b: array<f32, 256>;
var<workgroup> carry_f: f32;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u) {
    let jl = lid.x;            // local column within the chunk
    let v_const: f32 = log_trans[2u * 5u + 2u]; // I → I (constant)
    let nchunk = (LY + 1u + CHUNK - 1u) / CHUNK; // uniform; barriers stay uniform

    // Sweep every row in this one workgroup; the row dependency is satisfied
    // by the end-of-row workgroupBarrier (one workgroup ⇒ workgroup-scoped
    // storage ordering suffices).
    var i: u32 = 0u;
    loop {
        if (i > LX) { break; }

        // F[i, -1, I] does not exist; the j=0 boundary is the scan identity.
        if (jl == 0u) { carry_f = NEG_INF; }
        workgroupBarrier();

        var c: u32 = 0u;
        loop {
            if (c >= nchunk) { break; }
            let jg = c * CHUNK + jl; // global column

            // ---- Phase 1: M and D for cell (i, jg) ----
            if (i > 0u && jg > 0u && jg <= LY && visits(i, jg, 0u)) {
                var log_prev_s: f32 = NEG_INF;
                if (i == 1u && jg == 1u) { log_prev_s = log_trans[0u * 5u + 1u]; } // S → M
                let lpm = dp[dp_idx(i - 1u, jg - 1u, 0u)] + log_trans[1u * 5u + 1u]; // M → M
                let lpi = dp[dp_idx(i - 1u, jg - 1u, 1u)] + log_trans[2u * 5u + 1u]; // I → M
                let lpd = dp[dp_idx(i - 1u, jg - 1u, 2u)] + log_trans[3u * 5u + 1u]; // D → M
                let lm = log_match[(i - 1u) * LY + (jg - 1u)];
                dp[dp_idx(i, jg, 0u)] = logaddexp4(log_prev_s, lpm, lpi, lpd) + lm;
            }
            if (i > 0u && jg <= LY && visits(i, jg, 2u)) {
                var log_prev_s: f32 = NEG_INF;
                if (i == 1u && jg == 0u) { log_prev_s = log_trans[0u * 5u + 3u]; } // S → D
                let lpm = dp[dp_idx(i - 1u, jg, 0u)] + log_trans[1u * 5u + 3u]; // M → D
                let lpi = dp[dp_idx(i - 1u, jg, 1u)] + log_trans[2u * 5u + 3u]; // I → D
                let lpd = dp[dp_idx(i - 1u, jg, 2u)] + log_trans[3u * 5u + 3u]; // D → D
                dp[dp_idx(i, jg, 2u)] = logaddexp4(log_prev_s, lpm, lpi, lpd);
            }
            storageBarrier(); // phase-1 dp[i,*,M/D] writes visible to phase-2 dp reads
            workgroupBarrier();

            // ---- Phase 2: u_jl = non-I contributions to F[i, jg, I] ----
            // jg==0 / jg>LY use the (NEG_INF, 0) boundary identity (carry passes
            // through).  Out-of-band I cells (jg∈[1,LY] but !visits) use
            // (NEG_INF, NEG_INF) so the affine I-carry is KILLED across the band
            // gap — a (NEG_INF, 0) identity would wrongly leak I-mass past the
            // band's trailing edge.  Gated cells then scan to NEG_INF (Phase 4).
            var elem_u: f32 = NEG_INF;
            var elem_v: f32 = 0.0;
            if (jg >= 1u && jg <= LY) {
                if (visits(i, jg, 1u)) {
                    var log_prev_s: f32 = NEG_INF;
                    if (i == 0u && jg == 1u) { log_prev_s = log_trans[0u * 5u + 2u]; } // S → I
                    let lpm = dp[dp_idx(i, jg - 1u, 0u)] + log_trans[1u * 5u + 2u]; // M → I
                    let lpd = dp[dp_idx(i, jg - 1u, 2u)] + log_trans[3u * 5u + 2u]; // D → I
                    elem_u = logaddexp3(log_prev_s, lpm, lpd);
                    elem_v = v_const;
                } else {
                    elem_v = NEG_INF;
                }
            }
            u_scan_a[jl] = elem_u;
            v_scan_a[jl] = elem_v;
            workgroupBarrier();

            // ---- Phase 3: Hillis-Steele inclusive scan over the chunk ----
            var stride: u32 = 1u;
            var src_a: bool = true;
            loop {
                if (stride >= CHUNK) { break; }
                if (src_a) {
                    if (jl >= stride) {
                        let u_a = u_scan_a[jl - stride];
                        let v_a = v_scan_a[jl - stride];
                        let u_b = u_scan_a[jl];
                        let v_b = v_scan_a[jl];
                        u_scan_b[jl] = logaddexp(u_b, v_b + u_a);
                        v_scan_b[jl] = v_b + v_a;
                    } else {
                        u_scan_b[jl] = u_scan_a[jl];
                        v_scan_b[jl] = v_scan_a[jl];
                    }
                } else {
                    if (jl >= stride) {
                        let u_a = u_scan_b[jl - stride];
                        let v_a = v_scan_b[jl - stride];
                        let u_b = u_scan_b[jl];
                        let v_b = v_scan_b[jl];
                        u_scan_a[jl] = logaddexp(u_b, v_b + u_a);
                        v_scan_a[jl] = v_b + v_a;
                    } else {
                        u_scan_a[jl] = u_scan_b[jl];
                        v_scan_a[jl] = v_scan_b[jl];
                    }
                }
                workgroupBarrier();
                src_a = !src_a;
                stride = stride * 2u;
            }
            let local_u = select(u_scan_b[jl], u_scan_a[jl], src_a);
            let local_v = select(v_scan_b[jl], v_scan_a[jl], src_a);

            // ---- Phase 4: apply cross-chunk carry; write F[i, jg, I] ----
            let cf = carry_f; // F[i, c*256-1, I]; identical for all threads this chunk
            let f_ij = logaddexp(local_u, local_v + cf);
            if (jg >= 1u && jg <= LY) {
                dp[dp_idx(i, jg, 1u)] = f_ij;
            }
            workgroupBarrier(); // finish all reads of carry_f before updating it
            // Last thread carries F at the chunk's final slot.  For a padded
            // final chunk that slot is identity-propagated, so it equals F at
            // the last real column — exactly the carry the next chunk needs.
            if (jl == CHUNK - 1u) {
                carry_f = logaddexp(local_u, local_v + cf);
            }
            workgroupBarrier(); // carry_f visible to the next chunk
            c = c + 1u;
        }

        storageBarrier(); // dp[i] (M/I/D) fully written & visible to row i+1's reads
        workgroupBarrier();
        i = i + 1u;
    }
}
