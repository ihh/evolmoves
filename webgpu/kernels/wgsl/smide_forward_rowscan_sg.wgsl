// SMIDE 5-state Pair-HMM Forward DP, cooperative row-scan — SUBGROUP variant.
//
// Identical to smide_forward_rowscan.wgsl (Pattern B: one workgroup of 256
// threads sweeps all rows i ∈ [0, LX] in a single dispatch; columns in 256-
// wide chunks; the affine I-recurrence solved by an inclusive scan) EXCEPT the
// per-chunk scan (Phase 3) uses a TWO-LEVEL SUBGROUP scan instead of the
// barrier-synced shared-memory Hillis-Steele:
//   - intra-subgroup inclusive scan via subgroupShuffleUp — register-only,
//     NO workgroupBarriers (lanes in a subgroup advance in lockstep);
//   - one shared-memory step combines per-subgroup totals across the chunk.
// This removes ~log2(256)=8 workgroupBarriers + the ping-pong shared-memory
// traffic per chunk (the bulk of the single-workgroup row-scan's exec time),
// replacing them with ~5 shuffles + 2 barriers.
//
// Requires the 'subgroups' device feature.  The dispatcher uses this kernel
// only when device.features.has('subgroups'); otherwise it falls back to the
// portable barrier kernel (smide_forward_rowscan.wgsl).  Both are validated
// cell-for-cell against the TS reference (run-smide-{parity,envelope-parity,
// scalar-parity,protein-parity}).
//
// Correctness note: the cross-subgroup combine assumes the de-facto linear
// lane↔lid mapping (subgroup index = lid.x / subgroup_size, lane = lid.x %
// subgroup_size).  WGSL does not guarantee this, so it is VALIDATED by the
// exhaustive parity tests, not assumed — if a host mapped subgroups
// non-linearly, parity would fail loudly and the dispatcher's fallback path
// is used instead.

enable subgroups;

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
@group(0) @binding(4) var<storage, read>       envmask: array<u32>;    // (Lx+1)*(Ly+1)*3

fn dp_idx(i: u32, j: u32, s: u32) -> u32 {
    return (i * (LY + 1u) + j) * 3u + s;
}

fn visits(i: u32, j: u32, k: u32) -> bool {
    if (params.use_mask == 0u) { return true; }
    return envmask[(i * (LY + 1u) + j) * 3u + k] != 0u;
}

// Per-subgroup affine totals and exclusive prefixes for the cross-subgroup
// combine.  Sized 256 = worst case (subgroup_size ≥ 1); only the first
// (256/subgroup_size) entries are used.
var<workgroup> sg_tot_u: array<f32, 256>;
var<workgroup> sg_tot_v: array<f32, 256>;
var<workgroup> sg_pre_u: array<f32, 256>;
var<workgroup> sg_pre_v: array<f32, 256>;
var<workgroup> carry_f: f32;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u,
        @builtin(subgroup_size) sg_size: u32,
        @builtin(subgroup_invocation_id) sg_id: u32) {
    let jl = lid.x;            // local column within the chunk
    let v_const: f32 = log_trans[2u * 5u + 2u]; // I → I (constant)
    let nchunk = (LY + 1u + CHUNK - 1u) / CHUNK; // uniform; barriers stay uniform
    let sg_index = jl / sg_size;                 // subgroup index within the chunk
    let n_sub = (CHUNK + sg_size - 1u) / sg_size; // number of subgroups in the chunk

    var i: u32 = 0u;
    loop {
        if (i > LX) { break; }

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

            // ---- Phase 2: affine element (u, v) for F[i, jg, I] ----
            // jg==0 / jg>LY use the (NEG_INF, 0) scan identity; out-of-band I
            // cells use (NEG_INF, NEG_INF) so the I-carry is killed across the
            // band gap (a (NEG_INF, 0) identity would leak I-mass past the band).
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

            // ---- Phase 3: two-level subgroup inclusive scan ----
            // Affine compose in the (logaddexp, +) semiring; combining a LEFT
            // accumulator `a` into the CURRENT `b` gives
            //   (logaddexp(b.u, b.v + a.u), b.v + a.v).
            // Identity = (NEG_INF, 0).

            // (3a) Intra-subgroup inclusive scan — no barriers (lockstep lanes).
            var u: f32 = elem_u;
            var v: f32 = elem_v;
            {
                var d: u32 = 1u;
                loop {
                    if (d >= sg_size) { break; }
                    let pu = subgroupShuffleUp(u, d);
                    let pv = subgroupShuffleUp(v, d);
                    if (sg_id >= d) {
                        u = logaddexp(u, v + pu);
                        v = v + pv;
                    }
                    d = d * 2u;
                }
            }
            // Now (u, v) is the inclusive scan within this subgroup [sg_start..jl].

            // (3b) Publish per-subgroup totals (last lane of each subgroup).
            if (sg_id == sg_size - 1u) {
                sg_tot_u[sg_index] = u;
                sg_tot_v[sg_index] = v;
            }
            workgroupBarrier();

            // (3c) Thread 0 exclusive-scans the n_sub subgroup totals.
            if (jl == 0u) {
                var au: f32 = NEG_INF; // identity
                var av: f32 = 0.0;
                var s: u32 = 0u;
                loop {
                    if (s >= n_sub) { break; }
                    let tu = sg_tot_u[s];
                    let tv = sg_tot_v[s];
                    sg_pre_u[s] = au; // exclusive prefix for subgroup s
                    sg_pre_v[s] = av;
                    au = logaddexp(tu, tv + au);
                    av = tv + av;
                    s = s + 1u;
                }
            }
            workgroupBarrier();

            // (3d) Apply this subgroup's exclusive prefix to the intra-scan.
            let pre_u = sg_pre_u[sg_index];
            let pre_v = sg_pre_v[sg_index];
            let local_u = logaddexp(u, v + pre_u);
            let local_v = v + pre_v;

            // ---- Phase 4: apply cross-chunk carry; write F[i, jg, I] ----
            let cf = carry_f; // F[i, c*256-1, I]; identical for all threads this chunk
            let f_ij = logaddexp(local_u, local_v + cf);
            if (jg >= 1u && jg <= LY) {
                dp[dp_idx(i, jg, 1u)] = f_ij;
            }
            workgroupBarrier(); // finish all reads of carry_f before updating it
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
