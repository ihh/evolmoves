// FSA pair-HMM linear-space BACKWARD strip (#16).  Rolls the row-wise
// Backward DP of the TKF92 joint pair HMM from row i1 down to row i0 in
// O(LY) rolling storage and emits the (LY+1)·5 row B[i0] for the host
// D&C orchestrator.
//
// Standard probability convention, matching the Forward strip and the
// CPU reference (ts/fsa/pair_fb.ts, rust/src/fsa/pair_fb.rs):
//   M emission contribution at (i, j): log_emit_m[i*LY + j]   for i<Lx, j<Ly
//   I emission contribution at (i, j): log_emit_i[j]          for j<Ly
//   D emission contribution at (i, j): log_emit_d[i]          for i<Lx
//
// Boundary: the host uploads B[i1] (full 5-vector per j).  At the
// top-level call, B[Lx] is built by buildBoundaryB_atLastRow: B[Lx][Ly][E]=0,
// B[Lx][Ly][s≠E]=log_chi[s][E], propagated right-to-left through the
// within-row I-stays.  Inside the strip we don't need any special-case
// logic — only s→M, s→I, s→D inter-row reads.
//
// Single-workgroup, single-thread sequential implementation, mirroring
// stripBackward in the CPU reference.

override LY: u32;       // descendant length (columns 0..LY)
override LX: u32;       // ancestor length (rows 0..LX)
override A:  u32;       // alphabet size (unused here; kept for symmetry)

const NEG_INF: f32 = -3.402823466e+38f;
const S: u32 = 0u;
const M: u32 = 1u;
const I: u32 = 2u;
const D: u32 = 3u;
const E: u32 = 4u;

struct StripParams {
    i0: u32,
    i1: u32,
}

@group(0) @binding(0) var<uniform>             params:      StripParams;
@group(0) @binding(1) var<storage, read>       log_chi:     array<f32>;   // 5*5 row-major
@group(0) @binding(2) var<storage, read>       log_emit_m:  array<f32>;   // Lx*LY row-major
@group(0) @binding(3) var<storage, read>       log_emit_i:  array<f32>;   // LY
@group(0) @binding(4) var<storage, read>       log_emit_d:  array<f32>;   // Lx
@group(0) @binding(5) var<storage, read>       b_i1:        array<f32>;   // (LY+1)*5 boundary
@group(0) @binding(6) var<storage, read_write> rows:        array<f32>;   // 2*(LY+1)*5 rolling
@group(0) @binding(7) var<storage, read_write> out_row:     array<f32>;   // (LY+1)*5 cut row

fn logaddexp(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}

fn lc(fr: u32, t: u32) -> f32 { return log_chi[fr * 5u + t]; }
fn slot(i: u32) -> u32 { return (i & 1u) * (LY + 1u) * 5u; }
fn idx(slt: u32, j: u32, s: u32) -> u32 { return slt + j * 5u + s; }

@compute @workgroup_size(1)
fn main() {
    let i0 = params.i0;
    let i1 = params.i1;

    // Seed slot(i1) from b_i1.
    {
        let slt = slot(i1);
        var j: u32 = 0u;
        loop {
            if (j > LY) { break; }
            for (var s: u32 = 0u; s < 5u; s = s + 1u) {
                rows[idx(slt, j, s)] = b_i1[j * 5u + s];
            }
            j = j + 1u;
        }
    }

    // Decrease i from i1-1 down to i0.
    if (i1 > i0) {
        var i: u32 = i1 - 1u;
        loop {
            let cur = slot(i);
            let nxt = slot(i + 1u);
            let e_d_i = log_emit_d[i];

            // Reset cur row.
            {
                var j: u32 = 0u;
                loop {
                    if (j > LY) { break; }
                    for (var s: u32 = 0u; s < 5u; s = s + 1u) {
                        rows[idx(cur, j, s)] = NEG_INF;
                    }
                    j = j + 1u;
                }
            }

            // Sweep j right-to-left so cur[j+1][I] is available when we
            // compute cur[j][s] (the within-row I-stay contribution).
            var j_plus_1: u32 = LY + 1u;
            loop {
                if (j_plus_1 == 0u) { break; }
                let j = j_plus_1 - 1u;
                for (var s: u32 = 0u; s < 5u; s = s + 1u) {
                    var acc: f32 = NEG_INF;
                    // s → M: (i, j) → (i+1, j+1)
                    if (i + 1u <= LX && j + 1u <= LY) {
                        let v = lc(s, M) + log_emit_m[i * LY + j] + rows[idx(nxt, j + 1u, M)];
                        acc = logaddexp(acc, v);
                    }
                    // s → I: (i, j) → (i, j+1)
                    if (j + 1u <= LY) {
                        let v = lc(s, I) + log_emit_i[j] + rows[idx(cur, j + 1u, I)];
                        acc = logaddexp(acc, v);
                    }
                    // s → D: (i, j) → (i+1, j)
                    if (i + 1u <= LX) {
                        let v = lc(s, D) + e_d_i + rows[idx(nxt, j, D)];
                        acc = logaddexp(acc, v);
                    }
                    // s → E only at (Lx, Ly); never inside a strip with i < i1 <= Lx.
                    rows[idx(cur, j, s)] = acc;
                }
                j_plus_1 = j_plus_1 - 1u;
            }

            if (i == i0) { break; }
            i = i - 1u;
        }
    }

    // Copy slot(i0) to out_row.
    let src = slot(i0);
    var j: u32 = 0u;
    loop {
        if (j > LY) { break; }
        for (var s: u32 = 0u; s < 5u; s = s + 1u) {
            out_row[j * 5u + s] = rows[idx(src, j, s)];
        }
        j = j + 1u;
    }
}
