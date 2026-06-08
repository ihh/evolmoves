// FSA pair-HMM linear-space FORWARD strip (#16).  Rolls the row-wise
// Forward DP of the TKF92 joint pair HMM from row i0 to row i1 in O(LY)
// rolling storage and emits the (LY+1)·5 row F[i1] for the host D&C
// orchestrator to feed into the next strip or the base case.
//
// Convention is STANDARD probability (matching ts/fsa/pair_fb.ts and
// rust/src/fsa/pair_fb.rs), NOT the odds-ratio used by the SMIDE strips:
//   M at (i, j) emits log(π_a · P_ab) = `log_emit_m[(i-1)·LY + (j-1)]`
//   I at (i, j) emits log(π_b)        = `log_emit_i[j-1]`
//   D at (i, j) emits log(π_a)        = `log_emit_d[i-1]`
// All three tables are precomputed by the host and uploaded once per pair.
//
// State order matches the CPU reference: S=0, M=1, I=2, D=3, E=4.  S and E
// are explicit so the boundary row F[i0] uploaded by the host carries the
// full 5-vector; the strip itself produces M/I/D mass.
//
// Single-workgroup, single-thread sequential implementation.  Correct,
// straightforward; a 256-thread parallel version (Hillis-Steele scan for
// the I-affine within-row recurrence) is a follow-on optimization.

override LY: u32;       // descendant length (columns 0..LY)
override A:  u32;       // alphabet size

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
@group(0) @binding(5) var<storage, read>       f_i0:        array<f32>;   // (LY+1)*5 boundary
@group(0) @binding(6) var<storage, read_write> rows:        array<f32>;   // 2*(LY+1)*5 rolling
@group(0) @binding(7) var<storage, read_write> out_row:     array<f32>;   // (LY+1)*5 cut row

fn logaddexp(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}
fn lse5(a: f32, b: f32, c: f32, d: f32, e: f32) -> f32 {
    return logaddexp(logaddexp(logaddexp(a, b), logaddexp(c, d)), e);
}

fn lc(fr: u32, t: u32) -> f32 { return log_chi[fr * 5u + t]; }
fn slot(i: u32) -> u32 { return (i & 1u) * (LY + 1u) * 5u; }
fn idx(slt: u32, j: u32, s: u32) -> u32 { return slt + j * 5u + s; }

@compute @workgroup_size(1)
fn main() {
    let i0 = params.i0;
    let i1 = params.i1;

    // Seed slot(i0) from f_i0 (the host-supplied boundary, full 5-state row).
    {
        let slt = slot(i0);
        var j: u32 = 0u;
        loop {
            if (j > LY) { break; }
            for (var s: u32 = 0u; s < 5u; s = s + 1u) {
                rows[idx(slt, j, s)] = f_i0[j * 5u + s];
            }
            j = j + 1u;
        }
    }

    // Advance row by row.
    var i: u32 = i0 + 1u;
    loop {
        if (i > i1) { break; }
        let cur = slot(i);
        let prev = slot(i - 1u);
        let e_d_i = log_emit_d[i - 1u];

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

        // Forward pass left-to-right within the row.  M, D from prev; I from cur (just-set).
        var j: u32 = 0u;
        loop {
            if (j > LY) { break; }
            // M: tail prev[j-1]
            if (j >= 1u) {
                let pj = (j - 1u);
                let acc = lse5(
                    rows[idx(prev, pj, 0u)] + lc(0u, M),
                    rows[idx(prev, pj, 1u)] + lc(1u, M),
                    rows[idx(prev, pj, 2u)] + lc(2u, M),
                    rows[idx(prev, pj, 3u)] + lc(3u, M),
                    rows[idx(prev, pj, 4u)] + lc(4u, M),
                );
                rows[idx(cur, j, M)] = acc + log_emit_m[(i - 1u) * LY + (j - 1u)];
            }
            // D: tail prev[j]
            {
                let acc = lse5(
                    rows[idx(prev, j, 0u)] + lc(0u, D),
                    rows[idx(prev, j, 1u)] + lc(1u, D),
                    rows[idx(prev, j, 2u)] + lc(2u, D),
                    rows[idx(prev, j, 3u)] + lc(3u, D),
                    rows[idx(prev, j, 4u)] + lc(4u, D),
                );
                rows[idx(cur, j, D)] = acc + e_d_i;
            }
            // I: tail cur[j-1] (must be left-to-right so cur[j-1] is set).
            if (j >= 1u) {
                let pj = (j - 1u);
                let acc = lse5(
                    rows[idx(cur, pj, 0u)] + lc(0u, I),
                    rows[idx(cur, pj, 1u)] + lc(1u, I),
                    rows[idx(cur, pj, 2u)] + lc(2u, I),
                    rows[idx(cur, pj, 3u)] + lc(3u, I),
                    rows[idx(cur, pj, 4u)] + lc(4u, I),
                );
                rows[idx(cur, j, I)] = acc + log_emit_i[j - 1u];
            }
            j = j + 1u;
        }
        i = i + 1u;
    }

    // Copy slot(i1) into out_row.
    let src = slot(i1);
    var j: u32 = 0u;
    loop {
        if (j > LY) { break; }
        for (var s: u32 = 0u; s < 5u; s = s + 1u) {
            out_row[j * 5u + s] = rows[idx(src, j, s)];
        }
        j = j + 1u;
    }
}
