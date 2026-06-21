// FSA pair-HMM linear-space VITERBI backward-max strip.  The max-plus analogue
// of fsa_pair_fb_backward_strip.wgsl: rolls the row-wise backward Viterbi DP
// from row i1 up to row i_cut over the COLUMN WINDOW [j0..j1], so the path ends
// at (i1, j1, s1) (s1 ∈ {M, D, E}; E only at (Lx, Ly)), and emits the cut row
// R[i_cut] over [j0..j1].  Mirrors `viterbiReverseStripLastRow` in
// ts/fsa/viterbi_linspace.ts (max instead of logsumexp).  Emissions belong to
// the destination cell (standard one-hot convention).
//
// State order S=0, M=1, I=2, D=3, E=4.  Rolling buffer stores M/I/D at buffer
// indices 0/1/2 = state-1.  Single workgroup, single thread.

override LX: u32;       // ancestor length (global rows 0..LX)
override LY: u32;       // descendant length (global columns 0..LY)

const NEG_INF: f32 = -3.402823466e+38f;
const S: u32 = 0u;
const M: u32 = 1u;
const I: u32 = 2u;
const D: u32 = 3u;
const E: u32 = 4u;

struct StripParams {
    i_cut: u32,
    j0:    u32,
    i1:    u32,
    j1:    u32,
    s1:    u32,
}

@group(0) @binding(0) var<uniform>             params:     StripParams;
@group(0) @binding(1) var<storage, read>       log_chi:    array<f32>;   // 5*5 row-major
@group(0) @binding(2) var<storage, read>       log_emit_m: array<f32>;   // Lx*LY row-major
@group(0) @binding(3) var<storage, read>       log_emit_i: array<f32>;   // LY
@group(0) @binding(4) var<storage, read>       log_emit_d: array<f32>;   // Lx
@group(0) @binding(5) var<storage, read_write> rows:       array<f32>;   // 2*Cn*3 rolling
@group(0) @binding(6) var<storage, read_write> out_row:    array<f32>;   // Cn*3 cut row

fn lc(fr: u32, t: u32) -> f32 { return log_chi[fr * 5u + t]; }

// Max backward score of state s at (i, j), reading `cur_slot` (same row, j+1)
// and `next_slot` (row i+1).  Window-relative column index rj = j - j0.
fn calc(i: u32, j: u32, s: u32, j0: u32, i1: u32, j1: u32, s1: u32, cur_slot: u32, next_slot: u32) -> f32 {
    let rj = j - j0;
    var m: f32 = NEG_INF;
    if (i == i1 && j == j1 && s == s1) { m = 0.0; }
    if (s1 == E && i == LX && j == LY) { m = max(m, lc(s, E)); }
    if (i < i1 && j < j1) {
        m = max(m, lc(s, M) + log_emit_m[i * LY + j] + rows[next_slot + (rj + 1u) * 3u + 0u]);
    }
    if (j < j1) {
        m = max(m, lc(s, I) + log_emit_i[j] + rows[cur_slot + (rj + 1u) * 3u + 1u]);
    }
    if (i < i1) {
        m = max(m, lc(s, D) + log_emit_d[i] + rows[next_slot + rj * 3u + 2u]);
    }
    return m;
}

@compute @workgroup_size(1)
fn main() {
    let i_cut = params.i_cut;
    let j0 = params.j0;
    let i1 = params.i1;
    let j1 = params.j1;
    let s1 = params.s1;
    let cn = j1 - j0 + 1u;

    // i from i1 down to i_cut.  (Use i+1 in the loop guard to avoid u32 wrap.)
    var ip1: u32 = i1 + 1u;
    loop {
        if (ip1 <= i_cut) { break; }
        let i = ip1 - 1u;
        let cur  = (i & 1u) * cn * 3u;            // row i (being written)
        let next = (1u - (i & 1u)) * cn * 3u;     // row i+1 (already written)

        for (var rj: u32 = 0u; rj < cn; rj = rj + 1u) {
            rows[cur + rj * 3u + 0u] = NEG_INF;
            rows[cur + rj * 3u + 1u] = NEG_INF;
            rows[cur + rj * 3u + 2u] = NEG_INF;
        }

        // j from j1 down to j0 (so cur[rj+1] = (i, j+1) is already written).
        var jp1: u32 = j1 + 1u;
        loop {
            if (jp1 <= j0) { break; }
            let j = jp1 - 1u;
            let rj = j - j0;
            rows[cur + rj * 3u + 0u] = calc(i, j, M, j0, i1, j1, s1, cur, next);
            rows[cur + rj * 3u + 1u] = calc(i, j, I, j0, i1, j1, s1, cur, next);
            rows[cur + rj * 3u + 2u] = calc(i, j, D, j0, i1, j1, s1, cur, next);
            jp1 = jp1 - 1u;
        }
        ip1 = ip1 - 1u;
    }

    let src = (i_cut & 1u) * cn * 3u;
    for (var rj: u32 = 0u; rj < cn; rj = rj + 1u) {
        out_row[rj * 3u + 0u] = rows[src + rj * 3u + 0u];
        out_row[rj * 3u + 1u] = rows[src + rj * 3u + 1u];
        out_row[rj * 3u + 2u] = rows[src + rj * 3u + 2u];
    }
}
