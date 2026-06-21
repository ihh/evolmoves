// FSA pair-HMM linear-space VITERBI forward-max strip.  The max-plus analogue
// of fsa_pair_fb_forward_strip.wgsl: rolls the row-wise Viterbi DP from row i0
// to row i_cut over the COLUMN WINDOW [j0..j1], seeded at the single cell
// (i0, j0, s0), and emits the cut row V[i_cut] over [j0..j1] for the host
// Hirschberg orchestrator.  Mirrors `viterbiForwardStripLastRow` in
// ts/fsa/viterbi_linspace.ts exactly (max instead of logsumexp).
//
// STANDARD one-hot TKF92 emissions (M emits log(π_a·P_ab) = log_emit_m[(i-1)·LY
// + (j-1)], I emits log(π_b) = log_emit_i[j-1], D emits log(π_a) =
// log_emit_d[i-1]); same tables as the FB strip, uploaded once per pair.
//
// State order S=0, M=1, I=2, D=3, E=4.  The rolling buffer stores only the
// three "real" states (M, I, D) at buffer indices 0, 1, 2 = state-1.  Single
// workgroup, single thread (correct + simple; a parallel version is a
// follow-on, as for the FB strip).

override LY: u32;       // descendant length (global columns 0..LY)

const NEG_INF: f32 = -3.402823466e+38f;
const S: u32 = 0u;
const M: u32 = 1u;
const I: u32 = 2u;
const D: u32 = 3u;

struct StripParams {
    i0:    u32,
    j0:    u32,
    s0:    u32,
    i_cut: u32,
    j1:    u32,
}

@group(0) @binding(0) var<uniform>             params:     StripParams;
@group(0) @binding(1) var<storage, read>       log_chi:    array<f32>;   // 5*5 row-major
@group(0) @binding(2) var<storage, read>       log_emit_m: array<f32>;   // Lx*LY row-major
@group(0) @binding(3) var<storage, read>       log_emit_i: array<f32>;   // LY
@group(0) @binding(4) var<storage, read>       log_emit_d: array<f32>;   // Lx
@group(0) @binding(5) var<storage, read_write> rows:       array<f32>;   // 2*Cn*3 rolling
@group(0) @binding(6) var<storage, read_write> out_row:    array<f32>;   // Cn*3 cut row

fn lc(fr: u32, t: u32) -> f32 { return log_chi[fr * 5u + t]; }
fn mx4(a: f32, b: f32, c: f32, d: f32) -> f32 { return max(max(a, b), max(c, d)); }

@compute @workgroup_size(1)
fn main() {
    let i0 = params.i0;
    let j0 = params.j0;
    let s0 = params.s0;
    let i_cut = params.i_cut;
    let j1 = params.j1;
    let cn = j1 - j0 + 1u;

    var i: u32 = i0;
    loop {
        if (i > i_cut) { break; }
        let cur  = (i & 1u) * cn * 3u;
        let prev = (1u - (i & 1u)) * cn * 3u;

        // Reset cur window to NEG_INF.
        for (var rj: u32 = 0u; rj < cn; rj = rj + 1u) {
            rows[cur + rj * 3u + 0u] = NEG_INF;
            rows[cur + rj * 3u + 1u] = NEG_INF;
            rows[cur + rj * 3u + 2u] = NEG_INF;
        }

        var j: u32 = j0;
        loop {
            if (j > j1) { break; }
            let rj = j - j0;
            // M: tail (i-1, j-1).
            if (i > i0 && j > j0) {
                let pr = prev + (rj - 1u) * 3u;
                var ps: f32 = NEG_INF;
                if (s0 == S && i == i0 + 1u && j == j0 + 1u) { ps = lc(S, M); }
                let m = mx4(ps, rows[pr + 0u] + lc(M, M), rows[pr + 1u] + lc(I, M), rows[pr + 2u] + lc(D, M));
                rows[cur + rj * 3u + 0u] = m + log_emit_m[(i - 1u) * LY + (j - 1u)];
            }
            // D: tail (i-1, j).
            if (i > i0) {
                let pr = prev + rj * 3u;
                var ps: f32 = NEG_INF;
                if (s0 == S && i == i0 + 1u && j == j0) { ps = lc(S, D); }
                let m = mx4(ps, rows[pr + 0u] + lc(M, D), rows[pr + 1u] + lc(I, D), rows[pr + 2u] + lc(D, D));
                rows[cur + rj * 3u + 2u] = m + log_emit_d[i - 1u];
            }
            // I: tail (i, j-1) (current row, left-to-right).
            if (j > j0) {
                let cr = cur + (rj - 1u) * 3u;
                var ps: f32 = NEG_INF;
                if (s0 == S && i == i0 && j == j0 + 1u) { ps = lc(S, I); }
                let m = mx4(ps, rows[cr + 0u] + lc(M, I), rows[cr + 1u] + lc(I, I), rows[cr + 2u] + lc(D, I));
                rows[cur + rj * 3u + 1u] = m + log_emit_i[j - 1u];
            }
            // Seed the start cell (its emission was counted by the parent strip).
            if (i == i0 && j == j0 && s0 != S) {
                let sb = s0 - 1u;
                if (rows[cur + rj * 3u + sb] < 0.0) { rows[cur + rj * 3u + sb] = 0.0; }
            }
            j = j + 1u;
        }
        i = i + 1u;
    }

    // Copy row i_cut → out_row.
    let src = (i_cut & 1u) * cn * 3u;
    for (var rj: u32 = 0u; rj < cn; rj = rj + 1u) {
        out_row[rj * 3u + 0u] = rows[src + rj * 3u + 0u];
        out_row[rj * 3u + 1u] = rows[src + rj * 3u + 1u];
        out_row[rj * 3u + 2u] = rows[src + rj * 3u + 2u];
    }
}
