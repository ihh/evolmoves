// SMIDE linear-space REVERSE (backward) strip (#172): the cut-row of the
// backward DP over a subrectangle [iCut,i1]×[j0,j1], ending in state s1 at
// (i1,j1) (s1 ∈ {M,D,E}; E only at the global end (Lx,Ly)).  GPU analogue of
// ts/smide.ts `smideReverseStripLastRow` — the reverse companion of
// smide_forward_strip.wgsl for the linear-space stochastic traceback.
//
// Rolls two rows in workgroup memory; single workgroup, 256 threads (LY ≤ 255).
// Iterates rows i1 DOWN to iCut, columns j1 DOWN to j0.  Per the recurrence,
// R(i,j,s) for ALL s reads cur[j+1][I] (same row, higher column), so each row
// computes R(i,·,I) FIRST via a REVERSE affine scan, then R(i,·,M/D) from it.
//
//   R(i,j,s) = ⊕ {  0                              if (i,j,s)=(i1,j1,s1)   [seed]
//                   lt[s][E]                       if s1=E ∧ (i,j)=(Lx,Ly) [end]
//                   lt[s][M] + lm(i,j) + R(i+1,j+1,M)   if i<i1 ∧ j<j1
//                   lt[s][I] + R(i,j+1,I)               if j<j1
//                   lt[s][D] + R(i+1,j,D)               if i<i1 }
//   lm(i,j) = log_match[i*LMATCH_LY + j]  (odds-ratio M emission of the
//             M-step out of (i,j) into (i+1,j+1)).

override LY: u32;        // ≤ 255
override LMATCH_LY: u32; // stride of log_match rows (= original Ly)

const NEG_INF: f32 = -3.402823466e+38f;
// s1 codes: M=1, D=3, E=4.

struct StripParams {
    icut: u32,
    i1: u32,
    j0: u32,
    j1: u32,
    s1: u32,
    lx: u32,  // global Lx (for the E end-term)
    ly: u32,  // global Ly
}

@group(0) @binding(0) var<uniform>             params:    StripParams;
@group(0) @binding(1) var<storage, read>       log_trans: array<f32>;  // 5*5
@group(0) @binding(2) var<storage, read>       log_match: array<f32>;  // Lx*LMATCH_LY
@group(0) @binding(3) var<storage, read_write> out_row:   array<f32>;  // (LY+1)*3

fn logaddexp(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}

// next = row i+1, cur = row i.  Flattened j*3 + (s-1): s 0=M,1=I,2=D.
var<workgroup> next_r: array<f32, 768>;
var<workgroup> cur:    array<f32, 768>;
var<workgroup> u_a: array<f32, 256>;
var<workgroup> v_a: array<f32, 256>;
var<workgroup> u_b: array<f32, 256>;
var<workgroup> v_b: array<f32, 256>;

// log_trans[fr*5 + t]; M=1,I=2,D=3,E=4.
fn lt(fr: u32, t: u32) -> f32 { return log_trans[fr * 5u + t]; }

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u) {
    let jl = lid.x;
    let icut = params.icut;
    let i1 = params.i1;
    let j0 = params.j0;
    let j1 = params.j1;
    let s1 = params.s1;
    let vII = lt(2u, 2u); // I→I

    next_r[jl * 3u + 0u] = NEG_INF;
    next_r[jl * 3u + 1u] = NEG_INF;
    next_r[jl * 3u + 2u] = NEG_INF;
    workgroupBarrier();

    // i from i1 down to icut (unsigned loop with a +1 offset to allow icut=0).
    var ip1: u32 = i1 + 1u;
    loop {
        if (ip1 <= icut) { break; }
        let i = ip1 - 1u;

        cur[jl * 3u + 0u] = NEG_INF;
        cur[jl * 3u + 1u] = NEG_INF;
        cur[jl * 3u + 2u] = NEG_INF;
        workgroupBarrier();

        let in_range = (jl >= j0) && (jl <= j1);
        let end_here = (s1 == 4u) && (i == params.lx) && (jl == params.ly);

        // ---- Phase 1: R(i,·,I) via a reverse affine scan ----
        // u'_j = non-(I-recurrence) terms for s=I; v' = lt[I][I] (only when j<j1).
        var uI: f32 = NEG_INF;
        var vI: f32 = 0.0;
        if (in_range) {
            var terms_m: f32 = NEG_INF;
            if (i < i1 && jl < j1) {
                terms_m = lt(2u, 1u) + log_match[i * LMATCH_LY + jl] + next_r[(jl + 1u) * 3u + 0u];
            }
            var terms_d: f32 = NEG_INF;
            if (i < i1) {
                terms_d = lt(2u, 3u) + next_r[jl * 3u + 2u];
            }
            var e_i: f32 = NEG_INF;
            if (end_here) { e_i = lt(2u, 4u); }
            uI = logaddexp(logaddexp(terms_m, terms_d), e_i);
            if (jl < j1) { vI = vII; } else { vI = NEG_INF; }
        }
        u_a[jl] = uI;
        v_a[jl] = vI;
        workgroupBarrier();

        // Reverse Hillis-Steele inclusive scan (carry comes from jl+stride).
        var stride: u32 = 1u;
        var src_a: bool = true;
        loop {
            if (stride >= 256u) { break; }
            if (src_a) {
                if (jl + stride < 256u) {
                    u_b[jl] = logaddexp(u_a[jl], v_a[jl] + u_a[jl + stride]);
                    v_b[jl] = v_a[jl] + v_a[jl + stride];
                } else { u_b[jl] = u_a[jl]; v_b[jl] = v_a[jl]; }
            } else {
                if (jl + stride < 256u) {
                    u_a[jl] = logaddexp(u_b[jl], v_b[jl] + u_b[jl + stride]);
                    v_a[jl] = v_b[jl] + v_b[jl + stride];
                } else { u_a[jl] = u_b[jl]; v_a[jl] = v_b[jl]; }
            }
            workgroupBarrier();
            src_a = !src_a;
            stride = stride * 2u;
        }
        let rI = select(u_b[jl], u_a[jl], src_a);
        if (in_range) { cur[jl * 3u + 1u] = rI; }
        workgroupBarrier();

        // ---- Phase 2: R(i,·,M) and R(i,·,D) from cur[j+1][I] + next ----
        if (in_range) {
            let m_common = select(NEG_INF, log_match[i * LMATCH_LY + jl] + next_r[(jl + 1u) * 3u + 0u], i < i1 && jl < j1);
            let i_carry  = select(NEG_INF, cur[(jl + 1u) * 3u + 1u], jl < j1);
            let d_carry  = select(NEG_INF, next_r[jl * 3u + 2u], i < i1);
            // M (s=1)
            var rm: f32 = NEG_INF;
            if (i == i1 && jl == j1 && s1 == 1u) { rm = 0.0; }
            if (end_here) { rm = logaddexp(rm, lt(1u, 4u)); }
            rm = logaddexp(rm, logaddexp(lt(1u, 1u) + m_common, logaddexp(lt(1u, 2u) + i_carry, lt(1u, 3u) + d_carry)));
            cur[jl * 3u + 0u] = rm;
            // D (s=3)
            var rd: f32 = NEG_INF;
            if (i == i1 && jl == j1 && s1 == 3u) { rd = 0.0; }
            if (end_here) { rd = logaddexp(rd, lt(3u, 4u)); }
            rd = logaddexp(rd, logaddexp(lt(3u, 1u) + m_common, logaddexp(lt(3u, 2u) + i_carry, lt(3u, 3u) + d_carry)));
            cur[jl * 3u + 2u] = rd;
        }
        workgroupBarrier();

        // The seed/end can also add an I-component at the exact (i1,j1)/(Lx,Ly)
        // cell — already folded into uI above (e_i; s1=I never as a cut seed).
        // Roll: next ← cur.
        next_r[jl * 3u + 0u] = cur[jl * 3u + 0u];
        next_r[jl * 3u + 1u] = cur[jl * 3u + 1u];
        next_r[jl * 3u + 2u] = cur[jl * 3u + 2u];
        workgroupBarrier();

        ip1 = ip1 - 1u;
    }

    // next_r now holds row icut.
    out_row[jl * 3u + 0u] = next_r[jl * 3u + 0u];
    out_row[jl * 3u + 1u] = next_r[jl * 3u + 1u];
    out_row[jl * 3u + 2u] = next_r[jl * 3u + 2u];
}
