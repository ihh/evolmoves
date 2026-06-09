// SMIDE linear-space REVERSE (backward) strip (#172): the cut-row of the
// backward DP over a subrectangle [iCut,i1]×[j0,j1], ending in state s1 at
// (i1,j1) (s1 ∈ {M,D,E}; E only at the global end (Lx,Ly)).  GPU analogue of
// ts/smide.ts `smideReverseStripLastRow` — the reverse companion of
// smide_forward_strip.wgsl for the linear-space stochastic traceback and its
// reverse-cut-replay density (LaTeX §linspace).
//
// TRUE linear space, UNBOUNDED Ly (mirror of smide_forward_strip.wgsl):
//   - Two rows rolled in a STORAGE buffer `rows` (slot = i&1), O(SMIDE·Ly).
//   - A single 256-thread workgroup loops rows i1..iCut internally and sweeps
//     each row in 256-column CHUNKS, HIGH→LOW, threading the reverse I-carry
//     across chunks.  Per the recurrence R(i,j,s) reads R(i,j+1,I) (same row,
//     higher col), so each row computes R(i,·,I) FIRST (a REVERSE scan), then
//     R(i,·,M/D) from it.  Ly is unbounded, not the former Ly ≤ 255.
//   - Emissions computed ON THE FLY: lm(i,j) = logSumExp_k(xOdds[i][k]+yProf[j][k]).
//     Host folds −logExD[i]/−logEyI[j] into xOdds/yProf (constant across k), so
//     this is the profile-level odds[E] emission matching ts/smide.ts.
//
//   R(i,j,s) = ⊕ {  0                              if (i,j,s)=(i1,j1,s1)   [seed]
//                   lt[s][E]                       if s1=E ∧ (i,j)=(Lx,Ly) [end]
//                   lt[s][M] + lm(i,j) + R(i+1,j+1,M)   if i<i1 ∧ j<j1
//                   lt[s][I] + R(i,j+1,I)               if j<j1
//                   lt[s][D] + R(i+1,j,D)               if i<i1 }
// Full envelope only.  storageBarrier() orders the rolling rows; workgroupBarrier()
// the scan/carry shared state.

override LY: u32;
override A:  u32;

const NEG_INF: f32 = -3.402823466e+38f;
const CHUNK: u32 = 256u;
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
@group(0) @binding(2) var<storage, read>       x_odds:    array<f32>;  // Lx*A
@group(0) @binding(3) var<storage, read>       y_prof:    array<f32>;  // Ly*A
@group(0) @binding(4) var<storage, read_write> rows:      array<f32>;  // 2*(LY+1)*3 rolling
@group(0) @binding(5) var<storage, read_write> out_row:   array<f32>;  // (LY+1)*3 (cut row)

fn logaddexp(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}
fn logaddexp3(a: f32, b: f32, c: f32) -> f32 { return logaddexp(logaddexp(a, b), c); }

fn slot(i: u32) -> u32 { return (i & 1u) * (LY + 1u) * 3u; }
fn lt(fr: u32, t: u32) -> f32 { return log_trans[fr * 5u + t]; }
fn emit(i: u32, j: u32) -> f32 {
    let xb = i * A; let yb = j * A;
    var m: f32 = NEG_INF;
    for (var k: u32 = 0u; k < A; k = k + 1u) { let t = x_odds[xb + k] + y_prof[yb + k]; if (t > m) { m = t; } }
    if (m <= NEG_INF) { return NEG_INF; }
    var s: f32 = 0.0;
    for (var k: u32 = 0u; k < A; k = k + 1u) { s = s + exp((x_odds[xb + k] + y_prof[yb + k]) - m); }
    return m + log(s);
}

var<workgroup> u_a: array<f32, 256>;
var<workgroup> v_a: array<f32, 256>;
var<workgroup> u_b: array<f32, 256>;
var<workgroup> v_b: array<f32, 256>;
var<workgroup> carry_r: f32;   // R[i, (c+1)*256, I] threaded across chunks (high→low)

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u) {
    let jl = lid.x;
    let icut = params.icut;
    let i1 = params.i1;
    let j0 = params.j0;
    let j1 = params.j1;
    let s1 = params.s1;
    let lx = params.lx;
    let ly = params.ly;
    let vII = lt(2u, 2u);
    let nchunk = (LY + 1u + CHUNK - 1u) / CHUNK;

    // i from i1 down to icut (unsigned: +1 offset so icut=0 terminates).
    var ip1: u32 = i1 + 1u;
    loop {
        if (ip1 <= icut) { break; }
        let i = ip1 - 1u;
        let cur = slot(i);
        let nxt = slot(i + 1u);   // row i1 never reads nxt (M/D terms gated by i<i1)

        // clear cur row
        var cl: u32 = 0u;
        loop {
            if (cl >= nchunk) { break; }
            let jg = cl * CHUNK + jl;
            if (jg <= LY) { rows[cur + jg * 3u + 0u] = NEG_INF; rows[cur + jg * 3u + 1u] = NEG_INF; rows[cur + jg * 3u + 2u] = NEG_INF; }
            cl = cl + 1u;
        }
        storageBarrier(); workgroupBarrier();

        // ---- Sweep 1: R(i,·,I) via a reverse chunk scan, HIGH→LOW ----
        if (jl == 0u) { carry_r = NEG_INF; }
        workgroupBarrier();
        var cc: u32 = nchunk;
        loop {
            if (cc == 0u) { break; }
            cc = cc - 1u;
            let jg = cc * CHUNK + jl;
            let in_rect = (jg >= j0) && (jg <= j1);

            var elem_u: f32 = NEG_INF;
            var elem_v: f32 = 0.0;   // identity (NEG_INF, 0) passes the carry through
            if (in_rect) {
                var t: f32 = NEG_INF;
                if (i == i1 && jg == j1 && s1 == 2u) { t = logaddexp(t, 0.0); }              // seed (s1=I never)
                if (s1 == 4u && i == lx && jg == ly) { t = logaddexp(t, lt(2u, 4u)); }       // E-term lt[I][E]
                if (i < i1 && jg < j1) { t = logaddexp(t, lt(2u, 1u) + emit(i, jg) + rows[nxt + (jg + 1u) * 3u + 0u]); } // M-term
                if (i < i1) { t = logaddexp(t, lt(2u, 3u) + rows[nxt + jg * 3u + 2u]); }      // D-term
                elem_u = t;
                if (jg < j1) { elem_v = vII; } else { elem_v = NEG_INF; }                     // v'=lt[I][I] if jg<j1
            }
            u_a[jl] = elem_u; v_a[jl] = elem_v;
            workgroupBarrier();

            // reverse Hillis-Steele inclusive scan (carry from jl+stride)
            var stride: u32 = 1u;
            var src_a: bool = true;
            loop {
                if (stride >= CHUNK) { break; }
                if (src_a) {
                    if (jl + stride < CHUNK) { u_b[jl] = logaddexp(u_a[jl], v_a[jl] + u_a[jl + stride]); v_b[jl] = v_a[jl] + v_a[jl + stride]; }
                    else { u_b[jl] = u_a[jl]; v_b[jl] = v_a[jl]; }
                } else {
                    if (jl + stride < CHUNK) { u_a[jl] = logaddexp(u_b[jl], v_b[jl] + u_b[jl + stride]); v_a[jl] = v_b[jl] + v_b[jl + stride]; }
                    else { u_a[jl] = u_b[jl]; v_a[jl] = v_b[jl]; }
                }
                workgroupBarrier();
                src_a = !src_a;
                stride = stride * 2u;
            }
            let local_u = select(u_b[jl], u_a[jl], src_a);
            let local_v = select(v_b[jl], v_a[jl], src_a);

            let cr = carry_r;
            let r_i = logaddexp(local_u, local_v + cr);
            if (in_rect) { rows[cur + jg * 3u + 1u] = r_i; }
            storageBarrier(); workgroupBarrier();
            // carry for the next (lower) chunk = R at THIS chunk's lowest col (jl==0).
            if (jl == 0u) { carry_r = logaddexp(local_u, local_v + cr); }
            workgroupBarrier();
        }
        storageBarrier(); workgroupBarrier();   // all cur[*][I] written

        // ---- Sweep 2: R(i,·,M) and R(i,·,D) from cur[j+1][I] + next ----
        var c2: u32 = 0u;
        loop {
            if (c2 >= nchunk) { break; }
            let jg = c2 * CHUNK + jl;
            if ((jg >= j0) && (jg <= j1)) {
                let m_emit = select(NEG_INF, emit(i, jg) + rows[nxt + (jg + 1u) * 3u + 0u], i < i1 && jg < j1); // lm + next[j+1][M]
                let i_carry = select(NEG_INF, rows[cur + (jg + 1u) * 3u + 1u], jg < j1);                         // cur[j+1][I]
                let d_carry = select(NEG_INF, rows[nxt + jg * 3u + 2u], i < i1);                                 // next[j][D]
                var rm: f32 = NEG_INF;
                if (i == i1 && jg == j1 && s1 == 1u) { rm = logaddexp(rm, 0.0); }
                if (s1 == 4u && i == lx && jg == ly) { rm = logaddexp(rm, lt(1u, 4u)); }
                rm = logaddexp(rm, logaddexp3(lt(1u, 1u) + m_emit, lt(1u, 2u) + i_carry, lt(1u, 3u) + d_carry));
                rows[cur + jg * 3u + 0u] = rm;
                var rd: f32 = NEG_INF;
                if (i == i1 && jg == j1 && s1 == 3u) { rd = logaddexp(rd, 0.0); }
                if (s1 == 4u && i == lx && jg == ly) { rd = logaddexp(rd, lt(3u, 4u)); }
                rd = logaddexp(rd, logaddexp3(lt(3u, 1u) + m_emit, lt(3u, 2u) + i_carry, lt(3u, 3u) + d_carry));
                rows[cur + jg * 3u + 2u] = rd;
            }
            c2 = c2 + 1u;
        }
        storageBarrier(); workgroupBarrier();
        ip1 = ip1 - 1u;
    }

    // copy the cut row (slot icut) to out_row
    let src = slot(icut);
    var co: u32 = 0u;
    loop {
        if (co >= nchunk) { break; }
        let jg = co * CHUNK + jl;
        if (jg <= LY) { out_row[jg * 3u + 0u] = rows[src + jg * 3u + 0u]; out_row[jg * 3u + 1u] = rows[src + jg * 3u + 1u]; out_row[jg * 3u + 2u] = rows[src + jg * 3u + 2u]; }
        co = co + 1u;
    }
}
