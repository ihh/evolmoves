// SMIDE Forward DP, BAND-COMPACT + analytic-delete (mirrors
// ts/smide.ts:SmideForwardBandCompact / rust SmideForwardBandCompact).
//
// The optimized envelope Forward: materializes ONLY the coordinate band
// [xbegin(y), xend(y)) per descendant row; the trailing-delete staircase
// (i >= xend(y), LaTeX line 1292) is the closed-form geometric D-continuation
//   F(i,y,D) = F(xend(y), y, D) · t_DD^{i - xend(y)}
// seeded by the last band cell, fed into the next row's overhang.
//
// ORIENTATION (transposed from smide_forward_rowscan.wgsl): outer over
// descendant rows j (this ONE workgroup sweeps j = 0..LY sequentially), inner
// over the ancestor band i (one thread per band position).  D recurs WITHIN a
// row (D[i,j] <- (i-1,j)) → solved by an inclusive affine scan over the band
// (Hillis-Steele here; the same machinery the rowscan kernel uses for I).  M/I
// read the PREVIOUS row (j-1), via prev_f() which returns band cells from
// Fsparse or staircase D cells from the closed form.
//
// Band width is W (override) ≤ 256: one workgroup pass per row, no multi-chunk.
// The host caps W ≤ 256 and falls back to smide_forward_rowscan.wgsl for wider
// bands / full envelopes.
//
// Storage: Fsparse[j * W * 3 + t * 3 + s], t = i - xbegin[j] ∈ [0, W).  Only
// the band is written; the host reads it back (NOT the full Lx·Ly matrix).
// log_dseed[j] = log F(xend[j], j, D) caches each row's staircase seed.
//
// Emission: odds-ratio.  log_match(a,b) = lse_k x_odds[a,k] + y_prof[b,k] is
// computed inline for band M cells; the host adds logDelTotal + logInsTotal.

override LX: u32;
override LY: u32;
override A: u32; // alphabet size
override W: u32; // padded band width (≤ 256)

const NEG_INF: f32 = -3.402823466e+38f;

// SMIDE state indices: S=0, M=1, I=2, D=3, E=4 (only M/I/D stored, s∈{0,1,2}).
fn lae(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}
fn lae3(a: f32, b: f32, c: f32) -> f32 { return lae(lae(a, b), c); }
fn lae4(a: f32, b: f32, c: f32, d: f32) -> f32 { return lae(lae(a, b), lae(c, d)); }

@group(0) @binding(0) var<storage, read>       log_trans: array<f32>;  // 5*5
@group(0) @binding(1) var<storage, read>       x_odds: array<f32>;     // LX*A
@group(0) @binding(2) var<storage, read>       y_prof: array<f32>;     // LY*A
@group(0) @binding(3) var<storage, read>       xbegin: array<u32>;     // LY+1
@group(0) @binding(4) var<storage, read>       xend: array<u32>;       // LY+1
@group(0) @binding(5) var<storage, read_write> fsparse: array<f32>;    // W*(LY+1)*3
@group(0) @binding(6) var<storage, read_write> log_dseed: array<f32>;  // LY+1

fn t_(a: u32, b: u32) -> f32 { return log_trans[a * 5u + b]; }

// F(i, j, s) for a COMPLETED row j: band cell from fsparse, staircase D from
// the closed form, else NEG_INF.  s ∈ {0=M,1=I,2=D}.
fn prev_f(i: u32, j: u32, s: u32) -> f32 {
    // i is u32; callers pass i only when the arithmetic is in range.
    if (i > LX) { return NEG_INF; }
    let xb = xbegin[j];
    let xe = xend[j];
    if (i >= xb && i < xe) {
        let tt = i - xb;
        if (tt < W) { return fsparse[j * W * 3u + tt * 3u + s]; }
        return NEG_INF;
    }
    if (i >= xe && s == 2u) {
        let seed = log_dseed[j];
        if (seed <= NEG_INF) { return NEG_INF; }
        return seed + f32(i - xe) * t_(3u, 3u);
    }
    return NEG_INF;
}

fn log_match(a: u32, b: u32) -> f32 {
    // lse_k (x_odds[a,k] + y_prof[b,k])
    var mx: f32 = NEG_INF;
    for (var k: u32 = 0u; k < A; k = k + 1u) {
        let v = x_odds[a * A + k] + y_prof[b * A + k];
        if (v > mx) { mx = v; }
    }
    if (mx <= NEG_INF) { return NEG_INF; }
    var s: f32 = 0.0;
    for (var k: u32 = 0u; k < A; k = k + 1u) {
        s = s + exp((x_odds[a * A + k] + y_prof[b * A + k]) - mx);
    }
    return mx + log(s);
}

// Current row's M/I (one per band position), and the D-scan ping-pong buffers.
var<workgroup> rowM: array<f32, 256>;
var<workgroup> rowI: array<f32, 256>;
var<workgroup> u_a: array<f32, 256>;
var<workgroup> v_a: array<f32, 256>;
var<workgroup> u_b: array<f32, 256>;
var<workgroup> v_b: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u) {
    let t = lid.x; // band position within the current row
    let tDD = t_(3u, 3u);

    var j: u32 = 0u;
    loop {
        if (j > LY) { break; }
        let xb = xbegin[j];
        var xe = xend[j];
        if (xe > LX + 1u) { xe = LX + 1u; }
        let wj = select(0u, xe - xb, xe > xb);
        let i = xb + t;

        // ---- M and I for band cell (i, j) from the previous row ----
        var fm: f32 = NEG_INF;
        var fi: f32 = NEG_INF;
        if (t < wj) {
            if (i > 0u && j > 0u) {
                let pm = prev_f(i - 1u, j - 1u, 0u);
                let pi = prev_f(i - 1u, j - 1u, 1u);
                let pd = prev_f(i - 1u, j - 1u, 2u);
                var sterm: f32 = NEG_INF;
                if (i == 1u && j == 1u) { sterm = t_(0u, 1u); } // S→M
                fm = lae4(sterm, pm + t_(1u, 1u), pi + t_(2u, 1u), pd + t_(3u, 1u))
                    + log_match(i - 1u, j - 1u);
            }
            if (j > 0u) {
                let pm = prev_f(i, j - 1u, 0u);
                let pi = prev_f(i, j - 1u, 1u);
                let pd = prev_f(i, j - 1u, 2u);
                var sterm: f32 = NEG_INF;
                if (i == 0u && j == 1u) { sterm = t_(0u, 2u); } // S→I
                fi = lae4(sterm, pm + t_(1u, 2u), pi + t_(2u, 2u), pd + t_(3u, 2u));
            }
        }
        rowM[t] = fm;
        rowI[t] = fi;
        workgroupBarrier();

        // ---- D within-row affine scan over the band ----
        // D[i] = lae(sD, M[i-1]·tMD, I[i-1]·tID, D[i-1]·tDD)
        //      = u_t ⊕ v_t ⊗ D[t-1], with u_t = lae(sD, M[i-1]·tMD, I[i-1]·tID),
        //      v_t = tDD.  M[i-1]/I[i-1] = rowM[t-1]/rowI[t-1] (in band; the
        //      band's left edge (t=0, i=xb) has no in-band (i-1) predecessor).
        var elem_u: f32 = NEG_INF;
        var elem_v: f32 = NEG_INF; // out-of-band ⇒ identity-kill (NEG_INF v)
        if (t < wj) {
            var sD: f32 = NEG_INF;
            if (i == 1u && j == 0u) { sD = t_(0u, 3u); } // S→D
            let mPrev = select(NEG_INF, rowM[t - 1u], t > 0u);
            let iPrev = select(NEG_INF, rowI[t - 1u], t > 0u);
            elem_u = lae3(sD, mPrev + t_(1u, 3u), iPrev + t_(2u, 3u));
            elem_v = tDD;
        }
        u_a[t] = elem_u;
        v_a[t] = elem_v;
        workgroupBarrier();

        // Hillis-Steele inclusive scan over the band (compose:
        // (U,V) for current b with prefix a = (lae(u_b, v_b+u_a), v_b+v_a)).
        var stride: u32 = 1u;
        var src_a: bool = true;
        loop {
            if (stride >= W) { break; }
            if (src_a) {
                if (t >= stride) {
                    u_b[t] = lae(u_a[t], v_a[t] + u_a[t - stride]);
                    v_b[t] = v_a[t] + v_a[t - stride];
                } else {
                    u_b[t] = u_a[t];
                    v_b[t] = v_a[t];
                }
            } else {
                if (t >= stride) {
                    u_a[t] = lae(u_b[t], v_b[t] + u_b[t - stride]);
                    v_a[t] = v_b[t] + v_b[t - stride];
                } else {
                    u_a[t] = u_b[t];
                    v_a[t] = v_b[t];
                }
            }
            workgroupBarrier();
            src_a = !src_a;
            stride = stride * 2u;
        }
        // Inclusive scan value at t.  No cross-chunk carry (single chunk):
        // D[t] = local_u (the prefix-composed u; v is unused at the end since
        // there is no incoming carry, i.e. D[-1] = identity NEG_INF).
        let d_t = select(u_b[t], u_a[t], src_a);

        // ---- store the row; cache the staircase seed ----
        if (t < wj) {
            let base = j * W * 3u + t * 3u;
            fsparse[base + 0u] = rowM[t];
            fsparse[base + 1u] = rowI[t];
            fsparse[base + 2u] = d_t;
        }
        storageBarrier();
        workgroupBarrier();
        if (t == 0u) {
            if (wj > 0u) {
                let lt = wj - 1u; // last band cell
                let base = j * W * 3u + lt * 3u;
                log_dseed[j] = lae3(
                    fsparse[base + 0u] + t_(1u, 3u),
                    fsparse[base + 1u] + t_(2u, 3u),
                    fsparse[base + 2u] + t_(3u, 3u),
                );
            } else {
                log_dseed[j] = NEG_INF;
            }
        }
        storageBarrier();
        workgroupBarrier();
        j = j + 1u;
    }
}
