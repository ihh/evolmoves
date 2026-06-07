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
// descendant rows j (this ONE workgroup sweeps j = 0..LY), inner over the
// ancestor band i (one thread per band position).  D recurs WITHIN a row → an
// inclusive affine scan over the band (Hillis-Steele).  M/I read the PREVIOUS
// row.
//
// PERF: the previous row's band lives in WORKGROUP memory (prev_*), so the
// row-to-row reads (prev_f) and the analytic-staircase seed are workgroup
// reads with workgroup-barrier sync — NO storage reads and NO inter-row
// storageBarrier (the latency-bound costs of the naive version).  `fsparse`
// is WRITE-ONLY output (host readback + getLogF); it never feeds the
// recurrence, so its writes need no barrier.  log_dseed is likewise output.
//
// Band width W (override) ≤ 256: one workgroup pass per row, no multi-chunk.
// Host caps W ≤ 256, falls back to smide_forward_rowscan.wgsl for wider bands.
//
// Storage: fsparse[j * W * 3 + t * 3 + s], t = i - xbegin[j].  Emission:
// odds-ratio; log_match inline; host adds logDelTotal + logInsTotal.

override LX: u32;
override LY: u32;
override A: u32; // alphabet size
override W: u32; // padded band width (≤ 256)

const NEG_INF: f32 = -3.402823466e+38f;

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
@group(0) @binding(5) var<storage, read_write> fsparse: array<f32>;    // W*(LY+1)*3 (output)
@group(0) @binding(6) var<storage, read_write> log_dseed: array<f32>;  // LY+1 (output)

fn t_(a: u32, b: u32) -> f32 { return log_trans[a * 5u + b]; }

fn log_match(a: u32, b: u32) -> f32 {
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

// Previous row's band in workgroup memory (xbP/xeP = its bounds, prev_seed =
// its staircase seed), and the current row being built.  The D-scan ping-pong.
var<workgroup> prevM: array<f32, 256>;
var<workgroup> prevI: array<f32, 256>;
var<workgroup> prevD: array<f32, 256>;
var<workgroup> curM: array<f32, 256>;
var<workgroup> curI: array<f32, 256>;
var<workgroup> curD: array<f32, 256>;
var<workgroup> prev_seed: f32;
var<workgroup> cur_seed: f32;
var<workgroup> prev_xb: u32;
var<workgroup> prev_xe: u32;
var<workgroup> u_a: array<f32, 256>;
var<workgroup> v_a: array<f32, 256>;
var<workgroup> u_b: array<f32, 256>;
var<workgroup> v_b: array<f32, 256>;

// F(i, prev row, s) from workgroup memory: band cell or analytic staircase D.
fn prev_f(i: u32, s: u32) -> f32 {
    if (i > LX) { return NEG_INF; }
    if (i >= prev_xb && i < prev_xe) {
        let tt = i - prev_xb;
        if (tt >= W) { return NEG_INF; }
        if (s == 0u) { return prevM[tt]; }
        if (s == 1u) { return prevI[tt]; }
        return prevD[tt];
    }
    if (i >= prev_xe && s == 2u) {
        if (prev_seed <= NEG_INF) { return NEG_INF; }
        return prev_seed + f32(i - prev_xe) * t_(3u, 3u);
    }
    return NEG_INF;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u) {
    let t = lid.x;
    let tDD = t_(3u, 3u);

    // Init prev to empty (row 0 never reads it; defensive).
    prevM[t] = NEG_INF; prevI[t] = NEG_INF; prevD[t] = NEG_INF;
    if (t == 0u) { prev_seed = NEG_INF; prev_xb = 0u; prev_xe = 0u; }
    workgroupBarrier();

    var j: u32 = 0u;
    loop {
        if (j > LY) { break; }
        let xb = xbegin[j];
        var xe = xend[j];
        if (xe > LX + 1u) { xe = LX + 1u; }
        let wj = select(0u, xe - xb, xe > xb);
        let i = xb + t;

        // ---- M and I for band cell (i, j) from the previous row (workgroup) ----
        var fm: f32 = NEG_INF;
        var fi: f32 = NEG_INF;
        if (t < wj) {
            if (i > 0u && j > 0u) {
                let pm = prev_f(i - 1u, 0u);
                let pi = prev_f(i - 1u, 1u);
                let pd = prev_f(i - 1u, 2u);
                var sterm: f32 = NEG_INF;
                if (i == 1u && j == 1u) { sterm = t_(0u, 1u); }
                fm = lae4(sterm, pm + t_(1u, 1u), pi + t_(2u, 1u), pd + t_(3u, 1u))
                    + log_match(i - 1u, j - 1u);
            }
            if (j > 0u) {
                let pm = prev_f(i, 0u);
                let pi = prev_f(i, 1u);
                let pd = prev_f(i, 2u);
                var sterm: f32 = NEG_INF;
                if (i == 0u && j == 1u) { sterm = t_(0u, 2u); }
                fi = lae4(sterm, pm + t_(1u, 2u), pi + t_(2u, 2u), pd + t_(3u, 2u));
            }
        }
        curM[t] = fm;
        curI[t] = fi;
        workgroupBarrier();

        // ---- D within-row affine scan over the band ----
        var elem_u: f32 = NEG_INF;
        var elem_v: f32 = NEG_INF;
        if (t < wj) {
            var sD: f32 = NEG_INF;
            if (i == 1u && j == 0u) { sD = t_(0u, 3u); }
            let mPrev = select(NEG_INF, curM[t - 1u], t > 0u);
            let iPrev = select(NEG_INF, curI[t - 1u], t > 0u);
            elem_u = lae3(sD, mPrev + t_(1u, 3u), iPrev + t_(2u, 3u));
            elem_v = tDD;
        }
        u_a[t] = elem_u;
        v_a[t] = elem_v;
        workgroupBarrier();
        var stride: u32 = 1u;
        var src_a: bool = true;
        loop {
            if (stride >= W) { break; }
            if (src_a) {
                if (t >= stride) {
                    u_b[t] = lae(u_a[t], v_a[t] + u_a[t - stride]);
                    v_b[t] = v_a[t] + v_a[t - stride];
                } else { u_b[t] = u_a[t]; v_b[t] = v_a[t]; }
            } else {
                if (t >= stride) {
                    u_a[t] = lae(u_b[t], v_b[t] + u_b[t - stride]);
                    v_a[t] = v_b[t] + v_b[t - stride];
                } else { u_a[t] = u_b[t]; v_a[t] = v_b[t]; }
            }
            workgroupBarrier();
            src_a = !src_a;
            stride = stride * 2u;
        }
        let d_t = select(u_b[t], u_a[t], src_a);
        curD[t] = select(NEG_INF, d_t, t < wj);

        // ---- write output (no barrier needed; fsparse never feeds recurrence) ----
        if (t < wj) {
            let base = j * W * 3u + t * 3u;
            fsparse[base + 0u] = curM[t];
            fsparse[base + 1u] = curI[t];
            fsparse[base + 2u] = curD[t];
        }
        workgroupBarrier(); // curD visible to the seed computation
        if (t == 0u) {
            if (wj > 0u) {
                let lt = wj - 1u;
                cur_seed = lae3(curM[lt] + t_(1u, 3u), curI[lt] + t_(2u, 3u), curD[lt] + t_(3u, 3u));
            } else {
                cur_seed = NEG_INF;
            }
            log_dseed[j] = cur_seed;
        }
        workgroupBarrier();

        // ---- promote current row → previous (workgroup mem) ----
        prevM[t] = curM[t];
        prevI[t] = curI[t];
        prevD[t] = curD[t];
        if (t == 0u) { prev_seed = cur_seed; prev_xb = xb; prev_xe = xe; }
        workgroupBarrier();
        j = j + 1u;
    }
}
