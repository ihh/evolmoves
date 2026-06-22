// SMIDE substitution-emission profile precompute, on-GPU.
//
// Computes  x_odds[i*A + k] = log Σ_b exp(x_in[i*A + b] + e_M(b,k))
// for every ancestor position i ∈ [0, LX) and output letter k ∈ [0, A).
//
// BLOCK-DIAGONAL substitution: under a site-class mixture the augmented Q is
// block-diagonal (C classes of BS letters; a residue substitutes only within
// its own class), so e_M(b,k) is structurally −∞ whenever b and k lie in
// different blocks.  log_sub is therefore stored BLOCK-PACKED as C contiguous
// BS×BS blocks (C·BS² total, NOT the dense (C·BS)² = A²): the class-c block is
// log_sub[c*BS*BS + bl*BS + kl] (bl = ancestor-local, kl = descendant-local
// index).  The reduction below only sums the BS ancestor residues in k's own
// block.  Single class (BS=A, C=1) reproduces the old dense row-major read
// exactly: log_sub[bl*A + k].
//
// e_M(b,k) = log(π_b·exp(Qℓ)[b,k])
// — i.e. the ancestral PSWM is PREMULTIPLIED BY THE SUBSTITUTION MATRIX here.
// This is the profile-level odds[E] convention (matching ts/smide.ts
// SmideForwardMatrix), NOT a per-residue odds ratio: the two single-sequence
// backgrounds (−logExD[i], −logEyI[j]) are folded host-side into x_in and
// y_prof respectively (each constant across the reduced axis ⇒ it factors out
// of the log-sum-exp), so this kernel and smide_logmatch need no background
// term.  See doc/findings/alignment-mixing-conclusion.md.
//
// This per-ancestor-position reduction feeds the log_match pass
// (smide_logmatch.wgsl): log_match[i,j] = lse_k(x_odds[i,k] + y_prof[j,k]).
// It used to run host-side in JS (O(LX·A²) log-sum-exp); profiling
// (bench-smide.ts, SMIDE_PROF) put it at ~1.5 ms of the WGSL Forward at
// protein 300².  Moving it onto the (idle) GPU removes that host cost and
// shrinks the upload to x (LX·A) + log_sub (A·A) instead of x_odds (LX·A).
//
// Precision: f32 reduction (was f64 host).  For a delta-PSWM ancestor the
// reduction is a single term (exact); for a multi-residue Felsenstein root
// PSWM it is an A-term f32 lse (~few ULP), feeding the already-all-f32 DP —
// validated end-to-end (run-smide-{envelope,scalar,protein}-parity, incl. a
// multi-residue-profile case) at atol 1e-3.

override LX: u32;
override LY: u32; // unused here; shared module override set with logmatch
override A: u32;  // augmented alphabet size (= C·BS)
override BS: u32; // site-class block size (= A for a single class)

const NEG_INF: f32 = -3.402823466e+38f;

@group(0) @binding(0) var<storage, read>       x_in: array<f32>;     // LX * A (carries -logExD[i] folded in)
@group(0) @binding(1) var<storage, read>       log_sub: array<f32>;  // C * BS * BS, block-packed (e_M within block)
@group(0) @binding(2) var<storage, read_write> x_odds: array<f32>;   // LX * A

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = LX * A;
    if (idx >= total) { return; }
    let i = idx / A; // ancestor position
    let k = idx % A; // output letter (augmented alphabet)
    let xb = i * A;

    // k lies in class block `blk`; only ancestor residues in the same block
    // contribute (off-block e_M is structurally −∞).  Reduce over the BS
    // ancestor residues of that block, reading the block-packed log_sub:
    //   log_sub[blk*BS*BS + bl*BS + kl],  bl = ancestor-local, kl = k's column.
    let blk = k / BS;
    let kl = k - blk * BS;
    let anc_off = blk * BS;             // ancestor block base in augmented alphabet
    let sub_base = blk * BS * BS + kl;  // + bl*BS picks ancestor row bl

    var mx: f32 = NEG_INF;
    for (var bl: u32 = 0u; bl < BS; bl = bl + 1u) {
        let t = x_in[xb + anc_off + bl] + log_sub[sub_base + bl * BS];
        if (t > mx) { mx = t; }
    }
    if (mx <= NEG_INF) { x_odds[idx] = NEG_INF; return; }
    var s: f32 = 0.0;
    for (var bl: u32 = 0u; bl < BS; bl = bl + 1u) {
        s = s + exp((x_in[xb + anc_off + bl] + log_sub[sub_base + bl * BS]) - mx);
    }
    x_odds[idx] = mx + log(s);
}
