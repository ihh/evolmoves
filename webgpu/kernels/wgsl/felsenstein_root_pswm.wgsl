// Root PSWM (position-specific weight matrix) extraction.
//
// After the upward pass completes (subby's upward_step.wgsl applied in
// postorder), the root node holds the per-symbol likelihood
// distribution for each column.  The column log-prob under the model
// is then
//
//   logProb[c] = logNormU[root, c] + log( Σ_b π_b · likelihood[root, c, b] )
//
// where π is the equilibrium prior.  This shader emits both the
// per-column log-prob and the unnormalised root PSWM `logRootProfile[c,
// b] = logNormU[root, c] + log likelihood[root, c, b]` (matching
// `ts/felsenstein.ts:221-240`).
//
// Dispatch: ceil(C / 64); one thread per MSA column.

struct Params {
    C: u32,
    A: u32,
    root: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read>       likelihood: array<f32>; // R*C*A
@group(0) @binding(2) var<storage, read>       logNormU: array<f32>;   // R*C
@group(0) @binding(3) var<storage, read>       logPi: array<f32>;      // A
@group(0) @binding(4) var<storage, read_write> logColProb: array<f32>; // C
@group(0) @binding(5) var<storage, read_write> logRootPSWM: array<f32>; // C*A

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let c = gid.x;
    if (c >= params.C) { return; }

    let A = params.A;
    let root = params.root;
    let root_base = root * params.C * A + c * A;
    let ln = logNormU[root * params.C + c];

    // Σ_b exp(logPi[b]) · likelihood[root, c, b]
    var acc: f32 = 0.0;
    for (var b = 0u; b < A; b = b + 1u) {
        acc += exp(logPi[b]) * likelihood[root_base + b];
    }
    logColProb[c] = ln + log(max(acc, 1e-38));

    // logRootPSWM[c, b] = ln + log(likelihood[root, c, b])
    let pswm_base = c * A;
    for (var b = 0u; b < A; b = b + 1u) {
        let lk = likelihood[root_base + b];
        logRootPSWM[pswm_base + b] = ln + log(max(lk, 1e-38));
    }
}
