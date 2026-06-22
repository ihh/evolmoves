// One step of the upward (Felsenstein pruning) pass.
//
// Adapted from ~/subby/subby/webgpu/shaders/upward_step.wgsl per
// doc/plans/webgpu-port.md §2.1.  Equivalent in semantics to
// computeFelsensteinMatrix in ts/felsenstein.ts (with linear-space
// arithmetic + per-row max rescaling for f32 stability, exactly the
// same convention subby uses).
//
// Dispatch: ceil(C / 64) workgroups; each thread handles one MSA
// column.  Called R-1 times in tree-postorder, once per child.
//
// Buffers:
//   subMatrix[b * A + j] = P(child = j | parent = b, branch_length(parent,
//                          child)) — i.e. exp(Q · ℓ).  Linear space.
//   likelihood[r * C * A + c * A + b] = P(observed subtree leaves below
//                                          node r in column c | node = b).
//   logNormU[r * C + c]  = log of the running rescale factor for column
//                          c's likelihood at node r.

struct Params {
    C: u32,          // number of MSA columns
    A: u32,          // alphabet size (augmented = C_classes · block_size)
    child: u32,      // index of child node
    parent: u32,     // index of parent node
    block_size: u32, // site-class block size; == A for a single class
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read>       subMatrix: array<f32>;  // A*A
@group(0) @binding(2) var<storage, read_write> likelihood: array<f32>; // R*C*A
@group(0) @binding(3) var<storage, read_write> logNormU: array<f32>;   // R*C

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let c = gid.x;
    if (c >= params.C) { return; }

    let A = params.A;
    let child = params.child;
    let parent = params.parent;

    let child_base = child * params.C * A + c * A;
    let parent_base = parent * params.C * A + c * A;

    // child_contrib[b] = Σ_j subMatrix[b, j] * likelihood[child, c, j].
    // `subMatrix` is BLOCK-PACKED: numBlocks contiguous bs×bs blocks (the block
    // diagonal of the augmented matrix), NOT the dense A×A.  A parent state b
    // only transitions within its class block, so we sum k over that bs-wide
    // block — O(C·A²) rather than O((C·A)²).  Single class ⇒ bs == A, blk == 0,
    // row_base == b*A ⇒ identical to the dense full sum.
    let bs = params.block_size;
    for (var b = 0u; b < A; b = b + 1u) {
        var s: f32 = 0.0;
        let blk = b / bs;
        let block_start = blk * bs;
        let row_base = blk * bs * bs + (b - block_start) * bs;
        for (var k = 0u; k < bs; k = k + 1u) {
            s += subMatrix[row_base + k] * likelihood[child_base + block_start + k];
        }
        likelihood[parent_base + b] *= s;
    }

    // Rescale parent vector to unit max; accumulate log(max) into logNormU.
    // Floor at 1e-30 (subby's convention) to avoid log(0) on extreme reads.
    var max_val: f32 = likelihood[parent_base];
    for (var b = 1u; b < A; b = b + 1u) {
        max_val = max(max_val, likelihood[parent_base + b]);
    }
    max_val = max(max_val, 1e-30);

    for (var b = 0u; b < A; b = b + 1u) {
        likelihood[parent_base + b] /= max_val;
    }

    let child_ln = logNormU[child * params.C + c];
    logNormU[parent * params.C + c] += child_ln + log(max_val);
}
