// Hillis-Steele parallel prefix scan over S×S matrices, log-semiring
// matmul.  Adapted from
// `~/machineboss/js/webgpu/shaders/prefix-scan.wgsl` per
// `doc/plans/webgpu-port.md §2.3`.
//
// Computes inclusive prefix products: prefix[p] = M[0] @ M[1] @ ... @ M[p].
// Each pass: M'[i] = M[i - stride] @ M[i] for i >= stride; copy otherwise.
//
// Dispatch protocol (host side):
//   - Pass k uses stride 2^k.
//   - Run ceil(log2(L)) passes, double-buffered between input_mats and
//     output_mats.  The host swaps the two buffer bindings each pass.
//
// `S` is a compile-time override.  For EvolMoves's triad Forward at
// post-TriadElim, S = 12.

override S: u32;

@group(0) @binding(0) var<storage, read>       input_mats:  array<f32>;
@group(0) @binding(1) var<storage, read_write> output_mats: array<f32>;
@group(0) @binding(2) var<uniform>             params:      ScanParams;

struct ScanParams {
    l: u32,      // number of matrices
    stride: u32, // current stride (1, 2, 4, ...)
}

const NEG_INF: f32 = -3.402823466e+38f;

fn logaddexp(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let l = params.l;
    let stride = params.stride;
    if (idx >= l) { return; }

    let ss = S * S;
    let out_base = idx * ss;

    if (idx >= stride) {
        // C[i][k] = ⊕_j (left[i][j] ⊗ right[j][k])  (in log-semiring)
        let left_base = (idx - stride) * ss;
        for (var i: u32 = 0u; i < S; i = i + 1u) {
            for (var k: u32 = 0u; k < S; k = k + 1u) {
                var acc: f32 = NEG_INF;
                for (var j: u32 = 0u; j < S; j = j + 1u) {
                    let v = input_mats[left_base + i * S + j]
                          + input_mats[out_base + j * S + k];
                    acc = logaddexp(acc, v);
                }
                output_mats[out_base + i * S + k] = acc;
            }
        }
    } else {
        // Pass-through copy.
        for (var i: u32 = 0u; i < ss; i = i + 1u) {
            output_mats[out_base + i] = input_mats[out_base + i];
        }
    }
}
