// Log-space arithmetic for WGSL compute shaders.
// All values are f32 log-probabilities.
//
// Adapted verbatim from ~/machineboss/js/webgpu/shaders/logmath.wgsl
// (cited in doc/plans/webgpu-port.md §5).  Same NEG_INF sentinel and
// same log-add-exp idiom.  Mathematically equivalent to the TS
// reference's `logAddExp` in `ts/mathutil.ts:69-75` but at f32
// precision (see precision tiering in webgpu-port.md §5).

const NEG_INF: f32 = -3.402823466e+38f;

// log(exp(a) + exp(b)), numerically stable.
fn logaddexp(a: f32, b: f32) -> f32 {
  if (a <= NEG_INF) { return b; }
  if (b <= NEG_INF) { return a; }
  let m = max(a, b);
  return m + log(exp(a - m) + exp(b - m));
}

// log(exp(a) + exp(b) + exp(c) + exp(d)), via two-level reduce.
fn logaddexp4(a: f32, b: f32, c: f32, d: f32) -> f32 {
  return logaddexp(logaddexp(a, b), logaddexp(c, d));
}

// Viterbi-semiring max (kept for compatibility; not used by Forward).
fn logmax(a: f32, b: f32) -> f32 {
  return max(a, b);
}
