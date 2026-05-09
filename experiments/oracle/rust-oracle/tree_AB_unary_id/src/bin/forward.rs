// Generic stdin/stdout forward log-likelihood CLI for a Boss-codegen
// phylo-DP crate.  Reads a JSON request `{"params": {...}, "leaves":
// [[...], ...]}`; prints the forward log-likelihood as a single line.
//
// `Params` is patched at codegen-time to derive `serde::Deserialize`,
// so its JSON keys are the Rust field names (e.g. `t_A_`, `t_B_`).
// `leaves` is an array of NUM_LEAVES arrays of u32 alphabet indices,
// in the codegen's leaf order.
use phylo_dp::{forward, Params, NUM_LEAVES};
use std::io::Read;

#[derive(serde::Deserialize)]
struct Request {
    params: Params,
    leaves: Vec<Vec<u32>>,
}

fn main() {
    let mut input = String::new();
    std::io::stdin()
        .read_to_string(&mut input)
        .expect("read stdin");
    let req: Request = serde_json::from_str(&input).expect("parse JSON");
    assert_eq!(
        req.leaves.len(),
        NUM_LEAVES,
        "expected {} leaves, got {}",
        NUM_LEAVES,
        req.leaves.len()
    );
    let leaves_refs: Vec<&[u32]> = req.leaves.iter().map(|v| v.as_slice()).collect();
    let leaves_array: [&[u32]; NUM_LEAVES] = leaves_refs
        .as_slice()
        .try_into()
        .expect("convert to [&[u32]; NUM_LEAVES]");
    let log_z = forward(&req.params, leaves_array);
    println!("{}", log_z);
}
