//! TS ↔ Rust parity test for `triad_gap_block`.  Verifies every
//! `(d, s)` cell of the 3D log-Forward matrix against the TS
//! reference at `atol = 1e-9`.

use evolmoves::triad_gap_block::{GapStateType, TriadGapBlockMatrix};
use serde::de::{self, Deserializer};
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::path::PathBuf;

fn deser_f64_vec<'de, D>(d: D) -> Result<Vec<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw: Vec<Value> = Vec::deserialize(d)?;
    raw.into_iter()
        .map(|v| match v {
            Value::Number(n) => n.as_f64().ok_or_else(|| de::Error::custom("non-f64 number")),
            Value::String(s) => match s.as_str() {
                "Infinity" => Ok(f64::INFINITY),
                "-Infinity" => Ok(f64::NEG_INFINITY),
                "NaN" => Ok(f64::NAN),
                other => Err(de::Error::custom(format!("unknown sentinel {other}"))),
            },
            other => Err(de::Error::custom(format!("unexpected {other:?}"))),
        })
        .collect()
}

#[derive(Deserialize)]
struct GapFixture {
    inputs: GapInputs,
    outputs: GapOutputs,
    params: GapParams,
}

#[derive(Deserialize)]
struct GapParams {
    #[serde(rename = "dMax")]
    d_max: usize,
    #[serde(rename = "sMax")]
    s_max: usize,
    #[serde(rename = "numStates")]
    num_states: usize,
}

#[derive(Deserialize)]
struct GapInputs {
    #[serde(rename = "logT", deserialize_with = "deser_f64_vec")]
    log_t: Vec<f64>,
    /// `stateTypes[i]` ∈ {"Start", "End", "M", "I", "D", "N"} (matches
    /// the strings emitted by `ts/experiments/rust-port/gen-fixtures.ts`).
    #[serde(rename = "stateTypes")]
    state_types: Vec<String>,
}

#[derive(Deserialize)]
struct GapOutputs {
    queries: Vec<GapQuery>,
}

#[derive(Deserialize)]
struct GapQuery {
    d: usize,
    s: usize,
    #[serde(rename = "logProb", deserialize_with = "deser_f64_scalar")]
    log_prob: f64,
}

fn deser_f64_scalar<'de, D>(d: D) -> Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    let v: Value = Deserialize::deserialize(d)?;
    match v {
        Value::Number(n) => n.as_f64().ok_or_else(|| de::Error::custom("non-f64 number")),
        Value::String(s) => match s.as_str() {
            "Infinity" => Ok(f64::INFINITY),
            "-Infinity" => Ok(f64::NEG_INFINITY),
            "NaN" => Ok(f64::NAN),
            other => Err(de::Error::custom(format!("unknown sentinel {other}"))),
        },
        other => Err(de::Error::custom(format!("unexpected {other:?}"))),
    }
}

const ATOL: f64 = 1e-9;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn parse_state_type(s: &str) -> GapStateType {
    match s {
        "Start" => GapStateType::Start,
        "End" => GapStateType::End,
        "M" => GapStateType::M,
        "I" => GapStateType::I,
        "D" => GapStateType::D,
        "N" => GapStateType::N,
        other => panic!("unknown state type {other}"),
    }
}

fn run_one(name: &str) {
    let path = fixture_dir().join(format!("triad_gap_block__{}.json", name));
    let raw = fs::read_to_string(&path).expect(&format!("read {:?}", path));
    let fx: GapFixture = serde_json::from_str(&raw).expect("parse");
    let types: Vec<GapStateType> = fx.inputs.state_types.iter().map(|s| parse_state_type(s)).collect();
    assert_eq!(types.len(), fx.params.num_states);
    let dp = TriadGapBlockMatrix::new(&fx.inputs.log_t, &types, fx.params.d_max, fx.params.s_max);

    let mut max_diff: f64 = 0.0;
    let n_queries = fx.outputs.queries.len();
    for q in fx.outputs.queries.iter() {
        let got = dp.get_log_prob(q.d, q.s);
        let exp = q.log_prob;
        if got.is_infinite() && exp.is_infinite() && got.signum() == exp.signum() {
            continue; // -∞ == -∞ counts as a match
        }
        let diff = (got - exp).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        assert!(
            diff < ATOL,
            "[{name}] (d={}, s={}) Rust = {got}, TS = {exp}, |Δ| = {diff}",
            q.d,
            q.s
        );
    }
    eprintln!("[{name}] OK ({n_queries} queries; max |Δ| = {max_diff:.3e})");
}

#[test]
fn gap_numerator_5x5() {
    run_one("numerator_5x5");
}

#[test]
fn gap_numerator_8x8() {
    run_one("numerator_8x8");
}

#[test]
fn gap_denominator_5x5() {
    run_one("denominator_5x5");
}
