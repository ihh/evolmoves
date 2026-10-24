//! TS ↔ Rust parity for the TKF92 triad transition matrix (#175).  Compares
//! every entry of the 13×13 log-transition matrix from
//! `tkf92_triad_log_transition` against the TS `TriadHMM.tLog` reference at
//! atol = 1e-9, across several (λ, μ, r, ellY, ellZ, T_indel) fixtures
//! (incl. r=0, high r, tempered, tiny-t Taylor-branch, asymmetric).

use evolmoves::kernels::tkf92::{tkf92_triad_log_transition, NUM_TRIAD_STATES};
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
#[serde(rename_all = "camelCase")]
struct Params {
    lambda: f64,
    mu: f64,
    r: f64,
    ell_y: f64,
    ell_z: f64,
    temp_indel: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Outputs {
    #[serde(deserialize_with = "deser_f64_vec")]
    t_log: Vec<f64>,
}

#[derive(Deserialize)]
struct Fixture {
    case: String,
    params: Params,
    outputs: Outputs,
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn check(name: &str) {
    let path = fixtures_dir().join(format!("tkf92_triad__{name}.json"));
    let data = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let fx: Fixture = serde_json::from_str(&data).unwrap();
    let p = &fx.params;
    let got = tkf92_triad_log_transition(p.lambda, p.mu, p.r, p.ell_y, p.ell_z, p.temp_indel);
    assert_eq!(
        fx.outputs.t_log.len(),
        NUM_TRIAD_STATES * NUM_TRIAD_STATES,
        "fixture tLog length"
    );
    for i in 0..NUM_TRIAD_STATES {
        for j in 0..NUM_TRIAD_STATES {
            let exp = fx.outputs.t_log[i * NUM_TRIAD_STATES + j];
            let act = got[i][j];
            if exp.is_infinite() && exp < 0.0 {
                assert!(
                    act.is_infinite() && act < 0.0,
                    "[{}] ({i},{j}) expected -inf, got {act}",
                    fx.case
                );
            } else {
                assert!(
                    (exp - act).abs() < 1e-9,
                    "[{}] ({i},{j}) expected {exp}, got {act}, diff {}",
                    fx.case,
                    (exp - act).abs()
                );
            }
        }
    }
}

#[test]
fn basic() {
    check("basic");
}
#[test]
fn r0() {
    check("r0");
}
#[test]
fn highr() {
    check("highr");
}
#[test]
fn tempered() {
    check("tempered");
}
#[test]
fn tiny_t() {
    check("tiny_t");
}
#[test]
fn asymmetric() {
    check("asymmetric");
}
