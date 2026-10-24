//! Direct native-vs-wasm head-to-head on a BYTE-IDENTICAL workload.
//!
//! The wasm side (`engine_run_mcmc_native`) and this native side (`run_mcmc_native`) parse the SAME
//! (history_json, q, pi, config_json) strings — dumped by the TS bench:
//!   EVM_BENCH_DUMP=<dir> npx tsx ts/experiments/engine-vs-ts-bench.ts     # writes <dir>/<fixture>/*.json + prints wasm ms
//!   EVM_BENCH_DIR=<dir>  cargo bench --bench engine_external               # this: native ms on the same inputs
//! Because the engine is deterministic and native==wasm per-move (the O0b trajectory-hash gate), the two
//! runs do BIT-IDENTICALLY the same work — so wasm_ms / native_ms is the PURE codegen ratio (native machine
//! code vs V8's wasm JIT), with no model/startup/trajectory confound.  Run CPU-ISOLATED.  Default-config
//! (ExecMode::Audit), so it reflects the bit-identical engine.
use criterion::{black_box, criterion_group, criterion_main, Criterion};
use evolmoves::engine::{run_mcmc_native, HistoryData, NativeRunConfig};
use evolmoves::numerics::exec_mode::{set_mode, ExecMode};
use std::fs;
use std::time::Duration;

fn bench(c: &mut Criterion) {
    // EVM_EXEC_MODE=throughput ⇒ run the NON-reproducible fast path (today: detgemm→nalgebra for the
    // exp(Q·t) matmul; INC-O3 will add the SIMD hot-loop branch).  Default (unset) = Audit (bit-identical).
    if std::env::var("EVM_EXEC_MODE").as_deref() == Ok("throughput") {
        set_mode(ExecMode::Throughput);
        eprintln!("engine_external: ExecMode::Throughput (non-reproducible fast path)");
    }
    let dir = match std::env::var("EVM_BENCH_DIR") {
        Ok(d) => d,
        Err(_) => {
            eprintln!(
                "engine_external: set EVM_BENCH_DIR=<dir> (dumped by `EVM_BENCH_DUMP=<dir> npx tsx \
                 ts/experiments/engine-vs-ts-bench.ts`); nothing to bench — skipping."
            );
            return;
        }
    };
    let mut group = c.benchmark_group("engine_external");
    // A full N=500 protein chain is ~1-2s; cap the sample count + extend measurement time so criterion
    // doesn't want 100 samples (and warn-extends silently).  Median of ~10 is plenty for a ±few-% read.
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    let mut dirs: Vec<_> = fs::read_dir(&dir)
        .expect("read EVM_BENCH_DIR")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("history.json").exists())
        .collect();
    dirs.sort();
    if dirs.is_empty() {
        eprintln!("engine_external: no <fixture>/history.json under {dir} — did the TS dump run?");
        return;
    }

    for p in dirs {
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let hist_s = fs::read_to_string(p.join("history.json")).unwrap();
        let cfg_s = fs::read_to_string(p.join("config.json")).unwrap();
        let q: Vec<f64> =
            serde_json::from_str(&fs::read_to_string(p.join("q.json")).unwrap()).unwrap();
        let pi: Vec<f64> =
            serde_json::from_str(&fs::read_to_string(p.join("pi.json")).unwrap()).unwrap();
        let d: HistoryData = serde_json::from_str(&hist_s).expect("history.json");
        let cfg: NativeRunConfig = serde_json::from_str(&cfg_s).expect("config.json");

        group.bench_function(&name, |b| {
            b.iter(|| {
                // run_mcmc_native takes cfg by value; clone per iter (cheap vs the N=500 chain).  The
                // clone + the pre-parsed d/q/pi are OUTSIDE the timed body's real work, matching the wasm
                // side (which also parses once, then runs the chain).
                let out = run_mcmc_native(black_box(&d), black_box(&q), black_box(&pi), cfg.clone());
                black_box(out.trace.len());
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
