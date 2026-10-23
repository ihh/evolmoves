/**
 * INC-O0d-2: the direct-config Rust-engine MCMC driver.
 *
 * Runs an MCMC chain through the Rust/wasm engine (`engine_run_mcmc_native`) and returns the chain's
 * sampled histories as real TS {@link History} objects (via {@link historyFromRecord}) plus the readouts
 * the detailed-balance / SBC statistical harness consumes (acceptance rates, thinned logL, stopped reason).
 *
 * This is the backend the DB tests flip to once an INC-O3 throughput-tier numerics reordering moves the
 * chain off engine==TS bit-identity and the `engine-logsub-parity` 0.00e+0 backstop can no longer carry
 * DB — the chain's SAMPLING correctness (flux balance) is then re-proven against the Rust engine directly.
 *
 * It is a DIRECT-CONFIG driver, NOT a transparent `runMCMC` interception: the caller supplies the engine
 * `NativeRunConfig` explicitly (a test knows its model) because `MCMCConfig.priorTerms` are opaque
 * closures (e.g. `exponentialBranchLengthPrior`'s rate is closure-captured, not a field) that cannot be
 * marshalled back into the engine's typed owner config. `q`/`pi` are the base substitution generator
 * (ignored by the engine when a substitution OWNER — GTR/CAT/… — is present in the config, which derives
 * its own Q). `record_trace` is forced on so `sampled_histories` is populated.
 */
import { getWasmModuleSync } from './wasm/wasm-loader';
import { History, serializeHistoryData, historyFromRecord, EngineHistoryRecord } from './history';

/** The `engine_run_mcmc_native` return (`MoveChainOut`), as the fields this driver reads. */
interface MoveChainOut {
  acceptance: { iterations: number; builtin: Record<string, [number, number]>; term_operator: [number, number] };
  log_likelihood_thinned: number[];
  log_prior_thinned: number[];
  burn_in_records: number;
  sampled_histories: EngineHistoryRecord[];
  length_cap_rejections: number;
  stopped_reason: string | null;
  iterations: number;
  final_history: EngineHistoryRecord;
}

/** TS-friendly projection of a Rust-engine chain run, shaped for the DB/SBC harness. */
export interface EngineRunResult {
  /** Thinned post-burn-in sampled histories, reconstructed as TS `History` objects. */
  sampledHistories: History[];
  /** Final chain state. */
  finalHistory: History;
  /** Per-move acceptance, keyed by the engine's builtin move names + `'termOperator'` (lumped). */
  acceptanceRates: Map<string, { accepted: number; proposed: number }>;
  logLikelihoodThinned: number[];
  logPriorThinned: number[];
  burnInRecords: number;
  iterations: number;
  stoppedReason: 'iterations' | 'targetESS';
  lengthCapRejections: number;
}

type EngineFn = (historyJson: string, q: Float64Array, pi: Float64Array, configJson: string) => string;

/** True when the wasm engine entry is available (built via `npm run build:wasm`). */
export function engineBackendAvailable(): boolean {
  const mod = getWasmModuleSync() as unknown as { engine_run_mcmc_native?: EngineFn } | null;
  return !!mod && typeof mod.engine_run_mcmc_native === 'function';
}

/**
 * Drive an MCMC chain through the Rust engine.
 *
 * @param initial        the initial history (node ids are preserved by the engine, so its `nodeName` /
 *                       `leafAnnotations` are threaded onto every reconstructed sampled history)
 * @param nativeConfig   the explicit `NativeRunConfig` object (the caller builds it — `record_trace` is
 *                       forced on here so `sampled_histories` is populated)
 * @param q              base substitution rate matrix, row-major (ignored by the engine under an owner)
 * @param pi             base equilibrium frequencies
 */
export function runMCMCViaEngine(
  initial: History,
  nativeConfig: Record<string, unknown>,
  q: Float64Array,
  pi: Float64Array,
): EngineRunResult {
  const mod = getWasmModuleSync() as unknown as { engine_run_mcmc_native?: EngineFn } | null;
  if (!mod || typeof mod.engine_run_mcmc_native !== 'function') {
    throw new Error('runMCMCViaEngine: engine_run_mcmc_native unavailable — build with `npm run build:wasm`');
  }
  const cfg = { ...nativeConfig, record_trace: true }; // force sampled_histories to populate
  const raw = mod.engine_run_mcmc_native(serializeHistoryData(initial), q, pi, JSON.stringify(cfg));
  const parsed = JSON.parse(raw) as MoveChainOut | { err: string };
  if ('err' in parsed) throw new Error(`runMCMCViaEngine: engine returned error: ${parsed.err}`);
  const out = parsed;

  const acceptanceRates = new Map<string, { accepted: number; proposed: number }>();
  for (const [name, pair] of Object.entries(out.acceptance.builtin)) {
    acceptanceRates.set(name, { accepted: pair[0], proposed: pair[1] });
  }
  const [ta, tp] = out.acceptance.term_operator;
  if (tp > 0) acceptanceRates.set('termOperator', { accepted: ta, proposed: tp });

  return {
    sampledHistories: out.sampled_histories.map((r) => historyFromRecord(r, initial.nodeName, initial.leafAnnotations)),
    finalHistory: historyFromRecord(out.final_history, initial.nodeName, initial.leafAnnotations),
    acceptanceRates,
    logLikelihoodThinned: out.log_likelihood_thinned,
    logPriorThinned: out.log_prior_thinned,
    burnInRecords: out.burn_in_records,
    iterations: out.iterations,
    stoppedReason: out.stopped_reason === 'targetESS' ? 'targetESS' : 'iterations',
    lengthCapRejections: out.length_cap_rejections,
  };
}
