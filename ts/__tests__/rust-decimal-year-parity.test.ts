// Native I/O layer parse-parity gate (rust-port §I5 / #71): the Rust tip-date parser
// (`crate::decimal_year::parse_sampling_date`, via `engine_parse_sampling_date`) must reproduce TS
// `parseSamplingDate` (ts/io/decimal-year.ts) — the decimal year VALUE bit-identically (Object.is), AND
// the error message byte-for-byte (same disambiguation: decimal-form tested first, so bare `YYYY` is the
// decimal year, not the midpoint; leap-aware day-of-year; coarser forms → interval midpoint).

import '../wasm/node-preload';
import { parseSamplingDate } from '../io/decimal-year';
import { getWasmModuleSync } from '../wasm/wasm-loader';

const mod = getWasmModuleSync() as unknown as {
  engine_parse_sampling_date?: (raw: string) => string;
} | null;

const INPUTS: string[] = [
  // bare decimal-year forms (parseFloat path)
  '2003.5', '2020', '+2020.0', '.5', '1e3', '2020.', '-5.5', '  2003.5  ', '0', '2020.123456789',
  // calendar forms
  '2020-01-01', '2020-07-01', '2021-07-01', '2020-12-31', '2020-02-29', '2021-02-28',
  '2020-07', '2020-01', '2020-12', '2020-3-5', '1999-11-07',
  // errors
  '', '2020-13-01', '2020-00-01', '2020-02-30', '2021-02-29', 'notadate', '2020-', '2020-1-', 'abc-de-fg',
];

describe('P3 §I5 — Rust engine_parse_sampling_date == TS parseSamplingDate (value + error parity)', () => {
  if (!mod || typeof mod.engine_parse_sampling_date !== 'function') {
    test.skip('WASM engine_parse_sampling_date unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const raw of INPUTS) {
    test(`${JSON.stringify(raw)}`, () => {
      const ts = parseSamplingDate(raw);
      const eng = JSON.parse(mod.engine_parse_sampling_date!(raw)) as { value?: number; error?: string };
      if ('value' in ts) {
        // TS produced a value ⇒ Rust must too, bit-identical.
        expect(eng.error).toBeUndefined();
        expect(typeof eng.value).toBe('number');
        expect(Object.is(eng.value, ts.value)).toBe(true);
      } else {
        // TS errored ⇒ Rust must error with the SAME message.
        expect(eng.value).toBeUndefined();
        expect(eng.error).toBe(ts.error);
      }
    });
  }
});
