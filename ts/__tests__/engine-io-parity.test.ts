/**
 * §C INFRA (native-CLI foundation) — I/O parity gates.
 *
 * N1: the Rust `engine_parse_tree_and_msa` (rust/src/io/mod.rs, port of `parseTreeAndMSA`) must build the
 * SAME engine `HistoryData` as the TS CLI feeds `engine_move_chain`.  The engine deserializes
 * `HistoryData` order-independently and canonicalizes, so correctness is CONTENT equality (same edges /
 * branch-lengths / seq-lengths / seqs / per-branch pairwise) — NOT byte-identical JSON (Rust emits
 * deterministic sorted orders; TS emits tree-Set / Map-insertion order).  We compare as sets/maps.
 */
import '../wasm/node-preload';
import { parseTreeAndMSA, serializeHistoryData, historyToStockholm } from '../history';
import { GetTreeNodes } from '../tree';
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { buildBuiltInMatrix } from '../io/protein-matrices';
import { denseRateMatrixFromJSON } from '../submat';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { tolerantInput } from '../evolbrew/build-run';

type EngineHistoryData = {
  edges: [number, number][];
  branch_length: [number, number, number][];
  seq_len: [number, number][];
  seqs: [number, number[]][];
  pairwise: { lo: number; hi: number; pairs: [number, number][] }[];
};

/** Order-independent content equality of two serialized engine HistoryData payloads. */
function assertSameHistoryData(got: EngineHistoryData, ref: EngineHistoryData): void {
  // edges (as a set of "lo,hi")
  const es = (d: EngineHistoryData) => new Set(d.edges.map(([a, b]) => `${a},${b}`));
  expect([...es(got)].sort()).toEqual([...es(ref)].sort());
  // branch_length as lo,hi -> len (hex-exact)
  const bl = (d: EngineHistoryData) => {
    const m = new Map<string, number>();
    for (const [a, b, l] of d.branch_length) m.set(`${a},${b}`, l);
    return m;
  };
  const [blG, blR] = [bl(got), bl(ref)];
  expect([...blG.keys()].sort()).toEqual([...blR.keys()].sort());
  for (const [k, v] of blR) expect(blG.get(k)).toBe(v);   // exact f64
  // seq_len as node -> len
  const sl = (d: EngineHistoryData) => new Map(d.seq_len.map(([n, l]) => [n, l] as const));
  const [slG, slR] = [sl(got), sl(ref)];
  expect([...slG.keys()].sort((a, b) => a - b)).toEqual([...slR.keys()].sort((a, b) => a - b));
  for (const [n, l] of slR) expect(slG.get(n)).toBe(l);
  // seqs as node -> symbols
  const sq = (d: EngineHistoryData) => new Map(d.seqs.map(([n, s]) => [n, s] as const));
  const [sqG, sqR] = [sq(got), sq(ref)];
  expect([...sqG.keys()].sort((a, b) => a - b)).toEqual([...sqR.keys()].sort((a, b) => a - b));
  for (const [n, s] of sqR) expect(sqG.get(n)).toEqual(s);
  // pairwise as lo,hi -> pairs
  const pw = (d: EngineHistoryData) => {
    const m = new Map<string, [number, number][]>();
    for (const p of d.pairwise) m.set(`${p.lo},${p.hi}`, p.pairs);
    return m;
  };
  const [pwG, pwR] = [pw(got), pw(ref)];
  expect([...pwG.keys()].sort()).toEqual([...pwR.keys()].sort());
  for (const [k, pairs] of pwR) expect(pwG.get(k)).toEqual(pairs);
}

const CASES: Array<{ name: string; newick: string; rows: [string, string][]; alphabet: string[] }> = [
  {
    name: 'DNA-4 gapped',
    newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
    alphabet: ['A', 'C', 'G', 'T'],
    rows: [['A', 'ACGT-ACGTA'], ['B', 'AC-TCAC-TA'], ['C', 'AGGT-A-GTA'], ['D', 'ACT-AACGTA']],
  },
  {
    name: 'protein-6 gapped',
    newick: '((A:0.8,B:1.0,C:0.9)H:0.7,(D:0.6,E:0.9,F:1.1)K:0.5)R;',
    alphabet: 'ACDEFGHIKLMNPQRSTVWY'.split(''),
    rows: [
      ['A', 'ACDE-FGHIK'], ['B', 'AC-EFAG-IK'], ['C', 'ADDE-F-HIK'],
      ['D', 'ACE-FAGHIK'], ['E', 'A-DEFGHIKL'], ['F', 'ACDEFG-IK-'],
    ],
  },
  {
    name: 'DNA-8 degree-6 hub gapped (leaf-max-id contracted geometry source)',
    newick: '((A:1,B:1.1,C:.9,D:1.2,(E:.8,F:1)Q:.7)H:.9,(G:.8,I:1)K:.9)R;',
    alphabet: ['A', 'C', 'G', 'T'],
    rows: [
      ['A', 'ACGT-A'], ['B', 'AC-TCA'], ['C', 'A-GT-A'], ['D', 'ACGT-A'],
      ['E', 'ACGTA-'], ['F', 'A-GT-A'], ['G', '--GT-A'], ['I', '---TCA'],
    ],
  },
];

/** Dense id→name array (empty string for ids without a name) for the Rust writer. */
function denseNames(h: ReturnType<typeof parseTreeAndMSA>['history']): string[] {
  const maxId = Math.max(...GetTreeNodes(h.tree));
  const names = new Array<string>(maxId + 1).fill('');
  for (const [id, name] of h.nodeName.nodeToName) if (id <= maxId) names[id] = name;
  return names;
}

describe('N1: engine_parse_tree_and_msa == parseTreeAndMSA (content)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_parse_tree_and_msa?: (newick: string, rowsJson: string, alphJson: string, gap: string) => string;
  } | null;
  const have = !!mod?.engine_parse_tree_and_msa;
  (have ? describe : describe.skip)('wasm present', () => {
    for (const cse of CASES) {
      test(cse.name, () => {
        const rowMap = new Map(cse.rows);
        const { history } = parseTreeAndMSA(cse.newick, rowMap, cse.alphabet);
        const ref = JSON.parse(serializeHistoryData(history)) as EngineHistoryData;
        const rustJson = mod!.engine_parse_tree_and_msa!(
          cse.newick, JSON.stringify(cse.rows), JSON.stringify(cse.alphabet), '-');
        expect(rustJson.startsWith('{"err"')).toBe(false);
        const got = JSON.parse(rustJson) as EngineHistoryData;
        assertSameHistoryData(got, ref);
      });
    }
  });
});

describe('N2: engine_history_to_stockholm == historyToStockholm (byte-for-byte)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_history_to_stockholm?: (
      historyJson: string, alphJson: string, namesJson: string, gap: string, wild: string) => string;
  } | null;
  const have = !!mod?.engine_history_to_stockholm;
  (have ? describe : describe.skip)('wasm present', () => {
    for (const cse of CASES) {
      test(cse.name, () => {
        const { history } = parseTreeAndMSA(cse.newick, new Map(cse.rows), cse.alphabet);
        const tsSto = historyToStockholm(history, cse.alphabet);
        const rustSto = mod!.engine_history_to_stockholm!(
          serializeHistoryData(history), JSON.stringify(cse.alphabet),
          JSON.stringify(denseNames(history)), '-', '*');
        expect(rustSto.startsWith('{"err"')).toBe(false);
        expect(rustSto).toBe(tsSto);   // byte-for-byte
      });
    }
  });
});

describe('N8: engine_builtin_protein_matrix == buildBuiltInMatrix (byte-for-byte q/pi)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_builtin_protein_matrix?: (name: string) => string;
  } | null;
  const have = !!mod?.engine_builtin_protein_matrix;
  (have ? describe : describe.skip)('wasm present', () => {
    // N8a = LG, N8b = Dayhoff/JTT/WAG (PAML strings).  mtREV/HIVb = N8c (out of named scope).
    for (const name of ['lg', 'dayhoff', 'jtt', 'wag'] as const) {
      test(`${name} q/pi (PAML order) == denseRateMatrixFromJSON(buildBuiltInMatrix("${name}"))`, () => {
        const tsRM = denseRateMatrixFromJSON(buildBuiltInMatrix(name));
        const tsPi = tsRM.getEqmProbs();
        const tsQ2d = tsRM.getMatrix().toArray() as number[][];
        const tsQ: number[] = [];
        for (const row of tsQ2d) for (const v of row) tsQ.push(v);
        const rustJson = mod!.engine_builtin_protein_matrix!(name);
        expect(rustJson.startsWith('{"err"')).toBe(false);
        const [rq, rpi] = JSON.parse(rustJson) as [number[], number[]];
        expect(rq.length).toBe(400);
        expect(rpi.length).toBe(20);
        expect(tsQ.length).toBe(400);
        for (let i = 0; i < 400; i++) expect(rq[i]).toBe(tsQ[i]);   // exact f64
        for (let i = 0; i < 20; i++) expect(rpi[i]).toBe(tsPi[i]);
      });
    }
  });
});

// N1-codon (GY94-b): the Rust codon tokenizer in parse_tree_and_msa (fixed-width tw=3) must build the SAME
// HistoryData as TS parseTreeAndMSA with codonAlphabet + tokenizeCodonRow.  The direct tokenizer-vs-TS check
// (whole-codon `---` gaps, `***` internal placeholders) underpinning the native `-m <codon.json>` path.
//
// ★ RE-BASELINED 2026-10-28 (owner-composition sweep) — THE REFERENCE WAS WRONG, not the expectation.
// This case used to call `parseTreeAndMSA(..., decodeChar = undefined, tokenizeRow = tokenizeCodonRow)`,
// i.e. the RAW `parseMSA`, whose gap test with NO `decodeChar` is `c === gapChar` — so a whole-codon
// `'---'` was NOT a gap and the row was DROPPED from `seqs` (seq_len 5 instead of 4).  That is not the
// semantics of the path this function implements: the native CLI's TS counterpart is
// `tolerantInput(codonAlphabet, strict)` → `decodeChar = decodeToken`, which maps an all-gap-char token
// to −1 via the central `isGapToken` ("a gap column is a run of gap characters (e.g. '---')",
// build-run.ts:366) — exactly what `io/mod.rs is_gap_token` now does after the sweep's fix.  So the
// reference is switched to the CLI-faithful decoder.  MEASURED consequence of the old Rust behaviour it
// was pinning: a gapped-codon run emitted disjoint per-leaf column blocks with ZERO homology while the
// TS CLI produced the correct MSA, both tiers exit 0 — a silent wrong answer, now gated by
// `native-cli-combination-matrix`'s "ingest: GAPPED codon (---) × gy94" cell.
describe('N1-codon: engine_parse_tree_and_msa(codon, 3-char tokens) == parseTreeAndMSA (content)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_parse_tree_and_msa?: (newick: string, rowsJson: string, alphJson: string, gap: string) => string;
  } | null;
  const have = !!mod?.engine_parse_tree_and_msa;
  (have ? describe : describe.skip)('wasm present', () => {
    const alphabet = codonAlphabet();
    const CODON_CASES: Array<{ name: string; newick: string; rows: [string, string][] }> = [
      {
        name: 'codon-4 gapped (whole-codon --- gaps)',
        newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
        rows: [
          ['A', 'TTTGGGAAA---GAT'], ['B', 'TTCGGAAAGCCCGAC'],
          ['C', 'TTAGGG---CCGGAT'], ['D', 'CTTGGGAAACCAGAA'],
        ],
      },
    ];
    for (const cse of CODON_CASES) {
      test(cse.name, () => {
        const rowMap = new Map(cse.rows);
        // The CLI-faithful decoder (see the RE-BASELINED note above): an all-gap-char token is a gap.
        const { decodeChar } = tolerantInput(alphabet, false);
        const { history } = parseTreeAndMSA(cse.newick, rowMap, alphabet, '-', decodeChar, (r) => tokenizeCodonRow(r));
        const ref = JSON.parse(serializeHistoryData(history)) as EngineHistoryData;
        const rustJson = mod!.engine_parse_tree_and_msa!(cse.newick, JSON.stringify(cse.rows), JSON.stringify(alphabet), '-');
        expect(rustJson.startsWith('{"err"')).toBe(false);
        const got = JSON.parse(rustJson) as EngineHistoryData;
        assertSameHistoryData(got, ref);
      });
    }
  });
});

// N2-codon (GY94-b): the Rust history_to_stockholm writer must WIDTH-MATCH gap/wild columns to the token
// width for a codon alphabet (absent → `---`, present-unobserved → `***`), matching TS historyToStockholm's
// `gapCol = gapChar.repeat(tokenWidth)`.  The N2 single-char gate only exercised tw=1; this caught the native
// binary writing single `-` gaps for absent codon columns (ragged output).
describe('N2-codon: engine_history_to_stockholm(codon) == historyToStockholm (byte-for-byte)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_history_to_stockholm?: (historyJson: string, alphJson: string, namesJson: string, gap: string, wild: string) => string;
  } | null;
  const have = !!mod?.engine_history_to_stockholm;
  (have ? describe : describe.skip)('wasm present', () => {
    const alphabet = codonAlphabet();
    const CODON_CASES: Array<{ name: string; newick: string; rows: [string, string][] }> = [
      {
        name: 'codon-4 (disjoint leaves through empty internals → --- / *** columns)',
        newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
        rows: [
          ['A', 'TTTGGGAAA---GAT'], ['B', 'TTCGGAAAGCCCGAC'],
          ['C', 'TTAGGG---CCGGAT'], ['D', 'CTTGGGAAACCAGAA'],
        ],
      },
    ];
    for (const cse of CODON_CASES) {
      test(cse.name, () => {
        const { history } = parseTreeAndMSA(cse.newick, new Map(cse.rows), alphabet, '-', undefined, (r) => tokenizeCodonRow(r));
        const tsSto = historyToStockholm(history, alphabet);
        const rustSto = mod!.engine_history_to_stockholm!(
          serializeHistoryData(history), JSON.stringify(alphabet), JSON.stringify(denseNames(history)), '-', '*');
        expect(rustSto.startsWith('{"err"')).toBe(false);
        expect(rustSto).toBe(tsSto);   // byte-for-byte (incl. the width-matched --- / *** columns)
      });
    }
  });
});
