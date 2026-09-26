# BEAST2 example configs → EvolMoves

A small library of **valid, canonical BEAST2 XML** analyses, each paired with a
`.expected` file describing the EvolMoves CLI the converter
(`ts/io/beast-import.ts`, `beastToEvolMoves`) produces. They are kept small (a
handful of short taxa) so they parse instantly and drive the converter tests in
`ts/__tests__/io-beast-xml.test.ts`.

| File | Analysis | Target EvolMoves flags |
|---|---|---|
| `a-constant-coalescent-hky.xml` | Constant-coalescent + strict clock + HKY (the classic contemporaneous phylogenetics run) | `--time-tree --gtr --strict-clock` |
| `b-exponential-growth-coalescent.xml` | Exponential-growth coalescent (growth rate off dated genomes) | `--growth-coalescent-exp --gtr --dates` |
| `c-bdsky-serial-epi.xml` | Birth-death skyline SERIAL (genomic-epi R_e(t), dated tips) | `--bdsky --bdsky-intervals 3 --gtr --dates` |
| `d-yule-relaxed-clock.xml` | Yule pure-birth + UCLN relaxed clock | `--yule --gtr` |
| `e-gtr-gamma-invariant.xml` | GTR + Γ(4) + invariant sites | `--gtr --gamma 4 --invariable` |
| `f-codon-gy94-dnds.xml` | Codon GY94 dN/dS (Ka/Ks) + strict clock | `--sample-gy-omega --strict-clock` (with a 61-codon `-m`) |
| `g-dated-tip-coalescent.xml` | Heterochronous constant coalescent (tip-dating) | `--time-tree --gtr --dates` |
| `h-mascot-structured-coalescent.xml` | Mascot structured coalescent (phylogeography) | `--masco --masco-deme-data --gtr` |
| `i-calibrated-yule-mrca.xml` | Yule + monophyly-constrained lognormal node-age calibration (divergence dating) | `--yule --gtr --calibrate` |
| `j-strict-clock-gtr.xml` | Constant-coalescent + STRICT clock + GTR (strict clock, not the default UCLN relaxed) | `--time-tree --gtr --strict-clock` |
| `k-branch-site-omega.xml` | Codon branch-SITE model (Yang-Nielsen model A / PAML branch-site test) | `--branch-site-omega geneA,geneB` (with a 61-codon `-m`) |
| `l-branch-omega-tworatio.xml` | Codon TWO-RATIO branch model (PAML two-ratio / branch test) | `--branch-omega geneA,geneB` (with a 61-codon `-m`) |
| `m-coalescent-relaxed-clock.xml` | Constant coalescent + UCLN **relaxed** clock + GTR, dated tips (the dated-genome combo; NOT a strict clock) | `--time-tree --gtr --dates` |

## Running the converter

**The `evolmoves import <xml>` subcommand wraps this converter** — it parses the
XML, runs `beastToBuilderConfig`, and writes a runnable `manifest.json` plus the
`input.sto` / `dates.tsv` / `trait.tsv` sidecars (repointing the manifest option
values at the written files), printing the warnings + unsupported-construct list
to stderr:

```sh
evolmoves import a-constant-coalescent-hky.xml -o run/     # writes run/manifest.json + run/input.sto ...
evolmoves launch run/manifest.json                         # runs it (bit-identical replay)
```

The corpus is exercised end-to-end by `ts/__tests__/cli-beast-import.test.ts`
(the CLI) and `ts/__tests__/beast-roundtrip-corpus.test.ts` (every XML →
`BuilderConfig` → `validateComposition` → `RunManifest`, cross-checked against
each `.expected`).

You can also call the converter directly as a library function. From a Node/tsx script:

```ts
import { parseBeastXML } from '../ts/io/beast-xml';
import { beastToEvolMoves, cliString } from '../ts/io/beast-import';
import * as fs from 'fs';

const parsed = parseBeastXML(fs.readFileSync('a-constant-coalescent-hky.xml', 'utf8'));
const conv = beastToEvolMoves(parsed);

fs.writeFileSync('input.fasta', conv.alignmentFasta);   // the alignment (warm-start with `evolmoves init`)
if (conv.datesTSV) fs.writeFileSync('dates.tsv', conv.datesTSV);
if (conv.traitTSV) fs.writeFileSync('trait.tsv', conv.traitTSV);
console.log(cliString(conv, { input: 'input.sto', model: 'model.json' }));
for (const w of conv.warnings) console.warn('WARN:', w);
for (const u of conv.unsupported) console.warn('UNSUPPORTED:', u.construct, '—', u.reason);
```

The returned `BeastConversion` carries:

- `alignmentFasta` — the BEAST `<sequence>` rows as FASTA (feed to `evolmoves
  init` for a warm-start, or `toStockholm(rows, newick)` to embed a starting
  tree in a `#=GF NH` Stockholm file that `evolmoves mcmc` reads directly);
- `datesTSV` / `traitTSV` — the tip-date / discrete-trait sidecar TSVs;
- `startingNewick` — a fixed/starting tree if the XML gives one;
- `flags` — the EvolMoves CLI flags;
- `warnings` — non-fatal notes (fixed-alignment reminder, partial mappings);
- `unsupported` — BEAST constructs with no EvolMoves equivalent.

## Important: EvolMoves co-samples the alignment

BEAST runs on a **fixed** alignment. EvolMoves **jointly samples the alignment
and the tree**. The converter warns about this on every conversion. To
reproduce BEAST's fixed-alignment behaviour, append to `evolmoves mcmc`:

```
--electric-monk
```

For an imported manifest, set `options.electricMonk` to `true` before `launch`.
This holds the alignment fixed, treats gaps as missing data, and switches off
the indel likelihood while retaining non-realigning tree and parameter moves.
Original columns are preserved with a supplied tree or a tree-less BioNJ warm start.

See `doc/beast-compatibility-matrix.md` for the full construct-by-construct
status table (full / partial / unsupported).
