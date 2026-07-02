# BEAST2 example configs → EvolMoves

A small library of **valid, canonical BEAST2 XML** analyses, each paired with a
`.expected` file describing the EvolMoves CLI the converter
(`ts/io/beast-import.ts`, `beastToEvolMoves`) produces. They are kept small (a
handful of short taxa) so they parse instantly and drive the converter tests in
`ts/__tests__/io-beast-xml.test.ts`.

| File | Analysis | Target EvolMoves flags |
|---|---|---|
| `a-constant-coalescent-hky.xml` | Constant-coalescent + strict clock + HKY (the classic contemporaneous phylogenetics run) | `--time-tree --gtr` |
| `b-exponential-growth-coalescent.xml` | Exponential-growth coalescent (growth rate off dated genomes) | `--growth-coalescent-exp --gtr --dates` |
| `c-bdsky-serial-epi.xml` | Birth-death skyline SERIAL (genomic-epi R_e(t), dated tips) | `--bdsky --bdsky-intervals 3 --gtr --dates` |
| `d-yule-relaxed-clock.xml` | Yule pure-birth + UCLN relaxed clock | `--yule --gtr` |
| `e-gtr-gamma-invariant.xml` | GTR + Γ(4) + invariant sites | `--gtr --gamma 4 --invariable` |
| `f-codon-gy94-dnds.xml` | Codon GY94 dN/dS (Ka/Ks) | `--sample-gy-omega` (with a 61-codon `-m`) |
| `g-dated-tip-coalescent.xml` | Heterochronous constant coalescent (tip-dating) | `--time-tree --gtr --dates` |
| `h-mascot-structured-coalescent.xml` | Mascot structured coalescent (phylogeography) | `--masco --masco-deme-data --gtr` |
| `i-calibrated-yule-mrca.xml` | Yule + monophyly-constrained lognormal node-age calibration (divergence dating) | `--yule --gtr --calibrate` |

## Running the converter

The converter is a library function today (a future `evolmoves import`
subcommand will wrap it). From a Node/tsx script:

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
reproduce BEAST's fixed-alignment behaviour, append:

```
--weight-align 0 --weight-branch 0 --weight-node 0 --weight-spra 0 --weight-spr 0 --weight-nnia 0 --weight-nni 0
```

See `doc/beast-compatibility-matrix.md` for the full construct-by-construct
status table (full / partial / unsupported).
