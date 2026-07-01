/**
 * Generate the bundled EvolMoves ECMrest codon model JSON from the Holmes-lab
 * `historian/model/codon/ECMrest.json` (byte-symbol) + `ECMrest.dat` (codon
 * order).  Run with:
 *
 *   npx tsx scripts/generate-ecm-rest.ts \
 *     /home/yam/historian/model/codon/ECMrest.json \
 *     /home/yam/historian/model/codon/ECMrest.dat \
 *     ts/__tests__/__data__/ecm-rest.json
 *
 * The codon order is parsed FROM ECMrest.dat's header (the `TTT TTC TTA …` list)
 * and cross-checked against the module's {@link STANDARD_CODON_ORDER}; numbers
 * are copied programmatically (no hand transcription).
 */

import * as fs from 'fs';
import { convertHolmesCodonModel, HolmesCodonModelJSON } from '../ts/substmodels/ecm-convert';
import { STANDARD_CODON_ORDER } from '../ts/substmodels/codon';

/** Parse the 61-codon KGH07 order out of the `ECMrest.dat` trailer.  The dat
 *  file ends (before the prose) with the codon list `TTT TTC TTA … GGG`; scan
 *  for all 3-letter A/C/G/T tokens, in file order. */
function parseCodonOrderFromDat(datText: string): string[] {
  const tokens = datText.match(/\b[ACGT]{3}\b/g) ?? [];
  if (tokens.length !== 61) {
    throw new Error(
      `parseCodonOrderFromDat: found ${tokens.length} codon tokens, expected 61.`);
  }
  return tokens;
}

function main(): void {
  const [, , srcJsonPath, datPath, outPath] = process.argv;
  if (!srcJsonPath || !datPath || !outPath) {
    throw new Error(
      'usage: tsx scripts/generate-ecm-rest.ts <ECMrest.json> <ECMrest.dat> <out.json>');
  }
  const src: HolmesCodonModelJSON = JSON.parse(fs.readFileSync(srcJsonPath, 'utf-8'));
  const datOrder = parseCodonOrderFromDat(fs.readFileSync(datPath, 'utf-8'));

  // Cross-check the .dat-derived order against the module's baked order.
  for (let i = 0; i < 61; i++) {
    if (datOrder[i] !== STANDARD_CODON_ORDER[i]) {
      throw new Error(
        `codon-order mismatch at index ${i}: ECMrest.dat='${datOrder[i]}' vs ` +
        `STANDARD_CODON_ORDER='${STANDARD_CODON_ORDER[i]}'`);
    }
  }

  const out = convertHolmesCodonModel(src, datOrder);
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + '\n');
  process.stderr.write(
    `Wrote ${outPath}: 61-codon ECMrest model (alphabet array, ` +
    `${Object.keys(out.rootprob).length} freqs, indel λ=${out.insrate} μ=${out.delrate} ` +
    `r=${out.insextprob}).\n`);
}

main();
