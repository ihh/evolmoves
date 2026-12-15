/** The `insrate < delrate` support is REFUSED, never repaired.
 *
 *  `\secref{paramprior}`: at `insrate >= delrate` the TKF equilibrium length distribution
 *  `∝ (insrate/delrate)^n` is improper, so such a model specifies NO target distribution.
 *
 *  ⛔ Both tiers used to REWRITE a violating model to `insrate * 1.1` — TS with a warning, the
 *  native silently.  Every one of the nine shipped model files declared `insrate == delrate`,
 *  so the rewrite fired on ALL of them and `delrate` was a dead field across the whole corpus.
 *
 *  The repair is byte-NEUTRAL by construction: each file now DECLARES the value the clamp was
 *  producing.  That value is `0.011000000000000001` — the f64 `0.01 * 1.1` EXACTLY.  `0.011` is
 *  one ULP away and would silently re-baseline every chain that loads these files, which is
 *  what the bit-level test below exists to prevent.
 */
import { readFileSync } from 'node:fs';
import { indelDomainRefusal, DEFAULT_MU_RATIO } from '../evolbrew/build-run';

const MODELS = ['lg', 'ecm-rest', 'lg-c10', 'lg-c20', 'lg-c30',
                'lg-c40', 'lg-c50', 'lg-c60', 'prot1-4'] as const;

const read = (m: string) =>
  JSON.parse(readFileSync(`ts/__tests__/__data__/${m}.json`, 'utf8'));

describe('indel-rate domain', () => {
  it('every shipped model file declares insrate < delrate (none needs repair)', () => {
    expect(MODELS.length).toBe(9);                 // non-vacuity: the corpus is the whole corpus
    for (const m of MODELS) {
      const d = read(m);
      expect(typeof d.delrate).toBe('number');
      expect(d.insrate).toBeLessThan(d.delrate);
    }
  });

  /** ⛔ LOAD-BEARING.  If a file declared `0.011` instead, every assertion above still passes
   *  while the resolved mu moves by one ULP — a silent re-baseline of every chain. */
  it('the declared delrate is BIT-IDENTICAL to the clamp value 0.01*1.1', () => {
    const bits = (x: number) => { const b = Buffer.alloc(8); b.writeDoubleBE(x); return b.toString('hex'); };
    expect(bits(0.011)).not.toBe(bits(0.01 * DEFAULT_MU_RATIO));   // the check has power
    for (const m of MODELS) expect(bits(read(m).delrate)).toBe(bits(0.01 * DEFAULT_MU_RATIO));
  });

  it('the refusal message names both rates and the reason', () => {
    const msg = indelDomainRefusal(0.02, 0.01);
    expect(msg).toContain('improper at insrate >= delrate');
    expect(msg).toContain('0.02');
    expect(msg).toContain('0.01');
    expect(msg).toContain('refused rather than silently adjusted');
  });
});
