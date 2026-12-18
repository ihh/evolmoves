/**
 * ★★ **THE FROZEN SLOT VOCABULARY IS FAITHFUL TO THE LIVE REFERENCE — the half of the census that
 * dies with the TypeScript, and is the reason the other half can be frozen at all.**
 *
 * `rust/src/engine/slots.rs` carries `REFERENCE_SLOT_NAMES`, a transcription of every slot name the
 * reference declares, and a cargo census refuses any Rust-declared name that is not in it. That
 * census has to be frozen: a guard that reads `ts/` cannot outlive `ts/`. What a freeze cannot do
 * is prove it was faithful on the day it was taken — so this test does that, for as long as the
 * reference exists. The W2-5 shape: the durable half is the frozen list, the cross-tier half is
 * what certifies the freeze.
 *
 * ⛔ **WHY THE VOCABULARY MATTERS.** A slot name is the key a checkpoint, a linkage spec and a
 * cross-tier state comparison all use. ✔ MEASURED 2026-12-18, before the rename: **9 of 24**
 * names the Rust residents declared existed NOWHERE in the reference — six plain renames, two
 * under a nested namespace, and one (`mixdom.domains`) a different state DECOMPOSITION entirely,
 * one flat interleaved array where the reference has three separately-shaped slots. The
 * `SampledSlots` doc asserted the opposite throughout.
 */
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';

const ROOT = join(__dirname, '..', '..');

function tsFiles(dir: string, out: string[] = []): string[] {
  for (const e of readdirSync(dir)) {
    if (e === 'node_modules' || e === '.git') continue;
    const p = join(dir, e);
    if (statSync(p).isDirectory()) tsFiles(p, out);
    else if (p.endsWith('.ts') || p.endsWith('.tsx')) out.push(p);
  }
  return out;
}

/** Every dotted slot name the reference declares, from its `*_SLOT…` constants and `slotName:` literals. */
function liveReferenceSlotNames(): Set<string> {
  const out = new Set<string>();
  for (const f of tsFiles(join(ROOT, 'ts'))) {
    const src = readFileSync(f, 'utf8');
    for (const re of [/_SLOT[A-Z_]*\s*=\s*'([^']+)'/g, /slotName:\s*'([^']+)'/g]) {
      for (const m of src.matchAll(re)) if (/^[a-zA-Z][a-zA-Z0-9]*\./.test(m[1])) out.add(m[1]);
    }
  }
  return out;
}

/** The frozen transcription, read out of the Rust source. */
function frozenNames(): Set<string> {
  const src = readFileSync(join(ROOT, 'rust', 'src', 'engine', 'slots.rs'), 'utf8');
  const i = src.indexOf('const REFERENCE_SLOT_NAMES');
  expect(i).toBeGreaterThan(-1);
  const body = src.slice(i, src.indexOf('];', i));
  return new Set([...body.matchAll(/"([^"]+)"/g)].map((m) => m[1]));
}

describe('the frozen slot vocabulary matches the live reference', () => {
  it('is faithful in BOTH directions, as sets', () => {
    const live = liveReferenceSlotNames();
    const frozen = frozenNames();
    // ⛔ NON-VACUITY FIRST: two empty sets are equal, and a broken extractor on either side would
    //    otherwise make this the strongest-looking test in the file while asserting nothing.
    expect(live.size).toBeGreaterThan(90);
    expect(frozen.size).toBeGreaterThan(90);
    const missing = [...live].filter((n) => !frozen.has(n)).sort();
    const stale = [...frozen].filter((n) => !live.has(n)).sort();
    expect({ missing, stale }).toEqual({ missing: [], stale: [] });
  });
});
