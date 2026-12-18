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

/** Every `kind` tag the reference REGISTERS a codec for, wherever it registers it. */
function liveReferenceSlotKinds(): Set<string> {
  const out = new Set<string>();
  const files = tsFiles(join(ROOT, 'ts'));
  for (const f of files) {
    const src = readFileSync(f, 'utf8');
    for (const m of src.matchAll(/registerSlotCodec\(\s*([A-Za-z0-9_'"]+)/g)) {
      const tok = m[1];
      if (tok === 'kind') continue; // the definition of registerSlotCodec itself
      if (/^['"]/.test(tok)) {
        out.add(tok.slice(1, -1));
        continue;
      }
      // a CONSTANT argument (the two plugin registrations) — resolve it in the same file
      const c = src.match(new RegExp(`${tok}\\s*=\\s*'([^']+)'`));
      if (c) out.add(c[1]);
      else throw new Error(`cannot resolve the kind constant ${tok} in ${f}`);
    }
  }
  return out;
}

/** The kinds this Rust build can emit, read out of `SlotValue::KINDS`. */
function rustSlotKinds(): Set<string> {
  const src = readFileSync(join(ROOT, 'rust', 'src', 'engine', 'slots.rs'), 'utf8');
  const i = src.indexOf('pub const KINDS');
  expect(i).toBeGreaterThan(-1);
  const body = src.slice(i, src.indexOf('];', i));
  return new Set([...body.matchAll(/"([^"]+)"/g)].map((m) => m[1]));
}

describe('the slot VALUE SPACE matches the live reference', () => {
  /**
   * ⛔⛔ **THE REGISTRY IS EXTENSIBLE AND THE REFERENCE EXTENDS IT — the port read it as one
   * file's four.** ✔ MEASURED: `registerSlotCodec(` is called **six** times across **three**
   * files, and two of those are PLUGINS (`ts/ancestral-sampling.ts` → `AncestralSeqs`,
   * `ts/indel-ordering.ts` → `BranchPaths`), not the core `ts/priors.ts`. `SlotValue` had the
   * four core kinds and a doc comment asserting that set was exactly the registry.
   *
   * ⇒ this test is why that claim is now a CHECKED FACT. It would have failed naming both missing
   * kinds; a comment could not, which is the entire argument for having it.
   */
  it('registers the same KINDS, in both directions', () => {
    const live = liveReferenceSlotKinds();
    const rust = rustSlotKinds();
    // ⛔ NON-VACUITY: a scraper that matched nothing would make two empty sets agree. The floor is
    //    the four CORE kinds, so it still fails if the plugin scrape breaks.
    expect(live.size).toBeGreaterThanOrEqual(5);
    expect(rust.size).toBeGreaterThanOrEqual(5);
    const missing = [...live].filter((k) => !rust.has(k)).sort();
    const stale = [...rust].filter((k) => !live.has(k)).sort();
    expect({ missing, stale }).toEqual({ missing: [], stale: [] });
  });

  /**
   * ⚠ And the plugin half is pinned SEPARATELY, because it is the half that was missed: a scrape
   * that silently stopped resolving constant-valued kinds would leave the set equality above
   * passing against a four-kind reference, which is exactly the state this increment found.
   */
  it('includes the two kinds registered by PLUGINS rather than by the core', () => {
    const live = liveReferenceSlotKinds();
    expect([...live].sort()).toEqual(expect.arrayContaining(['AncestralSeqs', 'BranchPaths']));
    const core = readFileSync(join(ROOT, 'ts', 'priors.ts'), 'utf8');
    expect(core).not.toContain('AncestralSeqs');
    expect(core).not.toContain('BranchPaths');
  });
});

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
