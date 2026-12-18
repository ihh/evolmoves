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

/**
 * ⛔ A PRODUCTION `.set('x.y', …)`/`.get('x.y')` literal that is NOT a state slot. The pattern is
 * receiver-agnostic — it cannot tell `extra.set` from `leafAnnotations.get` — so the one false
 * positive is DECLARED with its reason rather than quietly filtered by a cleverer regex that the
 * next reader cannot audit. A name that disappears makes this list STALE and the test fails.
 */
const NOT_A_STATE_SLOT: Array<[string, string]> = [
  ['sampling.date', 'a LEAF ANNOTATION feature key (`history.leafAnnotations.get`), not a `ChainState.extra` slot'],
];

/**
 * Every dotted slot name the reference declares.
 *
 * ⛔⛔ **THE THIRD IDIOM WAS MISSING AND BOTH TIERS WERE BLIND THE SAME WAY.** The original scrape
 * looked for `*_SLOT… = '…'` constants and `slotName: '…'` schema entries. ✔ MEASURED: a
 * SYSTEM-OWNED slot is set by a MOVE with a bare literal — `extra.set('tree.nodeTimes', …)` — and
 * belongs to no term's `stateSchema`, so four production slots (`tree.nodeTimes`,
 * `tree.clockRates`, `tree.root`, `rates.invariantFraction`) were in NEITHER the frozen list nor
 * the live extraction. A two-sided set comparison cannot catch a blind spot its two sides share,
 * which is the one failure mode this shape has.
 *
 * ⚠ The third pattern is scoped to PRODUCTION files. The first two are not, and the frozen list
 * accordingly carries some of the reference's own test slots (`toy.counter`, `legacy.slot`,
 * `test.subScale`); widening the new one the same way would add a dozen more fixtures to a
 * vocabulary that is supposed to be the port's target. ⬜ Pruning the existing ones is a change to
 * a FROZEN transcription and is named in the plan, not done here.
 */
function liveReferenceSlotNames(): Set<string> {
  const out = new Set<string>();
  const notSlots = new Set(NOT_A_STATE_SLOT.map(([n]) => n));
  for (const f of tsFiles(join(ROOT, 'ts'))) {
    const src = readFileSync(f, 'utf8');
    for (const re of [/_SLOT[A-Z_]*\s*=\s*'([^']+)'/g, /slotName:\s*'([^']+)'/g]) {
      for (const m of src.matchAll(re)) if (/^[a-zA-Z][a-zA-Z0-9]*\./.test(m[1])) out.add(m[1]);
    }
    if (f.includes('__tests__') || f.includes('experiments')) continue;
    for (const m of src.matchAll(/\.(?:set|get)\(\s*'([a-zA-Z][a-zA-Z0-9]*\.[a-zA-Z][a-zA-Z0-9.]*)'/g)) {
      if (!notSlots.has(m[1])) out.add(m[1]);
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


/** Resolve a slot-name token: a quoted literal, or a CONSTANT defined anywhere in `ts/`. */
function resolveSlotToken(tok: string, own: string, all: Map<string, string>): string | undefined {
  if (tok.startsWith("'")) return tok.slice(1, -1);
  for (const src of [own, ...all.values()]) {
    const m = src.match(new RegExp(`\\b${tok}\\s*=\\s*'([^']+)'`));
    if (m) return m[1];
  }
  return undefined;
}

/**
 * Every slot name a TS file declares.
 *
 * ⚠ **THREE idioms, and the third was found the same way the second was** — by a census failing on
 * a resident that declared more than its mapped file appeared to. A term uses `slotName: …` in its
 * `stateSchema`; the SYSTEM-OWNED slots instead live in `TREE_STATE_SLOT_SPECS`
 * (`ts/tree-state.ts`) as object KEYS with a `kind` — *"reserved names; system-managed by the
 * runner, not claimed by terms"*. A scraper that knows only the first idiom reports the second's
 * slots as Rust inventions.
 */
function termSlots(files: string[], all: Map<string, string>): Set<string> {
  const out = new Set<string>();
  for (const f of files) {
    const src = all.get(f);
    if (src === undefined) throw new Error(`TERM_SLOT_SOURCES names ${f}, which does not exist`);
    for (const m of src.matchAll(/slotName:\s*('[^']+'|[A-Za-z0-9_]+)/g)) {
      const name = resolveSlotToken(m[1], src, all);
      // a `slotName: <variable>` that resolves to no literal is a generic helper, not a declaration
      if (name !== undefined && name.includes('.')) out.add(name);
    }
    // the system-owned registry shape: `'tree.nodeTimes': { kind: 'RealMap', … }`
    for (const m of src.matchAll(/'([a-z][A-Za-z0-9]*\.[A-Za-z0-9.]+)':\s*\{\s*\n?\s*kind:/g)) {
      out.add(m[1]);
    }
  }
  return out;
}

/**
 * ⛔ A slot the mapped reference file declares that the Rust resident correctly does NOT, with the
 * reason. One entry, and it is a genuine mutual exclusion rather than a gap: `TREE_STATE_SLOT_SPECS`
 * says so itself — `tree.branchLengths` is *"Mode-1 … mutually exclusive with the Mode-2
 * `tree.nodeTimes` + `tree.clockRates` slots"* — and `Mode2State` exists only in Mode 2.
 */
const TERM_SLOT_EXCLUSIONS: Array<[string, string, string]> = [
  ['Mode2State', 'tree.branchLengths',
   'the MODE-1 free-branch-length slot; TREE_STATE_SLOT_SPECS declares it mutually exclusive with the Mode-2 tree.nodeTimes + tree.clockRates pair, and Mode2State exists only in Mode 2'],
];

/** The slots one Rust resident declares, read out of its `slot_names` body. */
function rustResidentSlots(ty: string): Set<string> {
  const files = ['slots.rs', 'mixdom.rs', 'summed_out.rs', 'trait_ctmc.rs',
                 'timetree/state.rs', 'submodels/config.rs', 'submodels/tkfdp.rs'];
  for (const f of files) {
    const src = readFileSync(join(ROOT, 'rust', 'src', 'engine', f), 'utf8');
    const i = src.indexOf(`SampledSlots for ${ty} `);
    if (i < 0) continue;
    const a = src.indexOf('fn slot_names', i);
    const b = src.indexOf('fn sampled_slots', a);
    return new Set([...src.slice(a, b).matchAll(/"([^"]+)"/g)].map((m) => m[1]));
  }
  throw new Error(`no SampledSlots impl found for ${ty}`);
}

/**
 * ⛔⛔ **THE PER-TERM MAP — the census that found CAT (1 slot declared, 4 held) and `mix.normalize`.**
 *
 * The estate-wide name census compares the two tiers' slot vocabularies as flat SETS, so a resident
 * that declares three of its term's four slots passes: the fourth is declared by somebody. ⇒ the
 * comparison has to be PER TERM, and that needs a map from a Rust resident to the reference file(s)
 * that register its term's `stateSchema`.
 *
 * ⚠ It is a hand-written map and therefore the drift class this repo keeps paying for — which is
 * why every entry is CHECKED on both sides: a stale Rust type throws, a stale TS path throws, and a
 * mismatch in either direction fails naming the slot. A row cannot rot silently.
 */
const TERM_SLOT_SOURCES: Array<[string, string[]]> = [
  ['GtrModel', ['ts/substmodels/gtr-blockgibbs.ts']],
  ['CMixtureResident', ['ts/substmodels/cmixture.ts']],
  ['CatResident', ['ts/cluster/cat.ts']],
  ['Gy94Model', ['ts/substmodels/goldman-yang.ts']],
  ['RaserModel', ['ts/substmodels/raser.ts']],
  ['SiteNuResident', ['ts/substmodels/raser-persite.ts']],
  ['SiteOmegaResident', ['ts/substmodels/codon-site-omega.ts']],
  ['BranchOmegaResident', ['ts/substmodels/branch-omega.ts']],
  ['BranchSiteOmegaResident', ['ts/substmodels/branch-site-omega.ts']],
  ['MutSelModel', ['ts/substmodels/mutsel.ts']],
  ['MutSelSitesResident', ['ts/substmodels/mutsel-sites.ts']],
  ['PartitionResident', ['ts/substmodels/partition-rate.ts']],
  ['TraitModel', ['ts/phylogeo/trait-ctmc.ts']],
  ['SummedOutResident', ['ts/ancestral-sampling.ts']],
  ['TkfDpResident', ['ts/cluster/column-crp.ts']],
  // ⚠ TWO files, because the port FOLDED a composable wrapper into one model: the reference's
  // `withIndelOrdering` owns `indel.ordering` and composes with any indel model, while the port
  // keeps psi as a field of `MixDomResident`.
  ['MixDomResident', ['ts/substmodels/mixdom-train.ts', 'ts/indel-ordering.ts']],
  // ⚠ THIRTEEN files, because the port folded the reference's TWELVE separate tree-prior terms
  // (plus the system-owned tree-state slots) into ONE 216-field `Mode2State`. Its `slot_names`
  // dispatches on `tree_prior_kind`, so the set it CAN declare is the union over every prior.
  ['Mode2State', [
    'ts/tree-state.ts',
    'ts/timetree/coalescent.ts', 'ts/timetree/yule.ts', 'ts/timetree/growth-coalescent.ts',
    'ts/timetree/birth-death.ts', 'ts/timetree/fbd.ts', 'ts/timetree/bdsky.ts',
    'ts/timetree/bdsir.ts', 'ts/timetree/phydyn.ts', 'ts/timetree/epiinf.ts',
    'ts/timetree/bdmm.ts', 'ts/phylogeo/mascot.ts', 'ts/timetree/seir-phydyn.ts',
  ]],
];

describe('each resident declares its own term\'s slots', () => {
  it('matches the reference term for term, both directions', () => {
    const all = new Map<string, string>();
    for (const f of tsFiles(join(ROOT, 'ts'))) {
      all.set(f.slice(ROOT.length + 1), readFileSync(f, 'utf8'));
    }
    const problems: string[] = [];
    for (const [ty, files] of TERM_SLOT_SOURCES) {
      const live = termSlots(files, all);
      for (const [exTy, exName, why] of TERM_SLOT_EXCLUSIONS) {
        if (exTy !== ty) continue;
        // ⛔ STALE if the reference stops declaring it — an exclusion must not outlive its subject
        if (!live.has(exName)) problems.push(`${ty}: exclusion '${exName}' is STALE (${why})`);
        live.delete(exName);
      }
      const rust = rustResidentSlots(ty);
      // ⛔ NON-VACUITY per row: a file whose scrape found nothing would make the row pass silently.
      if (live.size === 0) problems.push(`${ty}: scraped NO slots from ${files.join(', ')}`);
      const missing = [...live].filter((n) => !rust.has(n)).sort();
      const extra = [...rust].filter((n) => !live.has(n)).sort();
      if (missing.length) problems.push(`${ty} does not declare ${JSON.stringify(missing)}`);
      if (extra.length) problems.push(`${ty} declares ${JSON.stringify(extra)}, which its term does not`);
    }
    expect(problems).toEqual([]);
    // ⛔ NON-VACUITY for the table as a whole, not just per row.
    expect(TERM_SLOT_SOURCES.length).toBeGreaterThanOrEqual(17);
  });

  /**
   * ⛔ And the MAP itself must not go stale — the hole a hand-written table always has. A NEW
   * resident that nobody adds a row for would simply not be compared, so the census would keep
   * passing while the thing it exists to check stopped being checked.
   */
  it('covers every production SampledSlots implementor', () => {
    const files = ['slots.rs', 'mixdom.rs', 'summed_out.rs', 'trait_ctmc.rs',
                   'timetree/state.rs', 'submodels/config.rs', 'submodels/tkfdp.rs'];
    const live = new Set<string>();
    for (const f of files) {
      const whole = readFileSync(join(ROOT, 'rust', 'src', 'engine', f), 'utf8');
      // production only: an impl inside a `#[cfg(test)]` module is a synthetic census fixture
      const cut = whole.indexOf('#[cfg(test)]');
      const src = cut < 0 ? whole : whole.slice(0, cut);
      for (const m of src.matchAll(/SampledSlots for (\w+)/g)) live.add(m[1]);
    }
    const mapped = new Set(TERM_SLOT_SOURCES.map(([ty]) => ty));
    expect(live.size).toBeGreaterThanOrEqual(17);
    const unmapped = [...live].filter((t) => !mapped.has(t)).sort();
    const stale = [...mapped].filter((t) => !live.has(t)).sort();
    expect({ unmapped, stale }).toEqual({ unmapped: [], stale: [] });
  });
});

describe('the frozen slot vocabulary matches the live reference', () => {
  it('declares its one non-slot false positive, and that declaration goes stale', () => {
    const prod = tsFiles(join(ROOT, 'ts'))
      .filter((f) => !f.includes('__tests__') && !f.includes('experiments'))
      .map((f) => readFileSync(f, 'utf8'))
      .join('\n');
    expect(NOT_A_STATE_SLOT.length).toBeGreaterThan(0);
    for (const [name, why] of NOT_A_STATE_SLOT) {
      expect(prod).toContain(`'${name}'`); // STALE if the reference stops using it
      expect(why.length).toBeGreaterThan(40); // a reason, not a label
    }
  });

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
