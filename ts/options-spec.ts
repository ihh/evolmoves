/**
 * Single-source CLI option registry (web-readiness §8).
 *
 * One declarative {@link OptionSpec} per CLI option.  Every other option surface
 * is a PROJECTION of this registry, so each option is declared exactly once:
 *   - the commander generator (`applyOptionSpecs` in `cli/evolmoves.ts`) registers
 *     the flags — replacing the inline `.option()` calls;
 *   - {@link parseOptions} coerces raw commander strings to typed values, driven
 *     by `kind`/`choices` (the same coercion the web form will use);
 *   - the run-manifest valid-key set is derived from the `mcmc` specs;
 *   - the web config form reads `kind`/`choices`/`group` to build controls.
 *
 * This module is PLATFORM-AGNOSTIC and browser-safe: its only import is the
 * generated sibling `./options-spec.generated`, which is pure data (no
 * `commander`, no `fs`).  Keep it that way — the CLI-only projection
 * (`applyOptionSpecs`) lives in the CLI layer, not here.
 *
 * ★ The 484 entries themselves are **AUTHORED IN RUST** since 2026-11-29
 * (`rust/src/cli/options_spec_table.rs`) and emitted here by
 * `npm run gen:options-spec`; this file contributes the TYPES, the coercion
 * helpers, and the two function-valued `parseArg` fields that data cannot carry.
 * `cli.test.ts` + `cli-manifest-drift.test.ts` still pin that the generated
 * commander surface matches the hand-written `.option()` chains it replaced.
 */

import { OPTION_SPECS_DATA } from './options-spec.generated';

export type OptionKind = 'int' | 'number' | 'string' | 'enum' | 'boolean' | 'file';

export type CommandName =
  | 'mcmc' | 'init' | 'consensus-alignment' | 'consensus-tree'
  | 'score-msa' | 'posterior-predictive' | 'marginal-likelihood'
  | 'model-finder' | 'calibrate-weights';

export interface OptionSpec {
  /** Which subcommand registers this option. */
  command: CommandName;
  /** camelCase attribute commander derives from the long flag (`opts[key]`). */
  key: string;
  /** Exact commander flags string, e.g. `'-i, --input <file>'`, `'--mixfrag [file]'`,
   *  `'--no-gtr-normalize'`.  Encodes short+long, value placeholder, and negation. */
  cliFlag: string;
  /** Coercion + form-control kind.  `int`/`number` → numeric; `enum` → `choices`;
   *  `file` → upload/paste widget; `boolean` → flag/toggle.  (Non-`mcmc` kinds are
   *  form metadata only — `parseOptions` coerces the `mcmc` command.) */
  kind: OptionKind;
  /** Help/form grouping (mirrors the old section-comment headers). */
  group: string;
  /** Commander description (the help text / form tooltip). */
  help: string;
  /** REQUIRED role of this option in a POSTED ledger manifest (see `ledger/ledger-safe.ts`).  A posted
   *  manifest declares WHAT the result is, not HOW to compute it.
   *  `'binding'`     = defines the sampled trajectory — model / alphabet / moves / priors / seed /
   *                    iteration-count / tier / dates / inputs / algorithm+sampling terms.  Belongs in the
   *                    posted manifest; a block computed under it can be independently re-run.
   *  `'non-binding'` = does NOT affect the trajectory — output sinks, recording (thinning / burn-in),
   *                    display (quiet / verbose), run-control / stop, execution / perf tuning.  Harmless
   *                    noise in a posted manifest (the client warns but still posts).
   *  `'tier-forcing'`= forces a specific, unenforceable / uncheckable compute backend (e.g. `--gpu`).  It
   *                    must NOT appear in a posted manifest (the client DECLINES to post) — the backend is
   *                    already recorded in the block's platform attestation.
   *  Every `OPTION_SPEC` MUST set this explicitly — `ledger-safe-classification.test.ts` fails otherwise,
   *  so a new option is FORCED to be classified (the anti-drift guard). */
  manifestRole: 'binding' | 'non-binding' | 'tier-forcing';
  /** RAW commander default, verbatim (the string commander registers, e.g. `'42'`,
   *  `'Infinity'`).  Omitted when the option has no default.  The TYPED default for
   *  the form is `parseOptions`-of-this, so there is exactly one default to drift. */
  default?: string;
  /** `requiredOption` — must be present (vs a defaultable `option`). */
  mandatory?: boolean;
  /** Allowed values for `kind:'enum'` (parseOptions falls back to `default`). */
  choices?: string[];
  /** Custom commander argParser (rare; e.g. `parseFloat`).  Browser-safe pure fn. */
  parseArg?: (value: string) => unknown;
}

/**
 * The registry — **GENERATED**, re-exported here with its two function-valued fields reattached.
 *
 * ★ **Authorship moved to Rust on 2026-11-29** (owner decision). The 484 entries used to be written
 * out longhand in this file and dumped INTO the Rust tree; the authored source is now
 * `rust/src/cli/options_spec_table.rs`, and `npm run gen:options-spec` emits
 * `./options-spec.generated.ts` from it. Edit the Rust table, regenerate, commit both.
 *
 * ⚠ **`parseArg` cannot be generated** — it is a FUNCTION, and the generated module is data (the same
 * reason the dump has always carried the note "minus parseArg"). The two specs that take one get it
 * reattached below, keyed by `command:key` so a renamed option fails loudly rather than silently losing
 * its parser.
 *
 * Order is preserved exactly: it is the commander registration order, which determines `--help`
 * listing order.
 */
const PARSE_ARG: Readonly<Record<string, ((value: string) => unknown) | undefined>> = {
  'consensus-alignment:gapFactor': parseFloat,
  'consensus-alignment:matchProbThreshold': parseFloat,
};

export const OPTION_SPECS: OptionSpec[] = OPTION_SPECS_DATA.map((s) => {
  const parseArg = PARSE_ARG[`${s.command}:${s.key}`];
  return parseArg ? { ...s, parseArg } : { ...s };
});

// ⛔ A `parseArg` entry naming a spec that no longer exists would silently stop being applied — the
//    generated data would simply not contain that key, and nothing else checks. Fail at module load.
for (const id of Object.keys(PARSE_ARG)) {
  const [command, key] = id.split(':');
  if (!OPTION_SPECS_DATA.some((s) => s.command === command && s.key === key)) {
    throw new Error(
      `options-spec: PARSE_ARG names '${id}', which is not in the generated spec. ` +
        `Either the option was renamed (update PARSE_ARG) or removed (delete the entry).`,
    );
  }
}

/** All specs for one command, in registration order. */
export function optionSpecsFor(command: CommandName): OptionSpec[] {
  return OPTION_SPECS.filter((s) => s.command === command);
}

/** A typed-but-loose coerced option bag (one entry per spec for `command`). */
export type ParsedOptions = Record<string, unknown>;

/**
 * Coerce a raw commander option object to typed values, driven by each spec's
 * `kind`/`choices`.  The SAME coercion backs the CLI handler and (eventually)
 * the web config form, so both surfaces agree byte-for-byte.
 *
 * Per-option ONLY: cross-option derivations (`--target-ess` implies `--auto`)
 * and single-option clamps (`--chains` floored at 2) stay in the caller
 * (web-readiness §8.3).  This reproduces exactly the scalar coercion the handler
 * used inline — `parseInt`/`parseFloat`/enum-fallback-to-default/`!!` — including
 * the `'Infinity'` sentinel for integer caps (e.g. `--band-width`) and
 * `parseFloat('Infinity')` for unbounded floats.  An absent flag with no default
 * coerces to `undefined` (numbers/strings) or `false` (booleans, matching `!!`).
 */
export function parseOptions(raw: ParsedOptions, command: CommandName = 'mcmc'): ParsedOptions {
  const out: ParsedOptions = {};
  for (const s of optionSpecsFor(command)) out[s.key] = coerceOption(s, raw[s.key]);
  return out;
}

/**
 * A `--no-…` NEGATION boolean: commander keys it off the POSITIVE name (`--no-gtr-normalize` →
 * `gtrNormalize`) and DEFAULTS IT TO TRUE — the flag turns a default-ON feature OFF.  Distinct from a
 * positive boolean (`--gtr`, default false).  Detected purely off the `--no-` cliFlag prefix (the
 * trailing hyphen disambiguates `--no-x` from e.g. `--node-…`), so no per-option annotation is needed.
 *
 * This matters for round-tripping through a manifest: a manifest that OMITS the key must reproduce the
 * default (feature ON), so {@link coerceOption} maps an absent negation boolean to `true`, and a
 * builder emits the key only when the user flipped it OFF (`false`).
 */
export function isNegationBoolean(s: OptionSpec): boolean {
  return s.kind === 'boolean' && s.cliFlag.startsWith('--no-');
}

function coerceOption(s: OptionSpec, v: unknown): unknown {
  // Booleans first so an absent flag is `false` (matches the old `!!opts.x`),
  // not `undefined`.
  if (s.kind === 'boolean') {
    // The default lives at the REGISTRATION POINT (this spec), applied ONCE here — downstream consumers
    // read the coerced value, they do NOT re-derive the default.  The default is:
    //   1. an explicit `s.default` string ('true'/'false') — the declarative default, e.g. an opt-in
    //      flag with `default: "false"`;
    //   2. else the flag-name CONVENTION: a `--no-…` negation boolean defaults TRUE (commander registers
    //      it that way — a manifest that OMITS the key must launch with the feature ON), a positive
    //      `--x` flag defaults FALSE.
    const dflt = s.default !== undefined ? s.default === 'true' : isNegationBoolean(s);
    if (v === undefined) return dflt;
    // A PRESENT value may be a real boolean (commander / optionValues) OR the raw string 'true'/'false'
    // (`defaultOptionSeed` seeds `s.default` verbatim as a string).  `!!"false"` is TRUE, so a string MUST
    // be parsed, not truthy-coerced — else a positive boolean with `default:"false"` silently defaults ON
    // through the manifest path.
    if (typeof v === 'string') return v === 'true';
    return !!v;
  }
  if (v === undefined) return undefined;   // absent value-flag without a default
  switch (s.kind) {
    case 'int': {
      // Integer caps register the sentinel 'Infinity' (e.g. --band-width,
      // --forward-memory-budget); everything else is a base-10 integer.
      // Coercion MUST be idempotent and JSON-round-trip-safe: a built manifest stores the
      // ALREADY-coerced number Infinity, which (a) JSON-serialises to `null` and (b) on a
      // second parseOptions, `parseInt(Infinity)` → NaN.  A NaN cap silently BANDS an
      // unbanded envelope (--band-width) → the SMIDE Forward returns NaN → every alignment
      // move's H-R is NaN → 100% rejection (the EvolBrew "frozen MSA" bug).  So accept the
      // string sentinel AND the number Infinity, and treat a null/NaN on an Infinity-defaulted
      // option as Infinity (its full-envelope / no-cap default) rather than a broken NaN.
      if (v === 'Infinity' || v === Infinity) return Infinity;
      const n = parseInt(v as string, 10);
      if (Number.isNaN(n) && s.default === 'Infinity') return Infinity;
      return n;
    }
    case 'number':
      return parseFloat(v as string);          // parseFloat('Infinity') === Infinity
    case 'enum': {
      const sv = String(v);
      return s.choices && s.choices.includes(sv) ? sv : s.default;
    }
    case 'file':
    case 'string':
    default:
      return v;   // pass through (string, or `true` for optional-value flags)
  }
}
