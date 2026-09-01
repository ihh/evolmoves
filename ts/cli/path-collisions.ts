/**
 * Guard against CLI path collisions: an output sink that aliases a read input, or two outputs
 * that alias each other.
 *
 * The MCMC CLI opens every sink independently, so nothing stopped `--trace` from naming the very
 * Stockholm file passed to `-i` (the run then overwrote the only copy of the input with TSV), or
 * `--trace` and `--samples` from naming the same file (the run exited 0 having silently produced
 * only one of the two requested artifacts).
 *
 * Comparison is by `path.resolve` — absolute, `..`/`.` normalised, but deliberately NOT
 * `fs.realpath`: the check must be pure and must work for outputs that do not exist yet.  Symlink
 * and hard-link aliasing are therefore out of scope; this catches the mistyped-path case that
 * actually bites.
 */
import * as path from 'path';

/** One CLI-supplied path, tagged with the flag that supplied it (for the error message). */
export interface PathSlot {
    /** User-facing flag, e.g. `--trace` or `-i, --input`. */
    flag: string;
    /** The raw path as given on the command line. */
    value: string;
}

/** Absolute, normalised form used for equality. Pure — never touches the filesystem. */
export function normalisePath(p: string): string {
    return path.resolve(p);
}

/**
 * Return one human-readable error per collision, or `[]` when the paths are all distinct.
 *
 * `allowedPairs` names flag pairs that MAY share a path.  `--checkpoint`/`--resume` is the
 * canonical case: resuming a chain and continuing to checkpoint into the same file is the normal
 * usage, and the read completes before the write.
 */
export function findPathCollisions(
    inputs: readonly PathSlot[],
    outputs: readonly PathSlot[],
    allowedPairs: ReadonlyArray<readonly [string, string]> = [],
): string[] {
    const errors: string[] = [];
    const allowed = new Set(allowedPairs.map(([a, b]) => [a, b].sort().join(' ')));
    const isAllowed = (a: string, b: string) => allowed.has([a, b].sort().join(' '));

    // 1. An output that would overwrite a declared input.
    for (const out of outputs) {
        for (const inp of inputs) {
            if (normalisePath(out.value) !== normalisePath(inp.value)) continue;
            if (isAllowed(out.flag, inp.flag)) continue;
            errors.push(
                `${out.flag} would write to ${out.value}, which is also the input given to ${inp.flag}. ` +
                `Refusing to overwrite an input; choose a different output path.`);
        }
    }
    // 2. Two outputs writing to one file — the later one silently wins.
    for (let i = 0; i < outputs.length; i++) {
        for (let j = i + 1; j < outputs.length; j++) {
            if (normalisePath(outputs[i].value) !== normalisePath(outputs[j].value)) continue;
            if (isAllowed(outputs[i].flag, outputs[j].flag)) continue;
            errors.push(
                `${outputs[i].flag} and ${outputs[j].flag} both write to ${outputs[i].value}. ` +
                `These formats cannot share a file; only one artifact would survive.`);
        }
    }
    return errors;
}

/** Flag pairs that are legitimately allowed to name the same file. */
export const ALLOWED_SAME_PATH: ReadonlyArray<readonly [string, string]> = [
    // Resume a chain and keep checkpointing into the same file: the read completes first.
    ['--checkpoint', '--resume'],
];

/** `opts` keys that are READ, paired with the flag name used in diagnostics. */
export const MCMC_INPUT_KEYS: ReadonlyArray<readonly [string, string]> = [
    ['input', '-i, --input'], ['model', '-m, --model'], ['resume', '--resume'],
    ['dates', '--dates'], ['weights', '--weights'], ['traitData', '--trait-data'],
    ['mascoDemeData', '--masco-deme-data'], ['bdmmDemeData', '--bdmm-deme-data'],
    ['seirPhydynDemeData', '--seir-phydyn-deme-data'], ['finalTarget', '--final-target'],
];

/** `opts` keys that are WRITTEN, paired with the flag name used in diagnostics. */
export const MCMC_OUTPUT_KEYS: ReadonlyArray<readonly [string, string]> = [
    ['output', '-o, --output'], ['trace', '--trace'], ['samples', '--samples'],
    ['manifest', '--manifest'], ['diagnosticsJson', '--diagnostics-json'],
    ['traceDashboard', '--trace-dashboard'], ['nnLogTrajectories', '--nn-log-trajectories'],
    ['checkpoint', '--checkpoint'],
];

/** Collect the populated slots named by `keys` from a commander `opts` object. */
export function collectSlots(
    opts: Record<string, unknown>,
    keys: ReadonlyArray<readonly [string, string]>,
): PathSlot[] {
    const out: PathSlot[] = [];
    for (const [key, flag] of keys) {
        const v = opts[key];
        if (typeof v === 'string' && v.trim() !== '') out.push({ flag, value: v });
    }
    return out;
}

/**
 * Check an `mcmc` invocation's paths.  Also folds in `--families <files...>`, which is a read
 * input supplied as a list.  Returns the error list (empty when the invocation is fine).
 */
export function findMcmcPathCollisions(opts: Record<string, unknown>): string[] {
    const inputs = collectSlots(opts, MCMC_INPUT_KEYS);
    const fams = opts.families;
    if (Array.isArray(fams)) {
        for (const f of fams) {
            if (typeof f === 'string' && f.trim() !== '') inputs.push({ flag: '--families', value: f });
        }
    }
    return findPathCollisions(inputs, collectSlots(opts, MCMC_OUTPUT_KEYS), ALLOWED_SAME_PATH);
}
