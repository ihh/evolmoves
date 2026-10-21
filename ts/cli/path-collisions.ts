/**
 * #45 — refuse CLI path collisions BEFORE any sink is opened.
 *
 * Two collision classes are rejected (each would silently lose data):
 *   - an OUTPUT that is the same file as an INPUT (the input is overwritten — e.g. `--trace` equal
 *     to `-i` replaces the source alignment with a TSV);
 *   - two OUTPUTS that are the same file (one requested artifact silently overwrites the other —
 *     e.g. `--trace` equal to `--samples`).
 *
 * Paths are compared after normalisation: `path.resolve` against the cwd, then `fs.realpathSync`
 * where the file (or failing that, its directory) exists, so `./a.stk`, `a.stk`, `dir/../a.stk`
 * and a symlink to it all compare equal.  Two INPUTS may share a file (reading twice is harmless),
 * and specific (input, output) label pairs may be explicitly allowed — `--checkpoint` and
 * `--resume` naming one file is the intended "continue and keep checkpointing" idiom.
 */
import * as fs from 'fs';
import * as path from 'path';

/** One CLI file argument: a user-facing label (e.g. `--trace`) and the path as given. */
export interface PathArg {
    label: string;
    path: string;
}

/** Normalise a path for identity comparison (see module doc). */
export function normalizePathForCompare(p: string, cwd: string = process.cwd()): string {
    const abs = path.resolve(cwd, p);
    try {
        return fs.realpathSync(abs);
    } catch {
        // Not (yet) existing: canonicalise the directory part if it exists.
        try {
            return path.join(fs.realpathSync(path.dirname(abs)), path.basename(abs));
        } catch {
            return abs;
        }
    }
}

/**
 * Return a user-facing error message describing the first collision, or `null` when every output
 * is distinct from every input and from every other output.  `allowed` lists `[inputLabel,
 * outputLabel]` pairs that may legitimately name the same file.
 */
export function findPathCollision(
    inputs: PathArg[],
    outputs: PathArg[],
    allowed: Array<[string, string]> = [],
    cwd: string = process.cwd(),
): string | null {
    const norm = (a: PathArg) => ({ ...a, key: normalizePathForCompare(a.path, cwd) });
    const ins = inputs.filter((a) => a.path).map(norm);
    const outs = outputs.filter((a) => a.path).map(norm);
    const isAllowed = (i: string, o: string) => allowed.some(([a, b]) => a === i && b === o);
    for (const o of outs) {
        for (const i of ins) {
            if (o.key === i.key && !isAllowed(i.label, o.label)) {
                return `${o.label} (${o.path}) is the same file as the input ${i.label} (${i.path}); ` +
                    `refusing to overwrite an input. Choose a different output path.`;
            }
        }
    }
    for (let a = 0; a < outs.length; a++) {
        for (let b = a + 1; b < outs.length; b++) {
            if (outs[a].key === outs[b].key) {
                return `${outs[a].label} and ${outs[b].label} both write to ${outs[a].path}; ` +
                    `each output needs its own file (one would overwrite the other).`;
            }
        }
    }
    return null;
}
