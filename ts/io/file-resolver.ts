/**
 * FileResolver — the host-agnostic seam for reading user INPUT DATA.
 *
 * The CLI run path (model matrix, input alignment, families, mixfrag, dates,
 * leaf-annotation / deme / trait TSVs, run manifest) reads its uploaded inputs
 * through an injected {@link FileResolver} instead of hard-coding `fs`.  On Node
 * the default is {@link fsFileResolver} (reads UTF-8 off disk); a browser host
 * has no `fs` and supplies {@link mapFileResolver} built from its in-memory
 * upload map.  This is the S2.3a enabling seam for the later host-agnostic
 * `buildRunFromConfig` (S2.3b) — see `doc/plans/compatibility-by-default.md` §3(e).
 *
 * The static `import * as fs` mirrors `ts/leaf-annotations.ts`: it is a Node-only
 * entry point that Vite externalizes to `__vite-browser-external` in a browser
 * bundle (dead code — the browser host uses {@link mapFileResolver}, which never
 * touches `fs`).
 */
import * as fs from 'fs';

/** Resolve an input-data path to its UTF-8 text contents. */
export type FileResolver = (path: string) => string;

/** Node default: read the file off disk as UTF-8 text. */
export const fsFileResolver: FileResolver = (p) => fs.readFileSync(p, 'utf-8');

/**
 * Browser/upload-map resolver: serve input-data reads from an in-memory
 * `Map<path, contents>`.  Throws a clear error naming the missing path (and the
 * available keys) when a requested path is not in the map.
 */
export function mapFileResolver(files: Map<string, string>): FileResolver {
    return (p) => {
        const content = files.get(p);
        if (content === undefined) {
            throw new Error(
                `mapFileResolver: no uploaded file for path '${p}'. ` +
                `Available keys: [${[...files.keys()].join(', ')}]`,
            );
        }
        return content;
    };
}
