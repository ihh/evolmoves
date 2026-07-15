/**
 * Resume-safety lint — the static guard that no kernel file picks a value from a NODE SET by
 * POSITION (Set-insertion order), which a checkpoint→cigartree→History round trip permutes.
 *
 * WHY (the checkpoint-resume-safety bug class, see [[checkpoint-resume-safety-class]]): a `Tree` is a
 * `Set<BranchKey>`, and `GetTreeNodes(T)` collects its nodes.  Selecting one by POSITION —
 * `GetTreeNodes(T).values().next()`, `[...GetTreeNodes(T)][k]`, `const ns = …GetTreeNodes(T); ns[ns.length-1]`
 * — reads the ORDER the Set happened to be built in.  On resume the same history is rebuilt from its
 * cigar encoding with the branches inserted in a DIFFERENT order, so the SAME history yields a
 * DIFFERENT pick.  For a Felsenstein PEEL ROOT that is catastrophic: reversibility makes the
 * likelihood root-independent only in EXACT arithmetic; in floating point two rootings differ at the
 * ULP, and a tight realignment envelope amplifies that ULP into a divergent sampled trajectory — a
 * straight run and a checkpoint/resume of the SAME run diverge.  Ledger reproducibility depends on
 * this not happening.  (`GetTreeNodes` itself now returns nodes in CANONICAL sorted order as
 * defense-in-depth, but the positional idiom is banned outright so a future consumer can't reintroduce
 * an order-dependence via `.values().next()` / float-accumulation-order, and so the intent is legible.)
 *
 * THE FIX / CONVENTION: pick a root with `canonicalRoot(tree)` / `canonicalRootOf(nodes)` (`ts/tree.ts`)
 * — a STABLE, content-determined root (the maximum node id), independent of how the Set was built.
 * Reversibility means ANY node is a valid root; the only requirement is that the CHOICE is a pure
 * function of content.
 *
 * The repo has no eslint, so this jest source-scan IS the lint (house style of the sibling guards,
 * e.g. `kernel-firewall-guard.test.ts` / `detmath-seam-guard.test.ts`).
 *
 * ALLOW-LIST: tests, type decls, and the boundary/diagnostic tiers that are not the reproducible chain
 * (`experiments/`, `benchmarks/`, `webgpu/scripts/`).  Everything else under `ts/` is the kernel
 * closure and MUST route root selection through `canonicalRoot`.
 */
import * as fs from 'fs';
import * as path from 'path';

const TS_ROOT = path.join(__dirname, '..');

/** Blank out `//` and `/* … *​/` comments (preserving newlines), so a banned token in a doc-comment
 *  or `@example` is not flagged.  (Same stateful stripper as the firewall guard.) */
function stripComments(src: string): string {
    let out = '';
    let inBlock = false;
    for (const line of src.split('\n')) {
        let res = '';
        let i = 0;
        while (i < line.length) {
            if (inBlock) {
                const e = line.indexOf('*/', i);
                if (e < 0) { i = line.length; } else { i = e + 2; inBlock = false; }
                continue;
            }
            const lc = line.indexOf('//', i);
            const bc = line.indexOf('/*', i);
            if (lc >= 0 && (bc < 0 || lc < bc)) { res += line.slice(i, lc); i = line.length; }
            else if (bc >= 0) { res += line.slice(i, bc); i = bc + 2; inBlock = true; }
            else { res += line.slice(i); i = line.length; }
        }
        out += res + '\n';
    }
    return out;
}

/** The banned resume-unsafe node-set positional-selection idioms.  Whole-source (multiline) match:
 *  a Set's iteration order is meaningful to NONE of these, so any positional pick is suspect. */
const BANNED: { name: string; re: RegExp; hint: string }[] = [
    {
        name: 'GetTreeNodes(...).values().next()',
        re: /GetTreeNodes\s*\([^;{}]*?\)\s*\.\s*values\s*\(\s*\)\s*\.\s*next\s*\(/,
        hint: 'a positional read of the node Set — use canonicalRoot(tree)',
    },
    {
        name: '[...GetTreeNodes(...)][k]',
        re: /\[\s*\.\.\.\s*GetTreeNodes\s*\([^\]]*?\)\s*\]\s*\[/,
        hint: 'a positional index into the spread node Set — use canonicalRoot(tree)',
    },
    {
        // `const ns = (Array.from(|[...))GetTreeNodes(...); … ; ns[ns.length - 1]` — same var, indexed at last.
        name: 'nodes[nodes.length - 1] from GetTreeNodes',
        re: /(?:const|let)\s+(\w+)\s*=\s*(?:Array\.from\s*\(\s*)?(?:\[\s*\.\.\.\s*)?GetTreeNodes\b[\s\S]{0,240}?\b(\1)\s*\[\s*\1\s*\.\s*length\s*-\s*1\s*\]/,
        hint: 'a positional last-node root — use canonicalRoot(tree) / canonicalRootOf(nodes)',
    },
];

function isExempt(rel: string): boolean {
    return rel.includes('__tests__/') || rel.includes('__test__/')
        || rel.endsWith('.test.ts') || rel.endsWith('.d.ts')
        || rel.startsWith('experiments/')
        || rel.startsWith('benchmarks/')
        || rel.startsWith('webgpu/scripts/')   // standalone GPU profiling scripts (diagnostic, not the chain)
        // `tree.ts` itself DEFINES canonicalRoot and documents the banned idioms in prose — but its
        // code must still be clean; it is scanned (not exempt).  (No entry needed; here for the record.)
        ;
}

function walkTs(dir: string): string[] {
    const out: string[] = [];
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const abs = path.join(dir, entry.name);
        if (entry.isDirectory()) out.push(...walkTs(abs));
        else if (entry.name.endsWith('.ts')) out.push(path.relative(TS_ROOT, abs).split(path.sep).join('/'));
    }
    return out;
}

/** Line number of the first index of a match, for a readable offender message. */
function lineOf(source: string, idx: number): number {
    let n = 1;
    for (let i = 0; i < idx && i < source.length; i++) if (source[i] === '\n') n++;
    return n;
}

describe('resume-safety lint — no positional node-set selection in the kernel closure', () => {
    test('no banned positional-root idiom (use canonicalRoot / canonicalRootOf)', () => {
        const offenders: string[] = [];
        for (const rel of walkTs(TS_ROOT)) {
            if (isExempt(rel)) continue;
            const src = stripComments(fs.readFileSync(path.join(TS_ROOT, rel), 'utf8'));
            for (const { name, re, hint } of BANNED) {
                const m = re.exec(src);
                if (m) offenders.push(`  ${rel}:${lineOf(src, m.index)}  [${name}]  — ${hint}`);
            }
        }
        expect(offenders.length === 0 ? '' :
            `Resume-UNSAFE positional node-set selection in the kernel closure.  A checkpoint→cigartree→\n`
            + `History round trip permutes the tree Set's iteration order, so a positional pick differs\n`
            + `after resume (ULP float divergence on a peel root → divergent trajectory).  Route root\n`
            + `selection through canonicalRoot(tree) / canonicalRootOf(nodes) (ts/tree.ts) — or, if this\n`
            + `is genuinely a diagnostic/boundary file, add it to isExempt() with a reason:\n${offenders.join('\n')}`,
        ).toBe('');
    });

    // Self-tests: the regexes actually fire on the offending idioms and stay quiet on the safe one.
    test('BANNED regexes match the offending idioms and not canonicalRoot', () => {
        const bad = [
            'const nodes = Array.from(GetTreeNodes(history.tree));\n  const root = nodes[nodes.length - 1];',
            'const r1 = GetTreeNodes(current.tree).values().next().value as Node;',
            'const root = [...GetTreeNodes(tree)][0];',
        ];
        for (const s of bad) expect(BANNED.some(({ re }) => re.test(s))).toBe(true);
        const good = [
            'const root = canonicalRoot(history.tree);',
            'const rootNode = canonicalRootOf(nodes);',
            'const internal = [...GetTreeNodes(h.tree)].filter(v => degree(v, h.tree) >= 3);',  // filter, not index
            'let best = nodes[0], bestDeg = -1;',  // accumulator seed (holmes-rubin chooseRoot), not [length-1]
        ];
        for (const s of good) expect(BANNED.some(({ re }) => re.test(s))).toBe(false);
    });
});
