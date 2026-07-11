/**
 * Guard: no tracked file may contain a git merge-conflict marker.
 *
 * During heavy parallel-agent merging a conflict marker was once committed into README.md (the
 * conflict-check grep had covered ts/ + doc/ + CLAUDE.md but not README.md).  This lints EVERY
 * tracked text file so a stray `<<<<<<<` / `=======` / `>>>>>>>` cannot land again — it runs in the
 * fast suite (so CI blocks it), independent of which paths a human happened to grep by hand.
 */
import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');

// A conflict marker is one of these at the START of a line (7 markers, then a space or EOL).
const MARKER = /^(<{7}|={7}|>{7})(\s|$)/;

// Binary / generated / vendored paths we never want to scan (and this test file itself, which
// necessarily mentions the marker strings in its regex + docs).
const SKIP = /(^|\/)(node_modules|rust\/pkg|rust\/pkg-web|dist|coverage|\.git|__snapshots__)\//;
const SELF = 'ts/__tests__/no-conflict-markers.test.ts';

describe('no committed git conflict markers', () => {
    it('every tracked text file is marker-free', () => {
        // `git ls-files` = exactly the tracked set (respects .gitignore, excludes untracked build output).
        const files = execFileSync('git', ['ls-files'], { cwd: REPO, encoding: 'utf8' })
            .split('\n').filter((f) => f.length > 0 && !SKIP.test(f) && f !== SELF);
        const offenders: string[] = [];
        for (const rel of files) {
            const abs = path.join(REPO, rel);
            let text: string;
            try { text = fs.readFileSync(abs, 'utf8'); } catch { continue; }        // unreadable / gone
            if (text.indexOf('\0') !== -1) continue;                                 // binary
            const lines = text.split('\n');
            for (let i = 0; i < lines.length; i++) {
                if (MARKER.test(lines[i])) { offenders.push(`${rel}:${i + 1}  ${lines[i].slice(0, 40)}`); break; }
            }
        }
        expect(offenders).toEqual([]);
    });
});
