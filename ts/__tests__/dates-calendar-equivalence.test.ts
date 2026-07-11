/**
 * F3.5 — `--dates` calendar-date acceptance, at the loader level.
 *
 * The `--dates` TSV flows through `loadLeafAnnotationsTSV(..., 'sampling.date', ...)` →
 * `coerceLeafAnnotationValue`, which now converts calendar `YYYY-MM-DD` / `YYYY-MM` / `YYYY-MM`
 * strings to decimal years while keeping a bare decimal year byte-identical.  The Mode-2 seeder
 * derives leaf ages as `dateOrigin − date` (dateOrigin = the most-recent = largest date), a pure
 * function of these parsed numbers — so a calendar TSV seeds the SAME ages as the equivalent
 * decimal-year TSV.  This test pins that equivalence (parsed values AND the derived ages).
 */
import { describe, it, expect, beforeAll, afterAll } from '@jest/globals';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Node } from '../tree';
import { loadLeafAnnotationsTSV, registerLeafAnnotationKind, LEAF_ANNOTATION_SPECS } from '../leaf-annotations';
import { parseSamplingDate } from '../io/decimal-year';

const KIND = 'sampling.date';

describe('F3.5 --dates calendar-vs-decimal equivalence', () => {
    beforeAll(() => {
        if (!(KIND in LEAF_ANNOTATION_SPECS)) {
            registerLeafAnnotationKind(KIND, { valueType: 'number', doc: 'tip sampling date (test)' });
        }
    });
    afterAll(() => { delete LEAF_ANNOTATION_SPECS[KIND]; });

    it('a calendar-date --dates TSV parses to the same map + seeds the same ages as decimal years', () => {
        const nameToNode = new Map<string, Node>([['A', 1], ['B', 2], ['C', 3]]);
        // Equivalent point dates in the two encodings.
        const decOf = (s: string): number => {
            const r = parseSamplingDate(s);
            if ('error' in r) throw new Error(r.error);
            return r.value;
        };
        const calendar = { A: '2019-01-01', B: '2020-07-01', C: '2021-03-15' };
        const decimal = { A: String(decOf('2019-01-01')), B: String(decOf('2020-07-01')), C: String(decOf('2021-03-15')) };

        const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'dates-eq-'));
        try {
            const calFile = path.join(tmp, 'cal.tsv');
            const decFile = path.join(tmp, 'dec.tsv');
            fs.writeFileSync(calFile, `A\t${calendar.A}\nB\t${calendar.B}\nC\t${calendar.C}\n`);
            fs.writeFileSync(decFile, `A\t${decimal.A}\nB\t${decimal.B}\nC\t${decimal.C}\n`);

            const calMap = loadLeafAnnotationsTSV(calFile, KIND, nameToNode) as Map<Node, number>;
            const decMap = loadLeafAnnotationsTSV(decFile, KIND, nameToNode) as Map<Node, number>;

            // (1) Parsed sampling.date values match.
            for (const nd of [1, 2, 3]) expect(calMap.get(nd)).toBeCloseTo(decMap.get(nd)!, 12);

            // (2) The derived Mode-2 ages (dateOrigin − date; dateOrigin = max date) match.
            const ages = (m: Map<Node, number>): Map<Node, number> => {
                const origin = Math.max(...[...m.values()]);
                return new Map([...m].map(([n, d]) => [n, origin - d]));
            };
            const calAges = ages(calMap);
            const decAges = ages(decMap);
            for (const nd of [1, 2, 3]) expect(calAges.get(nd)).toBeCloseTo(decAges.get(nd)!, 12);
            // Most-recent tip (C, 2021-03-15) is age 0.
            expect(calAges.get(3)).toBeCloseTo(0, 12);
        } finally {
            fs.rmSync(tmp, { recursive: true });
        }
    });

    it('a bare decimal-year --dates TSV is unchanged (byte-identical to the old numeric path)', () => {
        const nameToNode = new Map<string, Node>([['A', 1], ['B', 2]]);
        const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'dates-dec-'));
        try {
            const file = path.join(tmp, 'd.tsv');
            fs.writeFileSync(file, 'A\t2003.5\nB\t2007\n');
            const m = loadLeafAnnotationsTSV(file, KIND, nameToNode) as Map<Node, number>;
            expect(m.get(1)).toBe(2003.5);
            expect(m.get(2)).toBe(2007);
        } finally {
            fs.rmSync(tmp, { recursive: true });
        }
    });

    it('a malformed date value fails loudly', () => {
        const nameToNode = new Map<string, Node>([['A', 1]]);
        const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'dates-bad-'));
        try {
            const file = path.join(tmp, 'bad.tsv');
            fs.writeFileSync(file, 'A\t2020-13-40\n');
            expect(() => loadLeafAnnotationsTSV(file, KIND, nameToNode)).toThrow();
        } finally {
            fs.rmSync(tmp, { recursive: true });
        }
    });
});
