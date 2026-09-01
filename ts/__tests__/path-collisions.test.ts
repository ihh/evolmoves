/**
 * Tests for the CLI path-collision guard (`ts/cli/path-collisions.ts`).
 *
 * Regression for issue #45: the MCMC CLI opened every sink independently, so `--trace` could name
 * the very Stockholm file given to `-i` (overwriting the only copy of the input with TSV), and
 * `--trace`/`--samples` could name one file (exiting 0 having produced only one of the two
 * requested artifacts).  Both now fail before anything is opened.
 */
import { describe, it, expect } from '@jest/globals';
import * as path from 'path';
import {
    findPathCollisions,
    findMcmcPathCollisions,
    normalisePath,
    ALLOWED_SAME_PATH,
} from '../cli/path-collisions';

describe('normalisePath', () => {
    it('resolves to an absolute path', () => {
        expect(path.isAbsolute(normalisePath('a/b.stk'))).toBe(true);
    });
    it('collapses . and .. so aliases compare equal', () => {
        expect(normalisePath('/tmp/x/../out.stk')).toBe(normalisePath('/tmp/out.stk'));
        expect(normalisePath('/tmp/./out.stk')).toBe(normalisePath('/tmp/out.stk'));
    });
    it('treats a relative and absolute spelling of one file as equal', () => {
        expect(normalisePath('out.stk')).toBe(normalisePath(path.join(process.cwd(), 'out.stk')));
    });
});

describe('findPathCollisions', () => {
    const IN = (v: string) => ({ flag: '-i, --input', value: v });
    const TRACE = (v: string) => ({ flag: '--trace', value: v });
    const SAMPLES = (v: string) => ({ flag: '--samples', value: v });

    it('accepts an invocation whose paths are all distinct', () => {
        expect(findPathCollisions([IN('/t/in.stk')], [TRACE('/t/t.tsv'), SAMPLES('/t/s.stk')])).toEqual([]);
    });

    it('rejects an output that would overwrite an input', () => {
        const errs = findPathCollisions([IN('/t/in.stk')], [TRACE('/t/in.stk')]);
        expect(errs).toHaveLength(1);
        expect(errs[0]).toMatch(/--trace would write to/);
        expect(errs[0]).toMatch(/-i, --input/);
    });

    it('rejects two outputs sharing one file', () => {
        const errs = findPathCollisions([], [TRACE('/t/both.out'), SAMPLES('/t/both.out')]);
        expect(errs).toHaveLength(1);
        expect(errs[0]).toMatch(/--trace and --samples both write to/);
    });

    it('catches an alias spelled differently (.. and .)', () => {
        expect(findPathCollisions([IN('/t/in.stk')], [TRACE('/t/sub/../in.stk')])).toHaveLength(1);
    });

    it('honours an allowed same-path pair', () => {
        const cp = { flag: '--checkpoint', value: '/t/chain.json' };
        const rs = { flag: '--resume', value: '/t/chain.json' };
        expect(findPathCollisions([rs], [cp])).toHaveLength(1);                    // without the allowance
        expect(findPathCollisions([rs], [cp], ALLOWED_SAME_PATH)).toEqual([]);     // with it
    });

    it('reports every distinct collision', () => {
        const errs = findPathCollisions(
            [IN('/t/in.stk')],
            [TRACE('/t/in.stk'), SAMPLES('/t/in.stk')]);
        expect(errs.length).toBeGreaterThanOrEqual(3);   // 2 input clashes + 1 output/output clash
    });
});

describe('findMcmcPathCollisions (commander opts shape)', () => {
    it('passes a normal invocation', () => {
        expect(findMcmcPathCollisions({
            input: 'in.stk', model: 'lg.json', output: 'out.stk', trace: 't.tsv', samples: 's.stk',
        })).toEqual([]);
    });

    it('catches --trace pointed at the input', () => {
        expect(findMcmcPathCollisions({ input: 'in.stk', trace: 'in.stk' })).toHaveLength(1);
    });

    it('allows --checkpoint and --resume to name one file', () => {
        expect(findMcmcPathCollisions({
            input: 'in.stk', checkpoint: 'chain.json', resume: 'chain.json', output: 'o.stk',
        })).toEqual([]);
    });

    it('treats each --families entry as a read input', () => {
        expect(findMcmcPathCollisions({
            families: ['a.stk', 'b.stk'], trace: 'b.stk',
        })).toHaveLength(1);
    });

    it('ignores absent and blank options', () => {
        expect(findMcmcPathCollisions({ input: 'in.stk', trace: undefined, samples: '   ' })).toEqual([]);
    });

    it('does not flag a non-string option value', () => {
        expect(findMcmcPathCollisions({ input: 'in.stk', trace: true as unknown as string })).toEqual([]);
    });
});
