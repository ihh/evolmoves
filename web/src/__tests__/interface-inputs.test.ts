import { describe, it, expect } from 'vitest';
import { parseData, resolveAlphabet } from '../data-input';
import { resolveRunInputs } from '../sampler-inputs';
import { buildRunManifest } from '../../../ts/evolbrew/manifest-builder';
import { allPlugins } from '../../../ts/plugin-registry-index';
import { historyToStockholm, isValidHistory } from '../../../ts/history';
import { buildAnalysisConfig } from '../../../ts/run-analysis';
import lgModel from '../../../ts/__tests__/__data__/lg.json';

const dna = resolveAlphabet('dna', '', 'fasta');
const alignment = '>A\nACGT\n>B\nACGA\n>C\nACTT\n';
const dates = 'A\t2018.25\nB\t2020.75\nC\t2021.5\n';
const plugins = allPlugins();
function manifest(content = dates) {
    return buildRunManifest({ activePlugins: ['bdsky-tree-prior'], alphabet: 'dna',
        inputData: alignment, leafAnnotationData: [{ feature: 'sampling.date', content }] }, plugins);
}

describe('browser input contracts', () => {
    it.each([
        '>A\n------\n>B\n------\n',
        '>A\n------\n>B\n------\n(A:0.1,B:0.1);',
        '# STOCKHOLM 1.0\nA ------\nB ------\n//',
        '# STOCKHOLM 1.0\n#=GF NH (A:0.1,B:0.1);\nA ------\nB ------\n//',
    ])('rejects an alignment with no observed residues: %s', (text) => {
        const p = parseData(text, undefined, dna);
        expect(p.history).toBeUndefined();
        expect(p.error).toMatch(/no observed residues|all.gap/i);
    });
    it('retains an empty leaf alongside observed data through prepared Stockholm', () => {
        const p = parseData('>A\n----\n>B\nACGT\n>C\nACGA\n', undefined, dna);
        expect(p.error).toBeUndefined();
        const roundtrip = parseData(historyToStockholm(p.history!, dna), undefined, dna);
        expect(roundtrip.history?.seqs.size).toBe(3);
        expect(isValidHistory(roundtrip.history!)).toBe(true);
    });
    it('uses inline dates to satisfy composition and seed actual time-tree leaf ages', async () => {
        const m = manifest();
        expect(m.inputs.leafAnnotationData?.[0].content).toBe(dates);
        const inputs = resolveRunInputs(m);
        const setup = await buildAnalysisConfig(inputs.initialHistory, inputs.params, inputs.alphabet, inputs.opts, {}, {
            log: () => {}, fail: () => { throw new Error('analysis validation failed'); },
        });
        const times = setup.resumeExtra!.get('tree.nodeTimes').value as Map<number, number>;
        const names = inputs.initialHistory.nodeName.nameToNode;
        expect(['A', 'B', 'C'].map((n) => times.get(names.get(n)!))).toEqual([3.25, 0.75, 0]);
    });
    it.each(['A\tbogus\nB\t2020\nC\t2021', 'A\tInfinity\nB\t2020\nC\t2021',
        'A\t2019-02-30\nB\t2020\nC\t2021', 'A,2019\nB,2020\nC,2021',
        'A\t2019\nB\t2020', 'A\t2019\nB\t2020\nunknown\t2021'])('rejects unusable dates before a browser run', (content) => {
        const m = manifest(content);
        expect(() => resolveRunInputs(m)).toThrow();
    });
    it('self-contained inline model survives a retained path, while a path alone needs CLI', () => {
        const m = buildRunManifest({ activePlugins: [], inputData: '>A\nACD\n>B\nACE\n>C\nACT\n',
            modelPath: '/old/machine/lg.json', modelData: JSON.stringify(lgModel) }, plugins);
        expect(m.inputs.modelAbsPath).toBeTruthy();
        expect(resolveRunInputs(m).alphabet).toHaveLength(20);
        delete m.inputs.modelData;
        expect(() => resolveRunInputs(m)).toThrow(/model file path/);
    });
    it('refuses a run-machine date path in the browser', () => {
        const m = buildRunManifest({ activePlugins: ['bdsky-tree-prior'], alphabet: 'dna',
            inputData: alignment, optionValues: { dates: '/machine/dates.tsv' } }, plugins);
        expect(() => resolveRunInputs(m)).toThrow(/dates.*path|path.*dates/i);
    });
});
