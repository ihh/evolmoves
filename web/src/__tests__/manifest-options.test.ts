import { describe, expect, it } from 'vitest';
import { normalizeDateOption } from '../manifest-options';
import { buildRunManifest } from '../../../ts/evolbrew/manifest-builder';
import { allPlugins } from '../../../ts/plugin-registry-index';
import baseline from './fixtures/default-manifest.json';

const plugins = allPlugins();
const stamps = { evolmovesVersion: 'TEST_VERSION', gitSha: 'TEST_SHA', timestamp: '' };
const encode = (value: unknown) => JSON.stringify(value, null, 2) + '\n';

describe('manifest date option encoding', () => {
    // Captured from main 9db0cbd4 with the untouched manifest builder and registry.
    it.each([{}, { dates: undefined }, { dates: '' }, { dates: ' \t' }])(
        'keeps the serialized default manifest unchanged for %j', values => {
            const manifest = buildRunManifest({ activePlugins: [], inputPath: 'INPUT.stk',
                optionValues: normalizeDateOption(values), ...stamps }, plugins);
            expect(encode(manifest)).toBe(encode(baseline));
            expect(manifest.options).not.toHaveProperty('dates');
        });

    it('retains the selected date path and other options without mutating selection state', () => {
        const selection = { dates: '  /machine/dates.tsv  ', seed: '42', quiet: true };
        const normalized = normalizeDateOption(selection);
        expect(normalized).toEqual({ dates: '/machine/dates.tsv', seed: '42', quiet: true });
        expect(selection.dates).toBe('  /machine/dates.tsv  ');
        const manifest = buildRunManifest({ activePlugins: ['bdsky-tree-prior'], inputPath: 'INPUT.stk',
            optionValues: normalized, ...stamps }, plugins);
        expect(manifest.options.dates).toBe('/machine/dates.tsv');
        expect(JSON.parse(encode(manifest)).options.dates).toBe('/machine/dates.tsv');
    });

    it('embeds inline dates without emitting a dates file option', () => {
        const annotations = [{ feature: 'sampling.date', content: 'A\t2020\nB\t2021\n' }];
        const manifest = buildRunManifest({ activePlugins: ['bdsky-tree-prior'], inputData: '>A\nAC\n>B\nAG\n',
            optionValues: normalizeDateOption({ dates: ' ' }), leafAnnotationData: annotations, ...stamps }, plugins);
        expect(manifest.options).not.toHaveProperty('dates');
        expect(JSON.parse(encode(manifest)).inputs.leafAnnotationData).toEqual(annotations);
    });
});
