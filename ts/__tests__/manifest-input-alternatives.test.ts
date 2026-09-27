import { buildManifestOptions, validateComposition, type BuilderConfig } from '../evolbrew/manifest-builder';
import { allPlugins } from '../plugin-registry-index';
import type { PluginDescriptor } from '../plugin-registry';

const plugins = allPlugins();
const dated = plugins.find(p => p.name === 'bdsky-tree-prior')!;
const dates = { feature: 'sampling.date', content: 'A\t2020\nB\t2021\n' };

function check(config: BuilderConfig, descriptors: PluginDescriptor[], accepted: boolean) {
    const violations = validateComposition(config, descriptors).violations;
    expect(violations.some(v => v.code === 'missing-required-input')).toBe(!accepted);
    if (accepted) expect(() => buildManifestOptions(config, descriptors)).not.toThrow();
    else expect(() => buildManifestOptions(config, descriptors)).toThrow(/requires.*input/);
}

it('all date-requiring descriptors export their inline annotation alternative', () => {
    const required = plugins.filter(p => p.requiresInput?.includes('dates'));
    expect(required).toHaveLength(7);
    for (const p of required) expect(p.inputLeafAnnotations?.dates).toBe('sampling.date');
});

it.each([
    [{}, [dates], true],
    [{ dates: '/dates.tsv' }, [], true],
    [{ dates: '  ' }, [dates], true],
    [{}, [], false],
    [{}, [{ ...dates, content: ' \n\t' }], false],
    [{}, [{ ...dates, feature: 'other.date' }], false],
] as const)('agrees across both gates for options %j and annotations %j', (optionValues, entries, accepted) => {
    check({ activePlugins: [dated.name], optionValues, leafAnnotationData: [...entries] }, plugins, accepted);
});

it('does not accept annotations unless the descriptor declares the alternative', () => {
    const { inputLeafAnnotations: _unused, ...legacy } = dated;
    check({ activePlugins: [dated.name], leafAnnotationData: [dates] }, [legacy], false);
    check({ activePlugins: [dated.name], optionValues: { dates: '/dates.tsv' } }, [legacy], true);
});

it('supports a non-date input and feature through serialized descriptor data', () => {
    const synthetic: PluginDescriptor = { ...dated, name: 'annotation-test-prior',
        requiresInput: ['traits'], inputLeafAnnotations: { traits: 'example.trait' } };
    const descriptors = JSON.parse(JSON.stringify([synthetic]));
    check({ activePlugins: [synthetic.name], leafAnnotationData: [{ feature: 'example.trait', content: 'A\tnorth' }] }, descriptors, true);
    check({ activePlugins: [synthetic.name], leafAnnotationData: [dates] }, descriptors, false);
});
