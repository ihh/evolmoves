/** Production CLI regressions for issue #54's import and validation boundaries. */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '../..');
const CLI = path.join(REPO, 'ts/cli/evolmoves.ts');
const LOADER = path.join(REPO, 'node_modules/tsx/dist/loader.mjs');
const DATA = path.join(REPO, 'ts/__tests__/__data__');
let dir: string;
beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evolmoves-interface-')); });
afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));
function cli(args: string[], entry = CLI) {
    return spawnSync(process.execPath, ['--import', LOADER, entry, ...args], {
        encoding: 'utf8', timeout: 60000, cwd: dir,
    });
}
function xml(spec: string, datatype = 'nucleotide') {
    const seqs = datatype === 'standard' ? ['0101', '0111', '1101', '0100'] : ['ACGT', 'ACGA', 'ACGG', 'ACGC'];
    return `<beast><data dataType="${datatype}">${seqs.map((seq, i) =>
        `<sequence taxon="${'ABCD'[i]}" value="${seq}"/>`).join('')}</data>
<tree spec="Tree"><trait spec="TraitSet" traitname="type" value="A=X,B=X,C=Y,D=Y"/>
<trait spec="TraitSet" traitname="date" value="A=2011,B=2012,C=2013,D=2014"/></tree>
<run spec="MCMC"><distribution spec="${spec}"/></run></beast>`;
}
function importXml(body: string) {
    const input = path.join(dir, 'input.xml');
    fs.writeFileSync(input, body);
    return cli(['import', input, '-o', path.join(dir, 'imported')]);
}

it('wires the extracted BDMM trait and launches the imported manifest', () => {
    const imported = importXml(xml('bdmmprime.distribution.BDMMPrime'));
    expect(imported.status).toBe(0);
    const filename = path.join(dir, 'imported/manifest.json');
    const manifest = JSON.parse(fs.readFileSync(filename, 'utf8'));
    expect(manifest.options.bdmm).toBe(true);
    expect(manifest.options.bdmmDemeData).toBe(path.join(dir, 'imported/trait.tsv'));
    expect(fs.readFileSync(manifest.options.bdmmDemeData, 'utf8')).toContain('D\tY');
    Object.assign(manifest.options, { iterations: 2, thinning: 1, burnIn: 0, seed: 42 });
    fs.writeFileSync(filename, JSON.stringify(manifest));
    const launched = cli(['launch', filename]);
    expect(launched.status).toBe(0);
    expect(launched.stderr).toContain('BDMM multi-type birth-death');
});

it.each(['bdsky.evolution.speciation.BDSIR', 'phydyn.distribution.STreeLikelihood'])(
    'identifies unsupported epidemic construct %s before offering a fallback', spec => {
        const imported = importXml(xml(spec));
        expect(imported.status).toBe(0);
        expect(imported.stderr).toMatch(new RegExp(`UNSUPPORTED:.*${spec.replace(/\./g, '\\.')}`));
    });

it('explicitly reports standard data rather than silently assuming a DNA alphabet', () => {
    const imported = importXml(xml('Coalescent', 'standard'));
    expect(imported.stderr).toMatch(/UNSUPPORTED:.*dataType.*standard/i);
});

it.each(['abc', 'NaN', 'Infinity', '1.5', '3oops', '0'])(
    'rejects invalid iteration count %s before writing output', iterations => {
        const output = path.join(dir, 'out.stk');
        const run = cli(['mcmc', '-i', path.join(DATA, 'test.stk'), '-m', path.join(DATA, 'lg.json'),
            '-n', iterations, '-o', output]);
        expect(run.status).toBe(1);
        expect(run.stderr).toMatch(/--iterations.*positive.*integer/i);
        expect(fs.existsSync(output)).toBe(false);
    });

it.each([
    ['inputs', { manifestVersion: 1, command: 'mcmc', options: {} }],
    ['outputs', { manifestVersion: 1, command: 'mcmc', options: {}, inputs: { inputAbsPath: 'a', modelAbsPath: null } }],
    ['options', { manifestVersion: 1, command: 'mcmc', options: [], inputs: {}, outputs: {} }],
])('rejects a malformed manifest with an actionable %s diagnostic', (field, manifest) => {
    const file = path.join(dir, 'bad.json');
    fs.writeFileSync(file, JSON.stringify(manifest));
    const run = cli(['launch', file]);
    expect(run.status).toBe(1);
    expect(run.stderr).toMatch(new RegExp(`Error:.*[Mm]anifest.*${field}`));
    expect(run.stderr).not.toMatch(/TypeError:|\bat .*\.ts:\d/);
});

it.each([
    ['leafAnnotationAbsPaths', {}], ['leafAnnotationAbsPaths', [null]],
    ['leafAnnotationData', 42], ['leafAnnotationData', [{ feature: 'sampling.date' }]],
])('validates optional annotation structure in %s before materialization', (field, value) => {
    const file = path.join(dir, 'bad-annotation.json');
    fs.writeFileSync(file, JSON.stringify({ manifestVersion: 1, command: 'mcmc', options: {},
        inputs: { inputAbsPath: 'a', modelAbsPath: null, [field]: value },
        outputs: { outputAbsPath: null, traceAbsPath: null } }));
    const run = cli(['launch', file]);
    expect(run.status).toBe(1);
    expect(run.stderr).toContain(`inputs.${field}`);
    expect(run.stderr).not.toMatch(/TypeError:|ERR_INVALID_ARG_TYPE|\bat .*\.ts:\d/);
});

it('help and version never initialize or warn about a missing WASM kernel', () => {
    const clean = path.join(dir, 'clean');
    fs.mkdirSync(clean);
    fs.cpSync(path.join(REPO, 'ts'), path.join(clean, 'ts'), { recursive: true });
    fs.copyFileSync(path.join(REPO, 'package.json'), path.join(clean, 'package.json'));
    fs.symlinkSync(path.join(REPO, 'node_modules'), path.join(clean, 'node_modules'), 'dir');
    const entry = path.join(clean, 'ts/cli/evolmoves.ts');
    for (const args of [['--help'], ['mcmc', '--help'], ['--version'], ['help', 'mcmc']]) {
        const run = cli(args, entry);
        expect(run.status).toBe(0);
        expect(run.stdout).toMatch(/Usage:|1\.0\.0/);
        expect(run.stderr).toBe('');
    }
    // An actual analysis still diagnoses an unavailable accelerated backend.
    const run = cli(['mcmc', '-i', path.join(DATA, 'test.stk'), '-m', path.join(DATA, 'lg.json'), '-n', '1'], entry);
    expect(run.stderr).toMatch(/wasm-kernel.*SLOW/);
    const literal = cli(['mcmc', '-i', path.join(DATA, 'test.stk'), '-m', path.join(DATA, 'lg.json'), '-n', '1', '-o', '--help']);
    expect(literal.status).toBe(0);
    expect(fs.existsSync(path.join(dir, '--help'))).toBe(true);
});
