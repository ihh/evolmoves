/** Calibrated runs must replay independently of the launch working directory. */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const LOADER = path.join(REPO, 'node_modules', 'tsx', 'dist', 'loader.mjs');

function runCLI(cwd: string, args: string[]) {
    return spawnSync(process.execPath, ['--import', LOADER, CLI, ...args], {
        cwd, encoding: 'utf8', timeout: 60000,
    });
}

describe('calibrated weights in CLI manifests', () => {
    it.each([false, true])('replays relative weights from another directory (explicit override: %s)', (override) => {
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evolmoves-weights-replay-'));
        const origin = path.join(dir, 'origin');
        const other = path.join(dir, 'other');
        fs.mkdirSync(origin);
        fs.mkdirSync(other);
        try {
            fs.copyFileSync(path.join(REPO, 'ts', '__tests__', '__data__', 'test.stk'), path.join(origin, 'input.stk'));
            fs.copyFileSync(path.join(REPO, 'ts', '__tests__', '__data__', 'lg.json'), path.join(origin, 'model.json'));
            fs.writeFileSync(path.join(origin, 'weights.json'), JSON.stringify({ classWeights: { topology: 2, alignment: 3 } }));
            const manifestPath = path.join(origin, 'manifest.json');
            const outputPath = path.join(origin, 'output.stk');
            const original = runCLI(origin, ['mcmc', '-i', 'input.stk', '-m', 'model.json',
                '-n', '8', '-t', '1', '-b', '0', '-s', '42', '--weights', './weights.json',
                ...(override ? ['--class-weight-topology', '5'] : []),
                '--manifest', 'manifest.json', '-o', 'output.stk', '-q']);
            expect(original.stderr).not.toMatch(/Error:/);
            expect(original.status).toBe(0);
            const expected = fs.readFileSync(outputPath, 'utf8');
            const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
            expect(Number(manifest.options.classWeightTopology)).toBe(override ? 5 : 2);
            expect(manifest.options.classWeightAlignment).toBe(3);

            // No weights file exists in the replay cwd. Remove the output so a no-op cannot pass.
            fs.unlinkSync(outputPath);
            const replay = runCLI(other, ['launch', manifestPath]);
            expect(replay.stderr).not.toMatch(/Error:/);
            expect(replay.status).toBe(0);
            expect(fs.readFileSync(outputPath, 'utf8')).toBe(expected);
            expect(path.isAbsolute(manifest.options.weights)).toBe(true);
            // macOS exposes /var via /private/var; the child cwd uses the physical path.
            expect(fs.realpathSync(manifest.options.weights)).toBe(fs.realpathSync(path.join(origin, 'weights.json')));
        } finally {
            fs.rmSync(dir, { recursive: true, force: true });
        }
    });
});
