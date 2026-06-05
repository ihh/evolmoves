/**
 * TS↔WASM parity test: run the existing SBC fixture's SMIDE Forward
 * through both the TS implementation and the WASM kernel, assert that
 * the two `logForward` values agree at `atol = 1e-9`.
 *
 * Skipped if the WASM artifact at `rust/pkg/evolmoves.js` is missing
 * (e.g.\ in a fresh checkout before `wasm-pack build` has been run).
 */
import * as fs from 'fs';
import * as path from 'path';

import { TKF92JointPairHMM } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping, Alphabet, Sequence } from '../../sequence';
import { FullEnvelope } from '../../envelope';
import { SmideForwardMatrix, SmideStateIndex } from '../../smide';

const WASM_PKG = path.resolve(__dirname, '../../../rust/pkg/evolmoves.js');
const WASM_AVAILABLE = fs.existsSync(WASM_PKG);

// Skip the suite cleanly if the WASM artifact hasn't been built yet.
const maybeDescribe = WASM_AVAILABLE ? describe : describe.skip;

maybeDescribe('SMIDE WASM parity', () => {
    // Dynamically import the shim (which loads the WASM module) only
    // when the artifact is present.  Top-level import would otherwise
    // throw in a fresh checkout.
    let smideLogForwardFullWasm: (i: any) => number;

    beforeAll(async () => {
        const shim = await import('../smide-wasm');
        smideLogForwardFullWasm = shim.smideLogForwardFullWasm;
    });

    function makeFixture(xSeq: Sequence, ySeq: Sequence, t: number) {
        const dna: Alphabet = ['A', 'C', 'G', 'T'];
        const mapping = createDummyAlphabetMapping(dna);
        const sub = new DenseRateMatrix(mapping);
        for (let i = 0; i < 4; i++)
            for (let j = 0; j < 4; j++)
                if (i !== j) sub.setRate(i, j, 0.1);
        sub.setNegativeDiagonal();
        const hmm = new TKF92JointPairHMM(
            { sub, indel: { lambda: 0.1, mu: 0.105, r: 0.5 } },
            t,
        );
        const xProf = xSeq.map((s) => {
            const row = Array(4).fill(-Infinity);
            row[s] = 0;
            return row;
        });
        const yProf = ySeq.map((s) => {
            const row = Array(4).fill(-Infinity);
            row[s] = 0;
            return row;
        });
        const env = FullEnvelope(xSeq.length, ySeq.length, 5);
        const fwd = new SmideForwardMatrix(hmm, xProf, yProf, env);
        const tsLogZ = fwd.getLogForward();

        // Materialise flat inputs for WASM.
        const tLog = hmm.getLogTransitionMatrix();
        const logTrans: number[] = [];
        for (let i = 0; i < 5; i++)
            for (let j = 0; j < 5; j++)
                logTrans.push(tLog[i][j]);

        const logEmit = hmm.getLogEmissionFunction();
        const logSub: number[] = [];
        for (let i = 0; i < 4; i++)
            for (let j = 0; j < 4; j++)
                logSub.push(logEmit(SmideStateIndex.SmideStateM, i, j));
        const logIns: number[] = [];
        for (let j = 0; j < 4; j++)
            logIns.push(logEmit(SmideStateIndex.SmideStateI, null, j));
        const logDel: number[] = [];
        for (let i = 0; i < 4; i++)
            logDel.push(logEmit(SmideStateIndex.SmideStateD, i, null));

        const x: number[] = [];
        for (const row of xProf) for (const v of row) x.push(v);
        const y: number[] = [];
        for (const row of yProf) for (const v of row) y.push(v);

        return { tsLogZ, logTrans, logSub, logIns, logDel, x, y };
    }

    test.each([
        { name: 'empty', x: [] as Sequence, y: [] as Sequence, t: 1.0 },
        { name: '1x1_match', x: [0] as Sequence, y: [0] as Sequence, t: 1.0 },
        { name: '3x3_dna', x: [0, 1, 2] as Sequence, y: [0, 1, 3] as Sequence, t: 0.5 },
        { name: '5x4_dna', x: [0, 1, 2, 3, 0] as Sequence, y: [0, 1, 3, 2] as Sequence, t: 1.0 },
    ])('WASM matches TS on $name', ({ x, y, t }) => {
        const fx = makeFixture(x, y, t);
        const wasmLogZ = smideLogForwardFullWasm({
            logTrans: fx.logTrans,
            logSub: fx.logSub,
            logIns: fx.logIns,
            logDel: fx.logDel,
            x: fx.x,
            y: fx.y,
            A: 4,
            Lx: x.length,
            Ly: y.length,
        });
        const diff = Math.abs(wasmLogZ - fx.tsLogZ);
        expect(diff).toBeLessThan(1e-9);
    });
});
