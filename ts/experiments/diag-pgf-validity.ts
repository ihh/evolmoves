/** Does the NON-realigning pruneGraftForward really return invalid for most target
 * edges (vs the realigning pruneGraftAlignForward)?  Counts valid/invalid for both over
 * move_0's SPR candidate set, at realistic lengths. */
import * as fs from 'fs';
import { parseTreeAndMSA, History } from '../history';
import { pruneGraftForward, pruneGraftAlignForward } from '../mcmc';
import { proposeAttachmentPoint } from '../mcmc-runner';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { makeBranchKey, parseBranch } from '../tree';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { seededRNG } from '../rng';

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
const ext = extendedObservedAlphabet((lg.alphabet as string).split(''));
const dc = (c: string) => decodeResidue(c, ext, 'lenient');
function parseFasta(p: string) { const r = new Map<string, string>(); let nm = '', buf: string[] = []; for (const l of fs.readFileSync(p, 'utf8').split('\n')) { if (l.startsWith('>')) { if (nm) r.set(nm, buf.join('')); nm = l.slice(1).trim(); buf = []; } else buf.push(l.trim()); } if (nm) r.set(nm, buf.join('')); return r; }
const Ha: History = parseTreeAndMSA(fs.readFileSync('/home/yam/baliphy/exp/spr-moves-v3/move_0.before.tree', 'utf8').trim().replace(/'/g, ''), parseFasta('/home/yam/baliphy/exp/spr-moves-v3/move_0.before.fasta'), ext.alphabet, '-', dc).history;
const bl = (a: number, b: number) => Ha.branchLength.get(makeBranchKey(a, b)) ?? 0.1;

(async () => {
    const rng = seededRNG(99); const seen = new Set<string>();
    const cands: { i: number; j: number; x: number; l: number; n: number }[] = [];
    for (let t = 0; t < 40000 && cands.length < 400; t++) {
        const ap = proposeAttachmentPoint(rng, Ha, false); if (!ap) continue;
        const key = `${ap.j},${ap.x},${ap.l},${ap.n}`; if (seen.has(key)) continue; seen.add(key);
        cands.push({ i: ap.i, j: ap.j, x: ap.x, l: ap.l, n: ap.n });
    }
    let pgfValid = 0, pgfInvalid = 0, pgfThrew = 0, pgaValid = 0, pgaInvalid = 0;
    const r2 = seededRNG(7);
    for (const c of cands) {
        const lLn = bl(c.l, c.n), lJx = bl(c.j, c.x);
        try { const bd = await pruneGraftForward(r2, c.i, c.j, c.x, c.l, c.n, Ha, 0.5 * lLn, lJx, params); bd.valid ? pgfValid++ : pgfInvalid++; }
        catch { pgfThrew++; }
        try { const bd = await pruneGraftAlignForward(r2, c.i, c.j, c.x, c.l, c.n, Ha, 0.5 * lLn, lJx, Infinity, params); bd.valid ? pgaValid++ : pgaInvalid++; }
        catch { pgaInvalid++; }
    }
    console.log(`# move_0 before-history, ${cands.length} distinct SPR candidates, realistic lengths (0.5*l_ln offset, inherited pendant):`);
    console.log(`#   pruneGraftForward      (NO realign): valid=${pgfValid}  invalid=${pgfInvalid}  threw=${pgfThrew}`);
    console.log(`#   pruneGraftAlignForward (realign):    valid=${pgaValid}  invalid=${pgaInvalid}`);
})().catch(e => { console.error(e); process.exit(1); });
