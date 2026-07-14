import { parseTreeAndMSA } from '../history';
import { pruneGraftAlignForward } from '../mcmc';
import { proposeAttachmentPoint } from '../mcmc-runner';
import { denseRateMatrixFromJSON } from '../submat';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { seededRNG, forkRng } from '../rng';
import { makeBranchKey } from '../tree';
import { enablePerfCounters, resetPerfCounters, getPerfBreakdown } from '../perf-counters';
import * as fs from 'fs';
const lg=JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json','utf8'));
const params={sub:denseRateMatrixFromJSON(lg),indel:{lambda:0.02,mu:0.021,r:0.5}} as any;
const ext=extendedObservedAlphabet((lg.alphabet as string).split(''));
const dc=(c:string)=>decodeResidue(c,ext,'lenient');
const pf=(p:string)=>{const r=new Map<string,string>();let n='',b:string[]=[];const fl=()=>{if(n)r.set(n,b.join(''));};for(const l of fs.readFileSync(p,'utf8').split('\n')){if(l.startsWith('>')){fl();n=l.slice(1).trim();b=[];}else b.push(l.trim());}fl();return r;};
const nwk=fs.readFileSync('/tmp/bp-spr-globins/move_0.before.tree','utf8').trim().replace(/'/g,'');
const H=parseTreeAndMSA(nwk,pf('/tmp/bp-spr-globins/move_0.before.fasta'),ext.alphabet,'-',dc).history;
const N=Number(process.argv[2]??60);
(async()=>{
  enablePerfCounters(true); resetPerfCounters();
  const rng=seededRNG(1); const bl=(a:number,bb:number)=>H.branchLength.get(makeBranchKey(a,bb))??0.1;
  let ok=0; const t0=Date.now();
  for(let k=0;k<N;k++){const ap=proposeAttachmentPoint(rng,H,false);if(!ap)continue;
    const lLn=bl(ap.l,ap.n),lJx=bl(ap.j,ap.x);
    try{const bd=await pruneGraftAlignForward(forkRng(seededRNG(100+k)),ap.i,ap.j,ap.x,ap.l,ap.n,H,0.5*lLn,lJx,Infinity,params,3000);if(bd.valid)ok++;}catch{}}
  const dt=Date.now()-t0;
  for(const r of getPerfBreakdown().sort((a,b)=>b.ms-a.ms)) console.log('  '+r.label.padEnd(14)+r.ms.toFixed(0).padStart(7)+' ms '+String(r.n).padStart(6)+' calls '+(r.ms/r.n).toFixed(2)+' ms/call '+(r.ms/dt*100).toFixed(1)+'%');
  console.log(`${N} moves: ${(dt/N).toFixed(1)} ms/call, ${ok} valid`);
})();
