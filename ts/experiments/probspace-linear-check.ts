import { forwardLikelihoodLinearSpace } from '../smide';
import { smideProbspaceLogForwardLinear } from '../smide-probspace';
import { TKF92JointPairHMM } from '../tkf';
import { FullEnvelope } from '../envelope';
import { denseRateMatrixFromJSON } from '../submat';
import * as fs from 'fs';
const lg=JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json','utf8'));
const params={sub:denseRateMatrixFromJSON(lg),indel:{lambda:0.02,mu:0.021,r:0.5}} as any;
function rp(L:number,A:number,seed:number){let s=seed>>>0;const r=()=>{s=(1103515245*s+12345)>>>0;return s/0x100000000;};const o=[];for(let i=0;i<L;i++){const v=Array.from({length:A},()=>r()+0.02);const z=v.reduce((a,b)=>a+b,0);o.push(v.map(x=>Math.log(x/z)));}return o;}
const hmm=new TKF92JointPairHMM(params,0.3);
for(const L of [40,80,159,300]){
  const x=rp(L,20,1),y=rp(L,20,2); const env=FullEnvelope(L,L,hmm.getLogTransitionMatrix().length);
  const ref=forwardLikelihoodLinearSpace(hmm,x,y,env);
  const prob=smideProbspaceLogForwardLinear(hmm,x,y,env);
  const refI=forwardLikelihoodLinearSpace(hmm,x,y,env,{internal:true});
  const probI=smideProbspaceLogForwardLinear(hmm,x,y,env,{internal:true});
  const nrep=L<=80?40:12;
  let t0=performance.now();for(let r=0;r<nrep;r++)forwardLikelihoodLinearSpace(hmm,x,y,env);const tL=(performance.now()-t0)/nrep;
  t0=performance.now();for(let r=0;r<nrep;r++)smideProbspaceLogForwardLinear(hmm,x,y,env);const tP=(performance.now()-t0)/nrep;
  console.log(`L=${String(L).padStart(3)} |Δ|=${Math.abs(ref-prob).toExponential(2)} |Δinternal|=${Math.abs(refI-probI).toExponential(2)}  log=${tL.toFixed(2)}ms prob=${tP.toFixed(2)}ms  ${(tL/tP).toFixed(1)}x`);
}
