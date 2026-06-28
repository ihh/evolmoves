// CORRECT dimension-switch DB toy: per-dimension prior is NORMALIZED (Zp=1), so the target's
// prior factor and the proposal's draw distribution AGREE (the DP-6a-style cancellation). Tests
// whether downKR + dimension switch is DB-clean. coupling differs per dim; dims differ (3 vs 2).
import { mersenneTwisterRNG } from '../rng';
const wA=[1.0,1.5], S=[3,2];
const prior=[[0.25,0.5,0.25],[0.6667,0.3333]];   // NORMALIZED per dim
const coup=[[0.0,1.0,-0.5],[0.5,-1.0]];
const fUn=(a:number,x:number,b:number)=>prior[a][x]*Math.exp(b*coup[a][x]);
const draw=(a:number,rng:()=>number)=>{let u=rng();for(let x=0;x<S[a];x++){u-=prior[a][x];if(u<=0)return x;}return S[a]-1;};
const metro=(a:number,x:number,b:number,rng:()=>number)=>{const xp=Math.floor(rng()*S[a]);return Math.log(rng())<Math.log(fUn(a,xp,b))-Math.log(fUn(a,x,b))?xp:x;};
const ladder=(n:number)=>n<=0?[1]:Array.from({length:n+1},(_,i)=>1-i/n);
// exact
const w=new Map<string,number>();let Z=0;for(let a=0;a<2;a++)for(let x=0;x<S[a];x++){const v=wA[a]*fUn(a,x,1);w.set(`${a}:${x}`,v);Z+=v;}
const ex=new Map<string,number>();for(const[k,v]of w)ex.set(k,v/Z);
const n=parseInt(process.env.N??'1',10), iters=parseInt(process.env.ITERS??'8000000',10), beta=ladder(n);
const rng=mersenneTwisterRNG(2024); const cnt=new Map<string,number>(); let a=0,x=0;
for(let it=0;it<iters;it++){
  const ap=1-a; let logR=0; let u=x;
  for(let k=1;k<=n;k++){logR+=(beta[k]-beta[k-1])*coup[a][u];u=metro(a,u,beta[k],rng);}
  let y=draw(ap,rng); const y0=y;
  for(let kk=1;kk<=n;kk++){y=metro(ap,y,beta[n-kk+1],rng);logR+=(beta[n-kk]-beta[n-kk+1])*coup[ap][y];}  // downKR
  const couplingTerm=n>0?logR:(coup[ap][y0]-coup[a][x]);
  // repairRatio (apex-draw proposal) + priorDelta (target prior) using NORMALIZED prior → cancel.
  const repairRatio=Math.log(prior[a][x])-Math.log(prior[ap][y0]);
  const priorDelta=Math.log(prior[ap][y0])-Math.log(prior[a][x]);
  const align=Math.log(wA[ap])-Math.log(wA[a]);
  if(Math.log(rng())<couplingTerm+repairRatio+priorDelta+align){a=ap;x=y;}
  cnt.set(`${a}:${x}`,(cnt.get(`${a}:${x}`)??0)+1);
}
let tv=0,mz=0;for(const[k,pe]of ex){const e=(cnt.get(k)??0)/iters;tv+=Math.abs(e-pe);mz=Math.max(mz,Math.abs(e-pe)/Math.sqrt(pe*(1-pe)/iters));}
console.log(`SWITCH downKR n=${n} TV=${(tv*0.5).toFixed(5)} maxZ=${mz.toFixed(2)} ${tv*0.5<0.002?'CLEAN':'BIASED'}`);
