# MixFrag IndelOverride port spec (Inc 2) — from agent a0469030fed41a65d

File: ts/substmodels/mixfrag.ts (helpers: tkf.ts, hmm.ts, mathutil.ts, tree.ts, priors.ts, mcmc.ts).

## Transcendental seam
All Util.{exp,log,log1p,expm1,cos,pow} → detmath → libm. Rust MUST use crate::detm::DetMath, NOT bare f64.
Two DIFFERENT log-sum primitives (reproduce each exactly):
- logAddExp(a,b) [mathutil:74]: ±inf short-circuit; max + log1p(exp(min-max)). Used: matrix self-loop, gap DP, assembly.
- logSumExp(arr) [mathutil:46]: max=Math.max(...); max + log(reduce from 0 ascending exp(v-max)). Used: marginal-length DP ONLY.
- log1mexp(x) [mathutil:63]: x<LN2 ? log(-expm1(-x)) : log1p(-exp(-x)). (in ComputeTKFProbs)
- NINF=-Infinity.

## 1. mixfragIndelTarget → factorOverrideTerm
- factorOverrideTerm: stateSchema[], operators[], logProb:()=>0, likelihoodFactorOverrides={'indel-pairhmm'→override},
  moveWeightOverrides={'indelRSlide'→0}.
- override = async (h,params,extra)=>mixfragIndelScore(h,params,mixture); IGNORES extra (fixed-mixture v1).
- resident: mixture={exts:number[F], weights:number[F]}. Default MIXFRAG_F2_PFAM: exts=[0.4139631,0.8603085],
  weights=[0.7008607,0.2991393] (F=2). λ,μ read per-eval from params.indel; r inert.
- validate: F>=1, len match, r_f∈[0,1), w_f>=0, |Σw−1|<=1e-9.

## 2. mixfragPairTransLog(probs, mixture, tempIndel=1) → (3F+2)² log matrix
indices mixfragPairIndex(F): S=0; M0=1; I0=1+F; D0=1+2F; E=3F+1; n=3F+2. F=1→SMIDE(0,1,2,3,4).
logTKF91 = buildTKF91JointMatrixLog(probs) [5×5, SMIDE order].
precompute: log_w[g]=w>0?log(w):NINF; log_1mr[f]=log1p(-r_f); log_r[f]=r==0?NINF:log(r_f);
  blocks=[[M0,1],[I0,2],[D0,3]] (destBase, SMIDE type idx).
T init NINF n×n.
S row: for [db,dty] in blocks, g in 0..F: T[S][db+g]= logTKF91[0][dty]==NINF?NINF: log_w[g]+logTKF91[0][dty];
       T[S][E]=logTKF91[0][4].
emit rows: for [sb,sty] in blocks, f in 0..F: src=sb+f;
  for [db,dty] in blocks, g in 0..F:
    off = logTKF91[sty][dty]==NINF?NINF: (log_1mr[f]+log_w[g])+logTKF91[sty][dty];
    T[src][db+g] = (sty==dty && f==g) ? logAddExp(log_r[f], off) : off;
  T[src][E]= logTKF91[sty][4]==NINF?NINF: log_1mr[f]+logTKF91[sty][4];
E row NINF; S column NINF. tempIndel!=1 ⇒ ×(1/tempIndel) finite entries — DEAD in prod (always 1).

buildTKF91JointMatrixLog [tkf.ts:1207]: from kappa/logAlpha/log1mAlpha/logBeta/log1mBeta/logGamma/log1mGamma:
  logKappa=kappa>0?log(kappa):NINF; log1mKappa=kappa<1?log1p(-kappa):NINF.
  mrowM=(log1mBeta+logKappa)+logAlpha; mrowI=logBeta; mrowD=(log1mBeta+logKappa)+log1mAlpha; mrowE=log1mBeta+log1mKappa;
  drowM=(log1mGamma+logKappa)+logAlpha; drowI=logGamma; drowD=(log1mGamma+logKappa)+log1mAlpha; drowE=log1mGamma+log1mKappa;
  rows S,M,I=[NINF,mrowM,mrowI,mrowD,mrowE]; D=[NINF,drowM,drowI,drowD,drowE]; E=[NINF×5].

ComputeTKFProbs(params,t,transitionsOnly=true) [tkf.ts:708]: uses λ,μ (r inert, exp_Qt=[]). Landmines:
  t<-1e-9 throw else clamp0. logAlpha=-μt; log1mAlpha=(μt==0)?-inf:log1mexp(μt). muSafe=max(μ,1e-300); kappa=λ/muSafe.
  muMinusLam=μ-λ. If <=0: logBeta=0,log1mBeta=-inf,logGamma=-inf,log1mGamma=0.
  Else: E1=-expm1(-muMinusLam·t); denomMix=muMinusLam+λ·E1; logBeta=log(λ)+logE1−logDenomMix; log1mBeta=log(muMinusLam)−logDenomMix.
   γ Taylor if muMinusLam·t<1e-6: correction=(5μ+2λ)t/6; logGamma=(t==0)?-inf:log(λ)+log(t)−Math.LN2(0.6931471805599453)+log1p(-correction);
     log1mGamma=logGamma==-inf?0:log1mexp(-logGamma). Else logGamma=gamma==0?-inf:log(gamma); log1mGamma=log1p(-gamma) [real gamma from closed forms lines 771-790].

## 3. logMixFragPairGapProb(matLog, pairwise, lenX, lenY) → per-branch gap score
n=len; F=(n-2)/3. twoF=2F. localToMat[s]= s<F? I0+s : D0+(s-F).
Tind[s][sp]=matLog[localToMat[s]][localToMat[sp]] (2F×2F); exitM[s][g]=matLog[localToMat[s]][M0+g] (2F×F); exitE[s]=matLog[localToMat[s]][E].
gapForward(xIdx,i,j)→{toM:F, toE}:
  if i==0&&j==0: toM[g]=matLog[xIdx][M0+g]; toE=matLog[xIdx][E]; return.
  entryI[g]=matLog[xIdx][I0+g]; entryD[g]=matLog[xIdx][D0+g].
  prevRow = (j+1) cells all NINF (W(-1,·)). for a=0..i: curRow=new(j+1); for b=0..j:
    cell=[2F].fill(NINF); if a==0&&b==0 {curRow[b]=cell; continue}
    // I_g if b>=1: left=curRow[b-1]; acc=(a==0&&b==1)?entryI[g]:NINF; for s in 0..2F: acc=logAddExp(acc,left[s]+Tind[s][g]); cell[g]=acc
    // D_g if a>=1: up=prevRow[b]; acc=(a==1&&b==0)?entryD[g]:NINF; for s in 0..2F: acc=logAddExp(acc,up[s]+Tind[s][F+g]); cell[F+g]=acc
    curRow[b]=cell
    prevRow=curRow (after b loop)
  Wij=prevRow[j]; toM[g]=fold_{s 0..2F} logAddExp(·, Wij[s]+exitM[s][g]) from NINF; toE=fold_{s} logAddExp(·,Wij[s]+exitE[s]) from NINF.
walk: prevX=prevY=-1; phi=null(F-vec log). for [x,y] in pairwise.getPairs() [ascending anc x, 0-idx]:
   i=x-(prevX+1); j=y-(prevY+1);
   if phi==null: phi=gapForward(S,i,j).toM
   else: next=[F].fill(NINF); for f in 0..F(OUTER): if phi[f]==NINF continue; gM=gapForward(M0+f,i,j).toM;
         for g in 0..F: next[g]=logAddExp(next[g], phi[f]+gM[g]); phi=next
   prevX=x; prevY=y
 fi=lenX-(prevX+1); fj=lenY-(prevY+1);
 if phi==null: return gapForward(S,fi,fj).toE
 result=NINF; for f in 0..F: if phi[f]==NINF continue; result=logAddExp(result, phi[f]+gapForward(M0+f,fi,fj).toE); return result.
 (mirror of hmm.ts:530 logPairAlignGapProb anchor walk.)

## 4. mixfragMarginalLengthLogProb(L,λ,μ,mixture,tempIndel=1)
kappa=μ>0?λ/μ:2; if !(0<kappa<1) return NINF. if L==0: logP=log1p(-kappa).
else: logKappa=log(kappa); log1mKappa=log1p(-kappa); log_w[f]=w>0?log(w):NINF; log_1mr[f]=log1p(-r_f); log_r[f]=r==0?NINF:log(r_f);
  logS[f][g]= f==g? logAddExp(log_r[f], (log_1mr[f]+log_w[g])+logKappa) : (log_1mr[f]+log_w[g])+logKappa;
  logc[f]= log1p(-r_f)+log1mKappa;
  phi=log_w.slice(); for step 1..L-1: next[g]=logSumExp([phi[0]+logS[0][g],...,phi[F-1]+logS[F-1][g]]) (f ascending); phi=next;
  logP=logKappa + logSumExp([phi[f]+logc[f] ...]).
 return tempIndel==1?logP:logP/tempIndel. **USES logSumExp (not logAddExp)**.

## 5. ASSEMBLY mixfragIndelScore(history,params,mixture)
{λ,μ}=params.indel; logIndel=0.
(A) for branch in [...pairwise.keys()].sort(a-b): [m,n]=parseBranch; a=get(m,n); t=branchLength.get(branch);
    logIndel += logMixFragPairGapProb(matrix(λ,μ,mix,t), a, seqLen(m), seqLen(n)).
(B) for node in GetTreeNodes(tree) [ascending id]: deg=degree(node); if deg<=1 continue;
    logIndel -= (deg-1)*mixfragMarginalLengthLogProb(seqLen(node),λ,μ,mix,1).
return logIndel.  = Σ_branch gapProb − Σ_node (deg-1)·marginal. ASCENDING BranchKey / node-id (bit-critical).
MIRRORS base-TKF92 mcmc.ts:1068-1088 exactly (same sorts, orientation X=m=lo/Y=n=hi, deg-1 skip deg<=1).
Substitution factor NOT touched.

## 6. TEMPERING (mcmc.ts:1056): override returns UNTEMPERED; framework does logIndel += (1/T_indel)*override(...).
Rust IndelOverride::log_indel returns untempered Σ; engine applies 1/T_indel outside. Matrix+marginal built tempIndel=1 (no double-temper).

## 7. REDUCTION ANCHOR F=1,w=[1] (test cross-check, NOT the port's bit-identity target):
- matrix → BYTE-identical to TKF92JointPairHMM log matrix (log_w[0]=0 exact).
- gapProb → machine-precision = logPairAlignGapProb (DP vs 2F1 closed form).
- marginal → machine-precision = tkf92RootLengthLogProb (op structure differs).
Port bit-identity is vs THIS TS path, not TKF92.

## 8. LANDMINES: logSumExp≠logAddExp (different sites); ComputeTKFProbs removable singularities (μ<=λ branch, γ Taylor @<1e-6 w/ Math.LN2,
 t<0, muSafe, log1mexp); log1p/expm1 (never log(1-x)); W(0,0)=all-NINF; ===NINF guards change which adds happen; left-assoc sums;
 canonical order; cache is score-preserving (Rust need not replicate — from-scratch is bit-identical); ComputeTKFProbs transitionsOnly=true.

## Gate plan (Inc 2):
- VALUE: engine MixFragIndel.log_indel == TS mixfragIndelScore == 0.00e+0 (4/6/8×DNA/protein). F=1,w=[1] reduction == log_indel_history bit-check (machine-precision).
- CHAIN: full mixed-move (incl alignBranch/alignNode/reattachMtm — MixFrag KEEPS realigning) vs runMCMC {mixfrag override} — 0 sel/acc, maxHRΔ=0, final MSA/topo/BL bit-identical.
  ⇒ requires threading &IndelFactor into the ALIGN + reattach + prune_graft_align_forward fns too (Inc 0 only did the EM-path fns). This is the "Inc 2 threads the rest" step.
- v1 fixed mixture (chain-constant). v2 sampled (mixfragExtSlide/WeightSlide, σ adapt iter99) = later.
