# M3 sweep — focused grid (F-holdout)

Axes: (explicit points); held: {}.
Sizing: R=1 × numChains=4 (2 displaced) × 5000 iter, gpuPolicy=neither, seedBase=20260611.

Pareto on (mean **ESS_LL/sec**, mean **displaced-init pTopo**). Displaced pTopo = topology recovery from a wrong start = topology-mixing power; truth-init pTopo (pTopoT) is a sanity column that should stay high.

## Per grid point (aggregated across fixtures)

| pt | values | mean ESS/sec | min ESS/sec | mean pTopoD | min pTopoD | mean pTopoT | Pareto |
|--|--|--|--|--|--|--|--|
| 1 | band=24,logScl=0.5,subExp=0.4,wAlign=1,wPG=0.5,wPGA=0.5,wTS=1 | 0.014 | 0.014 | 0.000 | 0.000 | 0.666 | ★ |
| 0 | band=24,logScl=0.5,subExp=0.2,wAlign=0.5,wPG=0.5,wPGA=0.5,wTS=1 | 0.013 | 0.013 | 0.000 | 0.000 | 0.478 |  |
| 2 | band=24,logScl=0.5,subExp=0.2,wAlign=2,wPG=0.5,wPGA=0.5,wTS=1 | 0.012 | 0.012 | 0.000 | 0.000 | 0.334 |  |

## Top-3 (joint Pareto frontier, ranked by ESS/sec + displaced-pTopo rank-sum)

1. **band=24,logScl=0.5,subExp=0.2,wAlign=0.5,wPG=0.5,wPGA=0.5,wTS=1** — mean ESS/sec 0.013 (min 0.013), mean pTopoD 0.000 (min 0.000), mean pTopoT 0.478
   - F-holdout: ESS/sec 0.013, pTopoD 0.000, pTopoT 0.478, R̂ 6.38
2. **band=24,logScl=0.5,subExp=0.4,wAlign=1,wPG=0.5,wPGA=0.5,wTS=1** — mean ESS/sec 0.014 (min 0.014), mean pTopoD 0.000 (min 0.000), mean pTopoT 0.666
   - F-holdout: ESS/sec 0.014, pTopoD 0.000, pTopoT 0.666, R̂ 6.77
3. **band=24,logScl=0.5,subExp=0.2,wAlign=2,wPG=0.5,wPGA=0.5,wTS=1** — mean ESS/sec 0.012 (min 0.012), mean pTopoD 0.000 (min 0.000), mean pTopoT 0.334
   - F-holdout: ESS/sec 0.012, pTopoD 0.000, pTopoT 0.334, R̂ 11.23