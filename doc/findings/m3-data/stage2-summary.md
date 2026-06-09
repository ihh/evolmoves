# M3 sweep — focused grid (F-hard, F-std, F-big, F-easy)

Axes: wAlign, subExp; held: {"wPGA":0.5,"wTS":1,"wPG":0.5,"band":24,"logScl":0.5}.
Sizing: R=1 × numChains=4 (2 displaced) × 5000 iter, gpuPolicy=neither, seedBase=20260612.

Pareto on (mean **ESS_LL/sec**, mean **displaced-init pTopo**). Displaced pTopo = topology recovery from a wrong start = topology-mixing power; truth-init pTopo (pTopoT) is a sanity column that should stay high.

## Per grid point (aggregated across fixtures)

| pt | values | mean ESS/sec | min ESS/sec | mean pTopoD | min pTopoD | mean pTopoT | Pareto |
|--|--|--|--|--|--|--|--|
| 0 | band=24,logScl=0.5,subExp=0.2,wAlign=0.5,wPG=0.5,wPGA=0.5,wTS=1 | 0.152 | 0.094 | 0.594 | 0.222 | 0.801 | ★ |
| 1 | band=24,logScl=0.5,subExp=0.4,wAlign=0.5,wPG=0.5,wPGA=0.5,wTS=1 | 0.111 | 0.049 | 0.420 | 0.000 | 0.784 |  |
| 8 | band=24,logScl=0.5,subExp=0.2,wAlign=2,wPG=0.5,wPGA=0.5,wTS=1 | 0.110 | 0.062 | 0.466 | 0.000 | 0.889 |  |
| 5 | band=24,logScl=0.5,subExp=0.4,wAlign=1,wPG=0.5,wPGA=0.5,wTS=1 | 0.101 | 0.036 | 0.500 | 0.000 | 0.760 |  |
| 4 | band=24,logScl=0.5,subExp=0.2,wAlign=1,wPG=0.5,wPGA=0.5,wTS=1 | 0.097 | 0.041 | 0.489 | 0.000 | 0.833 |  |
| 2 | band=24,logScl=0.5,subExp=0.6,wAlign=0.5,wPG=0.5,wPGA=0.5,wTS=1 | 0.094 | 0.055 | 0.441 | 0.000 | 0.839 |  |
| 6 | band=24,logScl=0.5,subExp=0.6,wAlign=1,wPG=0.5,wPGA=0.5,wTS=1 | 0.093 | 0.036 | 0.368 | 0.138 | 0.763 |  |
| 10 | band=24,logScl=0.5,subExp=0.6,wAlign=2,wPG=0.5,wPGA=0.5,wTS=1 | 0.075 | 0.024 | 0.524 | 0.000 | 0.796 |  |
| 9 | band=24,logScl=0.5,subExp=0.4,wAlign=2,wPG=0.5,wPGA=0.5,wTS=1 | 0.074 | 0.019 | 0.434 | 0.000 | 0.875 |  |
| 12 | band=24,logScl=0.5,subExp=0.2,wAlign=4,wPG=0.5,wPGA=0.5,wTS=1 | 0.064 | 0.035 | 0.152 | 0.000 | 0.787 |  |
| 3 | band=24,logScl=0.5,subExp=0.8,wAlign=0.5,wPG=0.5,wPGA=0.5,wTS=1 | 0.063 | 0.018 | 0.584 | 0.247 | 0.835 |  |
| 7 | band=24,logScl=0.5,subExp=0.8,wAlign=1,wPG=0.5,wPGA=0.5,wTS=1 | 0.056 | 0.018 | 0.452 | 0.000 | 0.789 |  |
| 13 | band=24,logScl=0.5,subExp=0.4,wAlign=4,wPG=0.5,wPGA=0.5,wTS=1 | 0.049 | 0.013 | 0.152 | 0.000 | 0.763 |  |
| 14 | band=24,logScl=0.5,subExp=0.6,wAlign=4,wPG=0.5,wPGA=0.5,wTS=1 | 0.036 | 0.015 | 0.554 | 0.084 | 0.984 |  |
| 11 | band=24,logScl=0.5,subExp=0.8,wAlign=2,wPG=0.5,wPGA=0.5,wTS=1 | 0.035 | 0.016 | 0.372 | 0.000 | 0.798 |  |
| 15 | band=24,logScl=0.5,subExp=0.8,wAlign=4,wPG=0.5,wPGA=0.5,wTS=1 | 0.025 | 0.013 | 0.285 | 0.003 | 0.795 |  |

## Top-3 (joint Pareto frontier, ranked by ESS/sec + displaced-pTopo rank-sum)

1. **band=24,logScl=0.5,subExp=0.2,wAlign=0.5,wPG=0.5,wPGA=0.5,wTS=1** — mean ESS/sec 0.152 (min 0.094), mean pTopoD 0.594 (min 0.222), mean pTopoT 0.801
   - F-hard: ESS/sec 0.119, pTopoD 0.450, pTopoT 1.000, R̂ 6.72
   - F-std: ESS/sec 0.200, pTopoD 0.828, pTopoT 1.000, R̂ 20.99
   - F-big: ESS/sec 0.094, pTopoD 0.222, pTopoT 0.203, R̂ 4.11
   - F-easy: ESS/sec 0.193, pTopoD 0.875, pTopoT 1.000, R̂ 13.75
2. **band=24,logScl=0.5,subExp=0.4,wAlign=1,wPG=0.5,wPGA=0.5,wTS=1** — mean ESS/sec 0.101 (min 0.036), mean pTopoD 0.500 (min 0.000), mean pTopoT 0.760
   - F-hard: ESS/sec 0.107, pTopoD 0.284, pTopoT 1.000, R̂ 4.22
   - F-std: ESS/sec 0.140, pTopoD 0.894, pTopoT 1.000, R̂ 22.74
   - F-big: ESS/sec 0.036, pTopoD 0.000, pTopoT 0.041, R̂ 3.94
   - F-easy: ESS/sec 0.121, pTopoD 0.822, pTopoT 1.000, R̂ 9.97
3. **band=24,logScl=0.5,subExp=0.2,wAlign=2,wPG=0.5,wPGA=0.5,wTS=1** — mean ESS/sec 0.110 (min 0.062), mean pTopoD 0.466 (min 0.000), mean pTopoT 0.889
   - F-hard: ESS/sec 0.181, pTopoD 0.416, pTopoT 1.000, R̂ 7.68
   - F-std: ESS/sec 0.091, pTopoD 0.500, pTopoT 1.000, R̂ 7.79
   - F-big: ESS/sec 0.062, pTopoD 0.000, pTopoT 0.556, R̂ 4.79
   - F-easy: ESS/sec 0.106, pTopoD 0.947, pTopoT 1.000, R̂ 8.21