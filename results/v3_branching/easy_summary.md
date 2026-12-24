```
30 easy instances, 300 s, CPU, v3 checkpoint
row           solved SGM nodes SGM time  model s p time vs pc0 faster/30
mf_true         100%      1868      9.9      0.0      8.86e-05         7
pc0             100%      1455      7.4      0.0           nan         0
sb4             100%       607      7.9      0.0         0.516        14
paper_policy    100%       279      6.3      7.0        0.0405        16
hybrid_d0       100%      1124      5.9      0.0        0.0185        21
hybrid_d3       100%       493      3.1      0.3      2.61e-08        27
hybrid_d6       100%       343      3.6      1.7      2.76e-06        24
```
```
time ratio vs PC-0 (geometric mean, shift 1 s) [95% instance bootstrap CI]; node ratio (shift 10)
mf_true       time x1.30 [1.16, 1.46]   nodes x1.28
sb4           time x1.06 [0.87, 1.29]   nodes x0.42
paper_policy  time x0.87 [0.75, 1.00]   nodes x0.20
hybrid_d0     time x0.82 [0.72, 0.93]   nodes x0.77
hybrid_d3     time x0.49 [0.41, 0.58]   nodes x0.34
hybrid_d6     time x0.55 [0.45, 0.68]   nodes x0.24
```
