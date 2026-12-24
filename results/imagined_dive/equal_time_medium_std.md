```
medium: 15 instances, learned dives on cuda; LP dives on CPU (first deterministic, then randomised top-3 restarts)
learned mode     mean s     cost  LP same-time cost  learned better / worse  mean rel diff        p
learn_copy_r2     3.261   62.733             64.005           9 / 6                 -1.87%   0.0833
learn_copy_r4     2.763   62.885             64.005           8 / 7                 -1.61%    0.169
LP single dive: mean 2.400 s, cost 64.005; best of 4: mean 9.556 s, cost 62.372
```
