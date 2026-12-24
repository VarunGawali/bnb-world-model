```
easy: 30 instances, learned dives on cuda; LP dives on CPU (first deterministic, then randomised top-3 restarts)
learned mode     mean s     cost  LP same-time cost  learned better / worse  mean rel diff        p
learn_copy_r2     0.166   63.689             63.734          13 / 14                -0.03%    0.848
learn_copy_r4     0.121   63.556             64.216          18 / 9                 -0.95%   0.0102
LP single dive: mean 0.081 s, cost 64.216; best of 4: mean 0.309 s, cost 63.198
```
