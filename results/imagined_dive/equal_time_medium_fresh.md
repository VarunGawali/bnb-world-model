```
medium: 30 instances, learned dives on cuda; LP dives on CPU (first deterministic, then randomised top-3 restarts)
learned mode     mean s     cost  LP same-time cost  learned better / worse  mean rel diff        p
learn_copy_r2     3.304   63.710             64.609          20 / 9                 -1.35%  0.00222
learn_copy_r4     2.926   64.034             64.639          18 / 11                -0.90%    0.053
LP single dive: mean 2.533 s, cost 64.639; best of 4: mean 10.019 s, cost 63.494
```
