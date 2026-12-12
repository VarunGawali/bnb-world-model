```
train 200 / test 130 instances (all modes solved)
ridge lambda 100 (leave-one-seed-out CV)
best fixed mode on train: none
policy                                  SGM time     ratio vs none [95% CI]        p
none                                        6.26    1.000 [1.000, 1.000]      nan
zh_r2                                       6.47    1.029 [0.972, 1.093]    0.661
zh_root                                     6.72    1.064 [0.998, 1.135]    0.265
zh_tree                                     8.40    1.295 [1.228, 1.369] 6.11e-12
oracle (4 modes)                            5.05    0.834 [0.803, 0.865] 3.73e-16
noise oracle (none vs none_b)               6.19    0.990 [0.988, 0.992] 7.64e-13
learned ridge                               6.50    1.033 [0.994, 1.075] 5.97e-05
rule gain1>0.059 -> zh_root                 6.41    1.021 [1.008, 1.037] 1.15e-20
learned choice counts: none 64, zh_r2 62, zh_root 4, zh_tree 0
oracle choice counts: none 42, zh_r2 49, zh_root 35, zh_tree 4
mean feature time 0.030 s
```
