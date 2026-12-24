```
medium: 15 instances; reference SCIP (optimal on 0)
mode         mean gap   median  mean s    LPs  encodes   gap vs lp_k1 (p)  vs learn_root (p)
lp_k1           1.69%    1.87%   0.430   39.9      0.0                  –    -4.26 (0.00031)
learn_root      5.94%    6.22%   0.797   39.9      1.0    +4.26 (0.00031)                  –
learn_imag     17.16%   17.19%   1.213   45.3      1.0   +15.48 (6.1e-05)   +11.22 (6.1e-05)
learn_imag_r8     7.59%    6.96%   2.616   41.3      5.6    +5.91 (0.00012)      +1.65 (0.064)
learn_imag_r4     4.51%    4.52%   4.122   38.9      9.8     +2.83 (0.0015)       -1.43 (0.21)
learn_imag_r2     4.30%    5.21%   7.168   38.5     18.9     +2.62 (0.0054)       -1.64 (0.25)
learn_enc       5.09%    5.13%  13.549   40.7     39.7    +3.40 (0.00018)       -0.86 (0.25)
```
