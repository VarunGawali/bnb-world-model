```
easy: 30 instances; reference SCIP (optimal on 30)
mode         mean gap   median  mean s    LPs  encodes   gap vs lp_k1 (p)  vs learn_root (p)
lp_k1           2.78%    2.46%   0.088   26.5      0.0                  –      -1.43 (0.084)
learn_root      4.20%    3.11%   0.139   23.3      1.0      +1.43 (0.084)                  –
learn_imag     11.38%   12.52%   0.315   29.1      1.0      +8.60 (8e-08)    +7.18 (1.7e-06)
learn_imag_r8     4.07%    3.53%   0.383   25.5      3.6      +1.29 (0.064)        -0.13 (0.9)
learn_imag_r4     3.11%    3.01%   0.481   24.3      6.2        +0.33 (0.4)       -1.09 (0.27)
learn_imag_r2     1.52%    1.09%   0.672   21.8     10.6     -1.25 (0.0056)    -2.68 (0.00045)
learn_enc       1.69%    1.25%   1.039   22.6     21.6      -1.08 (0.032)     -2.51 (0.0021)
```
