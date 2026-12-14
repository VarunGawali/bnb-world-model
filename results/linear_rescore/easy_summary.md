```
method                                    regret          95% CI vs policy            95% CI   W   L   T  best
phase3_best:policy                         22.85 [ 13.4,  33.0]     +2.91 [  -5.0, +11.4]  24  36  39   39%
phase3_best:imagined                       22.78 [ 11.9,  36.1]     +2.84 [  -6.2, +11.1]  25  45  29   35%
phase3_best:real (saved)                   24.32 [ 13.4,  36.7]     +4.38 [  -7.6, +17.0]  23  41  35   32%
phase4_final:policy                        22.91 [ 10.5,  37.9]     +2.97 [  -2.3,  +9.3]  15  23  61   41%
phase4_final:imagined                      34.23 [ 19.6,  50.8]    +14.29 [  +6.3, +23.0]  21  49  29   31%
phase4_final:real (saved)                  24.41 [ 14.3,  36.8]     +4.47 [  -5.2, +14.1]  24  48  27   30%
phase4_best:policy                         19.94 [  8.9,  32.9]     +0.00 [  +0.0,  +0.0]   0   0  99   46%
phase4_best:imagined                       26.52 [ 16.1,  38.1]     +6.58 [  -0.5, +13.6]  18  46  35   24%
phase4_best:real (saved)                   23.29 [ 12.7,  35.2]     +3.35 [  -3.6, +10.6]  21  39  39   32%
mf                                         28.01 [ 14.4,  44.6]     +8.07 [  -1.1, +17.2]  23  52  24   27%
sb (oracle LP gains)                       15.52 [  8.0,  24.3]     -4.42 [ -15.2,  +3.1]  25  19  55   52%
phase3_best:real (replayed)                24.32 [ 13.4,  36.7]     +4.38 [  -7.6, +17.0]  23  41  35   32%
phase3_best:S log-sum                      34.28 [ 18.9,  51.6]    +14.34 [  +4.6, +25.5]  22  43  34   33%
phase3_best:S linear                       34.28 [ 18.9,  51.6]    +14.34 [  +4.6, +25.5]  22  43  34   33%
phase3_best:S linear+cal                   23.76 [ 13.7,  35.1]     +3.82 [  -3.8, +11.0]  21  45  33   30%
phase3_best:S linear+cal+var               23.79 [ 13.7,  35.1]     +3.85 [  -3.8, +11.0]  21  45  33   30%
phase3_best:C log-sum                      33.32 [ 18.2,  50.2]    +13.38 [  +4.5, +23.4]  23  42  34   36%
phase3_best:C linear                       33.51 [ 18.5,  50.4]    +13.57 [  +4.7, +23.6]  23  42  34   35%
phase3_best:C linear+cal                   27.93 [ 15.6,  42.1]     +7.99 [  -0.6, +16.7]  20  48  31   27%
phase3_best:C linear+cal+var               27.93 [ 15.6,  42.1]     +7.99 [  -0.6, +16.7]  20  48  31   27%
phase4_final:real (replayed)               24.41 [ 14.3,  36.8]     +4.47 [  -5.2, +14.1]  24  48  27   30%
phase4_final:S log-sum                     20.16 [ 13.3,  27.2]     +0.22 [ -11.5, +11.6]  22  48  29   31%
phase4_final:S linear                      22.28 [ 14.0,  31.6]     +2.34 [  -7.0, +11.8]  22  45  32   31%
phase4_final:S linear+cal                  22.76 [ 14.3,  32.1]     +2.82 [  -6.8, +12.7]  22  47  30   29%
phase4_final:S linear+cal+var              22.76 [ 14.3,  32.1]     +2.82 [  -6.8, +12.7]  22  47  30   29%
phase4_final:C log-sum                     21.23 [ 13.4,  29.7]     +1.29 [ -11.1, +13.3]  23  43  33   33%
phase4_final:C linear                      23.16 [ 14.2,  32.8]     +3.22 [  -6.7, +13.5]  24  40  35   35%
phase4_final:C linear+cal                  22.85 [ 13.9,  32.6]     +2.91 [  -7.6, +13.7]  24  40  35   35%
phase4_final:C linear+cal+var              22.85 [ 13.9,  32.6]     +2.91 [  -7.6, +13.7]  24  40  35   35%
phase4_best:real (replayed)                23.29 [ 12.7,  35.2]     +3.35 [  -3.6, +10.6]  21  39  39   32%
phase4_best:S log-sum                      22.03 [ 11.7,  34.3]     +2.09 [  -3.7,  +7.6]  20  42  37   30%
phase4_best:S linear                       24.04 [ 13.1,  36.6]     +4.10 [  -1.5, +10.4]  20  43  36   27%
phase4_best:S linear+cal                   23.36 [ 12.7,  35.8]     +3.42 [  -1.6,  +8.7]  20  42  37   29%
phase4_best:S linear+cal+var               23.35 [ 12.7,  35.8]     +3.41 [  -1.6,  +8.7]  21  42  36   30%
phase4_best:C log-sum                      21.98 [ 11.6,  34.2]     +2.04 [  -3.7,  +7.5]  20  40  39   31%
phase4_best:C linear                       24.41 [ 13.4,  36.9]     +4.47 [  -1.2, +10.7]  20  42  37   27%
phase4_best:C linear+cal                   24.41 [ 13.4,  36.9]     +4.47 [  -1.2, +10.7]  20  42  37   27%
phase4_best:C linear+cal+var               23.67 [ 13.0,  36.0]     +3.73 [  -1.3,  +8.9]  21  41  37   29%
oracle true counts, log-sum                 0.56 [  0.1,   1.2]    -19.38 [ -32.1,  -8.5]  51   0  48   94%
oracle true counts, linear                  0.00 [  0.0,   0.0]    -19.94 [ -32.9,  -8.9]  53   0  46  100%

phase3_best: 0.0
phase3_best:S child corr(pred, log1p true): -0.37491963765673586
phase3_best:S child mean(pred - log1p true): -2.674608158136029
phase3_best:S linear within-parent spearman vs work: -0.022221013712780638
phase3_best:C child corr(pred, log1p true): -0.372227380216013
phase3_best:C child mean(pred - log1p true): -2.5713246056026744
phase3_best:C linear within-parent spearman vs work: -0.002409946901975667
phase4_final: 0.0
phase4_final:S child corr(pred, log1p true): 0.23137420081418572
phase4_final:S child mean(pred - log1p true): 1.1138375996614485
phase4_final:S linear within-parent spearman vs work: -0.04383759763235385
phase4_final:C child corr(pred, log1p true): 0.22070084208188442
phase4_final:C child mean(pred - log1p true): 1.084552004509335
phase4_final:C linear within-parent spearman vs work: -0.07327216405719861
phase4_best: 0.0
phase4_best:S child corr(pred, log1p true): 0.6883553151019068
phase4_best:S child mean(pred - log1p true): 0.0735423337604802
phase4_best:S linear within-parent spearman vs work: -0.02617423506448367
phase4_best:C child corr(pred, log1p true): 0.6925303239942843
phase4_best:C child mean(pred - log1p true): 0.20489223271049825
phase4_best:C linear within-parent spearman vs work: -0.019641870080167167
infeasible children: 0
phase3_best:S within-parent child corr (same direction): 0.03180123527860499
phase3_best:C within-parent child corr (same direction): 0.05081715621545008
phase4_final:S within-parent child corr (same direction): 0.04356542364707072
phase4_final:C within-parent child corr (same direction): 0.03454129680282439
phase4_best:S within-parent child corr (same direction): -0.016443243807860282
phase4_best:C within-parent child corr (same direction): -0.0258363780506274
```
