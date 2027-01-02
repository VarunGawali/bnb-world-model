```
test: 75 parent nodes; regret = summed child work of pick - best in shortlist
method            mean regret   median  work-best       vs policy (95% CI)
most_fractional          25.8      3.0        28%     +0.3 [-12.4, +9.8]
policy                   25.5      2.0        35%     +0.0 [+0.0, +0.0]
sb_oracle                11.0      0.0        53%    -14.5 [-30.9, -2.5]
D_direct                 26.1      2.0        35%     +0.6 [-2.5, +4.0]
C_real                   24.7      2.0        37%     -0.8 [-5.7, +4.9]
C_imag                   21.2      1.0        40%     -4.3 [-19.1, +5.9]
```

{
 "D": {
  "train_rows": 3040,
  "val_huber": 0.9946644306182861
 },
 "C_real": {
  "train_rows": 3040,
  "val_huber": 0.652061939239502
 }
}
