```
medium: imagined (from root) vs re-encoded state along the same dive; rel = MSE(imagined, real) / MSE(root copy, real), < 1 beats copying
  t    n   z rel   h rel  rho imag  rho root  top1 imag  top1 root
  1   15    0.29    0.74     0.807     0.803       0.27       0.27
  2   15    0.18    0.58     0.760     0.757       0.20       0.13
  4   15    0.11    0.46     0.740     0.751       0.20       0.07
  8   15    0.12    0.40     0.680     0.703       0.20       0.13
 16   15    0.18    0.78     0.392     0.573       0.00       0.13
 32   14    0.11    0.91     0.072     0.206       0.21       0.07
```
