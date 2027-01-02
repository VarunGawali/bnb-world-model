```
medium: imagined (from root) vs re-encoded state along the same dive; rel = MSE(imagined, real) / MSE(root copy, real), < 1 beats copying
  t    n   z rel   h rel  rho imag  rho root  top1 imag  top1 root
  1   15    0.11    0.70     0.810     0.803       0.33       0.27
  2   15    0.04    0.50     0.767     0.757       0.20       0.13
  4   15    0.02    0.37     0.747     0.751       0.13       0.07
  8   15    0.04    0.40     0.682     0.703       0.13       0.13
 16   15    0.05    0.49     0.552     0.573       0.00       0.13
 32   14    0.10    0.68     0.049     0.206       0.00       0.07
```
