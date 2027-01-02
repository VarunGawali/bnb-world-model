```
medium: imagined (from root) vs re-encoded state along the same dive; rel = MSE(imagined, real) / MSE(root copy, real), < 1 beats copying
  t    n   z rel   h rel  rho imag  rho root  top1 imag  top1 root
  1   15    0.26    0.74     0.954     0.957       0.27       0.60
  2   15    0.24    0.64     0.937     0.944       0.07       0.13
  4   15    0.20    0.62     0.899     0.911       0.07       0.13
  8   15    0.15    0.51     0.811     0.859       0.13       0.00
 16   15    0.17    0.79     0.531     0.752       0.07       0.07
 32   14    0.12    0.86     0.480     0.657       0.07       0.14
```
