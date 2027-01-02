```
easy: imagined (from root) vs re-encoded state along the same dive; rel = MSE(imagined, real) / MSE(root copy, real), < 1 beats copying
  t    n   z rel   h rel  rho imag  rho root  top1 imag  top1 root
  1   30    0.93    1.05     0.950     0.959       0.23       0.37
  2   30    0.67    1.12     0.920     0.931       0.20       0.20
  4   30    0.42    1.19     0.851     0.885       0.07       0.03
  8   30    0.38    1.29     0.667     0.792       0.13       0.13
 16   27    0.14    1.25     0.322     0.577       0.00       0.07
```
