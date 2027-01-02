## Easy (50 instances, 293 nodes)

Instance means [95% cluster bootstrap CI]. Random is the exact uniform expectation. Lower SB loss is better. Paired p-values use instance sign flips with Holm adjustment across the metrics and comparisons in this tier.

| Method | acc@1 | acc@5 | Spearman | SB loss |
|---|---:|---:|---:|---:|
| random | 0.014 [0.013, 0.014] | 0.068 [0.066, 0.070] | 0.000 [0.000, 0.000] | 0.809 [0.802, 0.817] |
| MF | 0.050 [0.027, 0.077] | 0.219 [0.162, 0.280] | 0.735 [0.724, 0.746] | 0.661 [0.629, 0.690] |
| v3/phase1_best | 0.452 [0.383, 0.520] | 0.898 [0.855, 0.939] | 0.916 [0.910, 0.921] | 0.159 [0.133, 0.186] |
| dyn/phase4_best | 0.439 [0.371, 0.507] | 0.888 [0.843, 0.930] | 0.912 [0.905, 0.919] | 0.166 [0.140, 0.193] |
| nodyn/phase4_best | 0.428 [0.363, 0.495] | 0.885 [0.839, 0.927] | 0.914 [0.908, 0.920] | 0.173 [0.147, 0.200] |

| A − B | Metric | Paired difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|
| v3/phase1_best − MF | acc1 | 0.402 [0.329, 0.475] | 2e-05 | 0.00048 |
| dyn/phase4_best − MF | acc1 | 0.389 [0.315, 0.462] | 2e-05 | 0.00048 |
| nodyn/phase4_best − MF | acc1 | 0.378 [0.307, 0.450] | 2e-05 | 0.00048 |
| dyn/phase4_best − v3/phase1_best | acc1 | -0.013 [-0.043, 0.017] | 0.5456 | 1 |
| nodyn/phase4_best − v3/phase1_best | acc1 | -0.024 [-0.061, 0.013] | 0.246 | 1 |
| nodyn/phase4_best − dyn/phase4_best | acc1 | -0.011 [-0.041, 0.020] | 0.5475 | 1 |
| v3/phase1_best − MF | acc5 | 0.679 [0.612, 0.744] | 2e-05 | 0.00048 |
| dyn/phase4_best − MF | acc5 | 0.669 [0.598, 0.735] | 2e-05 | 0.00048 |
| nodyn/phase4_best − MF | acc5 | 0.665 [0.595, 0.733] | 2e-05 | 0.00048 |
| dyn/phase4_best − v3/phase1_best | acc5 | -0.010 [-0.027, 0.007] | 0.4531 | 1 |
| nodyn/phase4_best − v3/phase1_best | acc5 | -0.013 [-0.030, 0.003] | 0.2891 | 1 |
| nodyn/phase4_best − dyn/phase4_best | acc5 | -0.003 [-0.020, 0.013] | 1 | 1 |
| v3/phase1_best − MF | spearman | 0.181 [0.173, 0.189] | 2e-05 | 0.00048 |
| dyn/phase4_best − MF | spearman | 0.178 [0.170, 0.186] | 2e-05 | 0.00048 |
| nodyn/phase4_best − MF | spearman | 0.180 [0.171, 0.188] | 2e-05 | 0.00048 |
| dyn/phase4_best − v3/phase1_best | spearman | -0.003 [-0.005, -0.002] | 0.00042 | 0.00504 |
| nodyn/phase4_best − v3/phase1_best | spearman | -0.001 [-0.003, 0.000] | 0.07066 | 0.6512 |
| nodyn/phase4_best − dyn/phase4_best | spearman | 0.002 [0.001, 0.003] | 0.00076 | 0.00836 |
| v3/phase1_best − MF | loss | -0.502 [-0.540, -0.461] | 2e-05 | 0.00048 |
| dyn/phase4_best − MF | loss | -0.495 [-0.534, -0.454] | 2e-05 | 0.00048 |
| nodyn/phase4_best − MF | loss | -0.488 [-0.529, -0.445] | 2e-05 | 0.00048 |
| dyn/phase4_best − v3/phase1_best | loss | 0.007 [-0.006, 0.020] | 0.3258 | 1 |
| nodyn/phase4_best − v3/phase1_best | loss | 0.014 [-0.000, 0.029] | 0.06512 | 0.6512 |
| nodyn/phase4_best − dyn/phase4_best | loss | 0.007 [-0.005, 0.019] | 0.274 | 1 |
