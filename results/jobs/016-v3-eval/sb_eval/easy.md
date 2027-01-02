## Easy (50 instances, 293 nodes)

Instance means [95% cluster bootstrap CI]. Random is the exact uniform expectation. Lower SB loss is better. Paired p-values use instance sign flips with Holm adjustment across the metrics and comparisons in this tier.

| Method | acc@1 | acc@5 | Spearman | SB loss |
|---|---:|---:|---:|---:|
| random | 0.014 [0.013, 0.014] | 0.068 [0.066, 0.070] | 0.000 [0.000, 0.000] | 0.809 [0.802, 0.817] |
| MF | 0.050 [0.027, 0.077] | 0.219 [0.162, 0.280] | 0.735 [0.724, 0.746] | 0.661 [0.629, 0.690] |
| v3/phase1_best | 0.452 [0.383, 0.520] | 0.898 [0.855, 0.939] | 0.916 [0.910, 0.921] | 0.159 [0.133, 0.186] |
| joint/phase4_best | 0.459 [0.390, 0.526] | 0.895 [0.849, 0.937] | 0.905 [0.900, 0.910] | 0.161 [0.135, 0.188] |
| nodyn/phase4_best | 0.462 [0.395, 0.527] | 0.891 [0.845, 0.934] | 0.909 [0.903, 0.914] | 0.158 [0.133, 0.184] |
| checkpoints/retrain_v2/joint/phase4_best.pt | 0.000 [0.000, 0.000] | 0.003 [0.000, 0.010] | -0.175 [-0.192, -0.158] | 0.952 [0.939, 0.963] |

| A − B | Metric | Paired difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|
| v3/phase1_best − MF | acc1 | 0.402 [0.329, 0.475] | 2e-05 | 0.0008 |
| joint/phase4_best − MF | acc1 | 0.409 [0.337, 0.480] | 2e-05 | 0.0008 |
| nodyn/phase4_best − MF | acc1 | 0.412 [0.340, 0.481] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − MF | acc1 | -0.050 [-0.077, -0.027] | 0.0002441 | 0.002441 |
| joint/phase4_best − v3/phase1_best | acc1 | 0.007 [-0.017, 0.031] | 0.7158 | 1 |
| nodyn/phase4_best − v3/phase1_best | acc1 | 0.009 [-0.008, 0.027] | 0.4531 | 1 |
| checkpoints/retrain_v2/joint/phase4_best.pt − v3/phase1_best | acc1 | -0.452 [-0.520, -0.383] | 2e-05 | 0.0008 |
| nodyn/phase4_best − joint/phase4_best | acc1 | 0.003 [-0.012, 0.017] | 1 | 1 |
| checkpoints/retrain_v2/joint/phase4_best.pt − joint/phase4_best | acc1 | -0.459 [-0.526, -0.390] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − nodyn/phase4_best | acc1 | -0.462 [-0.527, -0.395] | 2e-05 | 0.0008 |
| v3/phase1_best − MF | acc5 | 0.679 [0.612, 0.744] | 2e-05 | 0.0008 |
| joint/phase4_best − MF | acc5 | 0.675 [0.605, 0.741] | 2e-05 | 0.0008 |
| nodyn/phase4_best − MF | acc5 | 0.672 [0.602, 0.738] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − MF | acc5 | -0.216 [-0.275, -0.159] | 2e-05 | 0.0008 |
| joint/phase4_best − v3/phase1_best | acc5 | -0.003 [-0.017, 0.010] | 1 | 1 |
| nodyn/phase4_best − v3/phase1_best | acc5 | -0.007 [-0.020, 0.007] | 0.625 | 1 |
| checkpoints/retrain_v2/joint/phase4_best.pt − v3/phase1_best | acc5 | -0.895 [-0.935, -0.851] | 2e-05 | 0.0008 |
| nodyn/phase4_best − joint/phase4_best | acc5 | -0.003 [-0.010, 0.000] | 1 | 1 |
| checkpoints/retrain_v2/joint/phase4_best.pt − joint/phase4_best | acc5 | -0.891 [-0.933, -0.846] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − nodyn/phase4_best | acc5 | -0.888 [-0.931, -0.841] | 2e-05 | 0.0008 |
| v3/phase1_best − MF | spearman | 0.181 [0.173, 0.189] | 2e-05 | 0.0008 |
| joint/phase4_best − MF | spearman | 0.171 [0.161, 0.180] | 2e-05 | 0.0008 |
| nodyn/phase4_best − MF | spearman | 0.174 [0.165, 0.183] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − MF | spearman | -0.912 [-0.937, -0.886] | 2e-05 | 0.0008 |
| joint/phase4_best − v3/phase1_best | spearman | -0.011 [-0.012, -0.009] | 2e-05 | 0.0008 |
| nodyn/phase4_best − v3/phase1_best | spearman | -0.007 [-0.008, -0.005] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − v3/phase1_best | spearman | -1.091 [-1.109, -1.073] | 2e-05 | 0.0008 |
| nodyn/phase4_best − joint/phase4_best | spearman | 0.004 [0.003, 0.004] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − joint/phase4_best | spearman | -1.080 [-1.097, -1.062] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − nodyn/phase4_best | spearman | -1.084 [-1.101, -1.066] | 2e-05 | 0.0008 |
| v3/phase1_best − MF | loss | -0.502 [-0.540, -0.461] | 2e-05 | 0.0008 |
| joint/phase4_best − MF | loss | -0.500 [-0.538, -0.460] | 2e-05 | 0.0008 |
| nodyn/phase4_best − MF | loss | -0.502 [-0.540, -0.464] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − MF | loss | 0.291 [0.259, 0.325] | 2e-05 | 0.0008 |
| joint/phase4_best − v3/phase1_best | loss | 0.002 [-0.010, 0.013] | 0.7825 | 1 |
| nodyn/phase4_best − v3/phase1_best | loss | -0.001 [-0.009, 0.008] | 0.8497 | 1 |
| checkpoints/retrain_v2/joint/phase4_best.pt − v3/phase1_best | loss | 0.793 [0.764, 0.821] | 2e-05 | 0.0008 |
| nodyn/phase4_best − joint/phase4_best | loss | -0.003 [-0.011, 0.005] | 0.5312 | 1 |
| checkpoints/retrain_v2/joint/phase4_best.pt − joint/phase4_best | loss | 0.791 [0.762, 0.818] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − nodyn/phase4_best | loss | 0.793 [0.765, 0.821] | 2e-05 | 0.0008 |
