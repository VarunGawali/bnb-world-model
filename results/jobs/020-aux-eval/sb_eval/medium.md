## Medium (20 instances, 80 nodes)

Instance means [95% cluster bootstrap CI]. Random is the exact uniform expectation. Lower SB loss is better. Paired p-values use instance sign flips with Holm adjustment across the metrics and comparisons in this tier.

| Method | acc@1 | acc@5 | Spearman | SB loss |
|---|---:|---:|---:|---:|
| random | 0.007 [0.007, 0.007] | 0.033 [0.033, 0.034] | 0.000 [0.000, 0.000] | 0.825 [0.812, 0.839] |
| MF | 0.050 [0.013, 0.100] | 0.237 [0.138, 0.350] | 0.869 [0.861, 0.877] | 0.576 [0.526, 0.629] |
| v3/phase1_best | 0.550 [0.425, 0.688] | 0.950 [0.900, 0.988] | 0.954 [0.952, 0.956] | 0.094 [0.061, 0.130] |
| dyn/phase4_best | 0.562 [0.438, 0.688] | 0.950 [0.900, 0.988] | 0.950 [0.947, 0.953] | 0.091 [0.060, 0.124] |
| nodyn/phase4_best | 0.562 [0.438, 0.688] | 0.938 [0.887, 0.975] | 0.951 [0.949, 0.954] | 0.095 [0.064, 0.127] |

| A − B | Metric | Paired difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|
| v3/phase1_best − MF | acc1 | 0.500 [0.375, 0.625] | 2e-05 | 0.00048 |
| dyn/phase4_best − MF | acc1 | 0.512 [0.388, 0.637] | 2e-05 | 0.00048 |
| nodyn/phase4_best − MF | acc1 | 0.512 [0.388, 0.637] | 2e-05 | 0.00048 |
| dyn/phase4_best − v3/phase1_best | acc1 | 0.013 [0.000, 0.037] | 1 | 1 |
| nodyn/phase4_best − v3/phase1_best | acc1 | 0.013 [0.000, 0.037] | 1 | 1 |
| nodyn/phase4_best − dyn/phase4_best | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| v3/phase1_best − MF | acc5 | 0.713 [0.600, 0.800] | 2e-05 | 0.00048 |
| dyn/phase4_best − MF | acc5 | 0.713 [0.600, 0.800] | 2e-05 | 0.00048 |
| nodyn/phase4_best − MF | acc5 | 0.700 [0.600, 0.787] | 2e-05 | 0.00048 |
| dyn/phase4_best − v3/phase1_best | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| nodyn/phase4_best − v3/phase1_best | acc5 | -0.013 [-0.037, 0.000] | 1 | 1 |
| nodyn/phase4_best − dyn/phase4_best | acc5 | -0.013 [-0.037, 0.000] | 1 | 1 |
| v3/phase1_best − MF | spearman | 0.085 [0.078, 0.092] | 2e-05 | 0.00048 |
| dyn/phase4_best − MF | spearman | 0.081 [0.074, 0.088] | 2e-05 | 0.00048 |
| nodyn/phase4_best − MF | spearman | 0.082 [0.075, 0.089] | 2e-05 | 0.00048 |
| dyn/phase4_best − v3/phase1_best | spearman | -0.004 [-0.005, -0.003] | 6e-05 | 0.00066 |
| nodyn/phase4_best − v3/phase1_best | spearman | -0.003 [-0.004, -0.002] | 2e-05 | 0.00048 |
| nodyn/phase4_best − dyn/phase4_best | spearman | 0.001 [0.000, 0.002] | 0.0589 | 0.589 |
| v3/phase1_best − MF | loss | -0.482 [-0.547, -0.422] | 2e-05 | 0.00048 |
| dyn/phase4_best − MF | loss | -0.485 [-0.549, -0.426] | 2e-05 | 0.00048 |
| nodyn/phase4_best − MF | loss | -0.482 [-0.548, -0.419] | 2e-05 | 0.00048 |
| dyn/phase4_best − v3/phase1_best | loss | -0.003 [-0.011, 0.003] | 0.625 | 1 |
| nodyn/phase4_best − v3/phase1_best | loss | 0.000 [-0.012, 0.015] | 1 | 1 |
| nodyn/phase4_best − dyn/phase4_best | loss | 0.003 [-0.005, 0.017] | 0.875 | 1 |
