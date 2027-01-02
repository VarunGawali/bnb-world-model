## Medium (20 instances, 80 nodes)

Instance means [95% cluster bootstrap CI]. Random is the exact uniform expectation. Lower SB loss is better. Paired p-values use instance sign flips with Holm adjustment across the metrics and comparisons in this tier.

| Method | acc@1 | acc@5 | Spearman | SB loss |
|---|---:|---:|---:|---:|
| random | 0.007 [0.007, 0.007] | 0.033 [0.033, 0.034] | 0.000 [0.000, 0.000] | 0.825 [0.812, 0.839] |
| MF | 0.050 [0.013, 0.100] | 0.237 [0.138, 0.350] | 0.869 [0.861, 0.877] | 0.576 [0.526, 0.629] |
| v3/phase1_best | 0.550 [0.425, 0.688] | 0.950 [0.900, 0.988] | 0.954 [0.952, 0.956] | 0.094 [0.061, 0.130] |
| joint/phase4_best | 0.550 [0.425, 0.688] | 0.950 [0.900, 0.988] | 0.944 [0.941, 0.946] | 0.096 [0.065, 0.127] |
| nodyn/phase4_best | 0.550 [0.425, 0.688] | 0.950 [0.900, 0.988] | 0.949 [0.946, 0.951] | 0.098 [0.067, 0.131] |
| checkpoints/retrain_v2/joint/phase4_best.pt | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.395 [-0.418, -0.375] | 0.971 [0.960, 0.981] |

| A − B | Metric | Paired difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|
| v3/phase1_best − MF | acc1 | 0.500 [0.375, 0.625] | 2e-05 | 0.0008 |
| joint/phase4_best − MF | acc1 | 0.500 [0.375, 0.625] | 2e-05 | 0.0008 |
| nodyn/phase4_best − MF | acc1 | 0.500 [0.375, 0.625] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − MF | acc1 | -0.050 [-0.100, -0.013] | 0.125 | 1 |
| joint/phase4_best − v3/phase1_best | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| nodyn/phase4_best − v3/phase1_best | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| checkpoints/retrain_v2/joint/phase4_best.pt − v3/phase1_best | acc1 | -0.550 [-0.688, -0.425] | 2e-05 | 0.0008 |
| nodyn/phase4_best − joint/phase4_best | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| checkpoints/retrain_v2/joint/phase4_best.pt − joint/phase4_best | acc1 | -0.550 [-0.688, -0.425] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − nodyn/phase4_best | acc1 | -0.550 [-0.688, -0.425] | 2e-05 | 0.0008 |
| v3/phase1_best − MF | acc5 | 0.713 [0.600, 0.800] | 2e-05 | 0.0008 |
| joint/phase4_best − MF | acc5 | 0.713 [0.600, 0.800] | 2e-05 | 0.0008 |
| nodyn/phase4_best − MF | acc5 | 0.713 [0.600, 0.800] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − MF | acc5 | -0.237 [-0.350, -0.138] | 0.0002441 | 0.002686 |
| joint/phase4_best − v3/phase1_best | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| nodyn/phase4_best − v3/phase1_best | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| checkpoints/retrain_v2/joint/phase4_best.pt − v3/phase1_best | acc5 | -0.950 [-0.988, -0.900] | 2e-05 | 0.0008 |
| nodyn/phase4_best − joint/phase4_best | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| checkpoints/retrain_v2/joint/phase4_best.pt − joint/phase4_best | acc5 | -0.950 [-0.988, -0.900] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − nodyn/phase4_best | acc5 | -0.950 [-0.988, -0.900] | 2e-05 | 0.0008 |
| v3/phase1_best − MF | spearman | 0.085 [0.078, 0.092] | 2e-05 | 0.0008 |
| joint/phase4_best − MF | spearman | 0.075 [0.068, 0.082] | 2e-05 | 0.0008 |
| nodyn/phase4_best − MF | spearman | 0.080 [0.073, 0.086] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − MF | spearman | -1.264 [-1.293, -1.238] | 2e-05 | 0.0008 |
| joint/phase4_best − v3/phase1_best | spearman | -0.010 [-0.011, -0.010] | 2e-05 | 0.0008 |
| nodyn/phase4_best − v3/phase1_best | spearman | -0.006 [-0.006, -0.005] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − v3/phase1_best | spearman | -1.349 [-1.373, -1.328] | 2e-05 | 0.0008 |
| nodyn/phase4_best − joint/phase4_best | spearman | 0.005 [0.004, 0.005] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − joint/phase4_best | spearman | -1.339 [-1.363, -1.318] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − nodyn/phase4_best | spearman | -1.344 [-1.367, -1.322] | 2e-05 | 0.0008 |
| v3/phase1_best − MF | loss | -0.482 [-0.547, -0.422] | 2e-05 | 0.0008 |
| joint/phase4_best − MF | loss | -0.481 [-0.547, -0.420] | 2e-05 | 0.0008 |
| nodyn/phase4_best − MF | loss | -0.478 [-0.545, -0.415] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − MF | loss | 0.395 [0.341, 0.447] | 2e-05 | 0.0008 |
| joint/phase4_best − v3/phase1_best | loss | 0.001 [-0.010, 0.014] | 1 | 1 |
| nodyn/phase4_best − v3/phase1_best | loss | 0.004 [-0.010, 0.022] | 1 | 1 |
| checkpoints/retrain_v2/joint/phase4_best.pt − v3/phase1_best | loss | 0.877 [0.841, 0.912] | 2e-05 | 0.0008 |
| nodyn/phase4_best − joint/phase4_best | loss | 0.003 [0.000, 0.008] | 1 | 1 |
| checkpoints/retrain_v2/joint/phase4_best.pt − joint/phase4_best | loss | 0.876 [0.843, 0.908] | 2e-05 | 0.0008 |
| checkpoints/retrain_v2/joint/phase4_best.pt − nodyn/phase4_best | loss | 0.873 [0.839, 0.907] | 2e-05 | 0.0008 |
