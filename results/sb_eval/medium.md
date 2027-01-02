## Medium (20 instances, 80 nodes)

Instance means [95% cluster bootstrap CI]. Random is the exact uniform expectation. Lower SB loss is better. Paired p-values use instance sign flips with Holm adjustment across the metrics and comparisons in this tier.

| Method | acc@1 | acc@5 | Spearman | SB loss |
|---|---:|---:|---:|---:|
| random | 0.007 [0.007, 0.007] | 0.033 [0.033, 0.034] | 0.000 [0.000, 0.000] | 0.825 [0.812, 0.839] |
| MF | 0.050 [0.013, 0.100] | 0.237 [0.138, 0.350] | 0.869 [0.861, 0.877] | 0.576 [0.526, 0.629] |
| highs_retrain/phase4_final | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.365 [-0.389, -0.342] | 0.969 [0.955, 0.981] |
| heads/phase4_best | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.286 [-0.310, -0.263] | 0.993 [0.989, 0.996] |
| joint/phase4_best | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.395 [-0.418, -0.375] | 0.971 [0.960, 0.981] |

| A − B | Metric | Paired difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|
| highs_retrain/phase4_final − MF | acc1 | -0.050 [-0.100, -0.013] | 0.125 | 1 |
| heads/phase4_best − MF | acc1 | -0.050 [-0.100, -0.013] | 0.125 | 1 |
| joint/phase4_best − MF | acc1 | -0.050 [-0.100, -0.013] | 0.125 | 1 |
| heads/phase4_best − highs_retrain/phase4_final | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − highs_retrain/phase4_final | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − heads/phase4_best | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| highs_retrain/phase4_final − MF | acc5 | -0.237 [-0.350, -0.138] | 0.0002441 | 0.003174 |
| heads/phase4_best − MF | acc5 | -0.237 [-0.350, -0.138] | 0.0002441 | 0.003174 |
| joint/phase4_best − MF | acc5 | -0.237 [-0.350, -0.138] | 0.0002441 | 0.003174 |
| heads/phase4_best − highs_retrain/phase4_final | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − highs_retrain/phase4_final | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − heads/phase4_best | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| highs_retrain/phase4_final − MF | spearman | -1.234 [-1.265, -1.206] | 2e-05 | 0.00048 |
| heads/phase4_best − MF | spearman | -1.155 [-1.184, -1.126] | 2e-05 | 0.00048 |
| joint/phase4_best − MF | spearman | -1.264 [-1.293, -1.238] | 2e-05 | 0.00048 |
| heads/phase4_best − highs_retrain/phase4_final | spearman | 0.078 [0.064, 0.093] | 2e-05 | 0.00048 |
| joint/phase4_best − highs_retrain/phase4_final | spearman | -0.030 [-0.036, -0.025] | 2e-05 | 0.00048 |
| joint/phase4_best − heads/phase4_best | spearman | -0.109 [-0.122, -0.096] | 2e-05 | 0.00048 |
| highs_retrain/phase4_final − MF | loss | 0.393 [0.343, 0.442] | 2e-05 | 0.00048 |
| heads/phase4_best − MF | loss | 0.417 [0.364, 0.468] | 2e-05 | 0.00048 |
| joint/phase4_best − MF | loss | 0.395 [0.341, 0.447] | 2e-05 | 0.00048 |
| heads/phase4_best − highs_retrain/phase4_final | loss | 0.024 [0.012, 0.039] | 0.0001 | 0.0014 |
| joint/phase4_best − highs_retrain/phase4_final | loss | 0.002 [-0.011, 0.015] | 0.7471 | 1 |
| joint/phase4_best − heads/phase4_best | loss | -0.022 [-0.033, -0.012] | 2e-05 | 0.00048 |
