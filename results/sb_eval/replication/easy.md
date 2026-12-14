## Easy (20 instances, 115 nodes)

Instance means [95% cluster bootstrap CI]. Random is the exact uniform expectation. Lower SB loss is better. Paired p-values use instance sign flips with Holm adjustment across the metrics and comparisons in this tier.

| Method | acc@1 | acc@5 | Spearman | SB loss |
|---|---:|---:|---:|---:|
| random | 0.014 [0.013, 0.014] | 0.068 [0.066, 0.071] | 0.000 [0.000, 0.000] | 0.816 [0.804, 0.828] |
| MF | 0.008 [0.000, 0.025] | 0.143 [0.078, 0.210] | 0.727 [0.711, 0.743] | 0.698 [0.661, 0.735] |
| highs_retrain/phase4_final | 0.000 [0.000, 0.000] | 0.013 [0.000, 0.037] | -0.207 [-0.235, -0.178] | 0.965 [0.950, 0.978] |
| heads/phase4_best | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.162 [-0.196, -0.127] | 0.988 [0.984, 0.992] |
| joint/phase4_best | 0.000 [0.000, 0.000] | 0.041 [0.000, 0.092] | -0.204 [-0.232, -0.175] | 0.953 [0.939, 0.966] |

| A − B | Metric | Paired difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|
| highs_retrain/phase4_final − MF | acc1 | -0.008 [-0.025, 0.000] | 1 | 1 |
| heads/phase4_best − MF | acc1 | -0.008 [-0.025, 0.000] | 1 | 1 |
| joint/phase4_best − MF | acc1 | -0.008 [-0.025, 0.000] | 1 | 1 |
| heads/phase4_best − highs_retrain/phase4_final | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − highs_retrain/phase4_final | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − heads/phase4_best | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| highs_retrain/phase4_final − MF | acc5 | -0.131 [-0.208, -0.055] | 0.003906 | 0.05078 |
| heads/phase4_best − MF | acc5 | -0.143 [-0.210, -0.078] | 0.0009766 | 0.01367 |
| joint/phase4_best − MF | acc5 | -0.102 [-0.188, -0.010] | 0.03174 | 0.3809 |
| heads/phase4_best − highs_retrain/phase4_final | acc5 | -0.013 [-0.037, 0.000] | 1 | 1 |
| joint/phase4_best − highs_retrain/phase4_final | acc5 | 0.028 [0.000, 0.077] | 0.5 | 1 |
| joint/phase4_best − heads/phase4_best | acc5 | 0.041 [0.000, 0.092] | 0.25 | 1 |
| highs_retrain/phase4_final − MF | spearman | -0.934 [-0.973, -0.894] | 2e-05 | 0.00048 |
| heads/phase4_best − MF | spearman | -0.889 [-0.934, -0.844] | 2e-05 | 0.00048 |
| joint/phase4_best − MF | spearman | -0.931 [-0.970, -0.892] | 2e-05 | 0.00048 |
| heads/phase4_best − highs_retrain/phase4_final | spearman | 0.045 [0.030, 0.059] | 0.0001 | 0.0018 |
| joint/phase4_best − highs_retrain/phase4_final | spearman | 0.003 [-0.012, 0.018] | 0.7004 | 1 |
| joint/phase4_best − heads/phase4_best | spearman | -0.042 [-0.058, -0.025] | 0.00014 | 0.00238 |
| highs_retrain/phase4_final − MF | loss | 0.267 [0.226, 0.309] | 2e-05 | 0.00048 |
| heads/phase4_best − MF | loss | 0.290 [0.252, 0.328] | 2e-05 | 0.00048 |
| joint/phase4_best − MF | loss | 0.255 [0.218, 0.293] | 2e-05 | 0.00048 |
| heads/phase4_best − highs_retrain/phase4_final | loss | 0.023 [0.011, 0.037] | 0.0003 | 0.0045 |
| joint/phase4_best − highs_retrain/phase4_final | loss | -0.012 [-0.033, 0.009] | 0.2618 | 1 |
| joint/phase4_best − heads/phase4_best | loss | -0.035 [-0.050, -0.022] | 0.00016 | 0.00256 |
