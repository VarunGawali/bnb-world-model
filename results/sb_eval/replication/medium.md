## Medium (10 instances, 40 nodes)

Instance means [95% cluster bootstrap CI]. Random is the exact uniform expectation. Lower SB loss is better. Paired p-values use instance sign flips with Holm adjustment across the metrics and comparisons in this tier.

| Method | acc@1 | acc@5 | Spearman | SB loss |
|---|---:|---:|---:|---:|
| random | 0.007 [0.006, 0.007] | 0.033 [0.032, 0.033] | 0.000 [0.000, 0.000] | 0.820 [0.799, 0.844] |
| MF | 0.050 [0.000, 0.125] | 0.200 [0.075, 0.325] | 0.888 [0.875, 0.899] | 0.543 [0.437, 0.647] |
| highs_retrain/phase4_final | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.381 [-0.411, -0.353] | 0.959 [0.939, 0.976] |
| heads/phase4_best | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.287 [-0.307, -0.268] | 0.994 [0.989, 0.998] |
| joint/phase4_best | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.410 [-0.435, -0.386] | 0.964 [0.945, 0.981] |

| A − B | Metric | Paired difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|
| highs_retrain/phase4_final − MF | acc1 | -0.050 [-0.125, 0.000] | 0.5 | 1 |
| heads/phase4_best − MF | acc1 | -0.050 [-0.125, 0.000] | 0.5 | 1 |
| joint/phase4_best − MF | acc1 | -0.050 [-0.125, 0.000] | 0.5 | 1 |
| heads/phase4_best − highs_retrain/phase4_final | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − highs_retrain/phase4_final | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − heads/phase4_best | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| highs_retrain/phase4_final − MF | acc5 | -0.200 [-0.325, -0.075] | 0.03125 | 0.4062 |
| heads/phase4_best − MF | acc5 | -0.200 [-0.325, -0.075] | 0.03125 | 0.4062 |
| joint/phase4_best − MF | acc5 | -0.200 [-0.325, -0.075] | 0.03125 | 0.4062 |
| heads/phase4_best − highs_retrain/phase4_final | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − highs_retrain/phase4_final | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − heads/phase4_best | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| highs_retrain/phase4_final − MF | spearman | -1.269 [-1.307, -1.232] | 0.001953 | 0.04688 |
| heads/phase4_best − MF | spearman | -1.175 [-1.200, -1.149] | 0.001953 | 0.04688 |
| joint/phase4_best − MF | spearman | -1.298 [-1.331, -1.264] | 0.001953 | 0.04688 |
| heads/phase4_best − highs_retrain/phase4_final | spearman | 0.094 [0.075, 0.112] | 0.001953 | 0.04688 |
| joint/phase4_best − highs_retrain/phase4_final | spearman | -0.029 [-0.035, -0.022] | 0.001953 | 0.04688 |
| joint/phase4_best − heads/phase4_best | spearman | -0.123 [-0.140, -0.105] | 0.001953 | 0.04688 |
| highs_retrain/phase4_final − MF | loss | 0.416 [0.313, 0.516] | 0.001953 | 0.04688 |
| heads/phase4_best − MF | loss | 0.451 [0.350, 0.553] | 0.001953 | 0.04688 |
| joint/phase4_best − MF | loss | 0.422 [0.316, 0.525] | 0.001953 | 0.04688 |
| heads/phase4_best − highs_retrain/phase4_final | loss | 0.035 [0.018, 0.054] | 0.001953 | 0.04688 |
| joint/phase4_best − highs_retrain/phase4_final | loss | 0.006 [-0.005, 0.018] | 0.418 | 1 |
| joint/phase4_best − heads/phase4_best | loss | -0.029 [-0.049, -0.014] | 0.001953 | 0.04688 |
