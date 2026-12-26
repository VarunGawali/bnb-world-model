## Hard (3 instances, 6 nodes)

Instance means [95% cluster bootstrap CI]. Random is the exact uniform expectation. Lower SB loss is better. Paired p-values use instance sign flips with Holm adjustment across the metrics and comparisons in this tier. Small pilot. Intervals and tests have limited resolution.

| Method | acc@1 | acc@5 | Spearman | SB loss |
|---|---:|---:|---:|---:|
| random | 0.004 [0.004, 0.004] | 0.020 [0.019, 0.021] | 0.000 [0.000, 0.000] | 0.830 [0.815, 0.844] |
| MF | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] | 0.927 [0.922, 0.930] | 0.507 [0.386, 0.684] |
| highs_retrain/phase4_final | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.465 [-0.467, -0.463] | 0.994 [0.991, 0.999] |
| heads/phase4_best | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.362 [-0.369, -0.358] | 0.993 [0.989, 0.997] |
| joint/phase4_best | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.466 [-0.471, -0.458] | 0.966 [0.914, 0.997] |

| A − B | Metric | Paired difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|
| highs_retrain/phase4_final − MF | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| heads/phase4_best − MF | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − MF | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| heads/phase4_best − highs_retrain/phase4_final | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − highs_retrain/phase4_final | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − heads/phase4_best | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| highs_retrain/phase4_final − MF | acc5 | -0.500 [-0.500, -0.500] | 0.25 | 1 |
| heads/phase4_best − MF | acc5 | -0.500 [-0.500, -0.500] | 0.25 | 1 |
| joint/phase4_best − MF | acc5 | -0.500 [-0.500, -0.500] | 0.25 | 1 |
| heads/phase4_best − highs_retrain/phase4_final | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − highs_retrain/phase4_final | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| joint/phase4_best − heads/phase4_best | acc5 | 0.000 [0.000, 0.000] | 1 | 1 |
| highs_retrain/phase4_final − MF | spearman | -1.392 [-1.396, -1.385] | 0.25 | 1 |
| heads/phase4_best − MF | spearman | -1.289 [-1.291, -1.286] | 0.25 | 1 |
| joint/phase4_best − MF | spearman | -1.393 [-1.398, -1.386] | 0.25 | 1 |
| heads/phase4_best − highs_retrain/phase4_final | spearman | 0.103 [0.094, 0.109] | 0.25 | 1 |
| joint/phase4_best − highs_retrain/phase4_final | spearman | -0.001 [-0.009, 0.009] | 1 | 1 |
| joint/phase4_best − heads/phase4_best | spearman | -0.104 [-0.109, -0.100] | 0.25 | 1 |
| highs_retrain/phase4_final − MF | loss | 0.487 [0.307, 0.613] | 0.25 | 1 |
| heads/phase4_best − MF | loss | 0.487 [0.309, 0.611] | 0.25 | 1 |
| joint/phase4_best − MF | loss | 0.460 [0.229, 0.611] | 0.25 | 1 |
| heads/phase4_best − highs_retrain/phase4_final | loss | -0.001 [-0.002, 0.002] | 0.75 | 1 |
| joint/phase4_best − highs_retrain/phase4_final | loss | -0.027 [-0.078, -0.001] | 0.25 | 1 |
| joint/phase4_best − heads/phase4_best | loss | -0.027 [-0.080, 0.000] | 1 | 1 |
