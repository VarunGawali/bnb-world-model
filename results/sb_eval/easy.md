## Easy (50 instances, 293 nodes)

Instance means [95% cluster bootstrap CI]. Random is the exact uniform expectation. Lower SB loss is better. Paired p-values use instance sign flips with Holm adjustment across the metrics and comparisons in this tier.

| Method | acc@1 | acc@5 | Spearman | SB loss |
|---|---:|---:|---:|---:|
| random | 0.014 [0.013, 0.014] | 0.068 [0.066, 0.070] | 0.000 [0.000, 0.000] | 0.809 [0.802, 0.817] |
| MF | 0.050 [0.027, 0.077] | 0.219 [0.162, 0.280] | 0.735 [0.724, 0.746] | 0.661 [0.629, 0.690] |
| highs_retrain/phase4_final | 0.003 [0.000, 0.010] | 0.010 [0.000, 0.023] | -0.192 [-0.210, -0.173] | 0.959 [0.950, 0.968] |
| heads/phase4_best | 0.000 [0.000, 0.000] | 0.007 [0.000, 0.017] | -0.147 [-0.168, -0.125] | 0.983 [0.978, 0.988] |
| joint/phase4_best | 0.000 [0.000, 0.000] | 0.003 [0.000, 0.010] | -0.175 [-0.192, -0.158] | 0.952 [0.939, 0.963] |

| A − B | Metric | Paired difference [95% CI] | p | Holm p |
|---|---|---:|---:|---:|
| highs_retrain/phase4_final − MF | acc1 | -0.047 [-0.073, -0.023] | 0.001587 | 0.01428 |
| heads/phase4_best − MF | acc1 | -0.050 [-0.077, -0.027] | 0.0002441 | 0.002686 |
| joint/phase4_best − MF | acc1 | -0.050 [-0.077, -0.027] | 0.0002441 | 0.002686 |
| heads/phase4_best − highs_retrain/phase4_final | acc1 | -0.003 [-0.010, 0.000] | 1 | 1 |
| joint/phase4_best − highs_retrain/phase4_final | acc1 | -0.003 [-0.010, 0.000] | 1 | 1 |
| joint/phase4_best − heads/phase4_best | acc1 | 0.000 [0.000, 0.000] | 1 | 1 |
| highs_retrain/phase4_final − MF | acc5 | -0.209 [-0.271, -0.151] | 2e-05 | 0.00048 |
| heads/phase4_best − MF | acc5 | -0.213 [-0.273, -0.155] | 2e-05 | 0.00048 |
| joint/phase4_best − MF | acc5 | -0.216 [-0.275, -0.159] | 2e-05 | 0.00048 |
| heads/phase4_best − highs_retrain/phase4_final | acc5 | -0.003 [-0.010, 0.000] | 1 | 1 |
| joint/phase4_best − highs_retrain/phase4_final | acc5 | -0.007 [-0.017, 0.000] | 0.5 | 1 |
| joint/phase4_best − heads/phase4_best | acc5 | -0.003 [-0.010, 0.000] | 1 | 1 |
| highs_retrain/phase4_final − MF | spearman | -0.929 [-0.956, -0.902] | 2e-05 | 0.00048 |
| heads/phase4_best − MF | spearman | -0.884 [-0.913, -0.854] | 2e-05 | 0.00048 |
| joint/phase4_best − MF | spearman | -0.912 [-0.937, -0.886] | 2e-05 | 0.00048 |
| heads/phase4_best − highs_retrain/phase4_final | spearman | 0.044 [0.034, 0.055] | 2e-05 | 0.00048 |
| joint/phase4_best − highs_retrain/phase4_final | spearman | 0.017 [0.007, 0.027] | 0.0025 | 0.02 |
| joint/phase4_best − heads/phase4_best | spearman | -0.028 [-0.042, -0.014] | 0.00022 | 0.00264 |
| highs_retrain/phase4_final − MF | loss | 0.299 [0.269, 0.331] | 2e-05 | 0.00048 |
| heads/phase4_best − MF | loss | 0.323 [0.293, 0.355] | 2e-05 | 0.00048 |
| joint/phase4_best − MF | loss | 0.291 [0.259, 0.325] | 2e-05 | 0.00048 |
| heads/phase4_best − highs_retrain/phase4_final | loss | 0.024 [0.017, 0.031] | 2e-05 | 0.00048 |
| joint/phase4_best − highs_retrain/phase4_final | loss | -0.008 [-0.019, 0.003] | 0.1901 | 1 |
| joint/phase4_best − heads/phase4_best | loss | -0.032 [-0.045, -0.020] | 2e-05 | 0.00048 |
