# Track B medium pilot — pre-registration (2026-12-27, before any run)

Instances: medium dev seeds 750000–750019 (idx 0). Reserved 760000+ untouched.
Solver: hybrid, v3 policy at depth <= 6, PC-0 below; no diving, no cuts;
node_limit 2000, time_limit 1800 s; rerank of the v3 top-5 at every node of
depth <= 6; probes on a separate, state-cleared HiGHS instance.
Arms: v3 | random top-5 (seeds 1, 2) | exact SB product | B-min | exact two-step
| (second batch) two-step + one discrepancy.

Primary endpoint: global lower bound after 2000 nodes, paired difference vs v3
(Wilcoxon, instance level). Screening: >= 5% of v3's (LB - root LB) closed
additionally, i.e. a meaningful bound gain, with paired CI excluding 0.
Secondary: dual-progress AUC over 0–2000 nodes,
P(n) = (LB(n) - LB_root) / (UB_init - LB_root) with UB_init = root rounding
incumbent (identical across arms); LB at 100/250/500/1000 nodes; proven gap;
incumbent; open nodes; ordinary / speculative LP solves and iterations;
decisions changed; wall time (probe timings inflated by state clearing).
