"""Analysis for tools/collector_basis_audit.py (legacy vs parent, job 009c collection replay)."""
import json, sys

import numpy as np


def _m(v):
    v = [x for x in v if x is not None]
    return (np.mean(v), len(v)) if v else (float("nan"), 0)


def main(paths):
    R = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    print(f"instances: {[(r['tier'], r['seed'], r['idx'], r['n']) for r in R]}; "
          f"thread violations {'none' if not any(r['thread_violations'] for r in R) else 'YES'}")
    for tier in ("easy", "medium", "all"):
        N = [n for r in R if tier in ("all", r["tier"]) for n in r["nodes"]]
        if not N:
            continue
        rej = sum(bc["rejected"] for r in R if tier in ("all", r["tier"]) for bc in r["basis_counts"]["P"])
        print(f"\n== {tier}: {len(N)} expanded nodes (legacy trajectory); parent-basis rejections {rej} ==")
        print(f"  node LP objective |L − P| max {max(n['obj_diff'] for n in N):.2e}; child objective/status mismatches "
              f"{sum(n.get('child_mismatch', 0) for n in N)}")
        print(f"  identical fractional candidate set {np.mean([n['cand_same'] for n in N]):.1%} "
              f"(mean Jaccard {np.mean([n['cand_jacc'] for n in N]):.3f})")
        print(f"  primal x max|Δ|: median {np.median([n['x_maxabs'] for n in N]):.2e}, nodes with > 1e-6: "
              f"{np.mean([n['x_maxabs'] > 1e-6 for n in N]):.1%}")
        for k, lab in (("y_maxabs", "duals y"), ("rc_maxabs", "reduced costs"), ("slack_maxabs", "slack")):
            print(f"  {lab:14s} max|Δ|: median {np.median([n[k] for n in N]):.2e}, nodes with > 1e-6: "
                  f"{np.mean([n[k] > 1e-6 for n in N]):.1%}")
        print(f"  basis status differs: columns {np.mean([n['basis_col_diff'] for n in N]):.2%}, rows "
              f"{np.mean([n['basis_row_diff'] for n in N]):.2%} (mean share per node); nodes with any column difference "
              f"{np.mean([n['basis_col_diff'] > 0 for n in N]):.1%}")
        cols = N[0]["vf_col_diff"].keys()
        print("  model var-feature columns differing (mean share of variables per node): "
              + ", ".join(f"{c} {np.mean([n['vf_col_diff'][c] for n in N]):.2%}" for c in cols))
        print(f"  any var feature differs: {np.mean([n['vf_any_diff'] for n in N]):.2%} of variables; nodes affected "
              f"{np.mean([n['vf_any_diff'] > 0 for n in N]):.1%}; con features: {np.mean([n['cf_any_diff'] for n in N]):.2%}")
        print(f"  SB labels: winner same {np.mean([n['sb_win_same'] for n in N]):.1%}; score Spearman (common candidates) "
              f"mean {_m([n['score_spear'] for n in N])[0]:.4f}; max |Δ gain| {max(n['gain_maxabs'] for n in N):.2e}")
        print(f"  frozen v3: z rel. change median {np.median([n['z_rel'] for n in N]):.2e} (max {max(n['z_rel'] for n in N):.2e}); "
              f"h rel. change median {np.median([n['h_rel'] for n in N]):.2e} (max {max(n['h_rel'] for n in N):.2e})")
        print(f"  frozen v3 policy: same choice {np.mean([n['pol_same'] for n in N]):.1%}; score Spearman mean "
              f"{_m([n['pol_spear'] for n in N])[0]:.4f}")
        print(f"  v3 SB regret: legacy {np.mean([n['regret_L'] for n in N]):.4f} | parent {np.mean([n['regret_P'] for n in N]):.4f}")
        diff_nodes = [n for n in N if n["basis_col_diff"] > 0]
        if diff_nodes:
            print(f"  on nodes whose basis differs (n {len(diff_nodes)}): policy same {np.mean([n['pol_same'] for n in diff_nodes]):.1%}, "
                  f"SB winner same {np.mean([n['sb_win_same'] for n in diff_nodes]):.1%}, z rel median "
                  f"{np.median([n['z_rel'] for n in diff_nodes]):.2e}")
        it = {k: sum(n["iters"].get(k, 0) for n in N) for k in ("L_probe", "P_probe", "L_child", "P_child")}
        print(f"  LP work: probes L {it['L_probe']} vs P {it['P_probe']} (P/L {it['P_probe'] / max(it['L_probe'], 1):.3f}); "
              f"children L {it['L_child']} vs P {it['P_child']} (P/L {it['P_child'] / max(it['L_child'], 1):.3f})")
        by = {}
        for n in N:
            by.setdefault(min(n["depth"], 10), []).append(n)
        print("  by depth (≥10 pooled): " + "; ".join(
            f"d{d}: n {len(v)}, basis-diff nodes {np.mean([x['basis_col_diff'] > 0 for x in v]):.0%}, pol same {np.mean([x['pol_same'] for x in v]):.0%}"
            for d, v in sorted(by.items())))


if __name__ == "__main__":
    main(sys.argv[1:])
