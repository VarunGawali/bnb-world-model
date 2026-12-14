"""Full HiGHS strong-branching imitation on cached, policy-independent Set Cover nodes.

From the repository root: PYTHONPATH=. python tools/sb_imitation_eval.py
Use --tiers easy medium hard for the complete suite. See --help for new checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import itertools
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import highspy
import numpy as np

from bnb_wm.solver.classical_bnb import ClassicalBnBSolver
from bnb_wm.solver.lp_backend import LPBackend
from tools.run_benchmark import instance, instance_hash

DEFAULTS = [
    "checkpoints/highs_retrain/phase4_final.pt",
    "checkpoints/retrain_v2/heads/phase4_best.pt",
    "checkpoints/retrain_v2/joint/phase4_best.pt",
]
# Seed count, instances per seed, best-bound visit indices, MF dive depths.
DESIGN = {
    "easy": (5, 10, (0, 4, 12), (4, 8, 12)),
    "medium": (2, 10, (0, 4), (4, 8)),
    "hard": (1, 3, (0,), (4,)),
}
EPS = 1e-6
FRAC = 1e-4
FIELDS = ("obj", "x", "rc", "y", "slack", "at_lb", "at_ub", "basis_status")
OUT = Path("results/sb_eval")


def candidates(x):
    return np.flatnonzero((x > FRAC) & (x < 1 - FRAC))


def solve(lp, lower, upper, basis):
    result = lp.solve(lower, upper, basis)
    if result.status not in ("optimal", "infeasible"):
        raise RuntimeError(f"Unresolved LP: {result.status}")
    return result


def child_bounds(lower, upper, j, value):
    lo, hi = lower.copy(), upper.copy()
    lo[j] = hi[j] = value
    return lo, hi


def sample_nodes(A, b, c, visits, depths, rng):
    """Best-bound prefix with eagerly solved children, then a separate random MF dive."""
    lp = LPBackend(highspy, A, b, c)
    lower, upper = np.zeros_like(c), np.ones_like(c)
    root = solve(lp, lower, upper, None)
    heuristic = ClassicalBnBSolver()
    heuristic._A, heuristic._b, heuristic._c = A, b, c
    cutoff, cover = heuristic._primal_heuristic(root.x)
    if cover is None or not np.all(A @ cover >= b - EPS):
        raise ValueError("Invalid root incumbent")
    queue = [(root.obj, 0, 0, lower, upper, root)]
    serial = itertools.count(1)
    seen = set()
    for visit in range(max(visits) + 1):
        if not queue:
            break
        bound, _, depth, lo, hi, node = heapq.heappop(queue)
        if bound >= cutoff - EPS:
            break
        if visit in visits:
            seen.add((lo.tobytes(), hi.tobytes()))
            yield "best_bound", depth, lo, hi, node, cutoff
        if visit == max(visits):
            break
        j = np.argmax(np.abs(node.x - node.x.round()))
        for value in (0, 1):
            left, right = child_bounds(lo, hi, j, value)
            child = solve(lp, left, right, node.basis)
            if not child.feasible or child.obj >= cutoff - EPS:
                continue
            if not candidates(child.x).size:
                rounded = child.x.round()
                if np.all(A @ rounded >= b - EPS):
                    cutoff = min(cutoff, float(c @ rounded))
                continue
            heapq.heappush(queue, (child.obj, next(serial), depth + 1, left, right, child))

    node = root
    for depth in range(1, max(depths) + 1):
        if not node.feasible or node.obj >= cutoff - EPS or not candidates(node.x).size:
            break
        j = np.argmax(np.abs(node.x - node.x.round()))
        lower, upper = child_bounds(lower, upper, j, rng.integers(2))
        node = solve(lp, lower, upper, node.basis)
        if (depth in depths and node.feasible and node.obj < cutoff - EPS
                and (lower.tobytes(), upper.tobytes()) not in seen):
            yield "dive", depth, lower, upper, node, cutoff


def label(lp, lower, upper, node, cutoff):
    gains = np.full((len(lower), 2), np.nan)
    infeasible = np.zeros_like(gains, dtype=bool)
    for j in candidates(node.x):
        for value in (0, 1):
            lo, hi = child_bounds(lower, upper, j, value)
            child = solve(lp, lo, hi, node.basis)
            infeasible[j, value] = not child.feasible
            gain = (child.obj if child.feasible else cutoff) - node.obj
            if not np.isfinite(gain) or gain < -EPS:
                raise ValueError(f"Invalid LP gain: {gain}")
            gains[j, value] = max(0., gain)
    return gains, infeasible


def collect(job):
    tier, seed, idx, directory = job
    path = directory / f"nodes_{tier}_{seed}_{idx:02d}.npz"
    A, b, c = instance(tier, seed, idx)
    digest = instance_hash(A, b, c)
    _, _, visits, depths = DESIGN[tier]
    protocol = json.dumps([1, digest, tier, seed, idx, visits, depths, FRAC, EPS])
    if path.exists():
        with np.load(path) as cache:
            if str(cache["protocol"]) != protocol:
                raise ValueError(f"Cache mismatch at {path}. Choose a new --out directory.")
        return path

    rng = np.random.default_rng([seed, idx, len(c)])
    probes = LPBackend(highspy, A, b, c)
    rows = []
    for source, depth, lo, hi, node, cutoff in sample_nodes(A, b, c, visits, depths, rng):
        if len(candidates(node.x)) < 2:
            continue
        gains, infeasible = label(probes, lo, hi, node, cutoff)
        row = {key: node.sol[key] for key in FIELDS}
        rows.append(dict(row, source=source, depth=depth, lower=lo, upper=hi, cutoff=cutoff,
                         gains=gains, infeasible=infeasible, sb=np.maximum(gains, EPS).prod(axis=1)))
    if not rows:
        raise ValueError(f"No branching nodes for {tier}/{seed}/{idx}")
    arrays = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    with tempfile.NamedTemporaryFile(dir=directory, delete=False, suffix=".npz") as tmp:
        np.savez_compressed(tmp, protocol=protocol, highs=highspy.Highs().version(), **arrays)
    os.replace(tmp.name, path)
    print(f"Cached {path.name}: {len(rows)} nodes, {probes.lp_count} probes", flush=True)
    return path


def jobs(tiers, directory, replication=False):
    for tier in tiers:
        n_seeds, n_instances, _, _ = DESIGN[tier]
        seeds = range(200, 202 if tier == "easy" else 201) if replication else range(100, 100 + n_seeds)
        for seed in seeds:
            for idx in range(n_instances):
                yield tier, seed, idx, directory


METRICS = ("acc1", "acc5", "spearman", "loss")


def metrics(scores, sb):
    from scipy.stats import rankdata

    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite model scores")
    order = np.argsort(-scores, kind="stable")
    best = sb.max()
    rho = None
    if np.ptp(sb) and np.ptp(scores):
        rho = float(np.corrcoef(rankdata(sb), rankdata(scores))[0, 1])
    return [int(sb[order[0]] == best), int(sb[order[:5]].max() == best),
            rho, float(1 - sb[order[0]] / best)]


def random_expectation(sb):
    """Exact metrics averaged over uniform random permutations, including oracle ties."""
    from math import comb

    n, k = len(sb), min(len(sb), 5)
    winners = int((sb == sb.max()).sum())
    return [winners / n, 1 - comb(n - winners, k) / comb(n, k),
            0.0 if np.ptp(sb) else None, float(1 - sb.mean() / sb.max())]


def evaluate(job, path, models):
    import torch
    from bnb_wm.solver.neural_bnb import NeuralBnBSolver

    tier, seed, idx, _ = job
    A, b, c = instance(tier, seed, idx)
    solver = NeuralBnBSolver(next(iter(models.values())), torch.device("cpu"))
    solver._A, solver._b, solver._c = A, b, c
    solver._m0, solver._n = A.shape
    solver._reset_instance_state()
    solver._lp_init()
    with np.load(path) as cache:
        data = {key: cache[key] for key in cache.files}
    records = []
    for i, x in enumerate(data["x"]):
        js = candidates(x)
        sb = data["sb"][i, js]
        if len(js) < 2 or not np.isfinite(sb).all() or sb.min() <= 0:
            raise ValueError(f"Invalid oracle in {path}, row {i}")
        np.testing.assert_allclose(sb, np.maximum(data["gains"][i, js], EPS).prod(axis=1))
        fractionality = np.abs(x[js] - x[js].round())
        values = {"random": random_expectation(sb), "MF": metrics(fractionality, sb)}
        # Post-hoc diagnostic: hold the five most fractional candidates fixed.
        shortlist = np.argsort(-fractionality, kind="stable")[:5]
        diagnostic = {"MF_fraction": float(fractionality.max()),
                      "SB_fraction": float(fractionality[sb.argmax()])}
        costs = c[js[shortlist]]
        diagnostic["highest_cost_loss"] = float(1 - sb[shortlist[costs.argmax()]] / sb.max())
        diagnostic["uniform_loss"] = float(1 - sb[shortlist].mean() / sb.max())
        sol = {field: data[field][i] for field in FIELDS}
        for name, model in models.items():
            solver.model = model
            h, z = solver._encode(sol, data["lower"][i], data["upper"][i])
            scores = solver._policy_scores(h, z, x).cpu().numpy()
            logits = scores[js]
            values[name] = metrics(logits, sb)
            pick = shortlist[logits[shortlist].argmax()]
            diagnostic[name] = dict(
                fraction=float(fractionality[logits.argmax()]),
                shortlist_rho=metrics(logits[shortlist], sb[shortlist])[2],
                reranked_loss=float(1 - sb[pick] / sb.max()),
            )
        records.append(dict(source=str(data["source"][i]), depth=int(data["depth"][i]),
                            candidates=len(js), winners=int((sb == sb.max()).sum()),
                            infeasible=int(data["infeasible"][i].sum()), metrics=values,
                            diagnostic=diagnostic))
    return dict(seed=seed, idx=idx, hash=instance_hash(A, b, c), cache=path.name,
                highs=str(data["highs"]), nodes=records)


def sign_pvalue(delta, rng):
    """Paired two-sided randomization of whole-instance differences."""
    d = delta[delta != 0]
    if not len(d):
        return 1.0
    threshold = abs(d.sum()) - 1e-12
    if len(d) <= 16:
        sums = np.array([0.])
        for x in d:
            sums = np.concatenate((sums + x, sums - x))
        return float(np.mean(np.abs(sums) >= threshold))
    count = 0
    for _ in range(50):
        signs = rng.integers(2, size=(1000, len(d))) * 2 - 1
        count += int(np.count_nonzero(np.abs(signs @ d) >= threshold))
    return (count + 1) / 50001


def estimate(x):
    # Reuse the same sampling indices when more checkpoints are added later.
    rng = np.random.default_rng(20261212)
    samples = rng.choice(x, size=(10000, len(x)), replace=True).mean(axis=1)
    return dict(mean=float(x.mean()), ci=np.quantile(samples, [.025, .975]).tolist(), n=len(x))


def summarize(records, names):
    """A node gets equal weight within its instance. Each instance gets one vote."""
    stats = {name: {} for name in names}
    tests = []
    for i, metric in enumerate(METRICS):
        samples = []
        for rec in records:
            block = np.array([[r["metrics"][name][i] for name in names]
                              for r in rec["nodes"]], dtype=float)
            samples.append(block)
        for col, name in enumerate(names):
            valid = [a[:, col][np.isfinite(a[:, col])] for a in samples]
            x = np.array([v.mean() for v in valid if len(v)])
            stats[name][metric] = estimate(x) if len(x) else None
            if len(x):
                stats[name][metric]["nodes"] = sum(map(len, valid))
        # Compare models with each other and with MF, restricting to common nodes.
        for left, right in itertools.combinations(range(1, len(names)), 2):
            delta = []
            for block in samples:
                d = block[:, right] - block[:, left]
                if np.isfinite(d).any():
                    delta.append(d[np.isfinite(d)].mean())
            if delta:
                d = np.asarray(delta)
                tests.append(dict(metric=metric, a=names[right], b=names[left],
                                  **estimate(d), p=sign_pvalue(d, np.random.default_rng(20261213))))
    holm(tests)
    return stats, tests


def holm(tests):
    adjusted = 0.
    for i, test in enumerate(sorted(tests, key=lambda t: t["p"])):
        adjusted = max(adjusted, min(1., test["p"] * (len(tests) - i)))
        test["holm"] = adjusted


def replication_tests(by_tier):
    """Fixed joint-v2 reranker against three controls on two new seed blocks."""
    tests = []
    for tier, records in by_tier.items():
        for control in ("MF", "uniform_loss", "highest_cost_loss"):
            paired = []
            for rec in records:
                pairs = []
                for node in rec["nodes"]:
                    diag = node["diagnostic"]
                    loss = diag["joint/phase4_best"]["reranked_loss"]
                    baseline = node["metrics"]["MF"][3] if control == "MF" else diag[control]
                    pairs.append((loss, baseline))
                paired.append(np.mean(pairs, axis=0))
            a, b = np.asarray(paired).T
            tests.append(dict(tier=tier, control=control, joint=estimate(a), baseline=estimate(b),
                              difference=estimate(a - b),
                              p=sign_pvalue(a - b, np.random.default_rng(20261213))))
    holm(tests)
    return tests


def shortlist_diagnostics(records, models):
    """Report the conditional rank and the full-oracle loss of an MF top-five reranker."""
    results = {}
    for name in models:
        means = []
        for rec in records:
            nodes = rec["nodes"]
            rows = [node["diagnostic"][name] for node in nodes]
            means.append([
                np.mean([row["fraction"] for row in rows]),
                np.mean([node["diagnostic"]["SB_fraction"] for node in nodes]),
                np.mean([row["reranked_loss"] for row in rows]),
                np.mean([row["reranked_loss"] - node["metrics"]["MF"][3]
                         for row, node in zip(rows, nodes)]),
                np.mean([row["shortlist_rho"] for row in rows
                         if row["shortlist_rho"] is not None])
                if any(row["shortlist_rho"] is not None for row in rows) else np.nan,
            ])
        fields = ("fraction", "SB_fraction", "reranked_loss", "delta_vs_MF", "shortlist_rho")
        results[name] = {}
        for field, sample in zip(fields, np.asarray(means).T):
            valid = sample[np.isfinite(sample)]
            results[name][field] = estimate(valid) if len(valid) else None
    return results


def table(tier, records, stats, tests):
    nodes = [node for rec in records for node in rec["nodes"]]
    lines = [f"## {tier.title()} ({len(records)} instances, {len(nodes)} nodes)", "",
             "Instance means [95% cluster bootstrap CI]. Random is the exact uniform expectation. "
             "Lower SB loss is better. Paired p-values use instance sign flips with Holm adjustment "
             "across the metrics and comparisons in this tier.", "",
             "| Method | acc@1 | acc@5 | Spearman | SB loss |",
             "|---|---:|---:|---:|---:|"]

    def cell(v):
        if v is None:
            return "undefined"
        lo, hi = v["ci"]
        return f"{v['mean']:.3f} [{lo:.3f}, {hi:.3f}]"

    if len(records) < 10:
        lines[2] += " Small pilot. Intervals and tests have limited resolution."
    for name, row in stats.items():
        lines.append("| " + name + " | " + " | ".join(cell(row[m]) for m in METRICS) + " |")
    lines += ["", "| A − B | Metric | Paired difference [95% CI] | p | Holm p |",
              "|---|---|---:|---:|---:|"]
    for t in tests:
        lines.append(f"| {t['a']} − {t['b']} | {t['metric']} | {cell(t)} | "
                     f"{t['p']:.4g} | {t['holm']:.4g} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiers", nargs="+", choices=DESIGN, default=["easy", "medium"])
    parser.add_argument("--checkpoints", nargs="+", default=DEFAULTS)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3,
                        help="Number of sampling workers, in addition to the coordinator")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--replication", action="store_true",
                        help="Run the fixed MF top-five reranking follow-up on separate seeds")
    args = parser.parse_args()
    if args.replication:
        if args.tiers != ["easy", "medium"] or args.checkpoints != DEFAULTS:
            parser.error("Replication uses the default tiers and checkpoints")
        args.out = args.out / "replication"
    if len(set(args.checkpoints)) != len(args.checkpoints):
        parser.error("Duplicate checkpoint path")
    args.out.mkdir(parents=True, exist_ok=True)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    tiers = list(dict.fromkeys(args.tiers))
    # Finish LP collection before loading any neural models in the coordinator.
    tasks = list(jobs(tiers, args.out, args.replication))
    with ProcessPoolExecutor(args.workers) as pool:
        paths = dict(zip(tasks, pool.map(collect, tasks), strict=True))

    import torch
    from tools.real_child_check import load_model

    torch.set_num_threads(1)
    models, checkpoints = {}, {}
    for path in args.checkpoints:
        p = Path(path)
        name = f"{p.parent.name}/{p.stem}"
        if name in models:
            name = str(p)
        if name in models or name in ("MF", "random"):
            parser.error(f"Ambiguous checkpoint label: {name}")
        models[name] = load_model(p)
        checkpoints[name] = dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    by_tier = {}
    for tier in tiers:
        records = [evaluate(job, paths[job], models) for job in tasks if job[0] == tier]
        by_tier[tier] = records
        stats, tests = summarize(records, ["random", "MF", *models])
        output = dict(tier=tier, checkpoints=checkpoints, metric_order=METRICS,
                      summary=stats, paired=tests, instances=records,
                      exploratory=shortlist_diagnostics(records, models))
        text = table(tier, records, stats, tests)
        (args.out / f"{tier}.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        (args.out / f"{tier}.md").write_text(text + "\n")
        print(text, flush=True)
    if args.replication:
        tests = replication_tests(by_tier)
        (args.out / "reranking.json").write_text(json.dumps(tests, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
