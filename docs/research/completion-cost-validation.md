# Does the completion-cost dive generalize?

24 December 2026 · Code and weights at `6b86c91` · [New run records](../../results/imagined_dive/cc_fresh.jsonl) · [Original design](optimality-aware-diving.md)

**Decision.** Keep the new head as a research result on medium Set Cover. In the new sample, changing heads under the same refresh schedule lowered mean relative cover cost by 5.15%. One learned dive beat one deterministic LP dive on 20/30 medium instances. Four LP attempts were faster on all 30 and cheaper on 19. Their mean cost advantage remains uncertain. The learned method has yet to demonstrate an advantage at a common wall time.

**Next comparison.** Keep the completion head fixed for job 021. Verify that its checkpoint has the same encoder as v3, then compare a single imagined update with copying between two-step refreshes on paired instances. Include the four-attempt baseline and a common wall-clock budget before claiming a solver speedup.

## What the original results establish

The [collector](../../tools/imagined_dive.py#L208-L284) scores up to eight candidates with highest fractional LP values, forces each in turn, continues with largest-LP diving and returns the final cost after feasibility repair and redundancy removal. That is a **policy-specific** label. Repair may remove the forced column. The [ranking loss](../../tools/imagined_dive.py#L286-L341) gives more weight to larger cost differences within a state. Dividing all weights by the best cost cancels when the state loss is divided by total weight. The deployed head selects from the entire fractional mask, including candidates outside that training shortlist.

We joined the original [easy](../../results/imagined_dive/easy_cc.json) and [medium](../../results/imagined_dive/medium_cc.json) results to the corresponding membership-head runs by tier, seed and index, and checked identical reference objectives and deterministic LP costs. These differences are in percentage points of gap to the same saved SCIP reference. A negative number favors the first method.

| Medium, 15 instances | W/T/L | Mean difference [95% interval] | Two-sided p |
|---|---:|---:|---:|
| Completion vs membership, refresh every step | 14/0/1 | −4.41 [−5.71, −2.93] | .00043 |
| Completion vs membership, copy between refreshes every 2 steps | 14/0/1 | −6.17 [−7.57, −4.63] | .00012 |
| Completion with copying vs one LP dive | 9/0/6 | −1.98 [−3.63, −0.47] | .083 |
| Completion with copying vs 120 s SCIP incumbent | 9/0/6 | −0.29 [−1.09, +0.49] | .561 |
| Completion with imagination vs copying, refresh every 2 steps | 3/0/12 | +2.09 [+1.07, +3.21] | .0026 |

The old and new heads differ in supervision, training set size (80 vs 160 source instances as reported), behavior policy and candidate sampling. These comparisons establish a difference between **trained heads**. Isolating the contribution of the loss alone would require a matched training ablation. The original medium reference is a feasible incumbent. Beating it on nine instances is a useful observation, with no certificate of optimality or reliable win over SCIP. The paired mean interval and signed-rank test answer different statistical questions.

## New test

We froze the available heads and used K = 2 for every learned method. Each tier uses 30 distinct generator seeds, index 0. Easy uses 740000–740029 and medium uses 740100–740129. These sets are disjoint from the published dive evaluations. The repository does not include a full manifest of the completion head's training inputs, so training disjointness cannot be independently certified. No checkpoint selection or training was done on these instances.

- **LP once** chooses the largest fractional LP value each step.
- **LP best of four** takes the cheapest verified cover from the deterministic run plus three independent randomized dives. At each step a randomized dive chooses uniformly among up to three largest fractional values with probability .30 and uses the largest otherwise. This is the collector's exploration rule. Time is the sum of the four dive times.
- **Membership / copy** and **completion / copy** use the same frozen v3 encoder and retain its output on the intervening step. **Completion / imagine** uses the original v3 dynamics on that step. No job 021 weights are used. The implementation also computes a transition just before refreshing, so its timing includes that overhead.

All methods re-solve the LP after each fixing and use the [same repair with feasibility checks](../../tools/dive_baselines.py#L41-L65). The method order is shuffled per instance. Times cover the dive loop and repair, excluding model load and solver initialization. These are CPU measurements under four concurrent workers, with fixed attempt counts. They do not compare best achievable quality under a common time limit.

### Paired comparisons

For the new test there is no SCIP reference. For each pair A and B compute **100 × (cost A / cost B − 1)** on each instance, then average. These are relative cost differences in percent, distinct from optimality gaps and from the original percentage-point comparisons. Negative favors A. W/T/L counts use a tolerance of 1e−8 in the reported units.

| Tier | A vs B | W/T/L | Mean relative difference [95% interval] | Two-sided p |
|---|---|---:|---:|---:|
| Easy | Completion / copy vs LP once | 18/3/9 | -0.75% [-1.48, -0.03] | 0.0366 |
| Easy | Completion / copy vs LP best of four | 10/5/15 | +0.82% [+0.18, +1.49] | 0.048 |
| Easy | Completion / copy vs membership / copy | 13/4/13 | +0.19% [-0.55, +0.97] | 0.675 |
| Easy | Completion / imagine vs completion / copy | 12/4/14 | +0.25% [-0.48, +0.97] | 0.551 |
| Medium | Completion / copy vs LP once | 20/1/9 | -1.39% [-2.12, -0.68] | 0.00316 |
| Medium | Completion / copy vs LP best of four | 10/1/19 | +0.78% [-0.13, +1.64] | 0.0856 |
| Medium | Completion / copy vs membership / copy | 27/0/3 | -5.15% [-6.34, -3.93] | 8.01e-08 |
| Medium | Completion / imagine vs completion / copy | 9/1/20 | +0.93% [+0.16, +1.74] | 0.035 |

### Mean CPU dive times in seconds

| Tier | LP once | LP best of four | Membership / copy | Completion / copy | Completion / imagine |
|---|---:|---:|---:|---:|---:|
| Easy | 0.084 | 0.335 | 0.350 | 0.341 | 0.417 |
| Medium | 0.439 | 1.761 | 6.849 | 6.035 | 6.103 |

All intervals here and above are exploratory paired percentile bootstrap intervals, resampling whole instances 20,000 times using NumPy default_rng(0). Two-sided Wilcoxon signed-rank p-values are unadjusted across comparisons. The new results measure one saved checkpoint per head. They do not measure variation across training seeds.

## Reproduction

Run the two scripts below from the repository root. The first regenerates the new data. The second can also be run against the committed JSONL without performing any new solves. The original environment used Python 3.12, PyTorch 2.8.0+cpu, PyG 2.8.1, highspy 1.16.1, NumPy 2.3.5 and SciPy 1.17.0. The SHA-256 prefixes for the v3 joint checkpoint, membership head and completion head respectively were `4dc792201ce1`, `90ac51dadb9d` and `883b65534ba4`.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python check.py > fresh.jsonl
python summary.py fresh.jsonl
```

<details>
<summary>check.py</summary>

```python
"""Paired validation of frozen dive heads. Run from the repository root."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from tools.imagined_dive import CKPT, FRAC, Head, _dive, _repair, _solver
from tools.real_child_check import load_model
from tools.run_benchmark import instance, instance_hash


def init():
    global model, heads
    torch.set_num_threads(1)
    model = load_model(CKPT)
    heads = {}
    for name in ("head", "head_cc"):
        head = Head()
        path = Path("results/imagined_dive") / (name + ".pt")
        head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        heads[name] = head.eval()


def randomized_lp(A, b, c, s, rng):
    """Same LP dive as lp_k1 with the collector's exploration rule."""
    start = time.perf_counter()
    lo = np.zeros_like(c)
    hi = np.ones_like(c)
    basis = None
    for step in range(400):
        r = s._lp_solve(lo, hi, basis)
        assert r.feasible and r.status == "optimal", r.status
        basis = r.basis
        if (A @ lo >= b).all():
            break
        cand = np.flatnonzero((r.x > FRAC) & (r.x < 1 - FRAC) & (lo < .5))
        if not len(cand):
            lo = np.maximum(lo, np.round(r.x))
            break
        order = cand[np.argsort(-r.x[cand], kind="stable")]
        j = order[0] if rng.random() >= .3 else rng.choice(order[:3])
        lo[j] = 1
    x = _repair(A, c, lo > .5)
    return float(c @ x), time.perf_counter() - start, step + 1, 0, 0


def run(job):
    tier, seed = job
    A, b, c = instance(tier, seed, 0)
    record = dict(tier=tier, seed=seed, idx=0, instance_sha=instance_hash(A, b, c))
    modes = ["lp_k1", "random1", "random2", "random3",
             "old_copy2", "cc_copy2", "cc_imag2"]
    np.random.default_rng([seed, 0]).shuffle(modes)
    methods = {}
    for key in modes:
        s = _solver(model, A, b, c)
        if key.startswith("random"):
            rng = np.random.default_rng([seed, int(key[-1])])
            row = randomized_lp(A, b, c, s, rng)
        else:
            h = heads["head" if key == "old_copy2" else "head_cc"]
            mode = {"lp_k1": "lp_k1", "cc_imag2": "learn_imag_r2"}.get(key, "learn_copy_r2")
            row = _dive(A, b, c, s, model, h, mode)
        cost, seconds, lps, encodes, dyn = row
        assert np.isfinite(cost) and cost > 0 and lps < 400
        methods[key] = dict(cost=cost, seconds=seconds, lps=lps, encodes=encodes, dyn=dyn)
    return dict(**record, methods=methods)


if __name__ == "__main__":
    jobs = [(tier, 740000 + 100 * t + i) for i in range(30)
            for t, tier in enumerate(("easy", "medium"))]
    with ProcessPoolExecutor(4, initializer=init) as pool:
        for r in pool.map(run, jobs):
            print(json.dumps(r), flush=True)
```

</details>

<details>
<summary>summary.py</summary>

```python
"""Recheck stored results, then summarize the new paired runs."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def paired(x):
    d = np.array(x, float)
    d[np.abs(d) < 1e-8] = 0
    lo, hi = np.percentile(np.random.default_rng(0).choice(d, (20000, len(d))).mean(1), [2.5, 97.5])
    p = wilcoxon(d).pvalue if np.any(d) else 1
    print(f"{(d<0).sum()}/{(d==0).sum()}/{(d>0).sum()}  {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.6g}")


def archive(tier):
    def load(run):
        path = Path(f"results/imagined_dive/{tier}_{run}.json")
        rows = json.loads(path.read_text())["records"]
        result = {(r["seed"], r["idx"]): r for r in rows}
        assert len(rows) == len(result)
        return result
    new, old, full = map(load, ["cc", "copy_control", "reencode"])
    assert new.keys() == old.keys() == full.keys()
    for i in new:
        assert new[i]["ref"] == old[i]["ref"] == full[i]["ref"]
        assert new[i]["methods"]["lp_k1"]["cost"] == old[i]["methods"]["lp_k1"]["cost"]
        for r in new[i]["methods"].values():
            assert abs(r["cost"] / new[i]["ref"] - 1 - r["gap"]) < 1e-9
    def gap(rows, key):
        return np.array([100 * rows[i]["methods"][key]["gap"] for i in new])
    print("Original", tier)
    lp = gap(new, "lp_k1")
    cc = gap(new, "learn_copy_r2")
    print("better than reference, CC2/LP", sum(cc < -1e-8), sum(lp < -1e-8))
    for name, d in [
        ("CC2 - LP", cc - lp),
        ("CC2 - reference", cc),
        ("CC2 - old2", cc - gap(old, "learn_copy_r2")),
        ("new full - old full", gap(new, "learn_enc") - gap(full, "learn_enc")),
        ("imag2 - copy2", gap(new, "learn_imag_r2") - cc),
        ("imag4 - copy4", gap(new, "learn_imag_r4") - gap(new, "learn_copy_r4")),
    ]:
        print(name, end="  ")
        paired(d)


def fresh(path, tier):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(data) == len({r["instance_sha"] for r in data}) == 60
    group = [r for r in data if r["tier"] == tier]
    assert len(group) == 30
    first = 740000 if tier == "easy" else 740100
    assert {(r["seed"], r["idx"]) for r in group} == {(first + i, 0) for i in range(30)}
    print("New", tier)
    methods = [r["methods"] for r in group]
    lp_keys = ("lp_k1", "random1", "random2", "random3")
    for m in methods:
        m["lp_best4"] = dict(cost=min(m[k]["cost"] for k in lp_keys),
                             seconds=sum(m[k]["seconds"] for k in lp_keys))
    def vec(key, field):
        return np.array([m[key][field] for m in methods])
    for name in ("lp_k1", "lp_best4", "old_copy2", "cc_copy2", "cc_imag2"):
        print(name, round(vec(name, "cost").mean(), 4), round(vec(name, "seconds").mean(), 4))
    for a, b in [("cc_copy2", "lp_k1"), ("cc_copy2", "lp_best4"),
                 ("cc_copy2", "old_copy2"), ("cc_imag2", "cc_copy2")]:
        print(a, "vs", b, end="  ")
        paired(100 * (vec(a, "cost") / vec(b, "cost") - 1))
    print("best4 faster", sum(vec("lp_best4", "seconds") < vec("cc_copy2", "seconds")))


if __name__ == "__main__":
    for tier in ["easy", "medium"]:
        archive(tier)
        if len(sys.argv) == 2:
            fresh(Path(sys.argv[1]), tier)
```

</details>
