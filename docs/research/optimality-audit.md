# Audit of conditional dive labels and saved periodic results

24 December 2026 · [Main findings](optimality-aware-diving.md) · [Literature](optimality-literature.md) · [30 raw easy records](../../results/optimality_audit/easy.jsonl)

## What was tested

These are CPU diagnostics on repository code at `7af3894`. No model was trained. The first two replay [collection](../../tools/imagined_dive.py#L106-L141) without computing embeddings, since embeddings do not affect the collector's choices. They test a **permanent select-to-one** interpretation of the labels, separate from the final repair comparison. They do not evaluate predictions from a checkpoint.

At each fractional decision, retained rows require both marked (in one reference optimum) and unmarked candidates. Follow the largest fractional LP value, with a 30% random threshold to prefer the largest fractional value among the marked candidates if present. Match the collector's deterministic random seed formula using the count of retained rows. Reuse the HiGHS basis. A prefix is on-reference if all selected columns are in that reference. A reversal means at least one marked action has strictly higher optimal completion cost than some unmarked action. The training distribution assigns probability mass to the former and zero to the latter. This says nothing about how many such preferences a trained head follows.

### A. Exhaustive candidate comparisons on small problems

Use the repository generator with 24 rows, 48 columns, density .16 and seeds 26000–26099. Each instance uses index zero. Solve the residual DP by pivoting on the lowest uncovered row and memoizing the uncovered bit mask. Check all subsets of one optimal cover per instance. For each fractional candidate compute the cost of forcing it plus the exact residual optimum, using an absolute comparison tolerance of $10^{-7}$.

| Quantity | Count | Instances exhibiting it |
|---|---:|---:|
| Selected-optimum subsets passing the residual identity | 14,848 / 14,848 | 100 |
| Fractional states retained | 150 / 150 | 58 |
| Off-reference | 43 / 150 | 21 |
| At least one marked action has positive regret | 33 / 43 off-reference | 18 |
| At least one unmarked action has zero regret | 34 / 43 off-reference | 18 |
| Strict reversal | 32 / 43 off-reference | 18 |
| Every marked choice has positive regret | 10 / 43 off-reference | 8 |
| Best action sets disjoint under two objectives | 9 / 150 | 7 |

All 107 on-reference states passed the marked-action check. No fractional mask in this sample missed every optimum. The [three-row example](optimality-aware-diving.md#1-the-exact-graph-and-the-limits-of-the-analogy) shows this is possible. The 42 instances with no fractional decision only contribute subset checks.

The last row compares **all** candidate first actions under two objectives. For the second objective we force the first choice, then fix the largest current fractional LP value to one at each step, re-solving until covered or integral, and apply the existing one-shot repair which may remove earlier choices. All returned covers were checked. In the other 141 states at least one best choice was shared. This does not establish identical rankings. These smaller, denser problems are useful for exhaustive checks. States within an instance are dependent and not representative of medium Set Cover.

### B. A witness at benchmark scale

Reconstruct the 30 easy instances (200 rows × 400 columns, seeds 0, 2, 3 with ten indices each) from [saved evaluation records](../../results/v3/easy_mf.jsonl). Use only instance identity, hash, status and objective there. Solve for a root cover with SCIP and check feasibility, optimal status, dual agreement and the saved objective. The replay is a reconstruction on evaluation instances. Training paths and the original reference vectors are not assumed available.

There were **745 decisions, 744 retained, 391 off-reference, 25 instances with a deviation among retained states**. Select at most one probe per instance, the first retained off-reference state at depth at least 12. All 25 had such a probe. This is a deliberately late test of the mechanism. It oversamples prefixes where deviations have accumulated.

1. Solve the full integer problem under the prefix locks. Let the returned optimum be $Y$ and its cost be $Z_P$.
2. Find the lowest-index marked fractional column $j$ outside $Y$ and lowest-index unmarked fractional column $k$ inside $Y$. If either is missing the probe is inconclusive.
3. The optimum itself witnesses that forcing $k$ costs no extra. Re-optimize with $j$ also required. Absence from one optimum alone would not suffice. Count a reversal if the objective exceeds $Z_P$ by more than $10^{-5}$.

**21 of 25 probes gave strict witnesses.** The other four had no such pair in the selected optimum. They are coded as `delta=0` without column IDs and must not be interpreted as proved ties. No other pairs were searched. In seed 0, index 1, depth 12, marked column 399 cost **0.5273964** extra, while unmarked 201 achieved the conditional optimum (zero-based IDs, absolute objective units). These are solver-optimal results within numerical tolerance. The first run hit a 30-second limit on a solve. The last two instances were rerun with 120 seconds. Every result counted requires optimal status.

The diagnostic establishes existence on 21 separate instances. Neither 21/25 nor 391/744 estimates the frequency of wrong labels in training. A deviation can be harmless, and the final repair is free to remove a bad choice.

### C. Reanalysis of existing results

Compare each instance's R2 percentage gap with the comparator. Negative favors R2. Paired percentile intervals resample whole instances within a tier 20,000 times. The two-sided Wilcoxon signed-rank p-values are exploratory, with no multiplicity adjustment. The R2 schedule was already seen. Comparison with a real encoding every step tests a different hypothesis from the missing copy-R2 control.

| Tier | Comparator | Wins / ties / losses | Mean difference in gap points [95% interval] | p |
|---|---|---:|---:|---:|
| Easy | Full encoding | 14 / 6 / 10 | −0.17 [−0.78, +0.45] | .440 |
| Medium | Full encoding | 7 / 0 / 8 | −0.79 [−2.14, +0.46] | .524 |
| Easy | LP at each step | 16 / 7 / 7 | −1.25 [−2.04, −0.50] | .0056 |
| Medium | LP at each step | 3 / 0 / 12 | +2.62 [+1.37, +3.69] | .0054 |

Inputs are [easy](../../results/imagined_dive/easy_reencode.json) and [medium](../../results/imagined_dive/medium_reencode.json) saved autonomous dives. No rerun of the original head was needed for this comparison. Timing was not normalized. Gap is relative to the saved reference, which on medium is an incumbent.

## Reproduction

Use the repository environment from its root with `PYTHONPATH=.`, `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. The audit environment had Python 3.12, NumPy 2.3.5, highspy 1.16.1, PySCIPOpt 6.3.0 and SciPy 1.17.0. Different LP optima, solver versions, tie breaks and hardware time limits may change replay paths. Do not disable assertions. Copy each standalone block to a separate file and run with Python. B writes JSON Lines to standard output. Its time limit is set to 120 seconds throughout for replication.

<details>
<summary>A. Exact DP and matched continuations</summary>

```python
from functools import lru_cache
from collections import Counter
from itertools import combinations
import highspy
import numpy as np
from tools.benchmark_solvers import gen_instance
from bnb_wm.solver.lp_backend import LPBackend
from tools.dive_baselines import repair

EPS = 1e-7
def audit(seed, m=24, n=48, density=.16):
    A,b,c = gen_instance(m,n,np.random.default_rng(seed),density)
    cover = [sum(1 << int(i) for i in np.flatnonzero(col)) for col in A.T]
    byrow = [np.flatnonzero(row).tolist() for row in A]
    root = (1 << m)-1
    @lru_cache(None)
    def dp(u):
        if not u:
            return 0., ()
        row = (u & -u).bit_length()-1
        def extend(j):
            cost, rest = dp(u & ~cover[j])
            return c[j]+cost, (j,)+rest
        return min(map(extend,byrow[row]))
    z, optimum = dp(root)
    assert (A[:,optimum].sum(1)>=b).all()
    def remain(cols):
        u = root
        for j in cols:
            u &= ~cover[j]
        return u
    stats = Counter(instances=1)
    for k in range(len(optimum)+1):
        for subset in combinations(optimum,k):
            assert abs(sum(c[j] for j in subset)+dp(remain(subset))[0]-z)<EPS
            stats["subsets"] += 1
    dp.cache_clear()
    lp = LPBackend(highspy,A,b,c)
    hi = np.ones(n)
    def solve(engine,lo,basis):
        r = engine.solve(lo,hi,basis)
        assert r.status == "optimal"
        return r
    def candidates(x,lo):
        return np.flatnonzero((x>1e-6)&(x<1-1e-6)&(lo<.5))
    def continuation(j,lo,basis):
        # Hold the first action fixed for this counterfactual. Thereafter
        # take largest fractional LP value, then original unrestricted repair.
        engine = LPBackend(highspy,A,b,c)
        lock = lo.copy()
        lock[j] = 1
        while True:
            r = solve(engine,lock,basis)
            if (A @ lock >= b).all():
                break
            ids = candidates(r.x,lock)
            if not len(ids):
                lock = np.maximum(lock,r.x.round())
                break
            lock[ids[r.x[ids].argmax()]] = 1
            basis = r.basis
        y = repair(A,c,lock>.5)
        assert (A @ y >= b).all()
        return float(c @ y)
    lo = np.zeros(n)
    basis, kept, past = None, 0, set()
    while True:
        r = solve(lp,lo,basis)
        basis = r.basis
        js = candidates(r.x,lo)
        if not len(js) or (A @ lo >= b).all():
            break
        stats['visited'] += 1
        u = remain(past)
        gold = np.array([c[j]+dp(u & ~cover[j])[0]-dp(u)[0] for j in js])
        assert gold.min()>=-EPS
        pos = np.isin(js,optimum)
        good = gold<EPS
        stats['mask_miss'] += int(not good.any())
        if pos.any() and not pos.all():
            kept += 1
            on = past.issubset(optimum)
            if on:
                assert good[pos].all()
            stats['kept'] += 1
            stats['off'] += int(not on)
            stats['wrong_pos'] += int((~good & pos).any())
            stats['missing_pos'] += int((good & ~pos).any())
            stats['reversal'] += int(gold[pos].max()>gold[~pos].min()+EPS)
            stats['all_pos_bad'] += int(not good[pos].any())
        costs = np.array([continuation(j,lo,basis) for j in js])
        stats['separated'] += int(costs.max()-costs.min()>EPS)
        stats['disjoint'] += int(costs[gold<gold.min()+EPS].min()>costs.min()+EPS)
        j = js[np.argmax(r.x[js])]
        if np.random.default_rng(kept+seed*1000).random()<.3 and pos.any():
            j = js[pos][np.argmax(r.x[js[pos]])]
        past.add(j)
        lo[j] = 1
    for key,value in list(stats.items()):
        stats[key+'_instances'] = int(value>0)
    dp.cache_clear()
    return stats

if __name__ == "__main__":
    total = Counter()
    for i in range(100):
        total.update(audit(26000+i))
        if i in [9,49,99]:
            print(i+1,dict(total),flush=True)
```

</details>

<details>
<summary>B. Easy replay and conditional witnesses</summary>

```python
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import highspy
import numpy as np
import pyscipopt as scip
from bnb_wm.solver.lp_backend import LPBackend
from tools.run_benchmark import instance, instance_hash

def optimize(A,c,fixed):
    m = scip.Model()
    m.hideOutput()
    m.setParam("limits/time", 120.)
    m.setParam("parallel/maxnthreads",1)
    x = [m.addVar(vtype="B",obj=float(cost),lb=int(j in fixed))
         for j,cost in enumerate(c)]
    for row in A:
        m.addCons(scip.quicksum(x[i] for i in np.flatnonzero(row))>=1)
    m.optimize()
    assert m.getStatus()=="optimal", m.getStatus()
    sol = np.array([round(m.getVal(v)) for v in x],bool)
    assert np.all(A @ sol >= 1) and all(sol[j] for j in fixed)
    assert abs(c @ sol - m.getDualbound())<1e-6
    return sol

def replay(ref):
    seed,idx = ref["seed"],ref["idx"]
    A,b,c = instance("easy",seed,idx)
    assert instance_hash(A,b,c)==ref["instance_sha"]
    y = optimize(A,c,set())
    assert abs(c@y-ref["obj"]) < 1e-6 and ref["status"]=="optimal"
    lp = LPBackend(highspy,A,b,c)
    lo,hi = np.zeros(len(c)),np.ones(len(c))
    basis,seen,off,visited,depth = None,0,0,0,0
    probe = None
    while True:
        r = lp.solve(lo,hi,basis)
        assert r.status=="optimal"
        basis=r.basis
        ids=np.flatnonzero((r.x>1e-6)&(r.x<1-1e-6)&(lo<.5))
        if not len(ids) or (A@lo>=1).all():
            break
        visited+=1
        pos=y[ids]
        if pos.any() and not pos.all():
            seen+=1
            if np.any((lo>0)&~y):
                off+=1
                if depth>=12 and probe is None:
                    fixed=set(np.flatnonzero(lo))
                    cond=optimize(A,c,fixed)
                    bad=ids[pos & ~cond[ids]]
                    missed=ids[~pos & cond[ids]]
                    probe=dict(depth=depth,delta=0.)
                    if len(bad) and len(missed):
                        j=int(bad.min())
                        forced=optimize(A,c,fixed|{j})
                        probe.update(marked=j,unmarked=int(missed.min()),
                                     delta=float(c@forced-c@cond))
        j=ids[np.argmax(r.x[ids])]
        if np.random.default_rng(seen+seed*1000+idx).random()<.3 and pos.any():
            j=ids[pos][np.argmax(r.x[ids[pos]])]
        lo[j]=1
        depth+=1
    return dict(seed=seed,idx=idx,seen=seen,off=off,visited=visited,probe=probe)

if __name__=="__main__":
    refs=[json.loads(l) for l in Path("results/v3/easy_mf.jsonl").read_text().splitlines()]
    with ProcessPoolExecutor(3) as pool:
        for row in pool.map(replay,refs):
            print(json.dumps(row),flush=True)
```

</details>

<details>
<summary>C. Paired reanalysis</summary>

```python
import json,numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
for tier in ["easy","medium"]:
    rs=json.loads(Path(f"results/imagined_dive/{tier}_reencode.json").read_text())["records"]
    a = "learn_imag_r2"
    for b in ["learn_enc","lp_k1","learn_root"]:
        d=np.array([100*(r["methods"][a]["gap"]-r["methods"][b]["gap"]) for r in rs])
        ci=np.percentile(np.random.default_rng(0).choice(d,(20000,len(d))).mean(1),[2.5,97.5])
        print(tier,b,len(d),sum(d< -1e-8),sum(abs(d)<=1e-8),sum(d>1e-8),d.mean(),ci,wilcoxon(d).pvalue)
```

</details>
