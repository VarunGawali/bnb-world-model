# Evidence for the two fallback studies

23 December 2026 · CutWorld revision `cdf5f0f` · [Hybrid branching](hybrid-branching-and-selective-inference.md) · [Imagined diving](imagined-diving-and-dynamics-objectives.md)

These are descriptive reanalyses of committed data. No training, solver benchmark, new LP solve or lab job is required. Run each Python block separately from the repository root using the project environment. The first uses NumPy and the standard library. The second imports the repository's instance generator. Only load the trusted, versioned pilot archives with pickle enabled.

## Branching and time

The original [CPU metadata](../../results/v3/easy_mf.meta.json) records a clean `f578e08`. Running `git diff f578e08 cdf5f0f -- configs/benchmark_rows.yaml tools/run_benchmark.py bnb_wm/solver/classical_bnb.py` yields no changes. Read the actual [branch selector](../../bnb_wm/solver/classical_bnb.py#L401-L436) together with the configuration and the log checks below. The counter confirms that the pseudocost code ran. The update and score formulas establish why its ordering can differ from most-fractional. The counter alone does not tell us how many decisions differed.

The first two lines of output give median encoding and model fractions, milliseconds per encoding and branch, milliseconds per LP solve, then all-in milliseconds per classical LP. In these no-cut runs the cut-gate count is a proxy for encoded branch decisions. The next line gives quartiles of initial incumbent gap (%) and count initially optimal. For each [cached set](../../results/sb_eval/), the five fields are loss of MF, highest cost within five, joint v2 within five, oracle within five, then frequency of containing any SB maximizer. Each instance contributes equally. For root-only comparisons the first three columns repeat, followed by win, tie and loss counts against highest cost.

```python
import json
from pathlib import Path
import numpy as np
def read(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines()]
pc = read('results/v3/easy_mf.jsonl')
joint = read('results/v3/easy_joint.jsonl')
assert len(pc) == len(joint) == 30
assert {r['instance_sha'] for r in pc} == {r['instance_sha'] for r in joint}
assert all(r['diagnostics']['pc_evals'] > 0 and r['diagnostics']['sb_evals'] == 0
           and r['status'] == 'optimal' and r['trace'][0][1] == 0 for r in pc)
def timing(r):
    t = r['diagnostics']['timing']
    n = r['diagnostics']['cut_gate_reason']['mode_none']
    assert t['cutbeam'] == t['rollout'] == 0
    return [t['encode']/r['wall_time'], r['model_time']/r['wall_time'],
            1000*t['encode']/n, 1000*t['branch']/n, 1000*r['lp_time']/r['lp_solves']]
print('joint median',np.median([timing(r) for r in joint],axis=0))
print('pc cost per LP ms',np.median([1000*r['wall_time']/r['lp_solves'] for r in pc]))
gap = np.array([(r['trace'][0][2]/r['obj']-1)*100 for r in pc])
print('initial gap and already optimal',np.percentile(gap,[25,50,75]),sum(gap<1e-6))
for folder in (Path('results/sb_eval'),Path('results/sb_eval/replication')):
    for tier in ('easy','medium'):
        records = json.loads((folder/f'{tier}.json').read_text())['instances']
        rows = []
        for rec in records:
            vals = []
            with np.load(folder/rec['cache']) as data:
                assert len(data['x']) == len(rec['nodes'])
                for x,s,node in zip(data['x'],data['sb'],rec['nodes']):
                    js = np.flatnonzero((x>1e-4)&(x<1-1e-4))
                    f = np.abs(x[js]-x[js].round())
                    top = js[np.argsort(-f,kind='stable')[:5]]
                    best = s[js].max()
                    diag = node['diagnostic']
                    assert np.isclose(1-s[top[0]]/best,node['metrics']['MF'][3])
                    vals.append([1-s[top[0]]/best,diag['highest_cost_loss'],
                                 diag['joint/phase4_best']['reranked_loss'],
                                 1-s[top].max()/best,s[top].max()==best])
            rows.append(np.mean(vals,axis=0))
        print(folder,tier,len(rows),np.mean(rows,axis=0))
        roots = [n for r in records for n in r['nodes'] if n['depth'] == 0]
        assert len(roots) == len(records)
        losses = np.array([[n['metrics']['MF'][3], n['diagnostic']['highest_cost_loss'],
                            n['diagnostic']['joint/phase4_best']['reranked_loss']]
                           for n in roots])
        delta = losses[:,2] - losses[:,1]
        print('root means, v2 wins/ties/losses vs cost', losses.mean(0),
              (delta < -1e-8).sum(), (abs(delta) <= 1e-8).sum(), (delta > 1e-8).sum())
```

## One fixing and repair

The [pilot](../../results/sb_collect/) stores the fractional LP vector at variable feature 13 and direction on the incoming edge. Reconstruct the ancestor locks and compare only where both real child vectors exist. Each row gives equal weight to a **parent**, so instances with more such nodes count more. The two directions belong to the same split. Restricting to expanded siblings conditions on survival in the collector. These are exploratory frequencies with no independence assumption.

The first eight sums count lower-bound choice wins, repair-cost ties, best real pair beating parent repair, best stale pair beating parent repair, parent repair beating the recorded cutoff, stale pair beating B, real pair beating B, and real pair beating both B and the best stale repair. The next five means give fractional retained improvement for best real, best stale, lower bound, fix zero, fix one. The last count is wins for fixing zero. The sibling sample had no tied costs.

```python
import numpy as np, json
from tools.run_benchmark import instance, instance_hash
from pathlib import Path

def repair(A, c, x, locks):
    y = (x >= .5).astype(int)
    free = np.ones(len(c), bool)
    for j,b in locks.items():
        y[j] = b
        free[j] = False
    cover = A @ y
    while cover.min() < 1:
        score = A[cover == 0].sum(0) / c
        score[(y == 1) | ~free] = 0
        j = score.argmax()
        assert score[j] > 0
        y[j] = 1
        cover += A[:,j]
    for j in np.argsort(-c, kind='stable'):
        if free[j] and y[j] and np.all(cover > A[:,j]):
            y[j] = 0
            cover -= A[:,j]
    assert (A @ y >= 1).all() and all(y[j] == b for j,b in locks.items())
    return c @ y

for tier,seed,n in [('easy',1000,20),('medium',1100,5)]:
    rows = []
    for k in range(n):
        f = Path('results/sb_collect',tier,f'traj_{tier}_{seed}_{k}.npz')
        with np.load(f,allow_pickle=True) as data:  # trusted pilot files only
            d = dict(data)
        A,b,c = instance(tier,seed,k)
        assert instance_hash(A,b,c) == json.loads(str(d["protocol"]))[4]
        A = A.astype(np.int8)
        ids = {j:i for i,j in enumerate(d['node_ids'])}
        locks = []
        for i,pid in enumerate(d['parent_ids']):
            fix = {}
            if pid != -1:
                p = ids[pid]
                fix.update(locks[p])
                fix[d['branching_vars'][p]] = int(d['branch_dirs'][i] > 0)
            locks.append(fix)
        for p,nid in enumerate(d['node_ids']):
            children = np.flatnonzero(d['parent_ids'] == nid)
            if len(children) != 2: continue
            ids2 = children[np.argsort(d['branch_dirs'][children])]
            assert list(d['branch_dirs'][ids2]) == [-1,1]
            x = d['var_features'][p][:,13]
            stop = repair(A,c,x,locks[p])
            stale = np.array([repair(A,c,x,locks[i]) for i in ids2])
            real = np.array([repair(A,c,d['var_features'][i][:,13],locks[i]) for i in ids2])
            low = d['dual_bounds'][ids2].argmin()
            assert np.ptp(d['dual_bounds'][ids2]) > 1e-8
            inc = d['cutoffs'][p]
            base = min(inc,stop)
            rows.append([real[low] < real[1-low]-1e-7, abs(real[0]-real[1])<=1e-7,
                         real.min() < stop-1e-7, stale.min() < stop-1e-7,
                         stop < inc-1e-7, stale.min() < base-1e-7,
                         real.min() < base-1e-7, real.min() < min(base,stale.min())-1e-7,
                         max(0,1-real.min()/base), max(0,1-stale.min()/base),
                         max(0,1-real[low]/base),max(0,1-real[0]/base),
                         max(0,1-real[1]/base),real[0] < real[1]])
    print(tier,len(rows),np.sum(rows,0),np.mean(rows,0))
```

## Sources and scope

The two reviews cite 23 distinct studies. The branching review covers nine and the diving review covers sixteen. PlanB&B and Khalil et al. appear in both. Primary papers, links to available implementations and SCIP source references are in the review tables. The numbered tables and figures refer to the linked papers. The papers motivate future experiments. All new CutWorld numbers come from the two blocks above or explicitly identified saved comparisons.

This was a targeted review. Google Scholar returned HTTP 403 from this environment. I searched the arXiv index for combinations of learning to branch, hybrid branching, inference cost, SCIP, strong branching, imitation, root nodes, neural diving, primal heuristics, primal integral, world models and combinatorial optimization. I followed references to primary papers and checked publisher proceedings, full texts and source repositories. I prioritized direct Set Cover comparisons, CPU timings, ablations and comparisons to classical methods. Adjacent work on control, planning and deferral supplies hypotheses where direct MILP evidence is missing.

Preprint dates identify the linked versions or first appearance. A preprint link alone does not establish peer review. Code links were checked for accessibility, without executing those projects. The review does not establish novelty, reproduce any external timing, or predict the outcome of the corrected-label retrain.
