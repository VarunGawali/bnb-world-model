"""DP kernel check after real LP solves. No solver performance claims."""

import argparse
import json
from types import SimpleNamespace
from time import perf_counter

from tools.intervention_screen import (
    build,
    solve,
    instance,
    require,
    runtime_info,
    check,
)
import numpy as np
from tools import dp_policy as dp


def fixture(rng):
    """Match the deployed shapes without requiring local checkpoints."""
    sd = {}
    for key, h, w in [
        ("rt.0", 32, 7),
        ("ct.0", 32, 7),
        ("body.0", 108, 455),
        ("body.2", 108, 108),
        ("head", 2, 108),
    ]:
        sd[key + ".weight"] = rng.normal(size=(h, w)) / np.sqrt(w)
        sd[key + ".bias"] = rng.normal(size=h) * 0.02
    nz = {}
    for prefix, scale in [
        ("rb", [0.1, 0.3, 60]),
        ("rc", [1.0, 5.0, 0.3]),
        ("co", [5.0, 1.0, 4.0, 1.0, 1.0, 5.0]),
    ]:
        nz[prefix + "m"] = np.array(scale) * 0.2
        nz[prefix + "s"] = np.array(scale)
    nz.update(mu=np.zeros(295), sd=np.r_[np.ones(277), np.full(18, 100.0)])
    fz = json.loads(dp.FROZEN.read_text())
    return dict(sd=sd, nz=nz, use=fz["use"], tau=fz["tau"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="medium")
    ap.add_argument("--seed", type=int, default=1600)
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--frozen", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(42)
    P = dp.load() if args.frozen else fixture(rng)
    A, b, c = instance(args.tier, args.seed, 0)
    h = build(A, c)
    root, _ = solve(h)
    info = runtime_info(h)
    if check(info):
        raise RuntimeError(info)
    x = np.asarray(h.getSolution().col_value)
    F = np.flatnonzero((x > 1e-6) & (x < 1 - 1e-6))
    times = {"reference": [], "native": []}
    caches = {}
    init = {}
    for key in times:
        t = perf_counter()
        caches[key] = dp._cache(A, b, c, P, key)
        init[key] = round((perf_counter() - t) * 1000, 3)
    errors = []
    choices = []
    for i in range(args.pairs + 2):
        j = int(F[(i // 2) % len(F)])
        side = i % 2
        require(h.changeColBounds(j, side, side))
        node = SimpleNamespace(var_lb=np.zeros_like(x), var_ub=np.ones_like(x))
        node.var_lb[j] = node.var_ub[j] = side
        X = rng.normal(size=(3, 277))
        outputs = {}
        # Repeat the same child solve before each method to avoid warm-cache bias.
        for key in list(times)[:: 1 if i % 4 in (0, 3) else -1]:
            solve(h, root)
            s = h.getSolution()
            sol = dict(
                x=np.asarray(s.col_value),
                y=np.asarray(s.row_dual),
                rc=np.asarray(s.col_dual),
                slack=np.asarray(s.row_value),
            )
            top = np.argsort(abs(sol["x"] - 0.5))[:3]
            t = perf_counter()
            g = dp._predict(caches[key], c, P, sol, node, top, X, key, {})
            choice = dp._choice(P, g)
            elapsed = 1000 * (perf_counter() - t)
            if i >= 2:
                times[key].append(elapsed)
            outputs[key] = (g, choice)
        require(h.changeColBounds(j, 0, 1))
        a, d = outputs["reference"], outputs["native"]
        np.testing.assert_allclose(a[0], d[0], atol=1e-10, rtol=1e-9, equal_nan=False)
        if a[1] != d[1]:
            raise ArithmeticError("choice mismatch")
        errors.append(float(np.max(abs(a[0] - d[0]))))
        choices.append(a[1])
    print(
        json.dumps(
            dict(
                config=vars(args),
                threads=info,
                cache_ms=init,
                ms_mean_median_p90={
                    key: [np.mean(v), *np.percentile(v, [50, 90])]
                    for key, v in times.items()
                },
                max_error=max(errors),
                choices_including_warmup=np.bincount(choices, minlength=3).tolist(),
            )
        )
    )


if __name__ == "__main__":
    main()
