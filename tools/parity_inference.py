"""Offline zero-half inference on original Set Cover rows and binary bounds."""

import json
from pathlib import Path
from tools.intervention_screen import (
    np,
    build,
    solve,
    instance,
    instance_hash,
    hs,
    B,
    require,
)


def separate(A, x, rhs0=None):
    """Greedy linear dependencies in order of slack. Return cuts with source counts and a violation upper bound."""
    m, n = A.shape
    rhs0 = np.ones(m, dtype=np.int64) if rhs0 is None else rhs0
    codes = [
        int.from_bytes(row, "little")
        for row in np.packbits(A % 2, axis=1, bitorder="little")
    ]
    codes += [1 << i for i in range(n)] * 2
    cost = np.r_[A @ x - rhs0, x, 1 - x]
    # Original rows, x>=0, -x>=-1. Last two kinds have the same parity vector.
    odd = int.from_bytes(np.packbits(rhs0 % 2, bitorder="little"), "little") | (
        ((1 << n) - 1) << (m + n)
    )
    basis = {}
    pool = {}
    bound = None
    for idx in np.argsort(cost, kind="stable").tolist():
        if cost[idx] >= 1:
            break
        v, mask = codes[idx], 1 << idx
        while v:
            k = v.bit_length() - 1
            if k not in basis:
                basis[k] = v, mask
                break
            row, combo = basis[k]
            v ^= row
            mask ^= combo
        if v or (mask & odd).bit_count() % 2 == 0:
            continue
        if bound is None:
            bound = (1 - cost[idx] - np.minimum(cost, 0).sum()) / 2
        bits = np.unpackbits(
            np.frombuffer(
                mask.to_bytes((len(cost) + 7) // 8, "little"), dtype=np.uint8
            ),
            bitorder="little",
        )[: len(cost)].astype(np.int64)
        u, lo, hi = np.split(bits, [m, m + n])
        a = A[u.astype(bool)].sum(axis=0, dtype=np.int64) + lo - hi
        rhs = int(u @ rhs0 - hi.sum())
        assert (a % 2 == 0).all() and rhs % 2
        w, h = a // 2, (rhs + 1) // 2
        viol = h - w @ x
        assert abs(viol - (1 - cost @ bits) / 2) < 1e-7
        if viol > 1e-6:
            pool[w.tobytes(), h] = (w, h, float(viol), int(u.sum()))
    return list(pool.values()), float(
        bound if bound is not None else -np.minimum(cost, 0).sum() / 2
    )


def add(h, parent, cuts):
    for w, rhs, *_ in cuts:
        I = np.flatnonzero(w)
        require(h.addRow(rhs, hs.kHighsInf, len(I), I, w[I].astype(float)))
    ext = hs.HighsBasis()
    ext.col_status = parent.col_status
    ext.row_status = parent.row_status + [B] * len(cuts)
    return solve(h, ext)


def run(tier, seed, ref):
    A, b, c = instance(tier, seed, 0)
    h = build(A, c)
    root, _ = solve(h)
    v = h.getObjectiveValue()
    assert abs(ref["L0"] - v) < 1e-6
    Ai = A.astype(np.int64)
    x = np.asarray(h.getSolution().col_value)
    pool, bound = separate(Ai, x)
    assert pool and max(p[2] for p in pool) <= bound + 1e-6
    pool.sort(key=lambda t: -t[2])
    out = dict(
        tier=tier,
        seed=seed,
        hash=instance_hash(A, b, c),
        count=len(pool),
        upper=bound,
        best=pool[0][2],
        rows=pool[0][3],
        nnz=int(np.count_nonzero(pool[0][0])),
        mip=ref["tracks"]["r1_2"][0]["best_viol"],
    )
    for key, cuts in [("best", pool[:1]), ("top10", pool[:10]), ("all", pool)]:
        tmp = build(A, c)
        _, bill = add(tmp, root, cuts)
        lift = tmp.getObjectiveValue() - v
        assert -1e-6 <= lift <= ref["U"] - v + 1e-6
        out[key + "_gap"] = 100 * lift / (ref["U"] - v)
        out[key + "_iters"] = bill[0]
    # Full-pool dual support gives hindsight labels. Verify it by re-solving.
    dual = np.array(tmp.getSolution().row_dual[len(A) :])
    important = np.flatnonzero(dual > 1e-9)
    support = [pool[i] for i in important]
    out["support"] = len(support)
    out["support_in_top10"] = int((important < 10).sum())
    reduced = build(A, c)
    add(reduced, root, support)
    assert abs(reduced.getObjectiveValue() - tmp.getObjectiveValue()) < 1e-6
    from bnb_wm.solver.zerohalf import separate_heuristic

    for rank in [1, 2]:
        active = []
        rounds = []
        x = np.array(h.getSolution().col_value)
        for rd in range(5):
            mat = (
                np.vstack([Ai] + [t[0] for t in active]) if rank == 2 and active else Ai
            )
            rhs = np.array([1] * len(A) + ([t[1] for t in active] if rank == 2 else []))
            assert np.abs(mat).max() < 10**9 and abs(rhs).max() < 10**9
            new, _ = separate(mat, x, rhs)
            new += [
                (w.astype(np.int64), int(beta), vi, len(rows))
                for w, beta, rows, vi in separate_heuristic(A, x, max_cuts=20)
            ]
            if not new:
                break
            combined = active + new
            tmp = build(A, c)
            _, work = add(tmp, root, combined)
            val = tmp.getObjectiveValue()
            x = np.array(tmp.getSolution().col_value)
            dual = np.array(tmp.getSolution().row_dual[len(A) :])
            active = [combined[i] for i in np.flatnonzero(dual > 1e-9)]
            assert val <= ref["U"] + 1e-6 and val >= v - 1e-6
            rounds.append(
                dict(
                    gap=100 * (val - v) / (ref["U"] - v),
                    n=len(combined),
                    active=len(active),
                    iters=work[0],
                )
            )
        reduced = build(A, c)
        add(reduced, root, active)
        assert abs(reduced.getObjectiveValue() - val) < 1e-6
        out["original" if rank == 1 else "recursive"] = rounds
    return out


if __name__ == "__main__":
    for rec in sorted(
        map(
            json.loads,
            Path("results/interventions/cg_headroom.jsonl").read_text().splitlines(),
        ),
        key=lambda r: (r["tier"], r["seed"]),
    ):
        print(json.dumps(run(rec["tier"], rec["seed"], rec)), flush=True)
