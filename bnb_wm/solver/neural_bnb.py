"""
neural_bnb.py — Neural branch-and-cut solver, gate-by-gate.

One code path, every component behind a flag on SolverConfig, so the ablation
ladder is a config sweep rather than a set of forked solvers.

Node pipeline
-------------
    pop node
      Gate 1  bound pruning          node.lb >= global_ub          -> prune
      Gate 2  ORS                    low significance              -> skip   [UNSAFE]
    LP solve (persistent HiGHS, warm-started from the parent basis)
      Gate 3  infeasible / dominated                               -> prune
      Gate 4  integral solution      -> record incumbent           -> prune
      Gate 5  primal heuristic       every N nodes + root          -> tighten UB
    GNN encode -> z, h_vars
      Gate 6  neural pruning         near-UB + bad predictions     -> prune  [UNSAFE]
    policy_scores (+ optional Katz blend) -> top-K candidates
      Gate 7  cut gate (7 sub-checks)
        NO  -> rollout over top-K -> branch variable
        YES -> Gomory cuts -> cut embeddings from h_vars
                 Phase A: latent cut beam (cut_rounds x cut_beam, d=0)
                 Phase B: rollout from the best cut state
               commit cuts -> re-solve LP -> re-encode -> branch
    score children, push

Design notes that differ from the earlier prototype
---------------------------------------------------
1. LAZY CHILD LPs. Children are pushed without solving; LP is solved once on
   pop. Children inherit the parent's LP bound as their priority.

2. ONE PERSISTENT HiGHS MODEL per instance. Built once; only changed bounds
   are pushed per node.

3. GLOBAL CUT POOL. Root Gomory cuts are globally valid; no per-node
   inherited_cuts bookkeeping.

4. CACHED GRAPH STRUCTURE. edge_index / edge_attr rebuilt only on cut commit.

5. SHARED FEATURES. Node features from bnb_wm.features.var_features —
   the same function the collector used.

Exactness: with exact=True (default) Gates 2 and 6 are off and every prune
is bound-justified.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from bnb_wm.features import edge_arrays
from bnb_wm.solver.config import SolverConfig
from bnb_wm.solver.lp_backend import (
    LPBackend, CutRecord, final_status, incumbent_check, open_lb,
    SearchTrace,
)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

# Alias so existing internal code (e.g. _cut_pool) still works unchanged.
CutData = CutRecord


@dataclass(order=False)
class Node:
    lb: float
    depth: int
    var_lb: np.ndarray
    var_ub: np.ndarray
    node_id: int
    parent_id: Optional[int] = None
    priority: float = 0.0
    past_tokens: Optional[torch.Tensor] = None
    warm_basis: Optional[tuple] = None
    # branching that created this node (for pseudocost updates)
    branch_var: Optional[int] = None
    branch_dir: float = 0.0
    branch_frac: float = 0.0
    parent_lb: Optional[float] = None

    def __lt__(self, other):
        return self.priority > other.priority


@dataclass
class SolveResult:
    status: str
    objective: float
    solution: Optional[np.ndarray]
    n_nodes: int
    solve_time: float
    optimality_gap: float
    lp_solves: int = 0
    lp_time: float = 0.0
    model_time: float = 0.0
    cuts_added: int = 0
    is_exact: bool = True
    diagnostics: dict = field(default_factory=dict)


class _LP:
    __slots__ = ("feasible", "obj", "x", "sol", "basis", "status")

    def __init__(self, feasible, obj=None, x=None, sol=None, basis=None,
                 status="optimal"):
        self.feasible = feasible
        self.obj = obj
        self.x = x
        self.sol = sol
        self.basis = basis
        self.status = status


# ---------------------------------------------------------------------------
# Katz centrality
# ---------------------------------------------------------------------------

def katz_frac_scores(A: np.ndarray, x_lp: np.ndarray,
                     alpha: float = 0.1, iters: int = 3) -> np.ndarray:
    """Fractionality-weighted Katz-style centrality.

    s <- frac + alpha * A^T (A s), repeated `iters` times.
    A variable scores highly when it is fractional AND shares constraints
    with other fractional variables.
    """
    frac = np.abs(x_lp - np.round(np.clip(x_lp, 0.0, 1.0))).astype(np.float64)
    s = frac.copy()
    for _ in range(max(0, int(iters))):
        s = frac + alpha * (A.T @ (A @ s))
    return s


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

class NeuralBnBSolver:

    def __init__(self, model, device, config: SolverConfig | None = None):
        self.model = model
        self.device = device
        self.cfg = config or SolverConfig()

        # Keep the dynamics token history inside the trained position range.
        dyn = getattr(model, "dynamics", None)
        if dyn is not None:
            dyn.history_window = self.cfg.dyn_history_window

        try:
            import highspy
            self._highs = highspy
        except ImportError as exc:
            raise RuntimeError(
                "highspy is required by NeuralBnBSolver."
            ) from exc

        self._cut_head_untrained = (
            self.cfg.cut_mode == "latent"
            and not bool(getattr(model, "cut_head_trained", torch.tensor(False)))
        )

    # ==================================================================
    # Public
    # ==================================================================

    def solve(self, A: np.ndarray, b: np.ndarray, c: np.ndarray) -> SolveResult:
        cfg = self.cfg
        t0 = time.perf_counter()

        self._t0 = t0
        A = np.ascontiguousarray(A, dtype=np.float64)
        b = np.ascontiguousarray(b, dtype=np.float64)
        c = np.ascontiguousarray(c, dtype=np.float64)
        self._A, self._b, self._c = A, b, c
        self._m0, self._n = A.shape

        if cfg.branch_mode == "hybrid" and (cfg.node_selection != "bound"
                                            or cfg.cut_mode != "none"):
            raise ValueError("branch_mode='hybrid' needs node_selection='bound' and cut_mode='none'")
        self._reset_instance_state()
        self._lp_init()  # creates self._lp

        root_lb = np.zeros(self._n)
        root_ub = np.ones(self._n)

        lp = self._lp_solve(root_lb, root_ub, warm_basis=None)
        if not lp.feasible:
            status = "infeasible" if lp.status == "infeasible" else "lp_error"
            return self._result(status, np.inf, None, 0, t0, np.inf)

        global_ub, best_sol = np.inf, None
        status = "infeasible"

        if cfg.primal_heuristic:
            obj, sol = self._primal_heuristic(lp.x)
            if sol is not None and obj < global_ub:
                global_ub, best_sol, status = obj, sol, "feasible"
                self._diag["primal_heur_hits"] += 1

        if self._is_integral(lp.x):
            obj = float(c @ np.round(lp.x))
            if obj < global_ub:
                global_ub, best_sol, status = obj, np.round(lp.x), "feasible"
            return self._result("optimal", global_ub, best_sol, 1, t0, 0.0)

        root = Node(lb=lp.obj, depth=0, var_lb=root_lb, var_ub=root_ub,
                    node_id=0, priority=-lp.obj, warm_basis=lp.basis)
        heap: list[Node] = [root]
        self._pending_root_lp = lp

        n_nodes = 0
        next_id = 1
        unresolved: list[Node] = []
        trace = SearchTrace(t0, cfg.trace_every)

        if cfg.root_dive != "none":
            trace.maybe(n_nodes, global_ub, heap, unresolved, force=True)
            obj, sol = self._root_dive()
            if sol is not None and obj < global_ub - 1e-9:
                global_ub, best_sol, status = obj, sol, "feasible"
                self._diag["root_dive_improved"] = True
            trace.maybe(n_nodes, global_ub, heap, unresolved, force=True)

        while heap:
            if time.perf_counter() - t0 > cfg.time_limit:
                self._diag["timeout"] = True
                break
            if n_nodes >= cfg.node_limit:
                self._diag["node_limit_hit"] = True
                break
            trace.maybe(n_nodes, global_ub, heap, unresolved)

            node = heapq.heappop(heap)

            # Gate 1: bound pruning
            if node.lb >= global_ub - 1e-6:
                self._diag["g1_bound_prune"] += 1
                continue

            # Gate 2: node significance (UNSAFE)
            if cfg.node_significance_prune and self._gate_node_significance(
                    node, global_ub):
                self._diag["g2_node_sig_skip"] += 1
                continue

            # LP solve
            if self._pending_root_lp is not None:
                lp = self._pending_root_lp
                self._pending_root_lp = None
            else:
                remaining = cfg.time_limit - (time.perf_counter() - t0)
                lp = self._lp_solve(node.var_lb, node.var_ub, node.warm_basis,
                                    time_limit=max(remaining, 1.0))
            n_nodes += 1

            # Gate 3: infeasible / dominated. Only a certified-infeasible LP
            # prunes; a time limit or solver failure must not drop the node.
            if not lp.feasible:
                if lp.status == "infeasible":
                    self._pc_observe(node, None)
                    self._diag["g3_infeasible"] += 1
                    continue
                if lp.status == "time_limit":
                    heapq.heappush(heap, node)
                    self._diag["timeout"] = True
                    break
                unresolved.append(node)
                self._diag["lp_unresolved"] += 1
                continue
            self._pc_observe(node, lp.obj)
            if lp.obj >= global_ub - 1e-6:
                self._diag["g3_dominated"] += 1
                continue
            node.lb = lp.obj

            # Gate 4: integral
            if self._is_integral(lp.x):
                obj = float(c @ np.round(lp.x))
                if obj < global_ub:
                    global_ub, best_sol, status = obj, np.round(lp.x), "feasible"
                self._diag["g4_integral"] += 1
                continue

            # Gate 4b: periodic node dive (time-share capped)
            if (cfg.dive_every > 0 and cfg.root_dive != "none"
                    and n_nodes % cfg.dive_every == 0
                    and self._diag.get("node_dive_time", 0.0)
                    < cfg.dive_time_frac * (time.perf_counter() - t0)):
                obj, sol = self._node_dive(node.var_lb, node.var_ub)
                if sol is not None and obj < global_ub - 1e-9:
                    global_ub, best_sol, status = obj, sol, "feasible"
                    self._diag["node_dive_hits"] = self._diag.get("node_dive_hits", 0) + 1
                    trace.maybe(n_nodes, global_ub, heap, unresolved, force=True)
                # the dive moved the shared LP; re-solve this node so lp/basis stay valid
                lp = self._lp_solve(node.var_lb, node.var_ub, lp.basis)
                if not lp.feasible:
                    continue

            # Gate 5: periodic primal heuristic
            if (cfg.primal_heuristic
                    and n_nodes % max(1, cfg.primal_heuristic_every) == 0):
                obj, sol = self._primal_heuristic(lp.x)
                if sol is not None and obj < global_ub:
                    global_ub, best_sol, status = obj, sol, "feasible"
                    self._diag["primal_heur_hits"] += 1

            frac_idx = np.where((lp.x > 1e-4) & (lp.x < 1 - 1e-4))[0]
            if len(frac_idx) == 0:
                continue

            if cfg.branch_mode == "hybrid" and node.depth > cfg.neural_max_depth:
                # Below the neural depth: PC-0 pseudocost branching, no encoder.
                t_br = time.perf_counter()
                sc = self._pc.scores(frac_idx, lp.x)
                branch_var = int(frac_idx[int(np.argmax(sc))])
                self._diag["hybrid_pc_time"] += time.perf_counter() - t_br
                self._diag["hybrid_pc_nodes"] += 1
                next_id = self._push_children(heap, node, branch_var, lp, global_ub,
                                              None, None, {1.0: None, -1.0: None}, next_id)
                continue

            # encode
            if cfg.branch_mode == "hybrid":
                counts = self._diag["policy_calls_by_depth"]
                counts[node.depth] = counts.get(node.depth, 0) + 1
            t_enc = time.perf_counter()
            h_vars, z = self._encode(lp.sol, node.var_lb, node.var_ub)
            self._timing["encode"] += time.perf_counter() - t_enc
            n_frac = int(len(frac_idx))

            # Gate 6: neural prune (UNSAFE)
            if cfg.neural_prune and self._gate_neural_prune(
                    z, h_vars, lp.obj, global_ub):
                self._diag["g6_neural_prune"] += 1
                continue

            leaf_prob = self._leaf_prob(z, node.depth, n_frac)

            # Gate 7: cut gate
            fire_cuts, reason = self._cut_gate(
                z, h_vars, node, leaf_prob, n_frac, lp, global_ub)
            self._diag["cut_gate_reason"][reason] = (
                self._diag["cut_gate_reason"].get(reason, 0) + 1)

            if fire_cuts:
                lp, h_vars, z, frac_idx, committed = self._do_cuts(
                    lp, h_vars, z, node, frac_idx)
                if lp is None:
                    continue
                if committed and self._is_integral(lp.x):
                    obj = float(c @ np.round(lp.x))
                    if obj < global_ub:
                        global_ub, best_sol, status = obj, np.round(lp.x), "feasible"
                    continue
                if len(frac_idx) == 0:
                    continue
                node.lb = max(node.lb, lp.obj)

            # dynamics-as-pseudocost: calibrate once at root
            if (self.cfg.branch_mode == "dyn_pseudo"
                    and not self._dyn_calib_done
                    and node.depth == 0):
                self._dyn_pseudo_calibrate(h_vars, z, lp.x, frac_idx, node, lp)

            # branch variable
            t_br = time.perf_counter()
            branch_var, child_tokens = self._select_branch_var(
                h_vars, z, lp.x, frac_idx, node, leaf_prob)
            self._timing["branch"] += time.perf_counter() - t_br
            if cfg.branch_mode == "hybrid" and cfg.shallow_rerank != "none":
                branch_var = self._shallow_rerank(node, lp, frac_idx, global_ub, branch_var)

            # children (lazy LPs)
            next_id = self._push_children(heap, node, branch_var, lp, global_ub,
                                          z, h_vars, child_tokens, next_id)

        trace.maybe(n_nodes, global_ub, heap, unresolved, force=True)
        self._diag["trace"] = trace.points
        status, gap = final_status(
            heap, unresolved, best_sol, global_ub, self._diag, cfg.gap_tolerance)
        self._diag["global_lb"] = open_lb(heap, unresolved, global_ub)
        self._diag["lp_iters_total"] = int(getattr(self._lp, "lp_iters", 0))
        self._diag["lp_count_total"] = int(self._lp.lp_count)

        return self._result(
            status,
            global_ub if best_sol is not None else np.inf,
            best_sol, n_nodes, t0, gap,
        )

    # ==================================================================
    # Instance state
    # ==================================================================

    def _reset_instance_state(self):
        from bnb_wm.solver.classical_bnb import _Pseudocosts
        self._cut_rng = np.random.default_rng(self.cfg.cut_random_seed)
        self._pc = _Pseudocosts(self._n) if self.cfg.branch_mode == "hybrid" else None
        self._lp: Optional[LPBackend] = None
        self._gomory_pool: Optional[list[CutData]] = None
        self._struct_cache = None
        self._pending_root_lp = None
        self._last_cut_gain = float("inf")
        # dynamics-as-pseudocost calibration (set once at root)
        self._dyn_calib_scale: float = 1.0
        self._dyn_calib_bias: float = 0.0
        self._dyn_calib_done: bool = False
        self._timing = {"encode": 0.0, "branch": 0.0, "rollout": 0.0,
                        "cutbeam": 0.0, "lp": 0.0}
        self._diag = {
            "g1_bound_prune": 0, "g2_node_sig_skip": 0, "g3_infeasible": 0,
            "g3_dominated": 0, "g4_integral": 0, "g6_neural_prune": 0,
            "primal_heur_hits": 0, "cuts_committed": 0, "cut_rounds_run": 0,
            "cut_gate_reason": {}, "leaf_gate_skips": 0,
            "confident_skips": 0, "timeout": False, "node_limit_hit": False,
            "lp_unresolved": 0, "cut_resolve_fallbacks": 0,
            "cut_stats": {"rounds": 0, "pool_size": 0, "violated_seen": 0,
                          "committed": 0, "violation_sum": 0.0,
                          "efficacy_sum": 0.0, "bound_gain_sum": 0.0,
                          "resolve_time": 0.0, "resolve_lps": 0},
            "cut_head_untrained": self._cut_head_untrained,
            "ors_nodes": 0, "ors_cands_seen": 0, "ors_cands_survived": 0,
            "ors_single_survivor": 0, "ors_choice_changed": 0,
        }

        if self._pc is not None:
            self._diag.update(hybrid_pc_time=0.0, hybrid_pc_nodes=0, policy_calls_by_depth={})

    def _result(self, status, obj, sol, n_nodes, t0, gap) -> SolveResult:
        lp = self._lp
        return SolveResult(
            status=status, objective=obj, solution=sol, n_nodes=n_nodes,
            solve_time=time.perf_counter() - t0, optimality_gap=gap,
            lp_solves=lp.lp_count if lp else 0,
            lp_time=lp.lp_time if lp else 0.0,
            model_time=sum(v for k, v in self._timing.items() if k != "lp"),
            cuts_added=len(lp.committed_cuts) if lp else 0,
            is_exact=self.cfg.is_exact,
            diagnostics={**self._diag, "timing": dict(self._timing),
                         "config": self.cfg.to_dict(),
                         "lp_status_counts": dict(lp.status_counts) if lp else {},
                         "lp_cold_retries": lp.cold_retries if lp else 0,
                         **incumbent_check(self._A, self._b, sol)},
        )

    # ==================================================================
    # LP layer  (delegated to LPBackend)
    # ==================================================================

    def _lp_init(self):
        self._lp = LPBackend(self._highs, self._A, self._b, self._c)
        self._spec_backend = None
        self._rerank_rng = None

    def _lp_solve(self, vlb, vub, warm_basis, time_limit: float = 1e30) -> _LP:
        res = self._lp.solve(vlb, vub, warm_basis, time_limit=time_limit)
        self._timing["lp"] = self._lp.lp_time
        if not res.feasible:
            return _LP(False, status=res.status)
        return _LP(True, obj=res.obj, x=res.x, sol=res.sol, basis=res.basis)

    def _lp_commit_cuts(self, cuts: list[CutData]):
        self._lp.commit_cuts(cuts)
        self._diag["cuts_committed"] = len(self._lp.committed_cuts)

    # ==================================================================
    # Encoding
    # ==================================================================

    def _structure(self):
        sv = self._lp.struct_version
        if self._struct_cache is not None and self._struct_cache[0] == sv:
            return self._struct_cache[1]

        A, b = self._lp.augmented_A_b()
        m, n = A.shape
        ei, ev = edge_arrays(A)

        rhs_src = b[ei[0]].astype(np.float32)
        edge_attr_np = np.stack(
            [ev, ev / (np.abs(rhs_src) + 1e-8), np.sign(ev)], axis=1
        ).astype(np.float32)

        con_to_var = np.vstack([ei[0] + n, ei[1]])
        var_to_con = np.vstack([ei[1], ei[0] + n])
        edge_index_np = np.hstack([con_to_var, var_to_con]).astype(np.int64)
        edge_attr_np = np.concatenate([edge_attr_np, edge_attr_np], axis=0)

        dev = self.device
        n_rows_per_var = (A != 0).sum(axis=0).astype(np.float32)
        n_rows_f = max(m, 1)

        # Cache constant parts of var_features / con_features (computed once per
        # structure version instead of every node).
        A_bin = (A != 0).astype(np.float32)          # for n_tight matmul
        obj_max = max(float(np.abs(self._c).max()), 1e-8)
        const_vf = np.zeros((n, 19), dtype=np.float32)
        const_vf[:, 0] = (self._c / obj_max).astype(np.float32)
        const_vf[:, 1] = 1.0          # has_lb
        const_vf[:, 2] = 1.0          # has_ub
        const_vf[:, 8] = n_rows_per_var / n_rows_f
        const_vf[:, 18] = 1.0         # ub

        obj_norm = self._c / (np.linalg.norm(self._c) + 1e-8)
        row_norms = np.linalg.norm(A, axis=1) + 1e-8
        obj_cos = ((A @ obj_norm) / row_norms).astype(np.float32)
        n_vars_norm = (A_bin.sum(axis=1) / max(n, 1)).astype(np.float32)
        const_cf = np.zeros((m, 5), dtype=np.float32)
        const_cf[:, 0] = obj_cos
        const_cf[:, 1] = b.astype(np.float32)
        const_cf[:, 4] = n_vars_norm

        struct = dict(
            edge_index=torch.as_tensor(edge_index_np, dtype=torch.long, device=dev),
            edge_attr=torch.as_tensor(edge_attr_np, dtype=torch.float32, device=dev),
            node_type=torch.cat([
                torch.zeros(n, dtype=torch.long, device=dev),
                torch.ones(m, dtype=torch.long, device=dev)]),
            batch=torch.zeros(n + m, dtype=torch.long, device=dev),
            n=n, m=m,
            n_rows_per_var=n_rows_per_var,
            A=A, b=b,
            A_bin=A_bin, const_vf=const_vf, const_cf=const_cf, n_rows_f=n_rows_f,
        )
        self._struct_cache = (sv, struct)
        return struct

    def _encode(self, sol, vlb, vub):
        st = self._structure()
        b, n, m = st["b"], st["n"], st["m"]

        # Compute only dynamic feature columns; constant cols come from cache.
        x_sol = np.asarray(sol["x"], dtype=np.float64)
        rc = np.asarray(sol["rc"], dtype=np.float64)
        rc_max = max(float(np.abs(rc).max()), 1e-8)
        lp_obj = float(sol["obj"])
        sol_frac = np.abs(x_sol - np.round(np.clip(x_sol, 0.0, 1.0)))
        slack = np.asarray(sol["slack"], dtype=np.float64) - b
        tight = (np.abs(slack) < 1e-4).astype(np.float32)
        n_tight_per_var = tight @ st["A_bin"]   # [n] float32

        vf = st["const_vf"].copy()
        vf[:, 3] = np.asarray(sol["at_lb"], dtype=np.float32)
        vf[:, 4] = np.asarray(sol["at_ub"], dtype=np.float32)
        vf[:, 5] = np.asarray(sol["basis_status"], dtype=np.float32)
        vf[:, 6] = (rc / rc_max).astype(np.float32)
        vf[:, 13] = x_sol.astype(np.float32)
        vf[:, 14] = sol_frac.astype(np.float32)
        vf[:, 15] = lp_obj / (abs(lp_obj) + 1e-8)
        vf[:, 16] = n_tight_per_var / st["n_rows_f"]
        # Local bounds (which variables are fixed at this node) for models
        # trained with them; older checkpoints keep the constant 0/1 columns.
        if float(getattr(self.model.encoder, "bound_features", 0.0)) > 0.5:
            vf[:, 17] = np.asarray(vlb, dtype=np.float32)
            vf[:, 18] = np.asarray(vub, dtype=np.float32)

        y = np.asarray(sol["y"], dtype=np.float64)
        y_max = max(float(np.abs(y).max()), 1e-8)
        cf = st["const_cf"].copy()
        cf[:, 2] = tight
        cf[:, 3] = (y / y_max).astype(np.float32)

        x_np = np.zeros((n + m, 19), dtype=np.float32)
        x_np[:n] = vf
        x_np[n:, :5] = cf
        x = torch.as_tensor(x_np, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            h_vars, z = self.model.encoder(
                x, st["edge_index"], st["node_type"], st["batch"],
                edge_attr=st["edge_attr"],
            )
        return h_vars, z

    # ==================================================================
    # Gates
    # ==================================================================

    def _gate_node_significance(self, node: Node, global_ub: float) -> bool:
        cfg = self.cfg
        score = float(cfg.significance_fn(self, node, {"global_ub": global_ub}))
        if score >= cfg.ors_sig_thresh:
            return False
        return np.random.random() >= cfg.ors_p_explore

    def _root_dive(self):
        """Run the configured root dive(s); return the best independently
        verified cover (obj, x) or (inf, None)."""
        from bnb_wm.solver import dive as D
        cfg = self.cfg
        A, b, c = self._A, self._b, self._c
        deadline = self._t0 + cfg.time_limit
        t = time.perf_counter()
        covers = []
        if cfg.root_dive == "lp4":
            rng = np.random.default_rng(0)
            covers = [D.lp_dive(self, None, deadline)] + \
                     [D.lp_dive(self, rng, deadline) for _ in range(3)]
        elif cfg.root_dive == "learned":
            if getattr(self, "_dive_head", None) is None:
                head = D.DiveHead(self.model.encoder.hidden_dim if hasattr(self.model.encoder, "hidden_dim") else 128)
                head.load_state_dict(torch.load(cfg.dive_head, map_location=self.device))
                self._dive_head = head.to(self.device).eval()
            covers = [D.learned_dive(self, self._dive_head, cfg.dive_refresh, deadline)]
        else:
            raise ValueError(f"unknown root_dive {cfg.root_dive!r}")
        best_obj, best_x, costs, rejected = np.inf, None, [], 0
        for x in covers:
            if not D.is_cover(A, b, x):           # independent check
                rejected += 1
                continue
            obj = float(c @ x)
            costs.append(obj)
            if obj < best_obj:
                best_obj, best_x = obj, x
        self._diag.update(root_dive_time=time.perf_counter() - t, root_dive_costs=costs,
                          root_dive_rejected=rejected)
        return best_obj, best_x

    def _node_dive(self, lo, hi):
        from bnb_wm.solver import dive as D
        cfg = self.cfg
        t = time.perf_counter()
        deadline = self._t0 + cfg.time_limit
        if cfg.root_dive == "learned":
            x = D.learned_dive(self, self._dive_head, cfg.dive_refresh, deadline, lo, hi)
        else:
            if getattr(self, "_dive_rng", None) is None:
                self._dive_rng = np.random.default_rng(1)
            x = D.lp_dive(self, self._dive_rng, deadline, lo, hi)
        dt = time.perf_counter() - t
        self._diag["node_dive_time"] = self._diag.get("node_dive_time", 0.0) + dt
        self._diag["node_dives"] = self._diag.get("node_dives", 0) + 1
        if not D.is_cover(self._A, self._b, x):     # independent check
            self._diag["node_dive_rejected"] = self._diag.get("node_dive_rejected", 0) + (x is not None)
            return np.inf, None
        return float(self._c @ x), x

    # ------------------------------------------------------------------
    # Track B pilot: shallow reranking of the policy's top-k
    # ------------------------------------------------------------------
    def _spec_lp(self, vlb, vub, basis):
        """Speculative LP: counted apart, never touches incumbents/pseudocosts,
        and limited to the solver's remaining time. Returns (result, state)
        with state "ok" | "infeasible" (certified) | "unresolved"."""
        # A separate HiGHS instance: probes must not change the internal state
        # of the main LP (HiGHS keeps state between runs, so extra solves can
        # move later node LPs to different optimal vertices).
        lpb = getattr(self, "_spec_backend", None)
        if lpb is None:
            lpb = self._spec_backend = LPBackend(self._highs, self._A, self._b, self._c)
        remaining = self._t0 + self.cfg.time_limit - time.perf_counter()
        d = self._diag
        if remaining <= 0:
            d["spec_unresolved"] = d.get("spec_unresolved", 0) + 1
            return None, "unresolved"
        c0, i0 = lpb.lp_count, getattr(lpb, "lp_iters", 0)
        t0 = time.perf_counter()
        try:
            lpb._model.clearSolver()      # each probe depends only on (bounds, warm basis)
        except Exception:
            pass
        res = lpb.solve(vlb, vub, basis, time_limit=remaining)
        r = (_LP(True, obj=res.obj, x=res.x, sol=res.sol, basis=res.basis) if res.feasible
             else _LP(False, status=res.status))
        d["spec_lp"] = d.get("spec_lp", 0) + (lpb.lp_count - c0)
        d["spec_iters"] = d.get("spec_iters", 0) + (getattr(lpb, "lp_iters", 0) - i0)
        d["spec_time"] = d.get("spec_time", 0.0) + time.perf_counter() - t0
        if r.feasible:
            return r, "ok"
        if r.status == "infeasible":
            return r, "infeasible"
        d["spec_unresolved"] = d.get("spec_unresolved", 0) + 1
        return r, "unresolved"

    def _shallow_rerank(self, node, lp, frac_idx, global_ub, default_var):
        """Rerank the policy's top-k at a hybrid node.

        sb            product of the two child LP gains (strong branching)
        sbmin         one-step minimum frontier: min over children of the child
                      bound (closed child = incumbent U); tie-break SB product
        tableau       product of one-row tableau gain estimates (no LP solves)
        twostep       min over children of the min over the two grandchildren
                      after branching the child on its most fractional variable
        twostep_lds   twostep + one discrepancy: the weaker child (a <= b) may
                      instead branch on its 2nd most fractional variable; score
                      max(a, min(a', b)). Skips alternatives that cannot beat
                      the current winner (b < best) or cannot help (b == a).
        twostep_rand  as twostep_lds, alternative variable uniformly at random
        twostep_prod  product of the two children's two-step gains
                      (frontier after branching the child on its most fractional
                      variable, minus the parent value; closed child = U);
                      tie-break SB product
        *_full        same without the skip (verification)
        Candidates with an unresolved probe (time limit / error) are dropped; if
        none remain the policy's choice is kept. Planning scores only order
        valid branches; nothing is pruned from them."""
        cfg = self.cfg
        mode = cfg.shallow_rerank
        t0 = time.perf_counter()
        sc = self._last_policy_scores
        ft = torch.as_tensor(frac_idx, dtype=torch.long, device=self.device)
        order = frac_idx[np.argsort(-sc[ft].detach().cpu().numpy(), kind="stable")]
        top = [int(j) for j in order[: cfg.rerank_k]]
        U = float(global_ub) if np.isfinite(global_ub) else np.inf
        v = float(lp.obj)
        BIG = 1e6

        def kids_of(j, lb0, ub0):
            out = []
            for up in (True, False):
                lb, ub = lb0.copy(), ub0.copy()
                if up:
                    lb[j] = 1.0
                else:
                    ub[j] = 0.0
                out.append((lb, ub))
            return out

        def closed(r, state):
            return state == "infeasible" or r.obj >= U - 1e-9 or self._is_integral(r.x)

        def frontier_after(r, lb, ub, var):
            """min of the two grandchild values after branching this child on var."""
            vals = []
            for lb2, ub2 in kids_of(var, lb, ub):
                r2, st2 = self._spec_lp(lb2, ub2, r.basis)
                if st2 == "unresolved":
                    return None
                vals.append(U if closed(r2, st2) else r2.obj)
            return min(vals)

        def frac_order(r, lb, ub):
            fr = np.abs(r.x - np.round(r.x)); fr[lb == ub] = 0
            return [int(k) for k in np.argsort(-fr, kind="stable") if fr[k] > 1e-4]

        rng = getattr(self, "_rerank_rng", None)
        if rng is None:
            rng = self._rerank_rng = np.random.default_rng(cfg.rerank_seed)

        scores = {}
        if mode == "rand_top5":                         # control: uniform choice in the top-k
            scores = {int(rng.choice(top)): (1.0,)}
        elif mode == "tableau":
            g = self._tableau_gains(lp, top, node, (U - v) if np.isfinite(U) else BIG)
            if g is not None:
                scores = {j: (max(a, 1e-6) * max(b, 1e-6),) for j, (a, b) in zip(top, g)}
        else:
            pend = {}                                   # j -> data for discrepancy pass
            for j in top:
                ks = []
                for lb, ub in kids_of(j, node.var_lb, node.var_ub):
                    r, st = self._spec_lp(lb, ub, lp.basis)
                    ks.append((r, st, lb, ub))
                if any(st == "unresolved" for _, st, _, _ in ks):
                    continue
                gains = [((U - v) if np.isfinite(U) else BIG) if st == "infeasible" else max(0.0, r.obj - v)
                         for r, st, _, _ in ks]
                prod = max(gains[0], 1e-6) * max(gains[1], 1e-6)
                if mode in ("sb", "probe_only"):
                    scores[j] = (prod,); continue
                if mode == "sbmin":
                    scores[j] = (min(U if closed(r, st) else r.obj for r, st, _, _ in ks), prod); continue
                fr_child, ok = [], True
                for r, st, lb, ub in ks:
                    if closed(r, st):
                        fr_child.append((U, None)); continue
                    fo = frac_order(r, lb, ub)
                    f = frontier_after(r, lb, ub, fo[0]) if fo else U
                    if f is None:
                        ok = False; break
                    fr_child.append((f, (r, lb, ub, fo)))
                if not ok:
                    continue
                if mode == "twostep_prod":
                    fv = [(f if np.isfinite(f) else v + BIG) for f, _ in fr_child]
                    scores[j] = (max(fv[0] - v, 1e-6) * max(fv[1] - v, 1e-6), prod); continue
                scores[j] = (min(f for f, _ in fr_child), prod)
                pend[j] = fr_child
            if mode.startswith(("twostep_lds", "twostep_rand")) and scores:
                skip_ok = not mode.endswith("_full")
                best = max(scores.values())
                # visit candidates with the highest attainable score b first
                for j in sorted(pend, key=lambda q: -max(f for f, _ in pend[q])):
                    (fa, da), (fb, db) = sorted(pend[j], key=lambda t: t[0])
                    a, b = fa, fb
                    if da is None or b - a <= 1e-12:
                        continue
                    if skip_ok and (b, scores[j][1]) < best:
                        self._diag["lds_skipped"] = self._diag.get("lds_skipped", 0) + 1
                        continue
                    r, lb, ub, fo = da
                    if len(fo) < 2:
                        continue
                    alt = fo[1] if mode.startswith("twostep_lds") else int(rng.choice(fo[1:]))
                    a2 = frontier_after(r, lb, ub, alt)
                    self._diag["lds_evaluated"] = self._diag.get("lds_evaluated", 0) + 1
                    if a2 is None:
                        continue
                    new = max(a, min(a2, b))
                    if new > scores[j][0]:
                        scores[j] = (new, scores[j][1])
                        best = max(best, scores[j])
        if mode == "probe_only":                       # diagnostic: probe, keep the policy choice
            scores = {}
        if not scores:
            best_var = default_var
            self._diag["rerank_fallback"] = self._diag.get("rerank_fallback", 0) + 1
        else:
            rank = {j: i for i, j in enumerate(top)}
            best_var = max(scores, key=lambda j: (scores[j], -rank[j]))
        d = self._diag
        d["rerank_nodes"] = d.get("rerank_nodes", 0) + 1
        d["rerank_changed"] = d.get("rerank_changed", 0) + int(best_var != default_var)
        d["rerank_time"] = d.get("rerank_time", 0.0) + time.perf_counter() - t0
        return best_var

    def _tableau_gains(self, lp, top, node, infeas_gain):
        """One-row tableau (Driebeck-Tomlin style) lower estimate of the LP gain
        of fixing each basic candidate up and down: continuous fractional
        knapsack over nonbasic movements priced by reduced cost; other basic
        bounds ignored. Returns [(gain_up, gain_down)] or None if the basis is
        unusable. No LP solves."""
        import scipy.linalg as sla
        hs = self._lp._hs
        kB, kU = hs.HighsBasisStatus.kBasic, hs.HighsBasisStatus.kUpper
        A = self._A
        m, n = A.shape
        cs, rs = lp.sol["col_status"], lp.sol["row_status"]
        M = np.hstack([A, -np.eye(m)])
        cost = np.concatenate([self._c, np.zeros(m)])
        stat = list(cs[:n]) + list(rs[:m])
        basic = [i for i, s_ in enumerate(stat) if s_ == kB]
        if len(basic) != m:
            return None
        pos = {b: k for k, b in enumerate(basic)}
        try:
            lu = sla.lu_factor(M[:, basic])
            y = sla.lu_solve(lu, cost[basic], trans=1)
        except Exception:
            return None
        nb = np.array([i for i in range(n + m) if stat[i] != kB])
        lo = np.concatenate([node.var_lb, self._b.astype(float)])
        hi = np.concatenate([node.var_ub, np.full(m, np.inf)])
        free = hi[nb] - lo[nb] > 1e-9
        nb = nb[free]
        s_dir = np.where(np.array([stat[i] == kU for i in nb]), -1.0, 1.0)
        r_nb = cost[nb] - M[:, nb].T @ y
        q = np.maximum(r_nb * s_dir, 0.0)
        cap = hi[nb] - lo[nb]
        out = []
        for j in top:
            j = int(j)
            if j not in pos:
                return None
            e = np.zeros(m); e[pos[j]] = 1.0
            w = sla.lu_solve(lu, e, trans=1)
            a = -(w @ M[:, nb]) * s_dir
            res = []
            for d in (1.0 - lp.x[j], -lp.x[j]):
                ok = np.sign(a) == np.sign(d)
                ok &= np.abs(a) > 1e-9
                if not ok.any():
                    res.append(infeas_gain); continue
                ratio = q[ok] / np.abs(a[ok]); order = np.argsort(ratio)
                need, tot = abs(d), 0.0
                for k in order:
                    take = min(need, np.abs(a[ok][k]) * cap[ok][k])
                    tot += ratio[k] * take; need -= take
                    if need <= 1e-12:
                        break
                res.append(tot if need <= 1e-12 else infeas_gain)
            out.append(tuple(res))
        return out

    def _primal_heuristic(self, x_lp: np.ndarray):
        A, b, c = self._A, self._b, self._c
        sol = (x_lp >= 0.5).astype(np.float64)

        cover = A @ sol
        uncovered = np.where(cover < b - 1e-9)[0]
        if len(uncovered):
            avail = sol < 0.5
            while len(uncovered):
                sub = A[uncovered][:, :]
                gain = (sub > 0).sum(axis=0).astype(np.float64)
                gain[~avail] = 0.0
                if gain.max() <= 0:
                    return np.inf, None
                ratio = gain / np.maximum(c, 1e-12)
                j = int(np.argmax(ratio))
                sol[j] = 1.0
                avail[j] = False
                cover = A @ sol
                uncovered = np.where(cover < b - 1e-9)[0]

        return float(c @ sol), sol

    def _leaf_prob(self, z, depth, n_frac) -> float:
        dev = self.device
        with torch.no_grad():
            logit = self.model.integrality_logit(
                z,
                torch.tensor([float(depth)], device=dev),
                torch.tensor([float(n_frac)], device=dev),
            )
            return float(torch.sigmoid(logit).item())

    def _gate_neural_prune(self, z, h_vars, lp_obj, global_ub) -> bool:
        cfg = self.cfg
        if not np.isfinite(global_ub):
            return False
        if lp_obj < global_ub * (1.0 - cfg.neural_prune_margin):
            return False
        bvec = torch.zeros(h_vars.size(0), dtype=torch.long, device=self.device)
        with torch.no_grad():
            s = float(self.model.subtree_size_pred(z, h_vars, bvec).item())
            v = float(self.model.value_pred(z, h_vars, bvec).item())
        return (s > cfg.neural_prune_s_thresh) and (v < cfg.neural_prune_v_thresh)

    def _cut_gate(self, z, h_vars, node, leaf_prob, n_frac, lp, global_ub):
        cfg = self.cfg
        if cfg.cut_mode == "none":
            return False, "mode_none"
        if node.depth == 0 and cfg.force_root_cuts:
            if len(self._lp.committed_cuts) >= cfg.cut_budget_cap:
                return False, "budget"
            return True, "root_forced"
        if leaf_prob >= cfg.cut_integrality_thresh:
            return False, "near_leaf"
        if n_frac < cfg.cut_min_nfrac:
            return False, "few_frac"
        if node.depth > cfg.cut_depth_max:
            return False, "too_deep"
        if len(self._lp.committed_cuts) >= cfg.cut_budget_cap:
            return False, "budget"
        if self._last_cut_gain < cfg.cut_min_gain:
            return False, "gain_vanished"
        if np.isfinite(global_ub):
            gap = (global_ub - lp.obj) / (abs(global_ub) + 1e-10)
            if gap < cfg.gap_tolerance:
                return False, "already_tight"
        if cfg.cut_subtree_thresh > 0.0:
            bvec = torch.zeros(h_vars.size(0), dtype=torch.long, device=self.device)
            with torch.no_grad():
                s = float(self.model.subtree_size_pred(z, h_vars, bvec).item())
            if s < cfg.cut_subtree_thresh:
                return False, "small_subtree"
        return True, "fire"

    # ==================================================================
    # Cuts
    # ==================================================================

    def _cut_pool(self) -> list[CutData]:
        if self._gomory_pool is None:
            from bnb_wm.solver.gomory import generate_root_gomory_cuts
            remaining = self.cfg.time_limit - (time.perf_counter() - self._t0)
            gomory_tl = max(min(remaining * 0.15, 30.0), 5.0)
            try:
                pool = generate_root_gomory_cuts(
                    self._A, self._b, self._c, self._highs,
                    max_cuts=self.cfg.cut_pool_max, time_limit=gomory_tl)
            except TypeError:
                pool = generate_root_gomory_cuts(
                    self._A, self._b, self._c, self._highs)
            self._gomory_pool = [
                CutData(np.asarray(lhs, dtype=np.float64), float(rhs))
                for lhs, rhs in (pool or [])
            ]
        return self._gomory_pool

    def _violated_cuts(self, x_lp: np.ndarray) -> list[CutData]:
        committed = {self._fingerprint(cut) for cut in self._lp.committed_cuts}
        out = []
        for cut in self._cut_pool():
            if self._fingerprint(cut) in committed:
                continue
            if float(cut.lhs @ x_lp) < cut.rhs - 1e-6:
                out.append(cut)
        return out

    @staticmethod
    def _fingerprint(cut: CutData):
        nz = np.flatnonzero(np.abs(cut.lhs) > 1e-9)
        return (nz.tobytes(), np.round(cut.lhs[nz], 6).tobytes(),
                round(float(cut.rhs), 6))

    def _cut_embeds(self, cuts: list[CutData], h_vars: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        H = h_vars.size(1)
        embeds = torch.zeros(len(cuts), H, device=self.device, dtype=h_vars.dtype)
        for i, cut in enumerate(cuts):
            nz = np.flatnonzero(np.abs(cut.lhs) > 1e-9)
            if len(nz) == 0:
                continue
            idx = torch.as_tensor(nz, dtype=torch.long, device=self.device)
            w = torch.as_tensor(cut.lhs[nz], dtype=h_vars.dtype, device=self.device)
            rows = h_vars.index_select(0, idx)
            e = (w.unsqueeze(1) * rows).sum(dim=0)

            if cfg.cut_embed_norm == "mean":
                e = e / float(len(nz))
            elif cfg.cut_embed_norm == "l2match":
                target = rows.norm(dim=1).mean()
                cur = e.norm()
                if float(cur) > 1e-8:
                    e = e * (target / cur)
            embeds[i] = e
        return embeds

    def _attention_cut_scores(
        self,
        cands: list[CutData],
        h_vars: torch.Tensor,
        x_lp: np.ndarray,
    ) -> np.ndarray:
        """
        Parameter-free cross-attention cut scorer.

        Scores cut k by how well it structurally aligns with constraints
        that are currently loose AND connected to fractional variables.
        Both cuts and constraints are embedded in variable space (weighted
        sum of h_vars), so the dot product is geometrically meaningful.

        Returns shape [K] scores — higher = more structurally useful.
        """
        import torch.nn.functional as F

        A = self._lp.A        # [m0, n]  original constraints only
        b = self._lp.b        # [m0]
        m0, n = A.shape
        H = h_vars.size(1)

        # --- looseness: slack * mean fractionality of the row's support ---
        slack = np.maximum((A @ x_lp - b) / (np.abs(b) + 1.0), 0.0)   # [m0]
        frac = np.abs(x_lp - np.round(x_lp))                           # [n]
        A_bin = (np.abs(A) > 1e-9).astype(np.float32)
        row_nnz = np.maximum(A_bin.sum(axis=1), 1.0)
        frac_support = (A_bin @ frac) / row_nnz                        # [m0]
        loose = torch.as_tensor(
            slack * frac_support, dtype=h_vars.dtype, device=self.device)  # [m0]

        # --- constraint embeddings: [m0, H] via single matmul ---
        A_w = torch.as_tensor(
            (A * A_bin).astype(np.float32), dtype=h_vars.dtype, device=self.device)
        row_nnz_t = torch.as_tensor(
            row_nnz.astype(np.float32), dtype=h_vars.dtype, device=self.device).unsqueeze(1)
        h_con = (A_w @ h_vars) / row_nnz_t   # [m0, H]

        # --- cut embeddings: [K, H] via single matmul ---
        K = len(cands)
        lhs_mat = np.stack([c.lhs for c in cands], axis=0).astype(np.float32)  # [K, n]
        lhs_nnz = np.maximum((np.abs(lhs_mat) > 1e-9).sum(axis=1, keepdims=True), 1.0)
        lhs_t = torch.as_tensor(lhs_mat, dtype=h_vars.dtype, device=self.device)
        lhs_nnz_t = torch.as_tensor(lhs_nnz.astype(np.float32), dtype=h_vars.dtype, device=self.device)
        h_cut = (lhs_t @ h_vars) / lhs_nnz_t   # [K, H]

        # --- cross-attention: K × m0 ---
        scale = H ** -0.5
        attn = (h_cut @ h_con.T) * scale          # [K, m0]
        alpha = F.softmax(attn, dim=1)            # [K, m0]
        scores = (alpha * loose.unsqueeze(0)).sum(1)  # [K]

        return scores.cpu().numpy()

    def _cut_beam(self, z, h_vars, cut_embeds, cuts, past_tokens):
        cfg = self.cfg
        C = cut_embeds.size(0)
        if C == 0:
            return z, past_tokens, []

        bvec = torch.zeros(h_vars.size(0), dtype=torch.long, device=self.device)

        with torch.no_grad():
            base_score = float(self.model.value_pred(z, h_vars, bvec).item())
        beams = [(base_score, z, past_tokens, [])]
        best = (base_score, z, past_tokens, [])

        with torch.no_grad():
            for _ in range(max(1, cfg.cut_rounds)):
                self._diag["cut_rounds_run"] += 1
                cands = []
                for score, z_cur, tok_cur, chosen in beams:
                    remaining = [i for i in range(C) if i not in chosen]
                    if not remaining:
                        continue
                    rem = torch.as_tensor(remaining, dtype=torch.long,
                                          device=self.device)
                    B = len(remaining)
                    z_b = z_cur.expand(B, -1)
                    a_b = cut_embeds.index_select(0, rem)
                    tok_b = (tok_cur.expand(B, -1, -1)
                             if tok_cur is not None else None)
                    d_b = torch.zeros(B, device=self.device, dtype=z.dtype)

                    z_next, tok_next, _ = self.model.dynamics_step(
                        z_b, a_b, tok_b, d_b)
                    h_flat = h_vars.unsqueeze(0).expand(B, -1, -1).reshape(
                        B * h_vars.size(0), -1)
                    bv = torch.arange(B, device=self.device).repeat_interleave(
                        h_vars.size(0))
                    vals = self.model.value_pred(z_next, h_flat, bv)

                    for bi in range(B):
                        cands.append((
                            float(vals[bi].item()),
                            z_next[bi:bi + 1],
                            tok_next[bi:bi + 1],
                            chosen + [remaining[bi]],
                        ))

                if not cands:
                    break
                cands.sort(key=lambda t: -t[0])
                beams = cands[:max(1, cfg.cut_beam)]
                if beams[0][0] > best[0]:
                    best = beams[0]

        chosen_cuts = [cuts[i] for i in best[3][:cfg.max_cuts_per_node]]
        return best[1], best[2], chosen_cuts

    def _do_cuts(self, lp, h_vars, z, node, frac_idx):
        cfg = self.cfg
        if time.perf_counter() - self._t0 > cfg.time_limit:
            return lp, h_vars, z, frac_idx, False
        cands = self._violated_cuts(lp.x)
        cs = self._diag["cut_stats"]
        cs["rounds"] += 1
        cs["pool_size"] = len(self._cut_pool())
        cs["violated_seen"] += len(cands)
        if not cands:
            self._last_cut_gain = 0.0
            return lp, h_vars, z, frac_idx, False

        if cfg.cut_mode == "random":
            idx = self._cut_rng.permutation(len(cands))[:cfg.max_cuts_per_node]
            chosen = [cands[i] for i in idx]
        elif cfg.cut_mode == "heuristic":
            viol = np.array([cut.rhs - float(cut.lhs @ lp.x) for cut in cands])
            chosen = [cands[i] for i in np.argsort(-viol)[:cfg.max_cuts_per_node]]
        elif cfg.cut_mode == "attention":
            viol = np.array([cut.rhs - float(cut.lhs @ lp.x) for cut in cands])
            attn_score = self._attention_cut_scores(cands, h_vars, lp.x)
            k = len(cands)
            r_viol = np.argsort(np.argsort(-viol)) / max(k - 1, 1)
            r_attn = np.argsort(np.argsort(-attn_score)) / max(k - 1, 1)
            blend = r_viol + cfg.cut_attn_lambda * r_attn
            chosen = [cands[i] for i in np.argsort(blend)[:cfg.max_cuts_per_node]]
        else:
            t0 = time.perf_counter()
            embeds = self._cut_embeds(cands, h_vars)
            _z_best, _tok_best, chosen = self._cut_beam(
                z, h_vars, embeds, cands, node.past_tokens)
            self._timing["cutbeam"] += time.perf_counter() - t0

        if not chosen:
            self._last_cut_gain = 0.0
            return lp, h_vars, z, frac_idx, False

        obj_before = lp.obj
        for cut in chosen:
            nrm = float(np.linalg.norm(cut.lhs))
            cs["committed"] += 1
            cs["violation_sum"] += cut.rhs - float(cut.lhs @ lp.x)
            cs["efficacy_sum"] += (cut.rhs - float(cut.lhs @ lp.x)) / max(nrm, 1e-12)
        self._lp_commit_cuts(chosen)
        remaining = cfg.time_limit - (time.perf_counter() - self._t0)
        if remaining <= 0:
            return lp, h_vars, z, frac_idx, False
        t_rs, lp_count0 = time.perf_counter(), self._lp.lp_count
        lp2 = self._lp_solve(node.var_lb, node.var_ub, lp.basis, time_limit=remaining)
        cs["resolve_time"] += time.perf_counter() - t_rs
        cs["resolve_lps"] += self._lp.lp_count - lp_count0
        if lp2.feasible:
            cs["bound_gain_sum"] += float(lp2.obj - obj_before)
        if not lp2.feasible:
            if lp2.status == "infeasible":
                return None, None, None, None, True
            # Cuts are globally valid, so the pre-cut LP is still a valid
            # (weaker) relaxation of this node; keep it rather than drop the node.
            self._diag["cut_resolve_fallbacks"] += 1
            return lp, h_vars, z, frac_idx, False

        self._last_cut_gain = float(lp2.obj - obj_before)
        t_enc = time.perf_counter()
        h2, z2 = self._encode(lp2.sol, node.var_lb, node.var_ub)
        self._timing["encode"] += time.perf_counter() - t_enc
        frac2 = np.where((lp2.x > 1e-4) & (lp2.x < 1 - 1e-4))[0]
        return lp2, h2, z2, frac2, True

    # ==================================================================
    # Branching
    # ==================================================================

    # ==================================================================
    # Dynamics-as-pseudocost
    # ==================================================================

    def _dyn_bound_delta(self, h_vars, z, tokens, cand_idx):
        """Predict bound improvement for up and down branches of cand_idx.

        Returns (delta_up, delta_down) as numpy floats, calibration-adjusted.
        """
        with torch.no_grad():
            a = h_vars[cand_idx].unsqueeze(0)
            z_up, _, _ = self.model.dynamics_step_full(
                z, a, h_vars.unsqueeze(0), tokens, 1.0)
            z_dn, _, _ = self.model.dynamics_step_full(
                z, a, h_vars.unsqueeze(0), tokens, -1.0)
            b_parent = float(self.model.dynamics_bound_pred(z))
            b_up = float(self.model.dynamics_bound_pred(z_up))
            b_dn = float(self.model.dynamics_bound_pred(z_dn))
        raw_up = b_up - b_parent
        raw_dn = b_dn - b_parent
        s, b = self._dyn_calib_scale, self._dyn_calib_bias
        return s * raw_up + b, s * raw_dn + b

    def _dyn_pseudo_calibrate(self, h_vars, z, x_lp, frac_idx, node, lp):
        """Root calibration (no-op): centering in _dynamics_pseudo_scores makes
        affine recalibration unnecessary.  Just marks the flag so the root check
        doesn't fire again."""
        self._dyn_calib_done = True

    def _dynamics_pseudo_scores(self, h_vars, z, x_lp, frac_idx, node):
        """Score each fractional candidate using predicted child-bound deltas.

        The dynamics model's absolute bound predictions are systematically
        biased (both children score below the parent), so the product rule on
        raw deltas collapses to eps^2 for every variable.  Instead we:
          1. Collect (d_up, d_dn) for every candidate.
          2. Cross-center: subtract each column's mean so the product rule
             operates on relative improvement across candidates.
          3. Apply the standard product rule on the centered values.

        Returns a 1-D array of length len(frac_idx).
        """
        cfg = self.cfg
        eps = cfg.dyn_pseudo_eps
        n = len(frac_idx)

        # Slice h_vars to the fractional subset — VarDynamics is pointwise so
        # the result is identical to passing all V variables, at n_frac/V cost.
        frac_t = torch.as_tensor(frac_idx, dtype=torch.long, device=self.device)
        h_frac = h_vars[frac_t]          # [n_frac, H]

        tokens = node.past_tokens
        s_cal, b_cal = self._dyn_calib_scale, self._dyn_calib_bias
        d_ups = np.zeros(n, dtype=np.float64)
        d_dns = np.zeros(n, dtype=np.float64)
        with torch.no_grad():
            b_parent = float(self.model.dynamics_bound_pred(z))
            h_frac_b = h_frac.unsqueeze(0)   # [1, n_frac, H] — reused each iter
            for i in range(n):
                a = h_frac[i].unsqueeze(0)
                z_up, _, _ = self.model.dynamics_step_full(z, a, h_frac_b, tokens, 1.0)
                z_dn, _, _ = self.model.dynamics_step_full(z, a, h_frac_b, tokens, -1.0)
                d_ups[i] = s_cal * (float(self.model.dynamics_bound_pred(z_up)) - b_parent) + b_cal
                d_dns[i] = s_cal * (float(self.model.dynamics_bound_pred(z_dn)) - b_parent) + b_cal

        d_ups -= d_ups.mean()
        d_dns -= d_dns.mean()
        scores = np.array([
            max(d_ups[i], eps) * max(d_dns[i], eps)
            for i in range(n)
        ], dtype=np.float64)
        return scores

    def _policy_scores(self, h_vars, z, x_lp):
        bvec = torch.zeros(h_vars.size(0), dtype=torch.long, device=self.device)
        with torch.no_grad():
            scores = self.model.policy_scores(h_vars, z, bvec)
        if self.cfg.katz_weight != 0.0:
            st = self._structure()
            katz = katz_frac_scores(st["A"][:self._m0], x_lp,
                                    self.cfg.katz_alpha, self.cfg.katz_iters)
            scores = scores + self.cfg.katz_weight * torch.as_tensor(
                np.log1p(katz), dtype=scores.dtype, device=self.device)
        if self.cfg.mf_blend_alpha is not None:
            alpha = self.cfg.mf_blend_alpha
            n = scores.size(0)
            # rank(policy): higher score → higher rank value
            p_np = scores.detach().cpu().numpy()
            r_policy = np.argsort(np.argsort(p_np)).astype(np.float32) / max(n - 1, 1)
            # rank(frac): closer to 0.5 → higher rank value
            frac = np.abs(x_lp - np.round(x_lp)).astype(np.float32)
            r_frac = np.argsort(np.argsort(frac)).astype(np.float32) / max(n - 1, 1)
            blended = alpha * r_policy + (1.0 - alpha) * r_frac
            scores = torch.as_tensor(blended, dtype=scores.dtype, device=self.device)
        return scores

    def _select_branch_var(self, h_vars, z, x_lp, frac_idx, node, leaf_prob):
        cfg = self.cfg

        same = {1.0: node.past_tokens, -1.0: node.past_tokens}
        if cfg.branch_mode == "most_fractional":
            fr = np.abs(x_lp - np.round(x_lp))
            return int(frac_idx[np.argmax(fr[frac_idx])]), same
        if cfg.branch_mode == "random":
            return int(np.random.choice(frac_idx)), same

        if cfg.branch_mode == "dyn_pseudo":
            scores = self._dynamics_pseudo_scores(h_vars, z, x_lp, frac_idx, node)
            v = int(frac_idx[np.argmax(scores)])
            return v, self._child_tokens(z, h_vars, v, node.past_tokens)

        scores = self._policy_scores(h_vars, z, x_lp)
        self._last_policy_scores = scores
        frac_t = torch.as_tensor(frac_idx, dtype=torch.long, device=self.device)
        if cfg.branch_mode in ("policy", "hybrid"):
            # An arbitrarily negative logit must never select a fixed variable.
            v = int(frac_idx[int(scores[frac_t].argmax())])
            if not self._needs_history():
                return v, same
            return v, self._child_tokens(z, h_vars, v, node.past_tokens)

        masked = torch.full_like(scores, -1e4)
        masked[frac_t] = scores[frac_t]

        def _advance(var):
            return self._child_tokens(z, h_vars, var, node.past_tokens)

        if leaf_prob > cfg.leaf_prob_skip:
            self._diag["leaf_gate_skips"] += 1
            v = int(masked.argmax())
            return v, _advance(v)

        if cfg.skip_confident is not None:
            p_top = float(torch.softmax(scores[frac_t], dim=0).max())
            if p_top >= cfg.skip_confident:
                self._diag["confident_skips"] += 1
                v = int(masked.argmax())
                return v, _advance(v)

        k = min(cfg.lookahead_k, len(frac_idx))
        top_k = masked.topk(k).indices
        valid_mask = torch.zeros(h_vars.size(0), dtype=torch.bool,
                                 device=self.device)
        valid_mask[frac_t] = True

        t0 = time.perf_counter()
        cands = [int(v) for v in top_k]

        # ORS cascade
        shallow_best = None
        if cfg.ors_cascade and len(cands) > 1:
            q_shallow, v1mag = self._ors_shallow(
                z, h_vars, cands, node, valid_mask)
            best_q = max(q_shallow)
            gpow = cfg.lookahead_gamma ** max(
                0, cfg.lookahead_depth - cfg.ors_shallow_depth)

            survivors = [
                cands[i] for i in range(len(cands))
                if q_shallow[i] + gpow * abs(v1mag[i]) >= best_q - cfg.ors_margin
            ]
            shallow_best = cands[int(np.argmax(q_shallow))]
            if shallow_best not in survivors:
                survivors.append(shallow_best)

            self._diag["ors_nodes"] += 1
            self._diag["ors_cands_seen"] += len(cands)
            self._diag["ors_cands_survived"] += len(survivors)

            if len(survivors) == 1:
                self._diag["ors_single_survivor"] += 1
                self._timing["rollout"] += time.perf_counter() - t0
                v = survivors[0]
                return v, _advance(v)
            cands = survivors

        # Full-depth rollout on survivors
        best_var, best_score = cands[0], -float("inf")
        with torch.no_grad():
            for cand in cands:
                r = self.model.rollout_candidate_batched(
                    z, h_vars, int(cand),
                    depth=cfg.lookahead_depth, gamma=cfg.lookahead_gamma,
                    valid_mask=valid_mask, past_tokens=node.past_tokens,
                    size_weight=cfg.size_weight, ctg_weight=cfg.ctg_weight,
                    branch_factor=cfg.branch_factor,
                    use_reward_return=cfg.use_reward_return,
                )
                r = float(r) if not torch.is_tensor(r) else float(r.item())
                if r > best_score:
                    best_score, best_var = r, int(cand)
        self._timing["rollout"] += time.perf_counter() - t0

        if shallow_best is not None and best_var != shallow_best:
            self._diag["ors_choice_changed"] += 1

        return best_var, _advance(best_var)

    def _child_tokens(self, z, h_vars, var, past_tokens):
        """History buffers for the up (+1) and down (-1) child of branching on var.

        Training appends token(z_parent, a, dir_child) with the child's own
        branch direction (SequenceDataset `dir_seq = bdir[dst]`), so each child
        gets the token for its direction, both computed in one batched step.
        """
        with torch.no_grad():
            a = h_vars[var].unsqueeze(0).expand(2, -1)
            pt = past_tokens.expand(2, -1, -1) if past_tokens is not None else None
            d = torch.tensor([1.0, -1.0], dtype=z.dtype, device=z.device)
            _z, tok = self.model.dynamics_step(z.expand(2, -1), a, pt, d)
        return {1.0: tok[0:1], -1.0: tok[1:2]}

    def _ors_shallow(self, z, h_vars, cands, node, valid_mask):
        """ORS Phase 2: shallow return and depth-1 value magnitude per candidate."""
        cfg = self.cfg
        K, V, H = len(cands), h_vars.size(0), h_vars.size(1)
        dev = self.device

        with torch.no_grad():
            q_shallow = []
            for cand in cands:
                r = self.model.rollout_candidate_batched(
                    z, h_vars, int(cand),
                    depth=cfg.ors_shallow_depth, gamma=cfg.lookahead_gamma,
                    valid_mask=valid_mask, past_tokens=node.past_tokens,
                    size_weight=cfg.size_weight, ctg_weight=cfg.ctg_weight,
                    branch_factor=cfg.branch_factor,
                    use_reward_return=cfg.use_reward_return,
                )
                q_shallow.append(float(r) if not torch.is_tensor(r)
                                 else float(r.item()))

            idx = torch.as_tensor(cands, dtype=torch.long, device=dev)
            a = h_vars.index_select(0, idx).repeat_interleave(2, dim=0)
            B = 2 * K
            z_b = z.expand(B, -1)
            h_b = h_vars.unsqueeze(0).expand(B, -1, -1)
            tok_b = (node.past_tokens.expand(B, -1, -1)
                     if node.past_tokens is not None else None)
            d_b = torch.tensor([1.0, -1.0], device=dev, dtype=z.dtype).repeat(K)

            z1, h1, _tok = self.model.dynamics_step_full_batched(
                z_b, a, h_b, tok_b, d_b)

            h1_flat = h1.reshape(B * V, H)
            bv = torch.arange(B, device=dev).repeat_interleave(V)
            v = self.model.value_pred(z1, h1_flat, bv).reshape(K, 2).abs()
            v1mag = v.max(dim=1).values.tolist()

        return q_shallow, v1mag

    def _push_children(self, heap, node, branch_var, lp, global_ub,
                       z, h_vars, child_tokens, next_id):
        """Create the two children (lazy LPs) of branching on branch_var."""
        x_j = float(lp.x[branch_var])
        frac = x_j - np.floor(x_j)
        for direction, fix in ((1.0, 1.0), (-1.0, 0.0)):
            vlb = node.var_lb.copy()
            vub = node.var_ub.copy()
            if fix == 1.0:
                vlb[branch_var] = 1.0
            else:
                vub[branch_var] = 0.0
            if np.any(vlb > vub + 1e-9):
                continue
            if node.lb >= global_ub - 1e-6:
                continue
            priority = (-lp.obj if z is None else
                        self._child_priority(z, h_vars, branch_var, direction, node, lp.obj))
            heapq.heappush(heap, Node(
                lb=node.lb,
                depth=node.depth + 1,
                var_lb=vlb, var_ub=vub,
                node_id=next_id, parent_id=node.node_id,
                priority=priority,
                past_tokens=child_tokens[direction],
                warm_basis=lp.basis,
                branch_var=int(branch_var), branch_dir=direction,
                branch_frac=frac, parent_lb=float(lp.obj),
            ))
            next_id += 1
        return next_id

    def _pc_observe(self, node, child_obj):
        """Pseudocost update from a solved child LP (ClassicalBnBSolver convention).
        child_obj None = certified infeasible child."""
        if self._pc is None or node.branch_var is None or node.parent_lb is None:
            return
        j = node.branch_var
        f = (1.0 - node.branch_frac) if node.branch_dir > 0 else node.branch_frac
        gain = (abs(self._c[j]) * 10.0 if child_obj is None
                else max(child_obj - node.parent_lb, 0.0))
        self._pc.update(j, int(node.branch_dir), gain, max(f, 1e-9))

    def _needs_history(self) -> bool:
        """Does any component read the dynamics token history?"""
        cfg = self.cfg
        return not (cfg.branch_mode in ("policy", "most_fractional", "random", "hybrid")
                    and cfg.node_selection == "bound"
                    and cfg.cut_mode != "latent")

    def _child_priority(self, z, h_vars, branch_var, direction, node, lp_obj):
        cfg = self.cfg
        if cfg.node_selection == "bound":
            return -lp_obj

        with torch.no_grad():
            a = h_vars[branch_var].unsqueeze(0)
            z_c, h_c, _tok = self.model.dynamics_step_full(
                z, a, h_vars, node.past_tokens, direction)
            bvec = torch.zeros(h_c.size(0), dtype=torch.long, device=self.device)
            if cfg.node_selection == "cost_to_go":
                return -float(self.model.cost_to_go_pred(z_c, h_c, bvec).item())
            return -float(self.model.subtree_size_pred(z_c, h_c, bvec).item())

    # ==================================================================
    # Utilities
    # ==================================================================

    @staticmethod
    def _is_integral(x: np.ndarray, tol: float = 1e-4) -> bool:
        return bool(np.all(np.abs(x - np.round(x)) < tol))
