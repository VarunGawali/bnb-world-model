"""
config.py — SolverConfig dataclass for NeuralBnBSolver.

One flag per component. Two key properties:

  exact=True (default): forces Gates 2 and 6 off, so every prune is
  bound-justified and the solver is certifiably correct. is_exact rides
  into every SolveResult so results always carry their regime.

  ladder() / heuristic_tier(): canonical ablation rows, one component added
  at a time, so the ablation is a config sweep not eight forked solvers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Callable, Optional


@dataclass
class SolverConfig:
    # ------------------------------------------------------------------ #
    # Correctness / exactness                                              #
    # ------------------------------------------------------------------ #
    exact: bool = True
    gap_tolerance: float = 1e-4
    time_limit: float = 300.0
    node_limit: int = 500_000
    # Anytime trace: sample (time, nodes, incumbent, bound, open nodes) at
    # this interval in seconds and on every incumbent improvement. 0 = off.
    trace_every: float = 5.0

    # ------------------------------------------------------------------ #
    # Branching mode                                                       #
    # ------------------------------------------------------------------ #
    # "most_fractional" | "random" | "policy" | "rollout" | "dyn_pseudo"
    branch_mode: str = "rollout"
    # branch_mode="hybrid": neural policy (no lookahead) at nodes with
    # depth <= neural_max_depth; below that, PC-0 pseudocost branching with
    # NO encoder call (the encoder is most of the per-node cost). Requires
    # node_selection="bound" and cut_mode="none".
    neural_max_depth: int = 0
    # Root primal diving (NeuralBnBSolver), run once after the rounding heuristic:
    #   "none" | "lp4" (1 deterministic + 3 randomised LP dives) |
    #   "learned" (completion-cost head on encoder embeddings, refreshed every
    #   dive_refresh fixings, no dynamics). Every dive cover is checked
    #   independently before it can become the incumbent.
    root_dive: str = "none"
    dive_head: str = "results/imagined_dive/head_cc.pt"
    dive_refresh: int = 2
    # Periodic node dives (needs root_dive != "none"): every dive_every nodes,
    # dive from the current node's local bounds, as long as total dive time
    # stays below dive_time_frac of elapsed time. "lp4" -> one randomised LP
    # dive per trigger; "learned" -> one learned dive. 0 disables.
    # Track B pilot: rerank the policy's top-k at hybrid nodes (depth <=
    # neural_max_depth) with "sb" (exact product strong branching on the top-k),
    # "tableau" (one-row simplex-tableau estimate of both child gains, no LP
    # solves) or "twostep" (exact frontier bound after branching each child on
    # its most fractional variable). Speculative LPs never change incumbents,
    # pseudocosts or node bases; their count/iterations/time are recorded apart.
    shallow_rerank: str = "none"
    rerank_k: int = 5
    rerank_seed: int = 12345           # rand_top5: RNG seed
    dive_every: int = 0
    dive_time_frac: float = 0.10

    # ------------------------------------------------------------------ #
    # Lookahead (rollout)                                                  #
    # ------------------------------------------------------------------ #
    lookahead_k: int = 3            # top-k candidates rolled out (paper Table 3)
    lookahead_depth: int = 3
    lookahead_gamma: float = 0.95
    size_weight: float = 0.0
    ctg_weight: float = 1.0
    branch_factor: int = 2
    use_reward_return: bool = True

    # Dynamics token history kept at inference (sliding window, in tokens).
    # Must not exceed (training max_path_len - 1): positions past that were
    # never trained. RawSequenceDataset / the latent cache use 32-node paths
    # (31 tokens); SequenceDataset uses 64 (63). None = no window (max_seq).
    dyn_history_window: Optional[int] = 31

    # Skip lookahead if the integrality head says leaf_prob >= this.
    leaf_prob_skip: float = 0.8
    # Skip lookahead if policy top-1 probability >= this (None = off).
    skip_confident: Optional[float] = None

    # ------------------------------------------------------------------ #
    # ORS cascade                                                         #
    # ------------------------------------------------------------------ #
    ors_cascade: bool = False
    ors_shallow_depth: int = 1
    ors_margin: float = 0.05
    # Node-level significance prune (UNSAFE — fires before LP).
    node_significance_prune: bool = False
    ors_sig_thresh: float = 0.1
    ors_p_explore: float = 0.05
    significance_fn: Optional[Callable] = field(default=None, repr=False)

    # ------------------------------------------------------------------ #
    # Dynamics-as-pseudocost                                             #
    # ------------------------------------------------------------------ #
    # branch_mode="dyn_pseudo": use the dynamics bound predictor to
    # estimate child-node bound improvements without solving child LPs.
    # Root calibration: strong-branch dyn_pseudo_calib_n candidates for
    # real, regress predicted Δ vs actual Δ, apply the affine map forward.
    dyn_pseudo_calib_n: int = 8       # candidates to SB at root (2 LPs each)
    dyn_pseudo_eps: float = 1e-6      # floor for product-rule scores

    # ------------------------------------------------------------------ #
    # MF blend  (rank-blend with most-fractional)                        #
    # ------------------------------------------------------------------ #
    # final_score = alpha * rank(policy) + (1-alpha) * rank(frac)
    # 0.0 = pure MF, 1.0 = pure policy.  None = off (pure policy scores).
    mf_blend_alpha: Optional[float] = None

    # ------------------------------------------------------------------ #
    # Katz blend                                                          #
    # ------------------------------------------------------------------ #
    katz_weight: float = 0.0
    katz_alpha: float = 0.1
    katz_iters: int = 3

    # ------------------------------------------------------------------ #
    # Cuts                                                                 #
    # ------------------------------------------------------------------ #
    # "none" | "random" | "heuristic" (max violation) | "latent" | "attention"
    # | "zerohalf" | "zerohalf_root" (classical solver; bnb_wm/solver/zerohalf.py)
    cut_mode: str = "none"
    cut_random_seed: int = 0
    force_root_cuts: bool = False
    cut_budget_cap: int = 200
    cut_pool_max: int = 200
    max_cuts_per_node: int = 10
    cut_rounds: int = 3
    cut_beam: int = 4

    # Gate 7 sub-thresholds
    cut_integrality_thresh: float = 0.7   # near-leaf gate (leaf_prob)
    cut_min_nfrac: int = 3                # min fractional variables
    cut_depth_max: int = 20               # don't cut deep nodes
    cut_min_gain: float = 1e-4            # skip if last cut barely moved obj
    cut_subtree_thresh: float = 0.0       # predicted subtree >= this (0 = off)

    # Zero-half cuts (cut_mode "zerohalf" / "zerohalf_root", classical solver):
    # rounds and cuts per round at the root; other nodes use cut_rounds and
    # max_cuts_per_node.
    zh_rounds_root: int = 10
    zh_cuts_root: int = 20

    # Cut embedding normalisation: "none" | "mean" | "l2match"
    cut_embed_norm: str = "mean"

    # Attention cut scoring (cut_mode="attention"):
    #   final_rank = rank(violation) + cut_attn_lambda * rank(attention_score)
    #   0.0 = pure violation, 1.0 = equal weight, 2.0 = attention-dominant
    cut_attn_lambda: float = 1.0

    # ------------------------------------------------------------------ #
    # Node selection                                                       #
    # ------------------------------------------------------------------ #
    # "bound" | "cost_to_go" | "subtree"
    node_selection: str = "bound"

    # ------------------------------------------------------------------ #
    # Primal heuristic                                                     #
    # ------------------------------------------------------------------ #
    primal_heuristic: bool = True
    primal_heuristic_every: int = 50

    # ------------------------------------------------------------------ #
    # Neural prune (UNSAFE)                                               #
    # ------------------------------------------------------------------ #
    neural_prune: bool = False
    neural_prune_margin: float = 0.02
    neural_prune_s_thresh: float = 2.0
    neural_prune_v_thresh: float = 0.5

    # ------------------------------------------------------------------ #
    # Derived: is_exact reflects which unsafe gates are actually on       #
    # ------------------------------------------------------------------ #
    @property
    def is_exact(self) -> bool:
        if self.exact:
            return True
        return not (self.node_significance_prune or self.neural_prune)

    def __post_init__(self):
        if self.exact:
            self.node_significance_prune = False
            self.neural_prune = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("significance_fn", None)
        d["is_exact"] = self.is_exact
        return d

    # ------------------------------------------------------------------ #
    # Ablation ladder                                                      #
    # ------------------------------------------------------------------ #

    @classmethod
    def mf(cls, **kw) -> "SolverConfig":
        """most_fractional baseline."""
        return cls(branch_mode="most_fractional", cut_mode="none",
                   ors_cascade=False, katz_weight=0.0,
                   node_selection="bound", **kw)

    @classmethod
    def dyn_pseudo(cls, **kw) -> "SolverConfig":
        """Dynamics-as-pseudocost branching: bound predictor replaces child LPs."""
        return cls(branch_mode="dyn_pseudo", cut_mode="none",
                   ors_cascade=False, katz_weight=0.0,
                   node_selection="bound", **kw)

    @classmethod
    def mf_blend(cls, alpha: float = 0.5, **kw) -> "SolverConfig":
        """rank(policy)*alpha + rank(frac)*(1-alpha) — no rollout overhead."""
        return cls(branch_mode="policy", cut_mode="none",
                   ors_cascade=False, katz_weight=0.0,
                   mf_blend_alpha=alpha, node_selection="bound", **kw)

    @classmethod
    def policy(cls, **kw) -> "SolverConfig":
        """GNN policy only (no rollout)."""
        return cls(branch_mode="policy", cut_mode="none",
                   ors_cascade=False, katz_weight=0.0,
                   node_selection="bound", **kw)

    @classmethod
    def rollout(cls, **kw) -> "SolverConfig":
        """Policy + rollout lookahead."""
        return cls(branch_mode="rollout", cut_mode="none",
                   ors_cascade=False, katz_weight=0.0,
                   node_selection="bound", **kw)

    @classmethod
    def rollout_ors(cls, **kw) -> "SolverConfig":
        """rollout + ORS cascade."""
        return cls(branch_mode="rollout", cut_mode="none",
                   ors_cascade=True, katz_weight=0.0,
                   node_selection="bound", **kw)

    @classmethod
    def rollout_ors_katz(cls, **kw) -> "SolverConfig":
        """rollout + ORS + Katz blend."""
        return cls(branch_mode="rollout", cut_mode="none",
                   ors_cascade=True, katz_weight=0.3,
                   node_selection="bound", **kw)

    @classmethod
    def cuts_heur(cls, **kw) -> "SolverConfig":
        """rollout + ORS + Katz + heuristic cuts."""
        return cls(branch_mode="rollout", cut_mode="heuristic",
                   ors_cascade=True, katz_weight=0.3,
                   node_selection="bound", **kw)

    @classmethod
    def cuts_latent(cls, **kw) -> "SolverConfig":
        """rollout + ORS + Katz + latent cut beam."""
        return cls(branch_mode="rollout", cut_mode="latent",
                   ors_cascade=True, katz_weight=0.3,
                   node_selection="bound", **kw)

    @classmethod
    def cuts_attention(cls, **kw) -> "SolverConfig":
        """rollout + attention-scored cuts (parameter-free, within variable space)."""
        return cls(branch_mode="rollout", cut_mode="attention",
                   ors_cascade=False, katz_weight=0.0,
                   node_selection="bound", **kw)

    @classmethod
    def nodesel_ctg(cls, **kw) -> "SolverConfig":
        """Full stack + cost-to-go node selection."""
        return cls(branch_mode="rollout", cut_mode="latent",
                   ors_cascade=True, katz_weight=0.3,
                   node_selection="cost_to_go", **kw)

    @classmethod
    def heuristic_tier(cls, tier: str, **kw) -> "SolverConfig":
        """Convenience: 'fast' = mf, 'standard' = rollout, 'full' = nodesel_ctg."""
        return {
            "fast": cls.mf,
            "standard": cls.rollout,
            "full": cls.nodesel_ctg,
        }[tier](**kw)
