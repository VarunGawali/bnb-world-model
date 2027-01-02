# What must a branching world model preserve?

30 December 2026 · Theory and existing evidence only

## Questions

1. Which predicted quantities are sufficient to reproduce the best supported controller?
2. Can local message passing always recover them?
3. Can the LP supply structured supervision without selecting an arbitrary target embedding?
4. Which remaining question actually requires empirical evidence?

## Summary

- For the tested one-step controller, relative products suffice. Neither accurate latent reconstruction nor arbitrary two-step planning follows from that fact.
- A weighted odd cycle proves a fixed local neighbourhood can miss even a tenfold difference in product. Retain a candidate-specific route to information beyond nearby rows.
- Parent dual prices turn a hypothetical child into a nonnegative decomposition of LP gain. This gives the model a small, interpretable state to predict before branching.
- Any single-use deterministic transition and readout defines a direct scorer. The case for a world model rests on reusable predictions, sample efficiency or computational savings. Architecture alone cannot prove an advantage.

## 1. What the controller needs

The [Stage 2C implementation](../../tools/latent_prop_solver.py#L60) takes A-3's three best fractional variables. Write v for the parent LP optimum, U for the incumbent, and v(j,d) for the reoptimised LP with x_j fixed to d. For finite U on a live node, set C = max(U−v, ε), ε = 10⁻⁶. For a resolved feasible probe define

    q(j,d) = max(ε, min(C, v(j,d) − v))
    L(j)   = log q(j,0) + log q(j,1).

The highest L wins, with A-3 order breaking ties. The implementation uses a finite sentinel cap when U is absent, the cap for certified infeasibility, and skips unresolved candidates. Theory below concerns finite feasible optima. Predicted values never certify pruning.

**Sufficient precision.** If each log gain error is at most δ, each log product error is at most 2δ. For the true winner j* and predicted winner k, insert and subtract the two predicted scores to obtain L(j*)−L(k) ≤ 4δ. A winner margin strictly greater than 4δ preserves the choice. Otherwise the selected true product is at least exp(−4δ) times the best. This is a deterministic conditional bound. Mean training error gives no such guarantee.

**Identifiability.** Swapping the two directions preserves the product. Away from floors and caps, scaling one by t and the other by 1/t also preserves it. Product-only supervision cannot establish intervention understanding. Use separate directional targets if that is the scientific claim. A score margin is actionable only with independently justified error limits.

**Scope.** This is equivalence for one controller on one shortlist. Grimm et al. define value equivalence through Bellman updates over specified policies and functions. A branch creates two obligations, while progress depends on the global frontier. For example, if another open node already has the same minimum bound as the parent, even two strictly improved children leave that minimum unchanged. No bound above transfers automatically to time-to-proof.

## 2. A local predictor can miss the right branch

The following is a derivation for weighted Set Cover. It is a worst-case example, with no frequency claim for the project generator.

On an odd cycle with n = 2m+1, let each edge e_i impose x_i+x_(i+1) ≥ 1 (indices cyclic), with variables in [0,1]. Choose strictly positive edge prices y_i and column costs c_i = y_(i−1)+y_i. The unique optimum is all halves, since

    cᵀx − Σ_i y_i = Σ_i y_i (x_i + x_(i+1) − 1) ≥ 0,

and equality forces every row tight. Rotate the proposed variable to index 0. Write s_i for each edge slack. Alternating signs cancel all variables except x_0, giving

    Σ_even s_i − Σ_odd s_i = 2x_0 − 1.

Fixing x_0 to 1 costs at least the minimum even edge price. Fixing it to 0 costs at least the minimum odd price. Each bound is attained by placing two ones on the chosen edge and alternating around the remaining path. Thus the two raw gains are **exactly the two parity minima**.

Take a long cycle with two well-separated edges priced 0.1 and all others priced 1. Choose one candidate far from both in each intervening arc. Moving the origin between those candidates reverses the relative parity of the two cheap edges because exactly one wraps around an odd cycle. One candidate has gains {0.1, 1}, the other {0.1, 0.1}. With an inactive cap their products are 0.1 and 0.01. The two local neighbourhoods have the same costs, incidence, primal values, prices and reduced costs. A shared pooled vector is also identical within this graph.

**Implication.** A fixed-radius permutation-equivariant update with only these local features and identical global context must tie those candidates. A global representation that already distinguishes their locations, positional or basis information, or an action-dependent global query can escape the example. It does not prove that the current checkpoints fail for this reason. It rules out relying solely on local incidence as a general solution. Dense token attention without information distinguishing the candidates can also tie.

## 3. A physically interpretable successor target

Write the parent relaxation as min cᵀx subject to Ax ≥ b, l ≤ x ≤ u. Choose an optimal parent dual y ≥ 0 for the covering rows. Define r = c−Aᵀy, r⁺ = max(r,0) and r⁻ = max(−r,0). Minimisation of rᵀx over the box and strong duality give

    v = bᵀy + (r⁺)ᵀl − (r⁻)ᵀu.

Subtract from the cost of any feasible child optimum x'. The **raw** directional gain is

    v(j,d) − v = yᵀ(Ax'−b) + (r⁺)ᵀ(x'−l) + (r⁻)ᵀ(u−x').

Every contribution is nonnegative. Bounds on the right are the original parent bounds. The identity holds for the common row system, before adding new local cuts, with optimal solves in exact arithmetic. A fractional parent variable has zero reduced cost by complementary slackness. Its direct bound movement therefore contributes zero. The gain is paid elsewhere, through extra coverage of priced rows and movement of other columns away from their preferred bounds. The cycle above illustrates the case where the entire gain comes from row slack.

**Proposed state.** For each hypothetical fixing predict four nonnegative totals, splitting the row term into rows incident to j and all remaining rows, plus the two reduced-cost terms. Their sum predicts the raw gain. Apply the cap and floor only for the controller. This is a compressed description of the successor, insufficient to simulate an arbitrary subsequent branch. Two states with equal total gains can have different decompositions.

**Why this might help.** The predicted state answers additional questions about where the LP incurs cost. The same frozen parent dual supplies both sibling labels, and no child dual or child embedding is required. A direct two-gain model can still be faster or generalise better. Individual terms can change with a different optimal parent dual or child primal. Keep their loss auxiliary, log the basis convention, and treat the sum as the invariant label. If only scalar probe results survive, the components cannot be recovered from those scalars alone. Do not regenerate probes solely for this proposal.

**Implementation implications.** Keep A-3's shortlist and cached context. Encode the signed fixing explicitly. Combine a sparse summary of incident rows with a candidate-specific summary of remote constraints, subject to the existing latency budget. Use parent-only inputs, independent paired sibling targets, and a separate directional loss plus within-parent product ranking. Avoid training solely on clipped logs near zero. A small smooth loss on raw gains normalised by a common parent scale can supplement ranking. A predicted decomposition is neither a feasible primal solution nor a certified dual bound.

## 4. Which work can be skipped?

[Stage 1](../../results/latent_corr/stage1_medium_analysis.txt) and [Stage 2C](../../results/latent_corr/stage2c_medium_analysis.txt) put exact SB3 ahead of A-3 by 0.73 and 0.68 points of gap closure at 1,000 nodes on separate four-instance panels. The tested exact two-step controller lost 0.99 points to SB3 in Stage 2C. The [JEPA review](cutworld-vs-jepa.md) records how copying plus real child observations nearly matched pretrained transitions. These findings favour prediction before acting and a one-step product controller.

- Defer full JEPA pretraining, MCTS, autonomous long rollouts and an RL controller. The tested two-step objective already failed with exact responses. Other objectives remain open.
- Avoid a separate sibling experiment for now. If matched labels already exist, direction sensitivity follows from evaluating the same predictions with correct and swapped target assignments. This cannot establish a runtime gain.
- A deterministic transition f and scalar controller h compose to a scorer h∘f. For one fixed query there is no inherent information advantage over a sufficiently expressive direct predictor on identical inputs. A decomposition that only gets summed could be ordinary auxiliary supervision. Demonstrate utility with matched direct scoring and two-gain controls, and ask whether a distinct successor query can be answered without refitting the transition.
- If one future evaluation is authorised, compare A-3, direct product, direct paired gains, and the structured successor with identical inputs and timing. Include A-3's existing diving on equal terms. Measure equal-time certified dual progress first, matched ordinary LP work second. Include every feature and all six predictions in latency. A final speed claim against SCIP requires the same endpoint and budget. No new run is justified by this derivation alone.

## Primary research and limits of transfer

| Source | Evidence and comparator | Transfer to CutWorld |
|---|---|---|
| [Grimm et al., NeurIPS 2020](https://arxiv.org/pdf/2011.03506) | Characterises equivalence by Bellman updates, compares model learning with maximum likelihood on tasks including Catch and Cart-Pole. | Specify the queries the representation must preserve. The product bound above is narrower. |
| [Schrittwieser et al., Nature 2020](https://arxiv.org/pdf/1911.08265) | MuZero learns policy, value and reward for search in board games and Atari, comparing with AlphaZero and Atari agents. | Task-specific supervision is relevant. Game-tree backups do not define global proof progress. |
| [Sanchez-Gonzalez et al., ICML 2020](https://arxiv.org/pdf/2002.09405) · [code](https://github.com/google-deepmind/deepmind-research/tree/master/learning_to_simulate) | Particle simulation rollout errors depend on message passing depth and training noise. | Pass the intervention through incidence edges, subject to the nonlocal limitation in §2. |
| [Hansen et al., ICLR 2024](https://arxiv.org/pdf/2310.16828) · [code](https://tdmpc2.com) | TD-MPC2 jointly trains latent dynamics and control signals across 104 continuous-control tasks against model-based and model-free agents. | Joint losses are plausible. Continuous-control returns differ from two-child proof obligations. |
| [Assran et al., 2025](https://arxiv.org/pdf/2506.09985) · [code](https://github.com/facebookresearch/vjepa2) | V-JEPA 2-AC predicts patch features under actions and plans toward goal images, including comparisons with Octo and Cosmos. | Preserve action identity and interactions. CutWorld lacks a known goal embedding. |
| [Yang et al., EJOR 2022](https://optimization-online.org/wp-content/uploads/2020/02/7626-1.pdf) | Set Cover Table 13 reports aggregate seconds of 12,759 for default CPLEX, 6,117 for learned SB and 5,995 for learned generalised SB. | Direct learned strong branching is an essential prior and comparator. |
| [Strang et al., PlanB&B, preprint](https://arxiv.org/pdf/2511.09219) | Model-based branching with tree search compared with imitation and RL across four MILP benchmarks including Set Cover. | Prior art for sibling-state planning. No claim of first use or novelty for the proposed decomposition. |

The mathematical arguments in §§1–3 are derived here. No new solver, training, timing or dataset experiments were performed.

### Fit with the [Stage 3A draft](stage3a-plan.md)

The draft already includes matched structural inputs, paired gains and a successor head. Its audit rules out treating the old trajectories as fresh training data. If collection is eventually approved, compute the four totals in §3 while each child primal is live, before discarding it. Store four scalars per resolved child and check the sum against the raw objective change before quantisation. This needs no additional LP solves. The five stored variable rows alone are insufficient. Use the same planned successor head for the auxiliary target if desired. For the immediate question of sibling discrimination, direction swaps on paired gains avoid the sampled full child encodes, though they leave the older checkpoint's embedding fidelity unanswered. Keep the draft unchanged until that trade-off is decided.
