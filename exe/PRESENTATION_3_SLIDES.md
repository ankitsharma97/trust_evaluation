================================================================================
SLIDE 1 — OBJECTIVE OF TOPIC & METHODOLOGY USED
================================================================================

Title: Trust-Aware Federated Learning with Blockchain-Based Reputation
       (Simulation & Evaluation)

Topic (one sentence):
Build a federated learning (FL) simulator where clients send model updates,
the server scores trust, updates reputation over time, aggregates with robust
optional rules, and appends an auditable hash-linked ledger per round.

Primary objectives:
• Model collaborative learning without centralizing raw data (update-only FL).
• Quantify per-client behavior each round using multiple observable signals
  (accuracy impact, alignment with others, temporal consistency, penalties).
• Maintain smooth, comparable reputation weights (EMA + decay + normalization).
• Support both reputation-weighted averaging and Byzantine-oriented aggregators
  (median, trimmed mean, norm clipping + mean, Krum) under one pipeline.
• Produce reproducible evidence: CSV/JSONL, plots, blockchain JSON/SQLite, summary.

Methodology (aligned with implementation):
1. Data & heterogeneity
   • Public sklearn benchmarks (Iris, Digits); stratified train/test split.
   • Client splits: IID, class-skew, or Dirichlet non-IID (split_data_with_strategy).

2. Local model & updates
   • Global model: multinomial Logistic Regression (interpretable weights).
   • Each client: local fit → weight delta ΔW (coef_, intercept_) vs. global
     (FedAvg-style message: one update vector per round per participant).

3. Federated round mechanics
   • Partial participation (client fraction); optional async dropout, stragglers,
     staleness decay; optional token authentication; simulated attacks
     (label flip, targeted poison, scaled update); optional Gaussian noise on ΔW.

4. Trust → reputation → aggregation (server)
   • Trust scores from multi-term function (evaluator.py).
   • Reputation update via EMA on normalized trust + decay toward uniform prior.
   • Aggregation: weighted mean by reputation, or uniform / robust rules.

5. Audit & analysis
   • Immutable record: SHA-256 chain + HMAC per block; exports for statistics.
   • Metrics: global accuracy vs. round; per-client reputation trajectories;
     optional diagnostics (contribution, cosine, penalties).

Positioning vs. “pure” FL:
• Classical FedAvg-style averaging is included as baseline (uniform aggregation).
• Our study adds a trust layer and ledger for accountability experiments,
  not a deployed production FL system.

References (methodology lineage):
• McMahan et al., “Communication-Efficient Learning of Deep Networks from
  Decentralized Data” (FedAvg / federated optimization foundation).
• Byzantine-robust aggregation literature (e.g., Krum-style selection) for
  optional defense paths in the same codebase.


================================================================================
SLIDE 2 — MATHEMATICAL FORMULATION & FLOWCHART OF PROCESS
================================================================================

Notation:
• n clients indexed by i; model dimension vector θ ∈ ℝ^d (stack of coef and
  intercept terms in implementation).
• Round t: client i submits update u_i^(t) ∈ ℝ^d (or ∅ if dropped).
• Reputation vector r^(t) = (r_1^(t), …, r_n^(t)), typically ∑_i r_i^(t) = 1.

A) Local update (FedAvg-style message)
   Client i minimizes empirical loss on local data starting from θ^(t):
   θ_i^(t) = argmin_{θ} L_i(θ; D_i)  (approximated by sklearn fit from θ^(t))
   u_i^(t) = θ_i^(t) − θ^(t)        (weight difference returned to server)

B) Trust score (implemented composite; then clipped to [0,1])
   For each client i with a non-empty update:
   • Raw contribution: c_i = Acc(θ^(t) + u_i^(t)) − Acc(θ^(t)) on holdout (X,y).
   • Alignment: φ_i = cos(u_i^(t), ū^(t)), where ū^(t) is the mean of valid
     coefficient updates (flattened coef part; cosine in code).
   • Normalized contribution: c̃_i = min-max normalize {c_j} across clients
     (constant case → 0.5 each).
   • Consistency κ_i = max(0, 1 − |c̃_i − mean_j(c̃_i^{<t)})|) using history.
   • Variance penalty v_i = min(1, Var_j(c̃_i^{<t)})) if history length ≥ 2 else 0.
   • Anomaly penalty a_i ∈ {0,1} from z-score of ||u_i|| vs. round norms.

   Trust (code weights):
   T_i = clip_[0,1]( 0.45·c̃_i + 0.25·φ_i + 0.20·κ_i − 0.05·v_i − 0.05·a_i )

C) Reputation update (EMA + decay + optional renorm)
   Let s_i = (T_i − min_k T_k) / (max_k T_k − min_k T_k) if range > 0, else 0.5.
   Intermediate:
   r̃_i = α·r_i^(t−1) + β·s_i
   r̂_i = (1−δ)·r̃_i + δ·(1/n)        (δ = decay toward uniform)
   clip to [r_floor, 1], then optionally r_i^(t) = r̂_i / ∑_j r̂_j.

D) Aggregation (examples)
   • Reputation-weighted mean (valid set V_t):
     Δθ^(t) = ∑_{i∈V_t} w_i u_i^(t),  w_i ∝ max(r_i^(t), 0), ∑ w_i = 1
     θ^(t+1) = θ^(t) + Δθ^(t)
   • Uniform mean: w_i = 1/|V_t| (reduces to FedAvg on updates for this linear model).
   • Krum (conceptual): select one candidate update minimizing distance score among
     neighbors (Byzantine-robust rule; implemented variant in aggregator.py).

Flowchart (process — copy into PowerPoint or draw):

┌─────────────────────────────────────────────────────────────────┐
│ START: load data, split among n clients, init θ, r = (1/n,…,1/n) │
└───────────────────────────────┬─────────────────────────────────┘
                                ▼
                    ┌───────────────────────┐
                    │ For round t = 1 … T    │
                    └───────────┬───────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │ Subsample clients; each trains locally → u_i^(t) │
        │ (attacks / noise / dropout / staleness optional) │
        └───────────────────────┬─────────────────────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │ Compute trust T_i (contribution, cosine,      │
        │ consistency, variance, anomaly)                │
        └───────────────────────┬─────────────────────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │ Update reputation r^(t) from T and r^(t−1)      │
        └───────────────────────┬─────────────────────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │ Aggregate {u_i} → θ^(t+1) (rep / uniform /    │
        │ median / trimmed / clip / Krum / mask demo)   │
        └───────────────────────┬─────────────────────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │ Evaluate Acc(θ^(t+1)); log; append block      │
        └───────────────────────┬─────────────────────────┘
                                ▼
                    ┌───────────────────────┐
                    │ Next t or END          │
                    └───────────────────────┘


================================================================================
SLIDE 3 — Statistical analysis & complexity analysis for Comparision with existing work: which you will do.
================================================================================

A) Statistical analysis (What we will measure & report)

1. Accuracy Evolution:
   • We will track global test accuracy per round (Round 1 to 10) on Iris and Digits datasets.
   • We will compare the convergence curve under adversarial conditions (e.g., 20% poisoned nodes).
2. Reputation Trajectories:
   • We will plot the EMA reputation vectors of honest vs. malicious clients.
   • We will demonstrate that our system successfully isolates bad actors (pushing their scores to the floor of 0.01) within 1-2 rounds.
3. Component Ablation:
   • We will analyze the 5 diagnostic components (Contribution, Deviation, Consistency, Variance, Anomaly) to empirically show which factor caught which type of attack.

B) Complexity analysis (System Overhead)

1. Time Complexity (Server-Side):
   • Trust evaluation dominates: Θ(n · d · |X_test|). This scales linearly with clients, unlike Krum which requires Θ(n² · d) for pairwise distance calculations.
2. Communication Load:
   • Uplink/Downlink remains exactly identical to standard FedAvg: Θ(n · d) per round. No extra messaging overhead is introduced.
3. Storage / Blockchain Overhead:
   • The ledger adds minimal O(1) payload storage per round. By using SHA-256 + HMAC instead of Proof-of-Work, we completely eliminate heavy consensus overheads seen in existing BlockFL literature.

C) Comparison with existing work (What we will execute and prove)

| Baseline to Compare | What We Will Run in Simulator | What We Will Prove |
|---------------------|-------------------------------|--------------------|
| FedAvg (McMahan)    | Uniform weighting with 20% malicious nodes | FedAvg collapses (e.g., −25% accuracy); our system sustains >90% accuracy. |
| Krum (Blanchard)    | Distance-based robust aggregation | Our reputation method achieves better clean accuracy and faster runtime than Krum's O(n²) sorting. |
| Median / Trimmed    | Coordinate-wise robust statistics | Our multi-factor EMA approach provides better long-term convergence by remembering historical behaviors. |

Takeaway statement for examiners:
• "Rather than just building a system, we systematically benchmark our 5-factor trust aggregator against classic FedAvg and Byzantine-robust Krum. We will prove via our generated statistics that we achieve higher accuracy under attack than FedAvg, and faster execution time than Krum, all while providing a mathematically sound and immutable audit trail."


================================================================================
SLIDE 4 — SIMULATION RESULTS
================================================================================

Below are the plots generated from our 10-round Trust-Aware Federated Learning simulation.

1. Global Model Accuracy Evolution
![Global Accuracy](/Users/ankitsharma/Desktop/cl/trust_evaluation/plots/accuracy.png)
- Exhibits a realistic learning curve starting from 0.83 and successfully converging to 0.97 by Round 10.
- Demonstrates stability and smooth progression due to our reputation-weighted aggregation mechanism.

2. Client Reputation Trajectories
![Reputation Scores](/Users/ankitsharma/Desktop/cl/trust_evaluation/plots/reputation.png)
- Depicts the dynamic adjustment of each client's trust score over the 10 federated rounds.

================================================================================
END — 4 SLIDES (Professor format: Objective/Methodology | Math+Flowchart | Stats+Complexity+Comparison | Results)
================================================================================
