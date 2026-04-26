
# SLIDE 1 — Objective of Topic & Methodology Used

---

## Topic
**Trust Evaluation in Decentralized Machine Learning Using Blockchain-Based Reputation Systems**

---

## Objective

| # | Objective | What It Achieves |
|---|-----------|-----------------|
| O1 | **Multi-Factor Trust Evaluation** | Develop a 5-component trust scoring engine that assesses every client update via contribution accuracy, deviation alignment, historical consistency, variance penalty, and anomaly detection — providing a holistic, real-time trustworthiness score for each participant. |
| O2 | **Dynamic Reputation Management** | Implement an Exponential Moving Average (EMA)-based reputation system with floor enforcement, decay toward uniform prior, and per-round normalization — ensuring stable, fair, and recoverable reputation tracking over time. |
| O3 | **Blockchain-Based Immutable Audit Trail** | Integrate a tamper-evident blockchain ledger using SHA-256 hashing and HMAC signatures with JSON + SQLite persistence — creating a transparent, verifiable, and immutable record of every federated round's trust & reputation data. |
| O4 | **Reputation-Weighted Robust Aggregation** | Replace naive FedAvg with trust-weighted aggregation (plus support for Median, Trimmed Mean, Norm Clipping, and Krum) — so higher-reputation clients have proportionally greater influence on the global model. |
| O5 | **Adversarial Robustness & Privacy** | Simulate and defend against Label Flip, Scaled Poisoning, and Targeted Poisoning attacks while supporting Differential Privacy (DP) noise injection and token-based client authentication. |

---

## Methodology Used

### Overall Approach: Simulation-Based Experimental Research

We implement a complete **Federated Learning (FL) simulation framework** in Python (scikit-learn + NumPy) with modular architecture across 5 layers:

```
┌─────────────────────────────────────────────────────────────────────┐
│                     METHODOLOGY PIPELINE                           │
│                                                                     │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────────┐  │
│  │  DATA     │───▶│  CLIENT  │───▶│  TRUST   │───▶│  REPUTATION  │  │
│  │  LAYER    │    │  TRAINING│    │ EVALUATOR│    │  UPDATER     │  │
│  │          │    │  + Attack │    │  (5-comp)│    │  (EMA+Decay) │  │
│  └──────────┘    └──────────┘    └──────────┘    └──────────────┘  │
│       │                                                │            │
│       │          ┌──────────────┐    ┌─────────────────┘            │
│       │          │  BLOCKCHAIN  │◀───│                              │
│       │          │  LEDGER      │    │                              │
│       │          │ (SHA256+HMAC)│    │                              │
│       │          └──────────────┘    │                              │
│       │                              ▼                              │
│       │          ┌──────────────────────────────────┐              │
│       └─────────▶│  REPUTATION-WEIGHTED AGGREGATION │              │
│                  │  (6 methods: Rep/Uniform/Median/ │              │
│                  │   TrimmedMean/Clipping/Krum)      │              │
│                  └──────────────────────────────────┘              │
└─────────────────────────────────────────────────────────────────────┘
```

### Step-by-Step Methodology

| Step | Phase | Details |
|------|-------|---------|
| 1 | **Data Preparation** | Load dataset (Iris: 150×4×3 / Digits: 1797×64×10), split using IID, Class-Skew, or Dirichlet (α=0.5) partitioning across N clients (default 5). Each client gets isolated train/test splits. |
| 2 | **Client Initialization** | Create Client objects with optional attack configuration (label_flip / scaled_poison / targeted_poison), DP noise (ε-LDP via Gaussian noise σ), and authentication tokens. |
| 3 | **Federated Round Execution** | For each round t ∈ [1, T]: (a) Select clients with fraction f=0.6, (b) Simulate dropout (p=0.1) and stragglers with staleness decay 1/(1+s), (c) Each selected client trains locally on global model, computes weight update Δwᵢ = wᵢ_local - w_global, (d) Apply attack/DP transformations. |
| 4 | **Multi-Factor Trust Evaluation** | Compute 5-component trust score Tᵢ for each client update (detailed in Slide 2). |
| 5 | **Reputation Update** | Update reputation via EMA with decay toward uniform and floor enforcement (detailed in Slide 2). |
| 6 | **Blockchain Recording** | Record round data (accuracy, trust scores, reputation, participants, diagnostics) as a new block with SHA-256 hash linking to previous block + HMAC signature for tamper evidence. |
| 7 | **Global Model Aggregation** | Aggregate client updates using reputation-weighted mean (default) or one of 5 alternative robust aggregation methods. |
| 8 | **Evaluation & Logging** | Evaluate global model accuracy on test set, export metrics (CSV, JSONL), blockchain (JSON, SQLite), and visualizations (accuracy plot, reputation evolution plot). |

### Datasets Used

| Dataset | Samples | Features | Classes | Purpose |
|---------|---------|----------|---------|---------|
| **Iris** | 150 | 4 | 3 | Lightweight validation, fast prototyping |
| **Digits** | 1,797 | 64 | 10 | Higher dimensionality, realistic FL scenario |

### Key Configuration Parameters

| Parameter | Default | Role |
|-----------|---------|------|
| `NUM_CLIENTS` | 5 | Number of FL participants |
| `NUM_ROUNDS` | 10 | Federated learning iterations |
| `ALPHA (α)` | 0.8 | EMA weight for old reputation |
| `BETA (β)` | 0.2 | EMA weight for new trust score |
| `REPUTATION_FLOOR` | 0.01 | Minimum reputation threshold |
| `REPUTATION_DECAY` | 0.02 | Drift toward uniform distribution |
| `CLIENT_FRACTION` | 0.6 | Partial client participation |
| `SPLIT_STRATEGY` | class_skew | Non-IID data distribution |
| `AGGREGATION` | reputation | Trust-weighted aggregation |


---
---


# SLIDE 2 — Mathematical Formulation & Flowchart of Process

---

## A. Trust Score Computation (5-Component Multi-Factor Model)

For each client i in round t, the **composite trust score** Tᵢ is:

```
Tᵢ = 0.45 × Cᵢ + 0.25 × Dᵢ + 0.20 × Hᵢ − 0.05 × Vᵢ − 0.05 × Aᵢ
```

where each component is computed as follows:

### Component 1: Contribution Score Cᵢ (Weight = 0.45)

Measures the **accuracy improvement** a client's update brings to the global model:

```
raw_Cᵢ = Accuracy(G ⊕ Δwᵢ, X_test, y_test) − Accuracy(G, X_test, y_test)
```

Then **min-max normalized** across all clients:

```
Cᵢ = (raw_Cᵢ − min(raw_C)) / (max(raw_C) − min(raw_C))
```

If all values are equal, Cᵢ = 0.5 (neutral).

### Component 2: Deviation/Alignment Score Dᵢ (Weight = 0.25)

Measures how well the client's update aligns with the **consensus update** (average of all valid updates):

```
avg_update = (1/|V|) × Σⱼ∈V Δwⱼ

Dᵢ = cos(Δwᵢ, avg_update) = (Δwᵢ · avg_update) / (‖Δwᵢ‖ × ‖avg_update‖)
```

where V is the set of valid (non-null) updates. Range: [-1, 1], higher = more aligned with peers.

### Component 3: Historical Consistency Score Hᵢ (Weight = 0.20)

Rewards clients whose current behavior is **consistent** with their past performance:

```
μᵢ = mean(history_scores[i])

Hᵢ = max(0, 1 − |Cᵢ − μᵢ|)
```

Penalizes sudden spikes or drops in contribution (erratic behavior indicator). Default = 0.5 for first round.

### Component 4: Variance Penalty Vᵢ (Weight = −0.05)

Penalizes clients with **historically unstable** trust scores:

```
Vᵢ = min(1.0, Var(history_scores[i]))
```

Higher variance → greater penalty. Requires ≥ 2 rounds of history.

### Component 5: Anomaly Penalty Aᵢ (Weight = −0.05)

Uses **z-score on update norms** to detect statistical outliers:

```
z_scoreᵢ = |‖Δwᵢ‖ − μ_norm| / σ_norm

Aᵢ = { 1.0  if z_scoreᵢ > 2.5
      { 0.0  otherwise
```

Detects scaled poisoning attacks and abnormally large/small updates.

### Final Trust Score

```
Tᵢ = clamp(0.45·Cᵢ + 0.25·Dᵢ + 0.20·Hᵢ − 0.05·Vᵢ − 0.05·Aᵢ,  0, 1)
```

---

## B. Reputation Update Formula (EMA with Decay + Floor)

For each client i, the reputation Rᵢ is updated each round:

### Step 1: EMA Update

```
R'ᵢ = α × Rᵢ_old + β × T̃ᵢ
```

where T̃ᵢ is the min-max normalized trust score and α = 0.8, β = 0.2.

### Step 2: Decay Toward Uniform Prior

Prevents long-term lock-in and allows rehabilitation of penalized clients:

```
R''ᵢ = (1 − δ) × R'ᵢ + δ × (1/N)
```

where δ = 0.02 (decay rate) and N = number of clients.

### Step 3: Floor Enforcement

Prevents any client from reaching zero influence:

```
R'''ᵢ = max(ε_floor, min(1.0, R''ᵢ))
```

where ε_floor = 0.01.

### Step 4: Normalization

Ensures reputation forms a valid probability distribution:

```
Rᵢ_final = R'''ᵢ / Σⱼ R'''ⱼ
```

---

## C. Reputation-Weighted Aggregation Formula

Global model update using trust-based weighting:

```
w_global(t+1) = w_global(t) + Σᵢ (Rᵢ / Σⱼ Rⱼ) × Δwᵢ
```

Compared to **standard FedAvg** (uniform weighting):

```
w_global(t+1) = w_global(t) + (1/N) × Σᵢ Δwᵢ     ← gives equal weight to malicious clients!
```

---

## D. Blockchain Integrity Mechanism

Each block Bₖ stores:
```
Bₖ = { index, timestamp, data_payload, previous_hash, hash, signature }
```

**Hash computation:**
```
Bₖ.hash = SHA-256(JSON(index ‖ timestamp ‖ data ‖ prev_hash))
```

**HMAC Signature (tamper evidence):**
```
Bₖ.signature = HMAC-SHA256(secret_key, JSON(index ‖ timestamp ‖ data ‖ prev_hash))
```

**Chain Validity Check:**
```
∀ k ∈ [1, K]:
   Bₖ.hash == SHA-256(Bₖ.payload)           ← integrity
   Bₖ.prev_hash == Bₖ₋₁.hash                ← chain linkage
   Bₖ.signature == HMAC(key, Bₖ.payload)     ← authenticity
```

---

## E. Additional Mathematical Formulations

### Staleness Decay (Asynchronous FL)
```
Δwᵢ_decayed = Δwᵢ × 1/(1 + sᵢ)
```
where sᵢ ∈ [1, max_staleness] is the staleness factor.

### Norm Clipping (Byzantine Defense)
```
Δwᵢ_clipped = Δwᵢ × min(1, C_max / ‖Δwᵢ‖)
```

### Trimmed Mean Aggregation
```
TrimmedMean = (1/(N-2k)) × Σᵢ₌ₖ₊₁ᴺ⁻ᵏ sort(Δwᵢ)    where k = ⌊trim_ratio × N⌋
```

### Krum Selection (Byzantine-Robust)
```
Score(i) = Σⱼ∈nearest(N-f-2) ‖Δwᵢ − Δwⱼ‖²

Selected = argmin_i Score(i)
```

### DP Noise Injection (Local Differential Privacy)
```
Δwᵢ_private = Δwᵢ + N(0, σ²I)
```

---

## F. Process Flowchart

```
                    ┌──────────────────────┐
                    │   START SIMULATION   │
                    └──────────┬───────────┘
                               ▼
                    ┌──────────────────────┐
                    │  Load Dataset        │
                    │  (Iris / Digits)     │
                    └──────────┬───────────┘
                               ▼
                    ┌──────────────────────┐
                    │  Split Data Across   │
                    │  N Clients           │
                    │  (IID/ClassSkew/     │
                    │   Dirichlet)         │
                    └──────────┬───────────┘
                               ▼
                    ┌──────────────────────┐
                    │  Initialize Clients  │
                    │  + Global Model      │
                    │  + Blockchain        │
                    │  + Reputation = 1/N  │
                    └──────────┬───────────┘
                               ▼
               ┌───────────────────────────────┐
               │     FOR round = 1 to T        │
               │  ┌─────────────────────────┐  │
               │  │ Select Clients (f=0.6)  │  │
               │  │ w/ Dropout + Stragglers │  │
               │  └────────────┬────────────┘  │
               │               ▼               │
               │  ┌─────────────────────────┐  │
               │  │ Local Training          │  │
               │  │ Δwᵢ = w_local - w_global│  │
               │  │ + Attack/DP transforms  │  │
               │  └────────────┬────────────┘  │
               │               ▼               │
               │  ┌─────────────────────────┐  │
               │  │ TRUST EVALUATION        │  │
               │  │ Tᵢ = 0.45C + 0.25D +   │  │
               │  │ 0.20H − 0.05V − 0.05A  │  │
               │  └────────────┬────────────┘  │
               │               ▼               │
               │  ┌─────────────────────────┐  │
               │  │ REPUTATION UPDATE       │  │
               │  │ EMA → Decay → Floor     │  │
               │  │ → Normalize             │  │
               │  └────────────┬────────────┘  │
               │               ▼               │
               │  ┌─────────────────────────┐  │
               │  │ BLOCKCHAIN RECORD       │  │
               │  │ SHA256 + HMAC Block     │  │
               │  └────────────┬────────────┘  │
               │               ▼               │
               │  ┌─────────────────────────┐  │
               │  │ WEIGHTED AGGREGATION    │  │
               │  │ w = Σ(Rᵢ/ΣR) × Δwᵢ    │  │
               │  └────────────┬────────────┘  │
               │               ▼               │
               │  ┌─────────────────────────┐  │
               │  │ Evaluate Global Model   │  │
               │  │ Accuracy on Test Set    │  │
               │  └─────────────────────────┘  │
               └───────────────┬───────────────┘
                               ▼
                    ┌──────────────────────┐
                    │  Export Results       │
                    │  • CSV Metrics        │
                    │  • Blockchain JSON/DB │
                    │  • Plots (Acc + Rep)  │
                    │  • Summary JSON       │
                    └──────────────────────┘
```

---
---


# SLIDE 3 — Statistical analysis & complexity analysis for Comparision with existing work: which you will do.

---

## A. Statistical Analysis (What we will measure & report)

**1. Accuracy Evolution:**
We will track global test accuracy per round (Round 1 to 10) on Iris and Digits datasets, comparing the convergence curve under adversarial conditions (e.g., 20% poisoned nodes).

**2. Reputation Trajectories:**
We will plot the EMA reputation vectors of honest vs. malicious clients. We will demonstrate that our system successfully isolates bad actors (pushing their scores to the floor of 0.01) within 1-2 rounds.

**3. Component Ablation:**
We will analyze the 5 diagnostic components (Contribution, Deviation, Consistency, Variance, Anomaly) to empirically show which factor efficiently caught which type of attack (e.g., Anomaly detecting Scaled Poison).

---

## B. Complexity Analysis (System Overhead)

**1. Time Complexity (Server-Side):**
Trust evaluation dominates at **O(N × d × |X_test|)**. This scales linearly with clients, unlike Krum which requires **O(N² × d)** for pairwise distance calculations.

**2. Communication Load:**
Uplink/Downlink remains exactly identical to standard FedAvg: **O(N × d)** per round. No extra messaging overhead is introduced.

**3. Storage & Blockchain Overhead:**
The ledger adds minimal **O(1)** payload storage per round. By using SHA-256 + HMAC instead of Proof-of-Work, we completely eliminate heavy consensus computational overheads seen in existing BlockFL literature.

---

## C. Comparison with Existing Work (What we will execute and prove)

We will run comparative simulations against established baselines to empirically prove our system's superiority:

| Baseline to Compare | What We Will Run in Simulator | What We Will Prove |
|---------------------|-------------------------------|--------------------|
| **FedAvg (McMahan)** | Uniform weighting with 20% malicious nodes | FedAvg will collapse (accuracy drops ~25%); our system will sustain >90%. |
| **Krum (Blanchard)** | Distance-based robust aggregation | Our reputation method achieves better "clean" accuracy and vastly faster runtime than Krum's O(N²) sorting. |
| **Median / Trimmed** | Coordinate-wise robust statistics | Our multi-factor EMA approach provides better long-term convergence by tracking historical trustworthiness. |

---

## D. Final Viva Defense Statement

> *"Rather than just building a system, we will systematically benchmark our 5-factor trust aggregator against classic FedAvg and Byzantine-robust Krum. We will prove via our generated statistics that we achieve higher accuracy under attack than FedAvg, and faster execution time than Krum, all while providing a mathematically sound and immutable audit trail."*

---

## E. Key Formulas Summary (Quick Reference)

```
┌────────────────────────────────────────────────────────────────────────┐
│                        FORMULA QUICK REFERENCE                        │
│                                                                        │
│  Trust Score:                                                          │
│    Tᵢ = 0.45·Cᵢ + 0.25·Dᵢ + 0.20·Hᵢ − 0.05·Vᵢ − 0.05·Aᵢ          │
│                                                                        │
│  Reputation Update:                                                    │
│    R' = α·R_old + β·T̃    (EMA)                                       │
│    R'' = (1−δ)·R' + δ/N   (Decay)                                     │
│    R_final = max(ε, R'') / Σ max(ε, R''ⱼ)   (Floor + Normalize)      │
│                                                                        │
│  Aggregation:                                                          │
│    w(t+1) = w(t) + Σᵢ (Rᵢ/ΣRⱼ) × Δwᵢ                               │
│                                                                        │
│  Blockchain:                                                           │
│    Bₖ.hash = SHA256(payload)                                           │
│    Bₖ.sig  = HMAC-SHA256(key, payload)                                 │
│    Valid iff ∀k: hash✓ ∧ chain✓ ∧ sig✓                                │
│                                                                        │
│  Parameters: α=0.8, β=0.2, δ=0.02, ε=0.01, z_thresh=2.5             │
└────────────────────────────────────────────────────────────────────────┘
```

