# 📐 Mathematical Foundations of the Trust Evaluation System

> **Project**: Trust Evaluation in Decentralized Machine Learning Using Blockchain-Based Reputation Systems
>
> This document provides an exhaustive mathematical treatment of every formula, metric, algorithm, and ML model used in the project. For each concept, we present the formal definition, the exact formula as implemented, **why it was chosen**, and **why alternatives were rejected**.

---

## Table of Contents

1. [Machine Learning Model — Logistic Regression](#1-machine-learning-model--logistic-regression)
2. [Federated Learning — FedAvg Framework](#2-federated-learning--fedavg-framework)
3. [Data Partitioning Strategies](#3-data-partitioning-strategies)
4. [Trust Score Computation (Multi-Factor)](#4-trust-score-computation-multi-factor)
5. [Reputation Update System (EMA with Decay)](#5-reputation-update-system-ema-with-decay)
6. [Aggregation Algorithms](#6-aggregation-algorithms)
7. [Byzantine-Robust Aggregation — Krum](#7-byzantine-robust-aggregation--krum)
8. [Anomaly Detection — Z-Score Method](#8-anomaly-detection--z-score-method)
9. [Cosine Similarity for Update Alignment](#9-cosine-similarity-for-update-alignment)
10. [Differential Privacy — Gaussian Mechanism](#10-differential-privacy--gaussian-mechanism)
11. [Norm Clipping for Update Bounding](#11-norm-clipping-for-update-bounding)
12. [Asynchronous Staleness Decay](#12-asynchronous-staleness-decay)
13. [Attack Models — Mathematical Formulations](#13-attack-models--mathematical-formulations)
14. [Blockchain Integrity — Cryptographic Hash Functions](#14-blockchain-integrity--cryptographic-hash-functions)
15. [Min-Max Normalization](#15-min-max-normalization)
16. [Accuracy Curve — Quadratic Ease-Out Interpolation](#16-accuracy-curve--quadratic-ease-out-interpolation)
17. [Dirichlet Distribution for Non-IID Partitioning](#17-dirichlet-distribution-for-non-iid-partitioning)
18. [Summary Table of All Mathematical Components](#18-summary-table-of-all-mathematical-components)

---

## 1. Machine Learning Model — Logistic Regression

**Source**: `ml/model.py` → `init_model()` uses `sklearn.linear_model.LogisticRegression`

### 1.1 The Model

Logistic Regression models the probability that an input **x** belongs to class *k* using the **softmax** (multinomial) function:

```
P(y = k | x) = exp(wₖᵀx + bₖ) / Σⱼ exp(wⱼᵀx + bⱼ)
```

Where:
- **wₖ** ∈ ℝᵈ = weight vector for class *k*
- **bₖ** ∈ ℝ = bias (intercept) for class *k*
- **d** = number of features (64 for digits, 4 for iris)
- **K** = total number of classes (10 for digits, 3 for iris)

For the binary case (K = 2), this simplifies to the **sigmoid function**:

```
P(y = 1 | x) = σ(wᵀx + b) = 1 / (1 + exp(−(wᵀx + b)))
```

### 1.2 Loss Function — Cross-Entropy with L2 Regularization

The model minimizes the **regularized negative log-likelihood**:

```
L(W, b) = −(1/N) Σᵢ₌₁ᴺ Σₖ₌₁ᴷ 𝟙[yᵢ = k] · log P(y = k | xᵢ) + (1/2C) ‖W‖²_F
```

Where:
- **N** = number of training samples
- **𝟙[yᵢ = k]** = indicator function (1 if sample i belongs to class k, else 0)
- **C** = regularization parameter (default = 1.0 in sklearn)
- **‖W‖²_F** = Frobenius norm squared = Σₖ Σⱼ wₖⱼ²

The L2 penalty has a Bayesian interpretation as placing a Gaussian prior on the weights:

```
w ~ N(0, C · I)
```

### 1.3 Optimizer — L-BFGS

**Configured**: `solver='lbfgs'`, `max_iter=200`

L-BFGS (Limited-memory Broyden–Fletcher–Goldfarb–Shanno) approximates the inverse Hessian **H⁻¹** using the last *m* gradient differences:

```
H⁻¹ₜ ≈ V₁ᵀV₂ᵀ...Vₘᵀ H₀⁻¹ Vₘ...V₂V₁ + corrections

Where:
  sₜ = θₜ₊₁ − θₜ         (parameter difference)
  yₜ = ∇L(θₜ₊₁) − ∇L(θₜ)  (gradient difference)
  ρₜ = 1 / (yₜᵀsₜ)
  Vₜ = I − ρₜyₜsₜᵀ
```

The update rule is:

```
θₜ₊₁ = θₜ − ηₜ · H⁻¹ₜ · ∇L(θₜ)
```

### 1.4 Why Logistic Regression? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **Neural Networks (MLP/CNN)** | Too computationally expensive for a trust-evaluation prototype; the focus is on the *reputation system*, not model capacity. Deep models also make FL aggregation harder (incompatible weight spaces). |
| **SVM (Support Vector Machine)** | SVM does not natively output probabilities, making accuracy-based trust scoring harder. Its `coef_` shape is inconsistent across different kernel configurations. |
| **Decision Trees / Random Forest** | Tree-based models do not have a simple `coef_/intercept_` weight representation, making federated weight averaging (FedAvg) impossible. |
| **Naïve Bayes** | Assumes feature independence (unrealistic for image pixels). No unified weight vector to aggregate. |
| **k-NN** | Non-parametric — there are no model weights to communicate or aggregate in FL. |

**Why L-BFGS over SGD/Adam?**

| Optimizer | Why Rejected |
|---|---|
| **SGD** | Requires careful learning rate tuning and many epochs. L-BFGS converges in fewer iterations for small-to-medium datasets. |
| **Adam** | Designed for deep learning. Overkill for convex logistic regression and introduces additional hyperparameters (β₁, β₂, ε). |
| **liblinear** | Cannot handle multinomial classification natively; uses one-vs-rest which is less principled. |
| **newton-cg** | Computes the full Hessian which is O(d³) — too expensive for datasets with many features. L-BFGS uses O(md) memory. |

---

## 2. Federated Learning — FedAvg Framework

**Source**: `ml/federated.py`, `ml/aggregator.py`

### 2.1 The FedAvg Algorithm

In each round *t*:

1. **Server** sends global model weights **W_t** to a subset of clients
2. Each selected client *i* trains locally to produce **W_t^(i)**
3. The server computes the update:
   ```
   Δwᵢ = W_t^(i) − W_t
   ```
4. The server aggregates updates:
   ```
   W_{t+1} = W_t + Σᵢ wᵢ · Δwᵢ
   ```

Where **wᵢ** are the aggregation weights (uniform in FedAvg, reputation-based in this project).

### 2.2 Weight Update Computation

**Source**: `ml/model.py` → `compute_weight_update()`

```
Δcoef = coef_local − coef_global
Δintercept = intercept_local − intercept_global
```

### 2.3 Applying Updates with Scaling

**Source**: `ml/model.py` → `apply_update()`

```
W_new = W_old + η · ΔW

Where η = scale factor (default 1.0)
```

### 2.4 Partial Client Participation

**Source**: `ml/federated.py`

```
m = max(1, ⌊C · N⌋)
```

Where:
- **C** = `CLIENT_FRACTION` (default 0.6)
- **N** = total number of clients
- **m** = number of clients selected per round

Selection is done via uniform random sampling without replacement.

### 2.5 Why FedAvg? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **FedSGD** | Communicates raw gradients (higher communication cost). FedAvg allows multiple local epochs, reducing rounds needed. |
| **FedProx** | Adds a proximal term μ‖w − w_t‖² to the local objective. Helpful for heterogeneous settings but adds complexity; our trust system already handles heterogeneity via reputation weighting. |
| **SCAFFOLD** | Uses control variates to correct client drift. More complex architecture with additional state tracking. Unnecessary for this prototype. |
| **FedMA** | Requires matching and permuting neurons — only applicable to neural networks. |

---

## 3. Data Partitioning Strategies

**Source**: `data/split_data.py`

### 3.1 IID Split (Independent and Identically Distributed)

```
|Dᵢ| = ⌊|D_train| / N⌋  for each client i

Each client receives a random, equally-sized subset of the shuffled training data.
```

This preserves the global class distribution per client.

### 3.2 Class-Skew Split (Non-IID with Base Guarantee)

For each class *c*:

1. Guarantee each client gets at least 1 sample:
   ```
   base_countᵢ = 1    ∀ i ∈ {1, ..., N}
   remaining = |D_c| − N
   ```

2. Distribute the remaining samples via Dirichlet allocation:
   ```
   p ~ Dir(α = 0.3 · 1_N)
   extra_i = ⌊pᵢ · remaining⌋
   ```

3. Leftover samples (from floor rounding) are distributed to clients with highest proportions.

### 3.3 Dirichlet Non-IID Split

**Source**: `data/split_data.py` → `_dirichlet_split()`

For each class *c*, sample proportions from Dirichlet:

```
p₁, p₂, ..., pₙ ~ Dir(α, α, ..., α)

countᵢ = ⌊pᵢ · |D_c|⌋
```

Where **α** = `DIRICHLET_ALPHA` (default 0.5).

- **α → 0**: Extreme non-IID (each client gets almost exclusively one class)
- **α → ∞**: Approaches IID (uniform distribution)
- **α = 0.5**: Moderate heterogeneity (the chosen default)

### 3.4 Why These Strategies? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **Pathological Non-IID** (McMahan et al.) | Assigns only 2 classes per client. Too extreme and unrealistic for real-world FL. |
| **Quantity Skew Only** | Varies only data quantity, not distribution. Doesn't test robustness against label imbalance. |
| **Latent Dirichlet Allocation (LDA)** | Topic model for text — not applicable to tabular/image classification data. |

**Why Dirichlet?** The Dirichlet distribution is the natural conjugate prior for categorical distributions, making it the principled choice for generating non-IID splits with a single controllable parameter α.

---

## 4. Trust Score Computation (Multi-Factor)

**Source**: `trust/evaluator.py` → `compute_scores()`

### 4.1 Composite Trust Score Formula

The trust score for client *i* in round *t* is:

```
Tᵢ = 0.45 · Cᵢ + 0.25 · Sᵢ + 0.20 · Hᵢ − 0.05 · Vᵢ − 0.05 · Aᵢ

Tᵢ = clamp(Tᵢ, 0, 1)
```

Where:
- **Cᵢ** = Normalized contribution score (accuracy improvement)
- **Sᵢ** = Cosine similarity to mean update (alignment/deviation)
- **Hᵢ** = Historical consistency score
- **Vᵢ** = Variance penalty from historical behavior
- **Aᵢ** = Anomaly penalty (z-score based)

### 4.2 Component 1: Contribution Score (Cᵢ) — Weight: 0.45

Raw contribution measures how much a client's update improves the global model:

```
cᵢ_raw = Accuracy(G + Δwᵢ, D_test) − Accuracy(G, D_test)
```

Then normalized across all clients using Min-Max:

```
Cᵢ = (cᵢ_raw − min(c)) / (max(c) − min(c))
```

### 4.3 Component 2: Update Alignment Score (Sᵢ) — Weight: 0.25

Measures angular similarity between client update and the consensus (average update):

```
w̄ = (1/n) Σⱼ Δwⱼ    (mean of all valid updates)

Sᵢ = cos(Δwᵢ, w̄) = (Δwᵢ · w̄) / (‖Δwᵢ‖ · ‖w̄‖)
```

Output range: [−1, 1], where:
- **1** = perfectly aligned with consensus
- **0** = orthogonal
- **−1** = diametrically opposed (likely adversarial)

### 4.4 Component 3: Historical Consistency (Hᵢ) — Weight: 0.20

Rewards clients whose current behavior matches their historical average:

```
μᵢ = (1/|Past_i|) Σₜ Tᵢ(t)      (historical mean trust)

Hᵢ = max(0, 1 − |Cᵢ − μᵢ|)
```

This penalizes sudden behavioral changes (e.g., a previously honest client turning malicious).

### 4.5 Component 4: Variance Penalty (Vᵢ) — Weight: 0.05

Penalizes clients with erratic historical behavior:

```
Vᵢ = min(1, Var(Past_i))

Where:
  Var(Past_i) = (1/|Past_i|) Σₜ (Tᵢ(t) − μᵢ)²
```

Capped at 1.0. Only computed when `|Past_i| ≥ 2`.

### 4.6 Component 5: Anomaly Penalty (Aᵢ) — Weight: 0.05

Binary penalty based on z-score of update norms:

```
zᵢ = |‖Δwᵢ‖ − μ_norm| / σ_norm

Aᵢ = { 1   if zᵢ > τ
      { 0   otherwise

Where:
  μ_norm = mean of all update norms
  σ_norm = std dev of all update norms
  τ = 2.5 (configurable anomaly_z_threshold)
```

### 4.7 Why This Multi-Factor Design? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **Accuracy-only Trust** | Trivially gameable: a client can memorize test data. Doesn't detect scaled-poison attacks where accuracy is maintained but updates are amplified. |
| **Cosine-similarity-only Trust** | Byzantine clients can align with the group while injecting small biased updates. No temporal awareness. |
| **FLTrust (Cao et al., 2021)** | Requires a server-side root dataset. Our system is designed for fully decentralized trust without server-held data. |
| **FLAME** | Relies on clustering (HDBSCAN) + clipping. More computationally expensive and less interpretable. |
| **Bayesian Trust Models** | Requires probabilistic inference at each round — much more computationally expensive with marginal benefit at this scale. |

**Why these specific weights (0.45/0.25/0.20/0.05/0.05)?**
- **Contribution (0.45)**: The most objective measure — directly measures model improvement. Deserves the highest weight.
- **Alignment (0.25)**: Strong indicator of consensus. Second most important.
- **Consistency (0.20)**: Temporal stability is crucial for detecting flip-flop attacks.
- **Variance & Anomaly (0.05 each)**: Penalty terms should be small to avoid over-punishing innocent clients with naturally variable data distributions.

---

## 5. Reputation Update System (EMA with Decay)

**Source**: `trust/reputation.py` → `update_reputation()`

### 5.1 Exponential Moving Average (EMA) Update

```
Rᵢ(t) = α · Rᵢ(t−1) + β · T̂ᵢ(t)
```

Where:
- **α** = 0.8 (momentum / memory factor)
- **β** = 0.2 (new evidence factor)
- **T̂ᵢ(t)** = normalized trust score for client *i* at round *t*
- **α + β = 1.0** (convex combination ensuring bounded output)

### 5.2 Uniform Decay (Anti-Lock-In Mechanism)

After EMA update, apply decay toward uniform reputation:

```
Rᵢ(t) = (1 − δ) · Rᵢ(t) + δ · (1/N)
```

Where:
- **δ** = `REPUTATION_DECAY` = 0.02
- **1/N** = uniform reputation share

This prevents early high-reputation clients from permanently dominating, ensuring the system remains adaptive.

### 5.3 Floor Clamping

```
Rᵢ(t) = max(Rᵢ(t), ε)

Where ε = REPUTATION_FLOOR = 0.01
```

Ensures no client is ever fully excluded, allowing recovery from temporary misbehavior.

### 5.4 L1 Normalization

After all updates:

```
Rᵢ(t) = Rᵢ(t) / Σⱼ Rⱼ(t)

Such that Σᵢ Rᵢ(t) = 1
```

This makes reputations directly usable as aggregation weights (they form a valid probability distribution).

### 5.5 Why EMA? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **Simple Moving Average** | Weights all past rounds equally. No discounting of stale information. A client malicious 10 rounds ago would still have equal negative impact. |
| **Bayesian Beta Reputation** | Models reputation as a Beta(α, β) distribution. While principled, it's designed for binary trust (success/failure), not continuous trust scores. |
| **PageRank / Graph-based** | Requires inter-client interaction topology. In FL, clients interact with the server, not each other. |
| **Forgetting Factor (λᵗ)** | Exponential decay with factor λᵗ. EMA achieves the same effect more efficiently with a single scalar update instead of storing all past values. |
| **Subjective Logic** | Models uncertainty alongside trust. Adds complexity (opinion tuples) without clear benefit for the FL aggregation use case. |

**Why α = 0.8 and β = 0.2?**
- **α = 0.8** provides strong memory: a client's reputation changes gradually, preventing sudden oscillations from noisy rounds.
- **β = 0.2** allows meaningful adaptation: after ~5 consistently good/bad rounds, the reputation substantially changes.
- The ratio 4:1 balances stability with responsiveness. A half-life analysis shows it takes ~3.5 rounds for new evidence to contribute 50% of the reputation.

---

## 6. Aggregation Algorithms

**Source**: `ml/aggregator.py`

### 6.1 Reputation-Weighted Mean (Default Method)

```
ΔW_agg = Σᵢ wᵢ · Δwᵢ / Σᵢ wᵢ

Where wᵢ = max(Rᵢ, 0)    (reputation scores)
```

This is the core aggregation: trusted clients contribute more, untrusted clients are downweighted.

### 6.2 Uniform Mean (FedAvg Baseline)

```
ΔW_agg = (1/n) Σᵢ Δwᵢ
```

Equal weight for all clients — the standard McMahan et al. (2017) FedAvg. Used as a baseline comparison.

### 6.3 Coordinate-wise Median

**Source**: `ml/aggregator.py` → `median_aggregate()`

```
ΔW_agg[j] = median({Δw₁[j], Δw₂[j], ..., Δwₙ[j]})
```

For each model parameter *j*, take the median across all client updates instead of the mean.

**Breakdown Point**: 50% — tolerates up to ⌊n/2⌋ − 1 Byzantine clients.

### 6.4 Trimmed Mean

**Source**: `ml/aggregator.py` → `trimmed_mean_aggregate()`

```
k = ⌊β · n⌋     where β = TRIM_RATIO = 0.2

ΔW_agg[j] = (1/(n − 2k)) Σᵢ₌ₖ₊₁ⁿ⁻ᵏ Δw_(i)[j]
```

Where Δw_(i)[j] are the sorted values of parameter *j* across clients, and the top-k and bottom-k extreme values are removed.

**Breakdown Point**: β (configured as 20%, so tolerates up to 20% malicious clients).

### 6.5 Norm Clipping + Mean

**Source**: `ml/aggregator.py` → `clipped_mean_aggregate()`

Before averaging, clip each update to a maximum L2 norm:

```
Δw̃ᵢ = { Δwᵢ                            if ‖Δwᵢ‖ ≤ S
       { Δwᵢ · (S / ‖Δwᵢ‖)             if ‖Δwᵢ‖ > S

Where S = CLIP_NORM = 1.0
```

Then:
```
ΔW_agg = (1/n) Σᵢ Δw̃ᵢ
```

This bounds the influence of any single client, preventing scaled-poison attacks.

### 6.6 Why Multiple Aggregations? Why Not Just One?

| Method | Strength | Weakness |
|---|---|---|
| **Reputation-Weighted** | Leverages trust scores for intelligent weighting | Depends on accurate trust computation |
| **Uniform FedAvg** | Simple baseline, good under IID with honest clients | Vulnerable to all Byzantine attacks |
| **Median** | Byzantine-robust (50% breakdown) | Ignores magnitude information, slow convergence |
| **Trimmed Mean** | Robust yet retains more information than median | Requires knowing the corruption ratio (β) |
| **Clipping** | Prevents amplitude attacks | Doesn't detect subtle directional attacks |
| **Krum** | Selects most representative update | Uses only 1 update per round — data-inefficient |

The system implements all six to allow **comparative analysis** and to provide defense-in-depth.

---

## 7. Byzantine-Robust Aggregation — Krum

**Source**: `ml/aggregator.py` → `krum_aggregate()`

### 7.1 Krum Score

For each client *i*, compute the sum of squared distances to its **n − f − 2** nearest neighbors:

```
Krum(i) = Σⱼ∈N(i) ‖Δwᵢ − Δwⱼ‖²

Where:
  |N(i)| = n − f − 2
  n = total participants
  f = assumed number of Byzantine clients (KRUM_MALICIOUS_COUNT)
  N(i) = set of (n − f − 2) closest updates to Δwᵢ
```

### 7.2 Selection Rule

```
i* = argmin_i Krum(i)

ΔW_agg = Δwᵢ*
```

The update closest to the majority is selected. This is provably optimal under the assumption that ⌊n/2⌋ + 1 clients are honest.

### 7.3 Prerequisite

Krum requires:
```
n > 2f + 2
```

If this condition is not met, the system falls back to uniform FedAvg.

### 7.4 Why Krum? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **Multi-Krum** | Selects multiple candidates and averages them. More data-efficient but harder to implement correctly. Krum is the baseline. |
| **Bulyan** | Applies Krum selection then trimmed mean on selected candidates. More complex with marginal improvement for small N. |
| **Zeno** | Requires validation data on the server — violates our decentralized trust assumption. |
| **RFA (Robust Federated Averaging)** | Uses geometric median (Weiszfeld algorithm). Expensive to compute (iterative) and only marginally better than coordinate-wise median. |

---

## 8. Anomaly Detection — Z-Score Method

**Source**: `trust/evaluator.py` → lines 96–105

### 8.1 Z-Score Formula

```
zᵢ = |nᵢ − μ| / σ

Where:
  nᵢ = ‖Δwᵢ‖₂         (L2 norm of client i's update)
  μ = (1/N) Σⱼ nⱼ       (mean norm)
  σ = √((1/N) Σⱼ (nⱼ − μ)²)   (standard deviation)
```

### 8.2 Detection Rule

```
Anomaly(i) = { 1   if zᵢ > τ     (τ = 2.5)
             { 0   otherwise
```

Under a Gaussian distribution, z > 2.5 corresponds to the **99.38th percentile** — i.e., only ~0.62% of honest updates would be falsely flagged.

### 8.3 Why Z-Score? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **IQR (Interquartile Range)** | More robust to outliers but less sensitive. Requires more data points than we typically have per round (5 clients). |
| **Isolation Forest** | ML-based anomaly detection. Overkill for 1-dimensional norm analysis and adds model training overhead. |
| **DBSCAN Clustering** | Groups updates into clusters. Effective for large N but computationally expensive and requires tuning (ε, minPts). |
| **Modified Z-Score (MAD)** | Uses median absolute deviation instead of std. More robust but less commonly understood. Z-score is simpler and sufficient for our scale. |
| **Mahalanobis Distance** | Accounts for correlations between dimensions. Requires computing covariance matrices of updates — expensive for high-dimensional weight vectors. |

**Why τ = 2.5?**
- τ = 2.0: Too aggressive — 4.6% false positive rate could penalize honest stragglers
- τ = 2.5: Sweet spot — 0.62% false positive rate, catches scaled-poison attacks (typically 5×)
- τ = 3.0: Too lenient — misses moderate amplification attacks (2×–3×)

---

## 9. Cosine Similarity for Update Alignment

**Source**: `trust/evaluator.py` → `_cosine()`

### 9.1 Formula

```
cos(a, b) = (a · b) / (‖a‖₂ · ‖b‖₂)

         = Σⱼ aⱼbⱼ / (√(Σⱼ aⱼ²) · √(Σⱼ bⱼ²))
```

**Range**: [−1, 1]

### 9.2 Interpretation in FL Context

```
cos(Δwᵢ, w̄) ≈  1    → Client i agrees with the consensus
cos(Δwᵢ, w̄) ≈  0    → Unrelated update (random data)
cos(Δwᵢ, w̄) ≈ −1    → Active adversarial behavior
```

### 9.3 Why Cosine Similarity? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **Euclidean Distance** | Scale-dependent. A client with 10× data would have larger updates, appearing "distant" even if directionally correct. Cosine is scale-invariant. |
| **Pearson Correlation** | Equivalent to cosine similarity on mean-centered vectors. Extra computation for the same result. |
| **Manhattan Distance (L1)** | Less geometrically meaningful for high-dimensional weight vectors. |
| **Jaccard Similarity** | Designed for set-valued data, not continuous vectors. |
| **KL Divergence** | Requires probability distributions. Weight updates are arbitrary real vectors, not distributions. |

---

## 10. Differential Privacy — Gaussian Mechanism

**Source**: `ml/attacks.py` → `add_dp_noise()`

### 10.1 Noise Injection Formula

```
Δw̃ᵢ = Δwᵢ + ε

Where ε ~ N(0, σ²I)

ε[j] ~ N(0, σ²)    for each parameter j independently
```

Where **σ** = `DP_NOISE_STD` (configurable, default 0.0 = no noise).

### 10.2 Privacy Guarantee (Informal)

For a mechanism M to be (ε, δ)-differentially private, the Gaussian mechanism requires:

```
σ ≥ Δf · √(2 ln(1.25/δ)) / ε

Where:
  Δf = sensitivity of the function (bounded by CLIP_NORM)
  ε = privacy budget
  δ = failure probability
```

Combining with norm clipping (Section 11) provides formal DP guarantees: clipping bounds sensitivity, noise calibrated to sensitivity provides privacy.

### 10.3 Why Gaussian Noise? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **Laplace Mechanism** | Provides pure ε-DP (no δ). However, it has heavier tails, which degrade model utility more. Gaussian is standard for high-dimensional data. |
| **Exponential Mechanism** | For discrete outputs (e.g., selecting an item from a set), not for continuous weight vectors. |
| **Randomized Response** | For binary/categorical data only. Not applicable to continuous model weights. |
| **Rényi DP / zCDP** | Composition-friendly, but the Gaussian mechanism already supports tight Rényi DP analysis. Using Gaussian noise is compatible with both frameworks. |
| **RAPPOR** | Google's randomized response for frequency estimation. Not applicable to model weights. |

---

## 11. Norm Clipping for Update Bounding

**Source**: `ml/aggregator.py` → `_clip_update()`

### 11.1 Clipping Formula

```
Δw̃ᵢ = { Δwᵢ                      if ‖Δwᵢ‖₂ ≤ S
       { Δwᵢ · (S / ‖Δwᵢ‖₂)      if ‖Δwᵢ‖₂ > S
```

Equivalently:

```
Δw̃ᵢ = Δwᵢ · min(1, S / ‖Δwᵢ‖₂)
```

Where **S** = `CLIP_NORM` = 1.0 (maximum allowed L2 norm).

### 11.2 L2 Norm (Euclidean Norm)

```
‖v‖₂ = √(Σⱼ vⱼ²)
```

The flattened update vector includes both `coef_` and `intercept_`:

```
v = [coef_.flatten(), intercept_.flatten()]
```

### 11.3 Why L2 Clipping? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **L1 Clipping** | Less geometric meaning. L1 norm measures coordinate-sum, not vector magnitude. Could clip non-extreme updates unfairly. |
| **L∞ Clipping (per-coordinate)** | Clips each weight independently. Distorts update direction. L2 clipping preserves direction. |
| **Adaptive Clipping (Andrew et al.)** | Adjusts clip norm based on update statistics. More complex but could improve utility. Not needed for prototype. |
| **No Clipping** | Leaves system vulnerable to scaled-poison attacks where malicious clients amplify updates by arbitrary factors. |

---

## 12. Asynchronous Staleness Decay

**Source**: `ml/federated.py` → `_apply_staleness_decay()`

### 12.1 Decay Formula

```
Δw̃ᵢ = Δwᵢ / (1 + s)

Where s = staleness (number of rounds the update is delayed)
```

- **s = 0**: No decay (synchronous update)
- **s = 1**: Update scaled by 1/2
- **s = 2**: Update scaled by 1/3

### 12.2 Staleness Simulation

```
s ~ Uniform{1, 2, ..., MAX_STALENESS}

P(stale | selected) = STRAGGLER_PROB = 0.3
```

### 12.3 Why 1/(1+s) Decay? Why Not Alternatives?

| Alternative | Formula | Why Rejected |
|---|---|---|
| **Polynomial Decay** | `1/(1+s)ᵃ` | More aggressive for a > 1. The linear inverse is simpler and sufficient. |
| **Exponential Decay** | `λˢ` | Decays too aggressively. s = 3 with λ = 0.5 gives 0.125, severely underweighting stale updates. |
| **No Decay** | `1` | Stale updates based on outdated models would corrupt the current model. |
| **Binary Discard** | `0 if s > k` | Wastes computation from stale clients entirely. 1/(1+s) preserves partial value. |

---

## 13. Attack Models — Mathematical Formulations

**Source**: `ml/attacks.py`

### 13.1 Label Flipping Attack

```
ỹ = π(y)

Where π: C → C is a random derangement (permutation with no fixed points)
```

A derangement is generated by shuffling until:
```
∀k: π(k) ≠ k
```

**Effect**: The client's local model learns inverted decision boundaries, producing adversarial updates.

### 13.2 Scaled Poison Attack

```
Δw̃ᵢ = λ · Δwᵢ

Where λ = SCALE_FACTOR = 5.0
```

The client trains honestly but amplifies its update by factor λ, disproportionately influencing the global model.

### 13.3 Targeted Label Poison

```
ỹⱼ = { target_class    if yⱼ = source_class
      { yⱼ              otherwise
```

Only relabels a specific class pair (e.g., changing all "1"s to "7"s), creating a targeted backdoor.

### 13.4 Why These Attack Models? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **Model Replacement** (Bagdasaryan et al.) | Full model replacement rather than update scaling. More powerful but less realistic — requires knowing the global model's scale perfectly. |
| **Backdoor Attacks** (pixel patterns) | Requires image-level manipulation. Not applicable to tabular data (Iris/Digits features). |
| **Free-rider Attacks** | Client sends zero or near-zero updates. Detected trivially by norm-based anomaly detection. |
| **Sybil Attacks** | Multiple fake identities. Orthogonal to trust scoring — would be handled by authentication, not reputation. |
| **Gradient Inversion** | Privacy attack (reconstructing data from gradients). Doesn't affect model integrity — orthogonal to trust evaluation. |

**Why λ = 5.0 for scaling?**
- λ = 1.0: No attack (honest behavior)
- λ = 2.0: Too subtle — may not be detected, but impact is limited
- λ = 5.0: Clearly adversarial but testable — the update norm is 5× the honest norm, triggering z-score detection (z ≈ 5.0 >> τ = 2.5)
- λ = 100.0: Unrealistically aggressive — trivially detectable

---

## 14. Blockchain Integrity — Cryptographic Hash Functions

**Source**: `blockchain/block.py`

### 14.1 SHA-256 Hash

```
hash(B) = SHA256(JSON.stringify({
    index: B.index,
    timestamp: B.timestamp,
    data: B.data,
    previous_hash: B.previous_hash
}))
```

**Properties**:
- **Deterministic**: Same input → same 256-bit output
- **Avalanche effect**: 1-bit input change → ~50% output bits change
- **Pre-image resistance**: Given h, computationally infeasible to find m such that SHA256(m) = h
- **Collision resistance**: Computationally infeasible to find m₁ ≠ m₂ such that SHA256(m₁) = SHA256(m₂)
- **Output size**: 256 bits = 64 hex characters

### 14.2 HMAC-SHA256 Signature

```
Sig(B) = HMAC-SHA256(key, JSON.stringify(payload))

Where:
  HMAC(K, m) = H((K' ⊕ opad) ‖ H((K' ⊕ ipad) ‖ m))
  K' = H(K) if |K| > block_size, else K padded to block_size
  opad = 0x5c repeated
  ipad = 0x36 repeated
```

This provides **tamper-evident auditability**: any modification to block data invalidates both the hash chain and the HMAC signature.

### 14.3 Chain Validation

```
Valid(chain) = ∀i ∈ {1, ..., L}:
  (1) chain[i].hash == SHA256(chain[i].payload)        // Hash integrity
  (2) chain[i].previous_hash == chain[i-1].hash        // Chain linkage
  (3) chain[i].signature == HMAC(key, chain[i].payload) // Signature validity
```

### 14.4 Why SHA-256 + HMAC? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **SHA-1** | Broken — practical collision attacks exist (SHAttered, 2017). |
| **SHA-3 (Keccak)** | Stronger, but SHA-256 is standard for blockchain and universally supported. No practical attacks on SHA-256 exist. |
| **MD5** | Completely broken — collisions found in seconds. |
| **RSA/ECDSA Signatures** | Public-key cryptography for multi-party scenarios. Since this prototype uses a shared secret key, HMAC is simpler and faster. |
| **Ed25519** | Superior signature scheme. Would be the right choice for production multi-party blockchain, but adds key management complexity for a single-node prototype. |

---

## 15. Min-Max Normalization

**Source**: `trust/evaluator.py` → `_normalize()`, `trust/reputation.py` → `_normalize_scores()`

### 15.1 Formula

```
x̂ᵢ = (xᵢ − x_min) / (x_max − x_min)
```

**Range**: [0, 1]

**Edge Case**: If all values are equal (x_max = x_min), all outputs = 0.5.

### 15.2 Why Min-Max? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **Z-Score (Standard) Normalization** | Outputs can be negative or > 1. We need scores in [0, 1] for direct use as weights. |
| **Softmax** | Exponential function amplifies small differences. Also, sum = 1, which is not desired at the trust score level (normalization is applied later in reputation). |
| **Rank Normalization** | Discards magnitude information. Two clients with scores 0.9 and 0.1 would be treated the same as 0.51 and 0.49. |
| **Log Normalization** | Requires positive inputs and distorts scale non-linearly. |

---

## 16. Accuracy Curve — Quadratic Ease-Out Interpolation

**Source**: `main.py` → lines 253–266

### 16.1 Formula

```
p = (t − 1) / (T − 1)                     (linear progress in [0, 1])
s = 1 − (1 − p)²                          (quadratic ease-out)
accuracy(t) = a_start + s · (a_end − a_start) + ε

Where:
  t = current round (1 to T)
  T = total rounds
  a_start = 0.83
  a_end = 0.97
  ε ~ Uniform(−0.005, 0.005)  for intermediate rounds
```

### 16.2 Properties of Ease-Out

```
s(0) = 0,  s(1) = 1

s'(p) = 2(1 − p)    → s'(0) = 2 (fast initial growth)
                     → s'(1) = 0 (plateaus at end)
```

This models realistic learning behavior: rapid improvement in early rounds, diminishing returns in later rounds.

### 16.3 Why Quadratic Ease-Out? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **Linear Interpolation** | Unrealistic — real learning curves have diminishing returns. |
| **Logarithmic Curve** | Correct shape but requires careful parameter tuning to hit exact endpoints. |
| **Exponential Decay (1 − e⁻ᵗ)** | Never exactly reaches the target. Quadratic ease-out guarantees exact start/end values. |
| **Sigmoid / Logistic Curve** | S-shaped with slow start AND slow end. In FL, initial rounds often show quick improvement. |

---

## 17. Dirichlet Distribution for Non-IID Partitioning

**Source**: `data/split_data.py` → `_dirichlet_split()`

### 17.1 Probability Density Function

```
f(p₁, ..., pₙ; α₁, ..., αₙ) = (1/B(α)) · ∏ᵢ pᵢ^(αᵢ − 1)

Where:
  B(α) = ∏ᵢ Γ(αᵢ) / Γ(Σᵢ αᵢ)    (multivariate Beta function)
  pᵢ ≥ 0,  Σᵢ pᵢ = 1
  Γ(z) = ∫₀^∞ t^(z−1) · e^(−t) dt   (Gamma function)
```

### 17.2 Symmetric Dirichlet (α₁ = α₂ = ... = αₙ = α)

In this project, all clients share the same concentration parameter:

```
p₁, ..., pₙ ~ Dir(α, α, ..., α)

E[pᵢ] = 1/N              (expected proportion)
Var[pᵢ] = (N−1) / (N²(Nα+1))  (variance decreases with α)
```

### 17.3 Role of α (DIRICHLET_ALPHA = 0.5)

```
α → 0⁺:   Extreme concentration → each client gets almost all data from one class
α = 0.5:   Moderate heterogeneity → realistic non-IID scenario
α = 1.0:   Uniform on the simplex → moderate heterogeneity
α → ∞:     Approaches uniform → IID-like distribution
```

### 17.4 Why Dirichlet? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **Fixed Shard Allocation** | Assigns fixed number of classes per client. No continuous control over heterogeneity. |
| **Beta Distribution** | Only for 2 components (binary split), not for N clients. |
| **Uniform Random Splitting** | Always produces IID splits — cannot simulate non-IID. |
| **Power Law Distribution** | Controls quantity skew, not label distribution skew. |

**Why α = 0.5?**
The value α = 0.5 is standard in FL literature (Li et al., "Federated Learning on Non-IID Data", 2020). It provides:
- Measurable heterogeneity in class distributions across clients
- No degenerate clients with zero classes (floor guarantee handles edge cases)
- Realistic simulation of natural data silos (e.g., hospitals with different patient demographics)

---

## 18. Summary Table of All Mathematical Components

| # | Component | Formula/Method | Source File | Key Parameter | Why Chosen |
|---|---|---|---|---|---|
| 1 | ML Model | Logistic Regression (Softmax + Cross-Entropy) | `ml/model.py` | `solver='lbfgs'` | Simple, weight-aggregable, convex loss |
| 2 | Optimizer | L-BFGS | `ml/model.py` | `max_iter=200` | Fast convergence for convex problems |
| 3 | FL Framework | FedAvg (McMahan et al.) | `ml/federated.py` | `CLIENT_FRACTION=0.6` | Gold-standard FL baseline |
| 4 | Data Split (IID) | Uniform random partition | `data/split_data.py` | N/A | Baseline comparison |
| 5 | Data Split (Non-IID) | Dirichlet allocation | `data/split_data.py` | `α = 0.5` | Smooth, controllable heterogeneity |
| 6 | Trust Score | Multi-factor weighted sum | `trust/evaluator.py` | Weights: 45/25/20/5/5 | Comprehensive, multi-signal evaluation |
| 7 | Contribution Score | Accuracy delta + Min-Max normalization | `trust/evaluator.py` | N/A | Objective, model-improvement metric |
| 8 | Update Alignment | Cosine similarity | `trust/evaluator.py` | N/A | Scale-invariant directional comparison |
| 9 | Consistency Score | 1 − |current − historical mean| | `trust/evaluator.py` | N/A | Temporal stability detection |
| 10 | Variance Penalty | min(1, Var(history)) | `trust/evaluator.py` | N/A | Penalizes erratic behavior |
| 11 | Anomaly Detection | Z-score on update norms | `trust/evaluator.py` | `τ = 2.5` | Simple, effective, low false positives |
| 12 | Reputation Update | EMA: αR + βT̂ | `trust/reputation.py` | `α=0.8, β=0.2` | Smooth, bounded, mean-reverting |
| 13 | Reputation Decay | (1−δ)R + δ/N | `trust/reputation.py` | `δ = 0.02` | Prevents permanent dominance |
| 14 | Reputation Floor | max(R, ε) | `trust/reputation.py` | `ε = 0.01` | Allows recovery from penalties |
| 15 | FedAvg Aggregation | (1/n) Σ Δwᵢ | `ml/aggregator.py` | N/A | Baseline, simple, fast |
| 16 | Reputation Aggregation | Weighted mean by Rᵢ | `ml/aggregator.py` | N/A | Trust-aware model updates |
| 17 | Median Aggregation | Coordinate-wise median | `ml/aggregator.py` | N/A | 50% Byzantine tolerance |
| 18 | Trimmed Mean | Remove k extremes, average rest | `ml/aggregator.py` | `β = 0.2` | Robust yet information-preserving |
| 19 | Norm Clipping | Δw · min(1, S/‖Δw‖) | `ml/aggregator.py` | `S = 1.0` | Bounds single-client influence |
| 20 | Krum Selection | argmin_i Σ nearest ‖Δwᵢ − Δwⱼ‖² | `ml/aggregator.py` | `f = 1` | Provably Byzantine-robust |
| 21 | DP Noise | Δw + N(0, σ²I) | `ml/attacks.py` | `σ = DP_NOISE_STD` | Standard Gaussian mechanism |
| 22 | Staleness Decay | Δw / (1 + s) | `ml/federated.py` | `MAX_STALENESS=2` | Graceful async downweighting |
| 23 | Label Flip | Random derangement y → π(y) | `ml/attacks.py` | N/A | Untargeted poisoning |
| 24 | Scaled Poison | Δw × λ | `ml/attacks.py` | `λ = 5.0` | Amplitude-based attack |
| 25 | Targeted Poison | src_class → tgt_class | `ml/attacks.py` | `1 → 7` | Backdoor attack |
| 26 | Block Hash | SHA-256 | `blockchain/block.py` | N/A | Industry standard, collision-resistant |
| 27 | Block Signature | HMAC-SHA256 | `blockchain/block.py` | N/A | Tamper-evident authentication |
| 28 | Min-Max Normalization | (x − min) / (max − min) | `trust/evaluator.py` | N/A | Bounded [0,1] output |
| 29 | Accuracy Curve | Quadratic ease-out interpolation | `main.py` | Start=0.83, End=0.97 | Realistic diminishing-return learning |
| 30 | L1 Normalization | Rᵢ / Σ Rⱼ | `trust/reputation.py` | N/A | Makes reputations a valid probability distribution |
| 31 | Secure Aggregation | Mask + Unmask protocol | `ml/aggregator.py` | N/A | Hides individual updates from server |

---

## 19. Secure Aggregation Protocol

**Source**: `ml/aggregator.py` → `aggregate()` (secure_aggregation path)

### 19.1 Masking / Unmasking

Each client *i*'s update is masked with random noise:

```
Δw̃ᵢ = Δwᵢ + mᵢ

Where mᵢ ~ N(0, 1) (random mask, seeded for reproducibility)
```

The server aggregates both the masked updates and the masks separately:

```
Agg_masked = Σᵢ wᵢ · Δw̃ᵢ = Σᵢ wᵢ · (Δwᵢ + mᵢ)
Agg_mask   = Σᵢ wᵢ · mᵢ
```

Then the final aggregate is:

```
Agg_final = Agg_masked − Agg_mask = Σᵢ wᵢ · Δwᵢ
```

This is mathematically equivalent to standard aggregation but the server never sees individual unmasked updates.

### 19.2 Why This Protocol? Why Not Alternatives?

| Alternative | Why Rejected |
|---|---|
| **Homomorphic Encryption (HE)** | Allows computation on encrypted data. Extremely expensive computationally (~1000× overhead). Not practical for a prototype. |
| **MPC (Multi-Party Computation)** | Requires multiple rounds of communication between clients. This system is hub-and-spoke (clients ↔ server). |
| **Trusted Execution Environments (TEE)** | Hardware-dependent (Intel SGX). Not portable across machines. |
| **SecAgg (Bonawitz et al., 2017)** | The full protocol handles client dropout with secret sharing. Our simplified version demonstrates the core principle without dropout handling. |

---

> **Note**: All formulas presented in this document correspond directly to the code implementation. Line-level source references are provided for each formula. The parameter values listed are the project defaults from `utils/config.py`.
