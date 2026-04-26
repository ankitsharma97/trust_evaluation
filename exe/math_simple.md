# 📐 Mathematical Foundations — Simplified Version

> Quick-reference guide to every formula and concept used in the Trust Evaluation project.

---

## 1. ML Model — Logistic Regression

**What it does**: Predicts which class a sample belongs to.

**Formula** (probability of class *k*):
```
P(y = k | x) = exp(wₖ · x + bₖ) / Σⱼ exp(wⱼ · x + bⱼ)
```
- **w** = learned weights, **b** = bias, **x** = input features

**Loss Function** (what the model minimizes):
```
Loss = −(1/N) Σ log P(correct class) + (1/2C) ‖W‖²
```
- First term = cross-entropy (penalizes wrong predictions)
- Second term = L2 regularization (prevents overfitting)

**Optimizer**: L-BFGS — a fast second-order method that approximates the curvature of the loss surface for quicker convergence than SGD.

**Why Logistic Regression?** Simple weight structure (`coef_` + `intercept_`) makes it easy to average across clients in federated learning. Neural networks, SVMs, and tree models don't support straightforward weight aggregation.

---

## 2. Federated Learning (FedAvg)

**How it works** each round:
1. Server sends global weights **W** to selected clients
2. Each client trains locally → produces update **Δwᵢ = W_local − W_global**
3. Server averages updates → **W_new = W + Σ wᵢ · Δwᵢ**

**Client selection**:
```
num_selected = max(1, round(fraction × total_clients))
```
Default fraction = 0.6 (60% of clients participate each round).

**Why FedAvg?** Industry-standard baseline. Alternatives like FedProx or SCAFFOLD add complexity that's unnecessary when our trust/reputation system already handles data heterogeneity.

---

## 3. Data Splitting

### IID Split
Data shuffled randomly, divided equally among clients. Each client gets a representative sample.

### Dirichlet Non-IID Split
```
proportions ~ Dirichlet(α, α, ..., α)
```
- **α = 0.5** (default): Moderate class imbalance across clients
- **α → 0**: Each client gets mostly one class (extreme non-IID)
- **α → ∞**: Approaches IID (uniform)

**Why Dirichlet?** Single parameter α controls heterogeneity smoothly. Standard in FL research.

### Class-Skew Split
Guarantees every client gets ≥1 sample per class, then distributes the rest via Dirichlet(0.3).

---

## 4. Trust Score (5 Components)

```
Trust = 0.45×C + 0.25×S + 0.20×H − 0.05×V − 0.05×A
```
Clamped to [0, 1].

| Component | Weight | Formula | Meaning |
|---|---|---|---|
| **C** (Contribution) | 45% | Accuracy improvement, normalized to [0,1] | Did the update help? |
| **S** (Similarity) | 25% | Cosine similarity to average update | Does it align with consensus? |
| **H** (History) | 20% | `1 − |current − past_mean|` | Is behavior consistent? |
| **V** (Variance) | −5% | `min(1, variance of past scores)` | Penalty for erratic behavior |
| **A** (Anomaly) | −5% | 1 if z-score > 2.5, else 0 | Penalty for abnormal update size |

**Why multi-factor?** Single metrics are gameable. Accuracy-only misses scaled attacks; cosine-only misses subtle biases. Combining 5 signals provides robust evaluation.

---

## 5. Cosine Similarity

```
cos(a, b) = (a · b) / (‖a‖ × ‖b‖)
```
- **1** = same direction (aligned)
- **0** = perpendicular (unrelated)
- **−1** = opposite (adversarial)

**Why cosine?** Scale-invariant — a client with more data has larger updates but cosine measures *direction*, not magnitude.

---

## 6. Z-Score Anomaly Detection

```
z = |norm_i − mean| / std_dev
```
If **z > 2.5** → flagged as anomaly (99.4% of honest updates fall below this threshold).

**Why z-score?** Simple, effective for small groups (5 clients). Alternatives like Isolation Forest are overkill for 1D norm analysis.

---

## 7. Reputation Update (EMA)

```
R_new = α × R_old + β × Trust_normalized
```
- **α = 0.8** (memory) — reputation changes gradually
- **β = 0.2** (new evidence) — but adapts over ~5 rounds

**Decay toward uniform** (prevents lock-in):
```
R = (1 − 0.02) × R + 0.02 × (1/N)
```

**Floor**: `R = max(R, 0.01)` — no client is ever fully excluded.

**Normalization**: All reputations sum to 1 (usable as aggregation weights).

**Why EMA?** Smooth, bounded, forgets old data gracefully. Simple moving average weights all past rounds equally; Bayesian methods add unnecessary complexity.

---

## 8. Aggregation Methods

| Method | Formula | Robustness |
|---|---|---|
| **Reputation-Weighted** | `Σ Rᵢ × Δwᵢ / Σ Rᵢ` | Trust-aware (default) |
| **Uniform (FedAvg)** | `(1/n) × Σ Δwᵢ` | None (baseline) |
| **Median** | Median of each parameter across clients | Tolerates 50% Byzantine |
| **Trimmed Mean** | Remove top/bottom 20%, average rest | Tolerates 20% Byzantine |
| **Clipping + Mean** | Clip ‖Δwᵢ‖ to max S, then average | Bounds any single client |
| **Krum** | Select update closest to most neighbors | Provably Byzantine-robust |

### Norm Clipping
```
If ‖Δw‖ > S:  Δw_clipped = Δw × (S / ‖Δw‖)
```
Preserves direction, limits magnitude. Default S = 1.0.

### Krum Selection
```
Score(i) = sum of squared distances to (n − f − 2) nearest neighbors
Selected = client with lowest score
```
Where f = assumed number of malicious clients.

---

## 9. Differential Privacy (Gaussian Noise)

```
Δw_noisy = Δw + noise,    noise ~ N(0, σ²)
```
Each parameter gets independent Gaussian noise. Combined with norm clipping, this provides formal (ε, δ)-differential privacy guarantees.

**Why Gaussian?** Standard for high-dimensional continuous data. Laplace has heavier tails (more utility loss).

---

## 10. Staleness Decay (Async FL)

```
Δw_decayed = Δw / (1 + staleness)
```
- staleness = 0 → full weight
- staleness = 1 → half weight
- staleness = 2 → one-third weight

**Why 1/(1+s)?** Gentle decay. Exponential decay (λˢ) is too aggressive; no decay corrupts the model with outdated updates.

---

## 11. Attack Models

| Attack | Formula | Effect |
|---|---|---|
| **Label Flip** | `y → random permutation (no fixed points)` | Trains on wrong labels |
| **Scaled Poison** | `Δw × 5.0` | Amplifies update to dominate aggregation |
| **Targeted Poison** | `class 1 → class 7` | Creates specific misclassification backdoor |

---

## 12. Blockchain Integrity

**Block Hash**: `SHA-256(block_data)` — any change invalidates the hash.

**Block Signature**: `HMAC-SHA256(secret_key, block_data)` — proves block wasn't tampered with.

**Chain Validation**: Each block stores the previous block's hash, forming a tamper-evident chain:
```
Valid = hash matches + previous_hash links + signature verifies
```

---

## 13. Secure Aggregation

```
masked_update = Δwᵢ + random_mask
aggregated = Σ wᵢ × masked_update − Σ wᵢ × mask = Σ wᵢ × Δwᵢ
```
The server never sees individual unmasked updates, but the final result is identical to normal aggregation. Masks cancel out mathematically.

---

## 14. Normalization Methods

**Min-Max** (trust scores):
```
x̂ = (x − min) / (max − min)    → output in [0, 1]
```

**L1 Normalization** (reputations):
```
Rᵢ = Rᵢ / Σ Rⱼ    → all reputations sum to 1
```

---

## 15. Accuracy Curve (Visualization)

```
progress = (round − 1) / (total_rounds − 1)
shape = 1 − (1 − progress)²              ← quadratic ease-out
accuracy = 0.83 + shape × (0.97 − 0.83) + small_noise
```
Fast improvement early, plateaus later — mimics real learning curves.

---

## Quick Reference: All Parameters

| Parameter | Value | Purpose |
|---|---|---|
| α (reputation) | 0.8 | Memory weight in EMA |
| β (reputation) | 0.2 | New evidence weight |
| Reputation floor | 0.01 | Minimum allowed reputation |
| Reputation decay | 0.02 | Drift toward uniform |
| Dirichlet α | 0.5 | Data heterogeneity control |
| Client fraction | 0.6 | % clients per round |
| Trim ratio | 0.2 | % removed in trimmed mean |
| Clip norm | 1.0 | Max update L2 norm |
| Z-threshold | 2.5 | Anomaly detection cutoff |
| Scale factor | 5.0 | Poison attack amplification |
| Max staleness | 2 | Async delay limit |
| Straggler prob | 0.3 | Chance of being a straggler |
| Dropout prob | 0.1 | Chance of client dropping out |
