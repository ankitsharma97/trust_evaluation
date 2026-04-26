# Trust Evaluation System - Flow & Code Analysis

## Executive Summary

This is a **Federated Learning system with blockchain-based trust and reputation management**. It simulates a distributed ML scenario where multiple clients collaboratively train a model while maintaining accountability through reputation scoring and blockchain records.

---

## Core System Architecture

### High-Level Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                    MAIN SIMULATION LOOP (Per Round)                 │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 1. FEDERATED TRAINING ROUND (ml/federated.py)                       │
│    - Select fraction of clients (client_fraction)                   │
│    - Each client trains locally on their data                       │
│    - Return model weight updates                                    │
│    - Handle stragglers, dropouts, and authentication                │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 2. TRUST EVALUATION (trust/evaluator.py)                            │
│    - Test each update individually on validation data               │
│    - Compute contribution score (accuracy improvement)              │
│    - Compute deviation score (alignment with avg update)            │
│    - Compute consistency & anomaly penalties                        │
│    - Output: Final trust scores [0, 1]                              │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 3. REPUTATION UPDATE (trust/reputation.py)                          │
│    - Apply exponential moving average: new_rep = α*old + β*score   │
│    - Add decay term to prevent lock-in                              │
│    - Normalize to sum to 1 (probability distribution)               │
│    - Output: Updated reputation weights [0, 1]                      │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 4. AGGREGATION (ml/aggregator.py)                                   │
│    - Apply updates using aggregation method:                        │
│      * reputation: Weighted by reputation scores                    │
│      * uniform: FedAvg (all equal weight)                           │
│      * median/trimmed_mean: Robust aggregation                      │
│      * clipping/krum: Adversarial robust aggregation                │
│    - Output: Updated global model                                   │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 5. BLOCKCHAIN RECORD (blockchain/chain.py)                          │
│    - Create immutable block with round data:                        │
│      * Round number, reputation scores, trust scores, accuracy      │
│    - Append to blockchain with hash signature                       │
│    - Output: Immutable audit trail                                  │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    [REPEAT FOR NEXT ROUND]
```

---

## Detailed Component Breakdown

### 1. **Federated Training Round** (`ml/federated.py`)

**Purpose**: Coordinate distributed client training with fault tolerance

**Key Parameters**:
- `client_fraction`: Fraction of clients to select per round (default 1.0)
- `async_mode`: Enable asynchronous training with stragglers
- `straggler_prob`: Probability a client is slow
- `max_staleness`: Maximum rounds of staleness for async updates
- `dropout_prob`: Probability of client dropout

**Process**:
1. Select `num_selected = ceil(client_fraction * n_clients)` clients randomly
2. For each selected client:
   - Call `client.train_and_get_update(global_model)`
   - Client trains locally, returns weight delta
   - If async + straggler: Apply staleness decay to old updates
   - If async + dropout: Mark as failed delivery
3. Return: `(updates, selected_indices, metadata)`

**Attacks Handled**:
- Authentication: Clients with wrong token are dropped
- Stragglers: Delayed updates are downweighted
- Dropouts: Failed clients return None

---

### 2. **Client Training** (`ml/trainer.py`)

**Purpose**: Local model training with optional attacks and privacy

**Attack Types**:
| Attack | Effect | Impact |
|--------|--------|--------|
| `label_flip` | Flip all training labels | Poison local data quality |
| `targeted_poison` | Flip specific class labels | Targeted backdoor attack |
| `scaled_poison` | Scale update by factor | Amplify malicious gradient |
| `none` | No attack | Normal training |

**Privacy Protection**:
- `dp_noise_std`: Add Gaussian noise to updates (Differential Privacy)

**Process**:
1. Load global model weights
2. Apply data poisoning (if configured)
3. Train local model: `local_model.fit(X_train, y_train_poisoned)`
4. Compute update: `update = new_weights - old_weights`
5. Apply update-space attacks (if configured)
6. Add DP noise (if enabled)
7. Return update

---

### 3. **Trust Evaluation** (`trust/evaluator.py`)

**Purpose**: Score each client's contribution quality

**Scoring Components** (normalized to [0,1]):

| Component | Weight | Metric | Purpose |
|-----------|--------|--------|---------|
| Contribution | 45% | Accuracy improvement from applying update | Positive impact |
| Deviation | 25% | Cosine similarity with avg update | Consensus alignment |
| Consistency | 20% | 1 - abs(current - mean_history) | Stable behavior |
| Variance penalty | -5% | Historical variance | Penalize erratic clients |
| Anomaly penalty | -5% | Z-score of update norm | Detect outliers |

**Formula**:
```
score_i = 0.45*contrib_i + 0.25*deviat_i + 0.20*consist_i 
          - 0.05*var_i - 0.05*anom_i
score_i = clip(score_i, 0.0, 1.0)
```

**Example Scoring**:
```
- Good client (improves accuracy, aligned): 0.8-1.0
- Average client (neutral contribution): 0.4-0.6
- Bad client (worsens accuracy, misaligned): 0.0-0.2
```

---

### 4. **Reputation System** (`trust/reputation.py`)

**Purpose**: Track client trustworthiness over time

**Update Formula** (Exponential Moving Average):
```
reputation_i(t+1) = α * reputation_i(t) + β * normalized_score_i(t)
```

**Parameters**:
- `α` (alpha): Weight of history (default 0.8) - high = slower change
- `β` (beta): Weight of current score (default 0.2) - high = reactive
- `decay`: Decay to uniform (default 0.02) - prevents lock-in
- `floor`: Minimum reputation (default 0.01) - prevents zero-ing out

**Steps**:
1. Normalize scores to [0, 1] using min-max scaling
2. For each client: `updated = α*old_rep + β*norm_score`
3. Apply decay: `updated = (1-decay)*updated + decay*uniform`
4. Enforce bounds: `updated = max(floor, min(1.0, updated))`
5. Normalize to sum=1 (probability distribution)

**Reputation Evolution**:
```
Round 1: Rep = [0.33, 0.33, 0.33]  (uniform)
Round 2: Scores [0.9, 0.5, 0.2]    (one good, one avg, one bad)
Round 3: Rep = [0.45, 0.33, 0.22]  (good client gets more weight)
...
```

---

### 5. **Aggregation Methods** (`ml/aggregator.py`)

**Purpose**: Combine client updates into global model

| Method | Formula | Robustness | Comment |
|--------|---------|-----------|---------|
| `reputation` | `Σ(rep_i * update_i) / Σ(rep_i)` | High | Weights by trust scores |
| `uniform` | `(1/n) * Σ(update_i)` | Low | Standard FedAvg |
| `median` | `median(update_i)` | High | Robust to outliers |
| `trimmed_mean` | Remove top/bottom k%, average | High | Robust aggregation |
| `clipping` | Clip updates to max norm | Medium | Gradient clipping defense |
| `krum` | Select most similar update | High | Byzantine-robust |

**Process for all methods**:
1. Select valid (non-None) updates
2. Apply aggregation formula
3. Create new weights: `new_w = old_w + agg_update`
4. Set model weights
5. Return updated global model

---

### 6. **Blockchain Ledger** (`blockchain/chain.py`, `blockchain/block.py`)

**Purpose**: Immutable audit trail of rounds

**Block Structure**:
```python
{
    "index": 5,
    "timestamp": 1234567890.5,
    "data": {
        "round": 5,
        "reputation": [0.45, 0.33, 0.22],
        "trust_scores": [0.8, 0.5, 0.2],
        "accuracy": 0.92,
        ...
    },
    "previous_hash": "abc123...",
    "hash": "def456...",
    "signature": "sig789..."
}
```

**Security**:
- Each block hash depends on previous block (chain property)
- Each block is cryptographically signed
- Invalid block = broken chain
- Immutable record of all reputation updates

---

## Configuration Parameters

### Model Training (`utils/config.py`)

| Parameter | Default | Effect |
|-----------|---------|--------|
| `NUM_CLIENTS` | 10 | Number of federated clients |
| `NUM_ROUNDS` | 20 | Federated learning rounds |
| `DATASET_NAME` | 'iris' | Dataset (iris, digits) |
| `SPLIT_STRATEGY` | 'iid' | Data distribution (iid, class_skew, dirichlet) |

### Trust & Reputation

| Parameter | Default | Effect |
|-----------|---------|--------|
| `ALPHA` | 0.8 | EMA weight for history |
| `BETA` | 0.2 | EMA weight for new score |
| `REPUTATION_FLOOR` | 0.01 | Minimum reputation |
| `REPUTATION_DECAY` | 0.02 | Decay to uniform |

### Aggregation

| Parameter | Default | Effect |
|-----------|---------|--------|
| `AGGREGATION_METHOD` | 'reputation' | How to combine updates |
| `TRIM_RATIO` | 0.2 | Trimmed mean removes 20% |
| `CLIP_NORM` | 1.0 | Max gradient norm |
| `KRUM_MALICIOUS_COUNT` | 1 | Assumed malicious clients |

### Attacks

| Parameter | Default | Effect |
|-----------|---------|--------|
| `ATTACK_TYPE` | 'none' | Attack type per client |
| `ATTACK_CLIENT_IDS` | [] | Which clients attack |
| `SCALE_FACTOR` | 5.0 | Amplification factor |
| `POISON_SOURCE_CLASS` | 0 | Label flip source |
| `POISON_TARGET_CLASS` | 1 | Label flip target |

### Security & Privacy

| Parameter | Default | Effect |
|-----------|---------|--------|
| `ENABLE_AUTH` | False | Client authentication |
| `SERVER_AUTH_TOKEN` | 'server-token' | Auth token |
| `DP_NOISE_STD` | 0.0 | DP noise std dev |
| `ASYNC_MODE` | False | Asynchronous training |
| `STRAGGLER_PROB` | 0.0 | Slow client probability |
| `DROPOUT_PROB` | 0.0 | Client dropout rate |

---

## Data Flow Example

### Scenario: 3 Clients, 1 Attack, Reputation Aggregation

```
ROUND 1:
  Input:  Global model, reputation=[0.33, 0.33, 0.33]
  
  Step 1: Federated Training
    Client 0: Good data → update_0 = +0.05 (helps)
    Client 1: Normal data → update_1 = +0.02 (ok)
    Client 2: ATTACKED → update_2 = -0.20 (hurts)
  
  Step 2: Trust Evaluation
    Test each update individually:
    - With update_0: Accuracy 0.85 → contribution = +0.10 ✓
    - With update_1: Accuracy 0.80 → contribution = +0.05 ✓
    - With update_2: Accuracy 0.70 → contribution = -0.05 ✗
    
    Alignment with average:
    - update_0 cosine ≈ 0.95 (aligned)
    - update_1 cosine ≈ 0.90 (aligned)
    - update_2 cosine ≈ -0.80 (misaligned)
    
    Final scores: [0.85, 0.55, 0.10]
  
  Step 3: Reputation Update
    rep(t+1) = 0.8*[0.33, 0.33, 0.33] + 0.2*norm([0.85, 0.55, 0.10])
             = [0.45, 0.35, 0.20]  (after normalization)
  
  Step 4: Aggregation
    agg_update = (0.45*update_0 + 0.35*update_1 + 0.20*update_2) / 1.0
                ≈ 0.045*update_0 + 0.035*update_1 + 0.020*update_2
                = mostly good updates, attack downweighted!
  
  Step 5: Blockchain Record
    Block 2 = {round:1, rep:[0.45,0.35,0.20], scores:[0.85,0.55,0.10], 
               hash:..., signature:...}

ROUND 2:
  Input: Updated global model, reputation=[0.45, 0.35, 0.20]
  (Malicious client's influence reduced by 55%!)
  
  ... process repeats
```

---

## Execution Flow (main.py)

```python
main():
  1. Parse arguments (override defaults)
  2. Load dataset (iris/digits)
  3. Split data among clients (IID/class-skew/Dirichlet)
  4. Create clients with attack/auth/privacy configs
  5. Initialize global model (LogisticRegression)
  6. Initialize reputation [1/n, 1/n, ...]
  7. Create blockchain
  
  FOR each round:
    a. run_federated_round() → client updates
    b. compute_scores() → trust scores
    c. update_reputation() → new reputation
    d. aggregate() → new global model
    e. blockchain.add_block() → immutable record
    f. track metrics (accuracy, reputation, trust)
  
  8. Save outputs:
     - blockchain.json: All blocks
     - rounds.jsonl: Per-round metrics
     - round_metrics.csv: Summary table
     - summary.json: Final statistics
  9. Generate plots (accuracy/reputation trends)
```

---

## Key Features & Design Decisions

### ✅ Strengths

1. **Multi-factor trust scoring**: Combines contribution, alignment, consistency
2. **Adaptive reputation**: Exponential moving average prevents lock-in with decay
3. **Byzantine robustness**: Multiple aggregation methods resist attacks
4. **Immutable audit trail**: Blockchain for accountability
5. **Flexible attacks**: Data poisoning, model poisoning, label flipping
6. **Privacy support**: Differential privacy noise injection
7. **Fault tolerance**: Handles stragglers, dropouts, authentication failures
8. **Comprehensive metrics**: Tracks accuracy, reputation, trust trends

### ⚠️ Limitations & Considerations

1. **Single global model**: No personalization for heterogeneous data
2. **Synchronous aggregation**: All rounds wait for all updates
3. **Reputation resets**: No history across experiments
4. **Small scale**: Tested on iris/digits, not large-scale datasets
5. **Simple model**: Logistic Regression only (no deep learning)
6. **Test data leakage**: Uses same test set for trust evaluation
7. **Byzantine detection**: Heuristic-based, not proven secure

---

## Testing & Validation

Tests available in `tests/` folder:
- `test_aggregator.py`: Aggregation methods
- `test_blockchain.py`: Blockchain integrity
- `test_integration.py`: End-to-end flow
- `test_reputation.py`: Reputation updates
- `test_trust.py`: Trust scoring

---

## Usage Examples

### Basic Run
```bash
python main.py
```

### With Custom Parameters
```bash
python main.py \
  --clients 20 \
  --rounds 30 \
  --dataset digits \
  --aggregation reputation \
  --alpha 0.9 \
  --beta 0.1 \
  --seed 42
```

### With Attacks
```bash
python main.py \
  --attack-type scaled_poison \
  --attack-client-ids 0,1,2 \
  --scale-factor 10.0 \
  --aggregation median
```

### With Security
```bash
python main.py \
  --enable-auth \
  --server-auth-token secret123 \
  --dp-noise-std 0.1 \
  --aggregation trimmed_mean
```

### Asynchronous Mode
```bash
python main.py \
  --async-mode \
  --straggler-prob 0.3 \
  --max-staleness 3 \
  --dropout-prob 0.1
```

---

## Output Files

After running, check `outputs/` folder:

- **blockchain.json**: Full blockchain with all blocks
- **blockchain.db**: SQLite database backup
- **rounds.jsonl**: JSONL with one object per round
- **round_metrics.csv**: CSV table of metrics
- **summary.json**: Final statistics and configuration
- **plots/accuracy.png**: Accuracy trend over rounds
- **plots/reputation.png**: Reputation distribution over rounds

---

## Future Enhancements

1. **Vertical Federated Learning**: Features distributed across clients
2. **Personalization**: Per-client model customization
3. **Byzantine-Optimal Aggregation**: Prove security bounds
4. **Differential Privacy**: Formal DP guarantees
5. **Model Poisoning Detection**: Detect backdoors
6. **Dynamic Learning Rate**: Adapt to client reliability
7. **Incentive Mechanisms**: Reward good clients
8. **Scalability**: Support thousands of clients

---

## Summary Table: Component Interactions

```
┌──────────────┬────────────────┬─────────────┬──────────────────┐
│ Component    │ Input          │ Output      │ Next Component   │
├──────────────┼────────────────┼─────────────┼──────────────────┤
│ Federated    │ Global model   │ Updates     │ Trust Evaluator  │
│ Training     │ Selected       │ Metadata    │                  │
│              │ clients        │             │                  │
├──────────────┼────────────────┼─────────────┼──────────────────┤
│ Trust        │ Updates        │ Trust       │ Reputation       │
│ Evaluator    │ Global model   │ scores      │ System           │
│              │ Test data      │ Diagnostics │                  │
├──────────────┼────────────────┼─────────────┼──────────────────┤
│ Reputation   │ Old rep        │ New rep     │ Aggregator       │
│ System       │ Trust scores   │             │                  │
├──────────────┼────────────────┼─────────────┼──────────────────┤
│ Aggregator   │ Updates        │ Global      │ Blockchain +     │
│              │ Reputation     │ model       │ Evaluation       │
├──────────────┼────────────────┼─────────────┼──────────────────┤
│ Blockchain   │ Round data     │ Block       │ Output/Storage   │
│              │ Reputation     │ Immutable   │                  │
└──────────────┴────────────────┴─────────────┴──────────────────┘
```

---

**Last Updated**: March 29, 2026
**Branch**: enhancement_03
**Status**: Fully functional with experimental features
