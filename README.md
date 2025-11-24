# Trust Evaluation in Decentralized ML using Blockchain-Based Reputation Systems

## Table of Contents
1. [Overview](#overview)
2. [What, Why, and How](#what-why-and-how)
3. [System Architecture](#system-architecture)
4. [Design Decisions](#design-decisions)
5. [Data Flow Diagrams](#data-flow-diagrams)
6. [Implementation Details](#implementation-details)
7. [Component Breakdown](#component-breakdown)
8. [Usage](#usage)

---

## Overview

This project implements a **federated learning system** with **trust evaluation** and **blockchain-based reputation management**. The system enables multiple clients to collaboratively train a machine learning model while maintaining trust through reputation scoring and immutable blockchain records.

### Key Concepts

- **Federated Learning**: Distributed ML training where clients train locally and share model updates
- **Trust Evaluation**: Assessment of client contributions based on accuracy improvement and update alignment
- **Reputation System**: Dynamic scoring mechanism that tracks client reliability over time
- **Blockchain Ledger**: Immutable record of reputation scores and training rounds

---

## What, Why, and How

### What We Built

A complete simulation system that:
1. Splits a dataset among multiple clients
2. Runs federated learning rounds where clients train locally
3. Evaluates each client's trustworthiness based on their updates
4. Updates reputation scores dynamically
5. Records all reputation changes in a blockchain
6. Aggregates model updates using reputation-weighted averaging
7. Visualizes accuracy and reputation trends

### Why This Approach

#### Problem Statement
In federated learning, not all clients are trustworthy:
- **Malicious clients** may send harmful updates (model poisoning)
- **Low-quality clients** may have poor data or computational errors
- **Heterogeneous data** leads to varying update quality
- **No accountability** without a trust mechanism

#### Solution Rationale

**1. Trust Evaluation**
- **Why**: Need to identify which clients contribute positively vs. negatively
- **How**: Multi-factor scoring combining:
  - **Contribution Score**: Does applying this update improve global accuracy?
  - **Deviation Score**: How aligned is this update with the consensus direction?

**2. Reputation System**
- **Why**: Trust should evolve over time, not be static
- **How**: Exponential moving average: `new_rep = α * old_rep + β * score`
  - Rewards consistent good behavior
  - Penalizes bad behavior gradually
  - Prevents reputation from changing too rapidly

**3. Blockchain Ledger**
- **Why**: Immutable audit trail for accountability and transparency
- **How**: Each round creates a block containing:
  - Round number
  - Reputation scores
  - Trust scores
  - Accuracy metrics
  - Timestamp and hash chain

**4. Weighted Aggregation**
- **Why**: Give more weight to trustworthy clients
- **How**: `global_update = Σ(reputation[i] * update[i]) / Σ(reputation)`

### How It Works

1. **Initialization**: Dataset split, clients created, global model initialized
2. **Federated Round**:
   - Global model sent to all clients
   - Each client trains locally
   - Clients return weight updates (differences)
3. **Trust Evaluation**:
   - Test each update individually on validation set
   - Compute gradient alignment with average update
   - Combine into trust score
4. **Reputation Update**: Apply exponential moving average
5. **Blockchain**: Append new block with round data
6. **Aggregation**: Weight updates by reputation and merge
7. **Repeat** for N rounds

---

## System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Main Pipeline (main.py)                  │
└─────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        ▼                     ▼                     ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│ Data Layer   │    │  ML Layer    │    │ Trust Layer  │
│              │    │              │    │              │
│ split_data   │───▶│ model        │    │ evaluator    │
│              │    │ trainer      │    │ reputation   │
│              │    │ federated    │    │              │
│              │    │ aggregator   │    │              │
└──────────────┘    └──────────────┘    └──────────────┘
                              │                     │
                              │                     ▼
                              │            ┌──────────────┐
                              │            │ Blockchain   │
                              │            │              │
                              │            │ block        │
                              │            │ chain        │
                              │            └──────────────┘
                              │
                              ▼
                    ┌──────────────┐
                    │ Visualization│
                    │              │
                    │ accuracy.png │
                    │ reputation.png│
                    └──────────────┘
```

### Component Interaction Flow

```
┌─────────┐
│ Dataset │
└────┬────┘
     │
     ▼
┌──────────────┐      ┌──────────────┐
│ split_data   │─────▶│ Client 1..N  │
└──────────────┘      └──────┬───────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Global Model    │
                    └────────┬────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│ Client Train │   │ Client Train │   │ Client Train │
│ Get Update 1 │   │ Get Update 2 │   │ Get Update N │
└──────┬───────┘   └──────┬───────┘   └──────┬───────┘
       │                  │                  │
       └──────────────────┼──────────────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │ Trust Evaluator │
                 │ Compute Scores  │
                 └────────┬────────┘
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                 │
        ▼                 ▼                 ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ Reputation   │  │ Blockchain   │  │ Aggregator   │
│ Update       │  │ Add Block    │  │ Weighted Avg │
└──────┬───────┘  └──────────────┘  └──────┬───────┘
       │                                    │
       └────────────────┬───────────────────┘
                        │
                        ▼
                 ┌──────────────┐
                 │ Updated      │
                 │ Global Model │
                 └──────────────┘
```

---

## Design Decisions

### 1. Dataset Choice: Iris vs. Digits

**Decision**: Support both Iris and Digits datasets (configurable)

**Why**:
- **Iris**: Small, fast, good for testing (150 samples, 4 features, 3 classes)
- **Digits**: More complex, better for realistic scenarios (1797 samples, 64 features, 10 classes)

**Alternatives Considered**:
- Custom dataset: More realistic but requires data preparation
- Synthetic data: Good for controlled experiments but less representative
- **Chosen**: sklearn built-in datasets for simplicity and reproducibility

### 2. Model Choice: Logistic Regression

**Decision**: Use sklearn's Logistic Regression

**Why**:
- **Simplicity**: Easy to extract and manipulate weights
- **Fast training**: Quick iterations for simulation
- **Interpretability**: Clear weight structure for updates
- **Sufficient**: Works well for classification tasks

**Alternatives Considered**:
- Neural Networks: More complex, harder to extract/manipulate weights
- SVM: Less straightforward weight updates
- **Chosen**: Logistic Regression for clear weight semantics

**Weight Structure**:
```python
weights = {
    'coef_': np.array of shape (n_classes, n_features),
    'intercept_': np.array of shape (n_classes,)
}
```

### 3. Trust Evaluation: Multi-Factor Scoring

**Decision**: Combine Contribution Score (60%) + Deviation Score (40%)

**Why**:
- **Contribution Score**: Directly measures if update improves accuracy
  - Tests update in isolation on validation set
  - Positive = helpful, Negative = harmful
- **Deviation Score**: Measures alignment with consensus
  - Computes cosine similarity with average update direction
  - High similarity = aligned, Low = outlier

**Alternatives Considered**:
- **Only accuracy**: Misses gradient alignment (could reward lucky updates)
- **Only gradient similarity**: Misses actual contribution (could reward aligned but useless updates)
- **Equal weights**: Less emphasis on actual contribution
- **Chosen**: 60/40 split favoring contribution (results matter more than alignment)

**Implementation**:
```python
# Contribution: Test update individually
test_model = apply_update(global_model, update)
contribution = test_model.accuracy - baseline_accuracy

# Deviation: Cosine similarity with average
cosine_sim = dot(update, avg_update) / (norm(update) * norm(avg_update))

# Combined
score = 0.6 * normalized_contribution + 0.4 * cosine_sim
```

### 4. Reputation Update: Exponential Moving Average

**Decision**: `new_rep = α * old_rep + β * score` where α=0.8, β=0.2

**Why**:
- **Smooth transitions**: Prevents reputation from jumping wildly
- **Memory**: Retains history (80% old, 20% new)
- **Responsive**: Still adapts to new behavior (20% weight on latest score)
- **Bounded**: Scores normalized to [0,1], reputation stays in [0,1]

**Alternatives Considered**:
- **Simple average**: Too slow to adapt, equal weight to all history
- **Latest score only**: Too volatile, ignores history
- **Decay factor**: More complex, similar effect
- **Chosen**: EMA for balance between stability and responsiveness

**Initial Reputation**:
- All clients start with `1.0 / NUM_CLIENTS` (equal trust)
- Allows system to learn client quality over time

### 5. Blockchain: Simple Hash Chain

**Decision**: Implement basic blockchain with SHA256 hashing

**Why**:
- **Immutability**: Previous hash in each block prevents tampering
- **Audit trail**: Complete history of reputation changes
- **Transparency**: All rounds recorded with timestamps
- **Simplicity**: No consensus needed (single authority simulation)

**Block Structure**:
```python
{
    'index': int,
    'timestamp': float,
    'data': {
        'round': int,
        'reputation': [float, ...],
        'accuracy': float,
        'trust_scores': [float, ...]
    },
    'previous_hash': str,
    'hash': str  # SHA256 of all fields
}
```

**Alternatives Considered**:
- **Database**: Simpler but not immutable
- **Log file**: No integrity verification
- **Full blockchain (PoW/PoS)**: Overkill for simulation
- **Chosen**: Hash chain for immutability without complexity

### 6. Aggregation: Reputation-Weighted Average

**Decision**: `global_update = Σ(rep[i] * update[i]) / Σ(rep)`

**Why**:
- **Trust-based**: Higher reputation = more influence
- **Normalized**: Weights sum to 1 (probability distribution)
- **Robust**: Handles zero reputation (falls back to uniform)

**Alternatives Considered**:
- **Uniform average**: Ignores trust (FedAvg)
- **Top-K selection**: Discards low-reputation clients (wasteful)
- **Threshold filtering**: Binary trust (too harsh)
- **Chosen**: Weighted average for smooth trust integration

**Edge Cases Handled**:
- All reputations zero → Uniform weights
- Missing updates → Skip client
- Negative reputation → Clamped to 0

---

## Data Flow Diagrams

### Complete Round Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                         ROUND K                                  │
└─────────────────────────────────────────────────────────────────┘

1. INITIALIZATION
   ┌──────────────┐
   │ Global Model │ (weights from previous round)
   └──────┬───────┘
          │
          ▼
   ┌─────────────────────────────────────┐
   │ Broadcast to N Clients             │
   └──────┬──────────────────────────────┘
          │
          ├─────────────────┬─────────────────┐
          ▼                 ▼                 ▼
   ┌──────────┐      ┌──────────┐    ┌──────────┐
   │ Client 1 │      │ Client 2 │    │ Client N │
   │ X₁, y₁   │      │ X₂, y₂   │    │ Xₙ, yₙ   │
   └────┬─────┘      └────┬─────┘    └────┬─────┘

2. LOCAL TRAINING
          │                 │                 │
          ▼                 ▼                 ▼
   ┌──────────┐      ┌──────────┐    ┌──────────┐
   │ Train on │      │ Train on │    │ Train on │
   │ Local    │      │ Local    │    │ Local    │
   │ Data     │      │ Data     │    │ Data     │
   └────┬─────┘      └────┬─────┘    └────┬─────┘
        │                 │                 │
        ▼                 ▼                 ▼
   ┌──────────┐      ┌──────────┐    ┌──────────┐
   │ Update 1 │      │ Update 2 │    │ Update N │
   │ Δw₁      │      │ Δw₂      │    │ Δwₙ      │
   └────┬─────┘      └────┬─────┘    └────┬─────┘
        │                 │                 │
        └─────────────────┼─────────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │ Collect All Updates   │
              │ [Δw₁, Δw₂, ..., Δwₙ] │
              └───────────┬───────────┘

3. TRUST EVALUATION
                          │
                          ▼
              ┌───────────────────────┐
              │ For each update:      │
              │ 1. Apply to model     │
              │ 2. Test accuracy      │
              │ 3. Compute gradient   │
              │    alignment          │
              └───────────┬───────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │ Trust Scores          │
              │ [s₁, s₂, ..., sₙ]    │
              └───────────┬───────────┘

4. REPUTATION UPDATE
                          │
                          ▼
              ┌───────────────────────┐
              │ Old Reputation        │
              │ [r₁, r₂, ..., rₙ]    │
              └───────────┬───────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │ new_rep[i] =          │
              │   α * old_rep[i] +    │
              │   β * score[i]        │
              └───────────┬───────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │ New Reputation        │
              │ [r₁', r₂', ..., rₙ'] │
              └───────────┬───────────┘

5. BLOCKCHAIN
                          │
                          ▼
              ┌───────────────────────┐
              │ Create Block:         │
              │ {                     │
              │   round: k,           │
              │   reputation: [...],  │
              │   accuracy: acc,      │
              │   trust_scores: [...] │
              │ }                     │
              └───────────┬───────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │ Append to Chain      │
              │ Hash = SHA256(...)   │
              └───────────┬───────────┘

6. AGGREGATION
                          │
                          ▼
              ┌───────────────────────┐
              │ Weighted Average:     │
              │ Σ(rep[i] * Δw[i]) /  │
              │ Σ(rep)                │
              └───────────┬───────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │ Updated Global Model  │
              │ w_new = w_old + Δw    │
              └───────────────────────┘
                          │
                          ▼
                    ┌──────────┐
                    │ Round K+1│
                    └──────────┘
```

### Weight Update Flow

```
┌──────────────┐
│ Global Model │
│ w_global     │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Client Copy  │
│ w_local =    │
│   w_global   │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Local Train  │
│ w_local =    │
│   train(     │
│     X, y)    │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Compute      │
│ Update       │
│ Δw = w_local │
│   - w_global │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Return Δw    │
└──────────────┘
```

### Trust Evaluation Flow

```
┌──────────────┐
│ Updates      │
│ [Δw₁...Δwₙ] │
└──────┬───────┘
       │
       ├─────────────────────────────────┐
       │                                 │
       ▼                                 ▼
┌──────────────┐              ┌──────────────────┐
│ CONTRIBUTION │              │ DEVIATION        │
│              │              │                  │
│ For each i:  │              │ 1. Compute avg   │
│ 1. Apply Δwᵢ│              │    update        │
│ 2. Test acc  │              │ 2. For each i:   │
│ 3. contrib = │              │    cosine_sim(   │
│    acc -     │              │      Δwᵢ, avg)  │
│    baseline  │              │                  │
└──────┬───────┘              └────────┬─────────┘
       │                              │
       │ contrib_scores               │ dev_scores
       │                              │
       └──────────┬───────────────────┘
                  │
                  ▼
         ┌─────────────────┐
         │ Normalize       │
         │ contrib → [0,1] │
         └────────┬────────┘
                  │
                  ▼
         ┌─────────────────┐
         │ Combine:        │
         │ score = 0.6 *   │
         │   contrib +     │
         │   0.4 * dev     │
         └────────┬────────┘
                  │
                  ▼
         ┌─────────────────┐
         │ Trust Scores    │
         │ [s₁...sₙ]      │
         └─────────────────┘
```

### Aggregation Flow

```
┌──────────────┐
│ Updates      │
│ [Δw₁...Δwₙ] │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Reputation   │
│ [r₁...rₙ]   │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Normalize:   │
│ wᵢ = rᵢ /    │
│   Σrⱼ        │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Weighted Sum:│
│ Δw = Σ(wᵢ *  │
│   Δwᵢ)       │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Apply:       │
│ w_new =      │
│   w_old + Δw │
└──────────────┘
```

---

## Implementation Details

### File Structure

```
trust_evaluation/
├── main.py                 # Main pipeline
├── requirements.txt        # Dependencies
├── data/
│   ├── __init__.py
│   └── split_data.py      # Dataset splitting
├── ml/
│   ├── __init__.py
│   ├── model.py           # Model initialization & weight ops
│   ├── trainer.py         # Client training
│   ├── federated.py       # Federated round execution
│   └── aggregator.py      # Weighted aggregation
├── trust/
│   ├── __init__.py
│   ├── evaluator.py       # Trust score computation
│   └── reputation.py      # Reputation updates
├── blockchain/
│   ├── __init__.py
│   ├── block.py           # Block class
│   └── chain.py           # Blockchain class
├── utils/
│   ├── __init__.py
│   ├── config.py          # Configuration
│   └── logger.py           # Logging utilities
└── plots/                 # Generated graphs
    ├── accuracy.png
    └── reputation.png
```

### Key Data Structures

#### Model Weights
```python
weights = {
    'coef_': np.ndarray,      # Shape: (n_classes, n_features)
    'intercept_': np.ndarray  # Shape: (n_classes,)
}
```

#### Client Update
```python
update = {
    'coef_': np.ndarray,      # Weight difference
    'intercept_': np.ndarray  # Bias difference
}
```

#### Block Data
```python
block_data = {
    'round': int,
    'reputation': [float, ...],
    'accuracy': float,
    'trust_scores': [float, ...]
}
```

### Algorithm Pseudocode

#### Main Loop
```
Initialize:
  - Load dataset (Iris/Digits)
  - Split among N clients
  - Initialize global model
  - Initialize reputation = [1/N, ..., 1/N]
  - Create blockchain

For round = 1 to NUM_ROUNDS:
  1. Collect updates from all clients
     For each client:
       - Copy global model
       - Train on local data
       - Compute update = new_weights - old_weights
   
  2. Evaluate trust
     For each update:
       - Test accuracy improvement (contribution)
       - Compute gradient alignment (deviation)
       - Combine: score = 0.6 * contrib + 0.4 * dev
   
  3. Update reputation
     For each client:
       rep[i] = α * rep[i] + β * score[i]
   
  4. Add blockchain block
     block = {
       round, reputation, accuracy, trust_scores
     }
     chain.add_block(block)
   
  5. Aggregate updates
     weights = Σ(rep[i] * update[i]) / Σ(rep)
     global_model += weights
   
  6. Evaluate and log
     accuracy = evaluate(global_model, test_set)
     log(round, accuracy, reputation)

Visualize:
  - Plot accuracy over rounds
  - Plot reputation over rounds
```

#### Trust Evaluation Algorithm
```
Input: updates [Δw₁, ..., Δwₙ], global_model, test_data

1. Contribution Scores:
   baseline_acc = evaluate(global_model, test_data)
   For each update Δwᵢ:
     test_model = global_model + Δwᵢ
     test_acc = evaluate(test_model, test_data)
     contrib[i] = test_acc - baseline_acc

2. Deviation Scores:
   avg_update = mean([Δw₁, ..., Δwₙ])
   For each update Δwᵢ:
     cosine_sim = dot(Δwᵢ, avg_update) / (norm(Δwᵢ) * norm(avg_update))
     dev[i] = cosine_sim

3. Normalize:
   contrib_norm = normalize(contrib) to [0, 1]
   dev_norm = dev (already in [-1, 1], map to [0, 1])

4. Combine:
   score[i] = 0.6 * contrib_norm[i] + 0.4 * dev_norm[i]

Output: scores [s₁, ..., sₙ]
```

---

## Component Breakdown

### 1. Data Module (`data/split_data.py`)

**Purpose**: Split dataset into client-specific training sets

**Key Function**:
```python
split_data(X, y, num_clients, test_size=0.2, random_state=42)
```

**Process**:
1. Split dataset into train/test (80/20)
2. Shuffle training indices
3. Divide indices into N chunks
4. Return list of (X_train, y_train, X_test, y_test) per client

**Design Choice**: Stratified split to maintain class distribution

### 2. Model Module (`ml/model.py`)

**Purpose**: Model initialization and weight manipulation

**Key Functions**:
- `init_model()`: Create LogisticRegression
- `get_model_weights(model)`: Extract weights dict
- `set_model_weights(model, weights)`: Set weights
- `compute_weight_update(old, new)`: Compute difference
- `apply_update(weights, update, scale)`: Apply update

**Design Choice**: Dictionary-based weight storage for flexibility

### 3. Trainer Module (`ml/trainer.py`)

**Purpose**: Client-side training

**Class**: `Client`
- `__init__(X_train, y_train, X_test, y_test)`: Initialize with data
- `train_and_get_update(global_model)`: Train and return update
- `evaluate(model)`: Evaluate on local test set

**Process**:
1. Copy global model
2. Train on local data
3. Compute weight difference
4. Return update

### 4. Federated Module (`ml/federated.py`)

**Purpose**: Execute federated learning round

**Function**: `run_federated_round(clients, global_model)`

**Process**:
1. For each client: train and get update
2. Return list of updates

### 5. Aggregator Module (`ml/aggregator.py`)

**Purpose**: Weighted aggregation of updates

**Function**: `weighted_aggregate(global_model, updates, reputation_scores)`

**Process**:
1. Normalize reputation to sum to 1
2. Weight each update by reputation
3. Sum weighted updates
4. Apply to global model

**Edge Cases**:
- All reputations zero → Uniform weights
- Missing updates → Skip client

### 6. Trust Evaluator (`trust/evaluator.py`)

**Purpose**: Compute trust scores

**Function**: `compute_scores(client_updates, global_model, clients, test_data)`

**Process**:
1. **Contribution**: Test each update individually
2. **Deviation**: Compute cosine similarity with average
3. **Combine**: Weighted sum (60/40)

**Design Choice**: Test updates in isolation for true contribution

### 7. Reputation Module (`trust/reputation.py`)

**Purpose**: Update reputation scores

**Function**: `update_reputation(old_reputation, scores, alpha=0.8, beta=0.2)`

**Process**:
1. Normalize scores to [0, 1]
2. Apply EMA: `new = α * old + β * score`
3. Clamp to [0, 1]

**Design Choice**: EMA for smooth, memory-retaining updates

### 8. Blockchain Module (`blockchain/`)

**Block Class** (`block.py`):
- Stores: index, timestamp, data, previous_hash
- Computes: SHA256 hash of all fields

**Chain Class** (`chain.py`):
- `create_genesis_block()`: Initialize chain
- `add_block(data)`: Append new block
- `is_valid()`: Verify chain integrity

**Design Choice**: Simple hash chain (no consensus needed for simulation)

### 9. Main Pipeline (`main.py`)

**Purpose**: Orchestrate entire simulation

**Process**:
1. Load and split data
2. Initialize model and reputation
3. For each round:
   - Run federated round
   - Evaluate trust
   - Update reputation
   - Add blockchain block
   - Aggregate updates
   - Log results
4. Generate visualizations

---

## Usage

### Installation

```bash
pip install -r requirements.txt
```

### Configuration

Edit `utils/config.py`:
```python
NUM_CLIENTS = 5        # Number of federated clients
NUM_ROUNDS = 10        # Number of training rounds
DATASET_NAME = 'iris'  # 'iris' or 'digits'
RANDOM_STATE = 42      # Random seed
ALPHA = 0.8            # Reputation decay
BETA = 0.2             # New score weight
```

### Running

```bash
python3 main.py
```

### Output

1. **Console Logs**:
   - Per-round accuracy
   - Per-round reputation
   - Final reputation table
   - Blockchain status

2. **Plots**:
   - `plots/accuracy.png`: Accuracy over rounds
   - `plots/reputation.png`: Reputation scores over rounds

3. **Blockchain**:
   - Chain length: NUM_ROUNDS + 1 (including genesis)
   - Each block contains round data

### Example Output

```
[INFO] Starting Federated Learning with Trust Evaluation Simulation
[INFO] Configuration: 5 clients, 10 rounds, dataset: iris
[INFO] Dataset loaded: 150 samples, 4 features

--- Round 1/10 ---
Accuracy: 0.8333
Reputation: ['0.200', '0.200', '0.200', '0.200', '0.200']

...

[INFO] Final accuracy: 0.9667
[INFO] Blockchain length: 11 blocks
[INFO] Blockchain valid: True
```

---

## Future Enhancements

### Possible Improvements

1. **Advanced Trust Metrics**:
   - Shapley values for contribution
   - Gradient magnitude analysis
   - Update consistency over time

2. **Adversarial Defense**:
   - Outlier detection (statistical tests)
   - Byzantine-robust aggregation
   - Differential privacy

3. **Blockchain Enhancements**:
   - Merkle trees for efficient verification
   - Smart contracts for automatic reputation
   - Distributed consensus (PoS/PoW)

4. **Model Improvements**:
   - Support for neural networks
   - Federated averaging variants
   - Adaptive learning rates

5. **Evaluation**:
   - More datasets
   - Malicious client injection
   - Heterogeneous data distribution

---

## References

- **Federated Learning**: McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data"
- **Trust in ML**: Li et al., "A Survey on Trustworthy Federated Learning"
- **Reputation Systems**: Resnick et al., "Reputation Systems"
- **Blockchain**: Nakamoto, "Bitcoin: A Peer-to-Peer Electronic Cash System"

---

## License

This project is for educational and research purposes.

---

**Author**: Trust Evaluation ML System  
**Version**: 1.0  
**Last Updated**: 2024

