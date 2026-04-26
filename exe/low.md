# Trust Evaluation in Federated Learning — Low-Level Technical Description

This document maps **directly to the current codebase**: modules, data structures, control flow, and formulas as implemented. Paths are relative to the repository root.

---

## 1. Repository layout (Python)

| Path | Role |
|------|------|
| `main.py` | CLI, orchestration loop, plotting, exports |
| `utils/config.py` | Default hyperparameters and flags |
| `utils/logger.py` | Console logging helpers |
| `utils/tracker.py` | `ExperimentTracker`: JSONL per round, CSV export, `summary.json` |
| `data/split_data.py` | Train/test split and per-client assignment (IID / class_skew / dirichlet) |
| `ml/model.py` | `LogisticRegression` wrapper, weight get/set, update math |
| `ml/trainer.py` | `Client` class: local fit, attacks, DP noise, auth |
| `ml/attacks.py` | Label flips, targeted poison, scale update, Gaussian noise on updates |
| `ml/federated.py` | `run_federated_round`: sampling, dropout, staleness, auth |
| `ml/aggregator.py` | `aggregate` and variants: reputation, uniform, median, trimmed mean, clip, Krum, masked path |
| `trust/evaluator.py` | `compute_scores`: multi-term trust + diagnostics |
| `trust/reputation.py` | `update_reputation`: EMA + decay + floor + normalize |
| `blockchain/block.py` | `Block`: SHA-256 hash, HMAC-SHA256 signature |
| `blockchain/chain.py` | `Blockchain`: genesis, append, validate, JSON/SQLite export |

**Entry point:** `python main.py` with optional arguments (see `parse_args()` in `main.py`).

---

## 2. Configuration sources

1. **Defaults** — `utils/config.py` (`NUM_CLIENTS`, `NUM_ROUNDS`, `DATASET_NAME`, `SPLIT_STRATEGY`, `AGGREGATION_METHOD`, async/attack/DP/auth keys, `OUTPUT_DIR`, etc.).
2. **CLI overrides** — All major knobs exposed in `parse_args()`; passed into `build_clients`, `run_federated_round`, `aggregate`, etc.

---

## 3. Data pipeline

### 3.1 Loading

- `load_dataset(name)` in `main.py`: `sklearn.datasets.load_iris` or `load_digits`.

### 3.2 Splitting (`data/split_data.py`)

- **Global stratified train/test** — `train_test_split(..., stratify=y, test_size=0.2)`.
- **IID** (`split_data`): shuffle train indices, contiguous chunks to clients; **same** `X_test, y_test` for every client.
- **class_skew** (`_class_skew_split`): per-class allocation with Dirichlet-style extras so clients get **different class mixes** but classes are spread.
- **dirichlet** (`_dirichlet_split`): per-class Dirichlet allocation across clients; **empty clients** are repaired by moving one sample from the largest client.

**Client tuple:** `(X_train, y_train, X_test, y_test)` — test set is **shared** across clients in all strategies.

---

## 4. Global model initialization (`main.py`)

- `global_model = init_model()` → `sklearn.linear_model.LogisticRegression(max_iter=200, solver='lbfgs', random_state=42)`.
- `global_model.fit(X_test, y_test)` — uses the **shared test set** as initialization data (non-standard for FL; affects baseline).

---

## 5. Client object (`ml/trainer.py`)

**Constructor stores:** local data, `client_id`, `attack_type` (`none` | `label_flip` | `scaled_poison` | `targeted_poison`), scale and class indices for targeted attacks, `auth_token`, `dp_noise_std`.

**`train_and_get_update(global_model, expected_auth_token, random_state)`**

1. If `expected_auth_token` is not `None` and `auth_token` mismatches → `PermissionError` (caller drops client).
2. `global_weights = get_model_weights(global_model)`; `local_model = deepcopy(global_model)`.
3. Training labels: `label_flip` → `flip_labels`; `targeted_poison` → `targeted_label_poison`; else raw `y_train`.
4. `local_model.fit(X_train, local_y)`.
5. `compute_weight_update(global_weights, get_model_weights(local_model))`.
6. **Update-space attack:** `scaled_poison` → `scale_update`.
7. `add_dp_noise(update, dp_noise_std, random_state)`.

**Output:** dict `{'coef_': ΔW, 'intercept_': Δb or None}` aligned to global class order (`ml/model.py` handles class reordering when local `classes_` differ).

---

## 6. Federated round (`ml/federated.py`)

**`run_federated_round(...)`**

- Computes `num_selected = max(1, round(fraction * n_clients))`, samples **without replacement** from client indices.
- For each selected index:
  - **Async dropout:** if `async_mode` and random `< dropout_prob` → index added to `dropped_clients`, no update.
  - Else `train_and_get_update` with `expected_auth_token` if `require_auth`.
  - **Straggler:** if `async_mode` and `max_staleness > 0` and random `< straggler_prob`, sample staleness `1..max_staleness` and **`_apply_staleness_decay`**: multiply `coef_` and `intercept_` by `1/(1+staleness)`.
- **Return:** `updates` — list of length `n_clients`, `None` where no contribution; `selected_indices`; metadata: `dropped_clients`, `staleness`, `authenticated`.

---

## 7. Trust evaluation (`trust/evaluator.py`)

**`compute_scores(client_updates, global_model, clients, test_data, history_scores, anomaly_z_threshold=2.5)`**

- `clients` is intentionally unused (`del clients`).
- **Baseline:** `baseline_accuracy = global_model.score(X_test, y_test)`.
- For each index `idx`:
  - If `update is None`: zeros for contribution, deviation, norm; skip model apply.
  - Else:
    - **Contribution:** deepcopy global → `apply_update` with full update → `score` on `(X_test, y_test)` → `contribution = acc - baseline_accuracy`.
    - **Deviation:** flatten `coef_` to vector `vec`; `avg_update_vec` = mean of **valid** updates’ coef flattened; `deviation_scores[idx] = cosine(vec, avg_update_vec)`.
    - **Norm:** \(\|vec\|\) for anomaly step.
- **Normalize contributions** across clients with `_normalize` (min-max to \([0,1]\); constant → `0.5` each).
- **Consistency:** for each client, compare current normalized contrib to **historical mean** of past trust scores in `history_scores[idx]` → `max(0, 1 - |current - mean_past|)`; if no history → `0.5`.
- **Variance penalty:** if `len(past) >= 2`, `min(1, var(past))` else `0`.
- **Anomaly:** z-score of update norms; if `z > anomaly_z_threshold`, penalty `1.0` else `0.0` (std 0 → no penalty).

**Final trust (per client `i`):**

\[
s_i = 0.45 \cdot \tilde{c}_i + 0.25 \cdot d_i + 0.20 \cdot k_i - 0.05 \cdot v_i - 0.05 \cdot a_i
\]

then clamp to \([0,1]\), where \(\tilde{c}\) = normalized contribution, \(d\) = cosine, \(k\) = consistency, \(v\) = variance penalty, \(a\) = anomaly penalty.

**Diagnostics dict** returned for logging: baseline accuracy, raw contributions, deviations, consistencies, variance and anomaly penalties.

**Note:** `main.py` appends each round’s `trust_scores` to `trust_history` **after** `compute_scores`, so consistency in round `r` uses history **through** `r-1`.

---

## 8. Reputation (`trust/reputation.py`)

**`update_reputation(old_reputation, scores, alpha, beta, floor, decay, normalize=True)`**

1. Require `len(old_reputation) == len(scores)`.
2. `normalized_scores = _normalize_scores(scores)` — min-max per vector to \([0,1]\); flat → `0.5` everywhere.
3. For each client \(i\):

   \[
   u_i = \alpha \cdot r_i^{old} + \beta \cdot \hat{s}_i
   \]

   then

   \[
   u_i' = (1-\delta)\cdot u_i + \delta \cdot \frac{1}{n}
   \]

   with \(\delta\) = `decay`, then clamp to `[floor, 1]`.

4. If `normalize`: divide by \(\sum_i u_i'\) so reputations sum to **1** (if sum is 0, reset to uniform).

Default config: `ALPHA=0.8`, `BETA=0.2`, `REPUTATION_FLOOR=0.01`, `REPUTATION_DECAY=0.02`.

---

## 9. Aggregation (`ml/aggregator.py`)

**Valid updates:** `_valid_indexed_updates` = list of `(index, update)` for non-`None` entries.

### 9.1 Reputation-weighted mean

- Weights: `max(reputation[idx], 0)` for each valid index; normalize to sum 1.
- `_aggregate_mean` builds weighted sum of `coef_` and `intercept_`.
- `apply_update(get_model_weights(global_model), agg_update, scale=1.0)` then `set_model_weights`.

### 9.2 Uniform (FedAvg-style on updates)

- Same with equal weights over valid updates.

### 9.3 Median / trimmed mean

- Stack `coef_` (and `intercept_` if present); coordinate-wise median or sort-trim-mean along client axis.

### 9.4 Clipping + mean

- `_clip_update` flattens coef (+ intercept), scales whole vector to `clip_norm` if L2 norm exceeds it, then uniform mean.

### 9.5 Krum

- Flatten each update; for each candidate \(i\), sum squared distances to **nearest** `n - malicious_count - 2` other points (standard Krum score); pick update with **minimum** score. If `n <= 2*malicious_count+2`, falls back to uniform.

### 9.6 Secure aggregation flag (`secure_aggregation=True` and method ∈ `{reputation, uniform}`)

- For each valid update, draw Gaussian mask matching shapes, add mask to update (“masked update”), aggregate masked updates and masks separately with same weights as mean aggregation, then **`agg_update = agg_masked - agg_mask`** (masks cancel in expectation). This is a **simplified** masking demo, not interactive cryptography.

---

## 10. Main loop order (`main.py`)

For `round_num` in `1..NUM_ROUNDS`:

1. `run_federated_round` → `client_updates`, `selected_clients`, `round_meta`.
2. `compute_scores(..., history_scores=trust_history)` → `trust_scores`, `trust_diag`.
3. For each client `idx`: `trust_history[idx].append(trust_scores[idx])`.
4. `reputation = update_reputation(reputation, trust_scores, ...)`.
5. `global_model = aggregate(global_model, client_updates, reputation_scores=reputation, method=..., ...)`.
6. `accuracy = model.score(X_test, y_test)`.
7. `tracker.log_round({...})`; `blockchain.add_block(round_record)`.
8. Append to `round_accuracies` and `round_reputations`.

**Important:** Aggregation uses **post-update** `reputation` for the current round.

---

## 11. Blockchain

**`blockchain/block.py`**

- Payload: `index`, `timestamp`, `data`, `previous_hash`.
- `hash = SHA256(json.dumps(payload, sort_keys=True))`.
- `signature = HMAC_SHA256(key=signature_key, message=payload_json)`.

**`blockchain/chain.py`**

- Genesis: `data={'round': 0, 'reputation': [], 'message': 'Genesis block'}`, `previous_hash='0'`.
- `is_valid`: for each block after genesis, recompute hash and signature, check `previous_hash` link.
- `save_to_file`: JSON array of block dicts.
- `save_to_sqlite`: `CREATE TABLE blocks`, `DELETE`, insert all rows.

**Block payload from FL** (`main.py`): includes `round`, `accuracy`, `trust_scores`, `reputation`, `participants`, `dropped`, `staleness`, `authenticated`, `trust_diagnostics`.

---

## 12. Experiment tracking (`utils/tracker.py`)

- `log_round`: append one JSON line to `output_dir/rounds.jsonl`.
- `export_csv`: columns `round`, `accuracy`, `trust_client_*`, `reputation_client_*`.
- `export_summary`: arbitrary dict → `summary.json` (from `main.py` includes CLI snapshot, paths, final accuracy, chain validity).

---

## 13. Plotting (`main.py`)

- `plots/accuracy.png` — accuracy vs round.
- `plots/reputation.png` — one series per client for reputation vs round.
- Y-limits `[0,1]` for both.

---

## 14. Edge cases and behaviors

- **All clients missing in a round:** aggregators return `global_model` unchanged; trust list length still equals `n_clients` with zeros for missing slots.
- **Reputation aggregation:** if sum of weights is 0, `_aggregate_mean` uses uniform weights.
- **Krum:** needs enough clients relative to `malicious_count`; otherwise uniform fallback.
- **Class alignment:** `compute_weight_update` maps local coef rows to global class indices when `classes_` differ.

---

## 15. Dependencies

See `requirements.txt` (typically `numpy`, `scikit-learn`, `matplotlib`; standard library for `json`, `csv`, `sqlite3`, `argparse`).

---

This file should be updated if signatures or formulas in `evaluator.py`, `reputation.py`, or `aggregate()` change.
