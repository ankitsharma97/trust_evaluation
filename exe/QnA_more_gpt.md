# Trust Evaluation Project - Deep Q&A, Code Walkthrough, Cross-Questions, and Key Notes

This document is a deeper companion to `QnA.md` and `QnA_more.md`.
It is written for viva, presentation defense, interview discussion, and code understanding.

Scope:
- Covers all executable Python files in the project.
- Explains why each file exists.
- Explains every important function or method.
- Adds related questions, cross-questions, and short defense-ready answers.
- Adds step-by-step reasoning for the main execution flow.
- Adds glossary, full forms, and quick notes for technical terms.

Note:
- `__init__.py` files are package markers. They do not contain core business logic, so they are noted briefly instead of being expanded like the main modules.

---

## 1. One-Line System Summary

This project simulates a federated learning system where multiple clients train locally, send model updates, get trust-scored, have their long-term reputation updated, and then contribute to a global model through configurable robust aggregation, while every round is logged and recorded in a signed blockchain-style audit chain.

---

## 2. End-to-End Flow of the Code

## Q: What is the exact pipeline from start to finish?
A:
1. Read configuration and CLI arguments.
2. Load dataset.
3. Split data across clients using IID or non-IID strategy.
4. Build client objects with attack, privacy, and authentication settings.
5. Initialize the global model.
6. Initialize equal reputation for all clients.
7. Create blockchain ledger and experiment tracker.
8. For each round, select clients and collect updates.
9. Compute trust scores from the received updates.
10. Append trust scores to client history.
11. Update reputations using trust scores.
12. Aggregate updates into the global model.
13. Evaluate global accuracy.
14. Log round outputs to tracker and blockchain.
15. Save plots, CSV, JSON, and SQLite outputs.

## Q: Why is this order important?
A: Because trust must be computed before reputation, and reputation must be updated before reputation-weighted aggregation can reflect past and present client behavior.

## Cross-Q: Why not aggregate first and score later?
Response: If aggregation happens first, malicious updates may already influence the global model before the system judges them. The current order reduces that risk.

---

## 3. Step-by-Step Reasoning for `main.py`

### Step 1: `parse_args()`
Why it exists:
- Lets the same code support many experiments without manual code edits.
- Makes the project reproducible and script-friendly.

Related questions:
- Q: Why use CLI instead of hardcoding values?
  A: It supports repeatable experiments and faster comparison between settings.
- Cross-Q: Why not use only `config.py`?
  Response: `config.py` provides defaults, while CLI allows runtime overrides.

### Step 2: `load_dataset()`
Why it exists:
- Keeps dataset loading separate from training logic.
- Makes it easy to switch between `iris` and `digits`.

Related questions:
- Q: Why only two datasets?
  A: This is a controlled simulation focused on system design, not benchmark scale.
- Cross-Q: Can it be extended?
  Response: Yes. The function is isolated, so more datasets can be added with minimal impact.

### Step 3: `split_data_with_strategy()`
Why it exists:
- Federated learning behavior depends heavily on how client data is distributed.
- Non-IID splits are needed for realism.

Related questions:
- Q: Why not always use IID?
  A: IID is simpler but unrealistic. Real devices often hold biased local data.
- Cross-Q: Why split before client creation?
  Response: Because each client object needs its own local training data at construction time.

### Step 4: `build_clients()`
Why it exists:
- Encapsulates client creation.
- Injects attack behavior, auth tokens, poisoning parameters, and DP noise settings cleanly.

Related questions:
- Q: Why use a builder function instead of creating clients inline in `main()`?
  A: It keeps `main()` readable and centralizes client-specific setup logic.
- Cross-Q: How are malicious clients selected?
  Response: Through `attack_client_ids`, which are parsed from CLI input.

### Step 5: Initialize global model with `init_model()` and fit once
Why it exists:
- The sklearn logistic regression model needs to be fitted once so attributes like `coef_`, `intercept_`, and `classes_` exist.
- The code uses the first client's test split as a bootstrap fit so weight extraction works.

Related questions:
- Q: Why fit on `X_test, y_test` initially?
  A: It is a bootstrap step to initialize model parameters for simulation. It is not ideal experimental protocol, but it enables weight-based FL operations with sklearn.
- Cross-Q: Is that a data leakage risk?
  Response: Yes, in strict ML evaluation terms it is not clean. In this project it is used as a practical initialization shortcut for the simulation.

### Step 6: Initialize equal reputation
Why it exists:
- All clients should start with equal trust unless prior evidence exists.
- This avoids bias at round 1.

Related questions:
- Q: Why uniform initialization?
  A: No client has behavioral history at the start.
- Cross-Q: Could prior reputation be used?
  Response: Yes, but that would require external evidence or previous runs.

### Step 7: Create blockchain and tracker
Why it exists:
- Tracker stores experiment outputs for analysis.
- Blockchain stores tamper-evident round history for auditability.

Related questions:
- Q: Why keep both?
  A: Tracker is for analytics; blockchain is for integrity and audit trail.
- Cross-Q: Is the blockchain decentralized?
  Response: No. It is a local signed hash chain, not a distributed consensus blockchain.

### Step 8: `run_federated_round()`
Why it exists:
- Simulates real FL participation dynamics.
- Handles partial participation, dropout, auth failure, and staleness.

Related questions:
- Q: Why not let all clients always participate?
  A: Real FL systems rarely have full participation every round.
- Cross-Q: What does async mode change?
  Response: It introduces dropouts and stale updates to make the round more realistic.

### Step 9: `compute_scores()`
Why it exists:
- Raw updates are not equally trustworthy.
- This step evaluates update usefulness and suspiciousness before reputation is updated.

Related questions:
- Q: Why use multiple trust factors?
  A: A single metric is easy to game and too noisy.
- Cross-Q: Why include both reward and penalty terms?
  Response: Because good trust should recognize contribution while also suppressing instability and anomalies.

### Step 10: Update `trust_history`
Why it exists:
- Historical consistency and variance require past round behavior.
- Trust is not only about current round performance.

Related questions:
- Q: Why track history externally instead of inside the client?
  A: Trust is a server-side decision and should remain separate from client internals.

### Step 11: `update_reputation()`
Why it exists:
- Converts short-term trust into long-term influence.
- Smooths noisy round-by-round fluctuations.

Related questions:
- Q: Why not use trust score directly as aggregation weight?
  A: Reputation gives memory and stability, while direct trust-only weighting can be too reactive.

### Step 12: `aggregate()`
Why it exists:
- Combines client updates into the next global model.
- Supports robust and secure variants.

Related questions:
- Q: Why make aggregation configurable?
  A: Different attack settings require different defenses, and comparison is a core project goal.

### Step 13: `evaluate_global_model()`
Why it exists:
- Measures whether the round improved the global model.
- Produces an interpretable outcome metric.

Related questions:
- Q: Why use accuracy?
  A: It is simple and sufficient for the chosen small classification datasets.
- Cross-Q: Is accuracy enough under targeted attacks?
  Response: Not always. Targeted attacks can preserve global accuracy while harming specific classes.

### Step 14: Log round record
Why it exists:
- Makes every round inspectable later.
- Supports debugging, plotting, and post-analysis.

### Step 15: Save plots and final artifacts
Why it exists:
- Makes results presentation-ready.
- Ensures reproducibility and audit availability after the run ends.

---

## 4. File-by-File Deep Q&A

## `main.py`
Purpose:
- Entry point and experiment orchestrator.

### `parse_int_list(text)`
What it does:
- Converts comma-separated strings like `"1,3,4"` into `[1, 3, 4]`.

Why needed:
- CLI arguments arrive as strings.
- Attack client IDs and unauthenticated client IDs must be converted into integer lists.

Q: Why return an empty list for blank input?
A: It avoids failure and treats missing configuration as "no selected clients."

Cross-Q: Why not validate duplicates here?
Response: Duplicate IDs do not break correctness because the downstream code converts them to sets.

### `parse_args()`
What it does:
- Defines all runtime parameters for data, attacks, aggregation, privacy, auth, and output handling.

Why needed:
- Turns the project into a configurable experiment runner.

Q: Which arguments matter most in viva discussion?
A: `--split`, `--aggregation`, `--attack-type`, `--client-fraction`, `--async-mode`, and reputation parameters.

Cross-Q: Why expose so many flags?
Response: Because the project is designed for comparison across scenarios, not a single fixed run.

### `load_dataset(dataset_name)`
What it does:
- Loads `iris` or `digits` from sklearn.

Why needed:
- Keeps external dataset selection separate from training logic.

Q: Why sklearn datasets?
A: They are lightweight, reliable, and enough to demonstrate system behavior.

### `evaluate_global_model(model, X_test, y_test)`
What it does:
- Calls `model.score`.

Why needed:
- Central place for global evaluation.
- Easy to replace later with richer metrics.

Q: Why wrap a one-line method?
A: To keep orchestration readable and preserve extension flexibility.

### `build_clients(args, client_data)`
What it does:
- Creates one `Client` per data split and injects attack/auth/privacy configuration.

Why needed:
- Separates experiment setup from training loop logic.

Q: Why assign attack type per client instead of globally?
A: Because FL threat models often involve only a subset of malicious clients.

Cross-Q: Why make invalid auth token deterministic as `invalid-token-{i}`?
Response: It makes auth-failure simulation explicit and repeatable.

### `main()`
What it does:
- Runs the complete simulation.

Why needed:
- Coordinates every module in the system.

Q: What is the most important design idea in `main()`?
A: The separation of short-term trust scoring, long-term reputation updating, and final aggregation.

Cross-Q: What is the biggest engineering compromise in `main()`?
Response: The bootstrap fitting of the global sklearn model using a test split so that model parameters exist before FL-style updates start.

Key notes:
- `args.seed + round_num` changes randomness per round while remaining reproducible.
- `trust_history` is a dictionary of per-client score history.
- `round_record` is the audit unit stored in both tracker and blockchain.

---

## `data/split_data.py`
Purpose:
- Creates per-client datasets under IID and non-IID conditions.

### `split_data(...)`
What it does:
- Performs a standard train/test split, shuffles training indices, and distributes them nearly equally across clients.

Why needed:
- Provides the IID baseline.

Q: Why stratify in `train_test_split`?
A: To preserve class balance in train and test sets.

Cross-Q: Why share the same test set across all clients?
Response: It gives a common evaluation target for comparing local and global behavior.

### `_class_skew_split(...)`
What it does:
- Distributes each class unevenly across clients while still trying to expose all classes to clients.

Why needed:
- Simulates class imbalance without making clients completely class-isolated.

Q: Why start with `base_counts = np.ones(num_clients)`?
A: It tries to give each client at least one sample from a class when enough samples exist.

Cross-Q: Why use Dirichlet proportions inside class skew too?
Response: To create controlled imbalance in the extra samples while keeping the split more realistic than simple equal slicing.

### `_dirichlet_split(...)`
What it does:
- Uses a Dirichlet distribution to assign class-specific proportions across clients.

Why needed:
- Dirichlet-based splitting is a standard way to simulate non-IID heterogeneity in FL research.

Q: Why does low alpha create stronger heterogeneity?
A: Because lower alpha produces more concentrated proportions, so a class is more likely to cluster on fewer clients.

Cross-Q: Why repair empty clients afterward?
Response: Because empty clients break training and distort participation logic.

### `split_data_with_strategy(...)`
What it does:
- Dispatches to IID, class skew, or Dirichlet splitting.

Why needed:
- Gives one public interface for all split modes.

Q: Why keep helper methods private with `_` prefix?
A: They are internal implementation details; the public API is the strategy dispatcher.

Key notes:
- IID = Independent and Identically Distributed.
- Non-IID = data is uneven, biased, or heterogeneous across clients.
- Dirichlet alpha controls skew intensity.

---

## `ml/model.py`
Purpose:
- Handles model creation and weight conversion needed for FL-style update passing.

### `init_model(n_features=None, n_classes=None)`
What it does:
- Returns a `LogisticRegression` model.

Why needed:
- Centralizes model configuration.

Q: Why logistic regression?
A: It is simple, fast, interpretable, and enough for demonstrating aggregation and trust behavior.

Cross-Q: Why are `n_features` and `n_classes` unused?
Response: They appear reserved for extensibility. The current sklearn model infers those during fitting.

### `get_model_weights(model)`
What it does:
- Extracts `coef_`, `intercept_`, and `classes_` into a dictionary.

Why needed:
- FL aggregation operates on parameter tensors, not on opaque sklearn objects.

Q: Why return a dictionary instead of a flat vector?
A: It preserves parameter structure and keeps intercept handling explicit.

### `set_model_weights(model, weights)`
What it does:
- Writes weight dictionaries back into a model object.

Why needed:
- Lets aggregated updates be reinserted into the global model.

Q: Why copy arrays during set/get?
A: To reduce accidental aliasing and side effects.

### `compute_weight_update(old_weights, new_weights)`
What it does:
- Computes the delta between old and new weights.
- Aligns class dimensions if local and global class sets differ.

Why needed:
- In FL, clients send updates, not full retrained server models.
- Class alignment is necessary because some local clients may not observe every class.

Q: Why is class alignment important in non-IID settings?
A: Without it, rows in `coef_` may refer to different classes across clients, producing meaningless aggregation.

Cross-Q: What happens if a client did not see a class?
Response: The aligned weight matrix keeps zeros for missing class rows so the update remains shape-compatible.

### `apply_update(weights, update, scale=1.0)`
What it does:
- Adds a scaled update to an existing weight dictionary.

Why needed:
- Used by both scoring and aggregation paths.

Q: Why keep `scale` as a parameter?
A: It supports flexible reuse, including subtraction-like operations or weighted application.

Key notes:
- `coef_` = learned feature weights.
- `intercept_` = bias term.
- `classes_` = class labels known to the fitted model.

---

## `ml/trainer.py`
Purpose:
- Defines the federated client and its local training behavior.

### `Client.__init__(...)`
What it does:
- Stores local data, identity, attack settings, auth token, and DP noise configuration.

Why needed:
- Each client must behave independently.

Q: Why store both train and test data in the client?
A: Training uses local train data, and optional evaluation can use local test data.

### `Client._get_training_labels(...)`
What it does:
- Applies label-space poisoning when configured.

Why needed:
- Label poisoning must happen before local fitting.

Q: Why separate targeted poisoning from label flipping?
A: Because one is broad corruption and the other is class-specific manipulation.

Cross-Q: Why return original labels when source or target class is missing?
Response: It fails safely instead of silently producing undefined behavior.

### `Client._attack_update(update)`
What it does:
- Applies update-space attack after training.

Why needed:
- Some attacks manipulate model updates rather than local data labels.

Q: Why apply scaled poison after training instead of before?
A: Because scaled poisoning is an update-magnitude attack, not a dataset attack.

### `Client.train_and_get_update(...)`
What it does:
- Authenticates client if required.
- Copies global model.
- Trains locally.
- Computes the weight update.
- Applies attacks and DP noise.

Why needed:
- This is the core client-side FL action.

Q: Why deep copy the global model?
A: To prevent one client's local training from modifying the shared global model in place.

Cross-Q: Why add DP noise after attack scaling?
Response: The method models the final transmitted update. Noise is applied to whatever the client sends outward.

### `Client.evaluate(model)`
What it does:
- Scores a model on the client's local test set.

Why needed:
- Provides a local evaluation hook even if the current pipeline mostly uses a shared test set.

Key notes:
- DP = Differential Privacy.
- Local training means data never leaves the client object.

---

## `ml/attacks.py`
Purpose:
- Contains adversarial and privacy transformations.

### `flip_labels(y, classes, random_state=None)`
What it does:
- Randomly remaps every class to a different class.

Why needed:
- Simulates broad label corruption.

Q: Why keep shuffling until no class maps to itself?
A: Because a self-map would leave part of the data unchanged and weaken the attack definition.

### `targeted_label_poison(y, source_class, target_class)`
What it does:
- Replaces only one source class with a target class.

Why needed:
- Simulates stealthier task-specific attacks.

Q: Why is targeted poisoning harder to detect?
A: Because overall accuracy may remain acceptable while one class pair is intentionally damaged.

### `scale_update(update, factor)`
What it does:
- Multiplies update vectors by a factor.

Why needed:
- Simulates high-magnitude poisoning designed to dominate averaging.

### `add_dp_noise(update, noise_std, random_state=None)`
What it does:
- Adds Gaussian noise to update parameters.

Why needed:
- Simulates local differential privacy protection.

Q: Why Gaussian noise?
A: It is a standard simple perturbation mechanism for privacy experiments.

Cross-Q: What tradeoff does DP noise introduce?
Response: Better privacy usually comes at the cost of lower utility or slower convergence.

---

## `ml/federated.py`
Purpose:
- Simulates one FL round with participation uncertainty.

### `_apply_staleness_decay(update, staleness)`
What it does:
- Scales down older updates by `1 / (1 + staleness)`.

Why needed:
- Older updates are less aligned with the current global model.

Q: Why use inverse decay?
A: It is simple, stable, and guarantees larger staleness means lower impact.

### `run_federated_round(...)`
What it does:
- Selects clients.
- Applies dropout.
- Enforces authentication.
- Requests updates.
- Applies staleness decay to stragglers.
- Returns updates and metadata.

Why needed:
- Encapsulates round-level systems behavior separately from model aggregation.

Q: Why return metadata as well as updates?
A: Because dropouts, authenticated clients, and staleness matter for analysis and audit.

Cross-Q: Why keep `updates` length equal to total clients and fill missing entries with `None`?
Response: That preserves client index alignment across trust scoring, reputation updates, and aggregation logic.

Key notes:
- Async = asynchronous.
- Straggler = a slow client whose update arrives late.
- Dropout = selected client that does not contribute that round.

---

## `ml/aggregator.py`
Purpose:
- Implements standard and robust aggregation methods.

### `_valid_indexed_updates(updates)`
What it does:
- Filters out `None` updates while preserving original client index.

Why needed:
- Some clients drop out or fail auth.

### `_flatten_update(update)`
What it does:
- Converts structured update tensors into one vector.

Why needed:
- Distance-based methods like Krum need vector-space comparisons.

### `_clip_update(update, max_norm)`
What it does:
- Reduces update magnitude if norm exceeds threshold.

Why needed:
- Limits the influence of extreme updates.

Q: Why clip by norm instead of clipping each coordinate?
A: Norm clipping preserves direction better while limiting total magnitude.

### `_add_updates(a, b, scale=1.0)`
What it does:
- Adds one update to another, optionally scaled.

Why needed:
- Used in secure aggregation masking and unmasking.

### `_random_mask_like(update, rng)`
What it does:
- Creates random tensors with the same shapes as the update.

Why needed:
- Simulates secure aggregation through masking.

### `_aggregate_mean(valid_updates, weights=None)`
What it does:
- Computes a weighted or uniform mean of valid updates.

Why needed:
- Serves as the shared primitive behind multiple aggregation modes.

### `weighted_aggregate(global_model, updates, reputation_scores)`
What it does:
- Uses reputation scores as aggregation weights.

Why needed:
- Gives more influence to historically reliable clients.

Q: Why clamp reputation to non-negative values?
A: Negative weights would be unstable and conceptually wrong for trust-based influence.

### `uniform_aggregate(global_model, updates)`
What it does:
- Standard mean aggregation, equivalent to FedAvg-style behavior here.

Why needed:
- Baseline for comparison.

### `median_aggregate(global_model, updates)`
What it does:
- Takes coordinate-wise median.

Why needed:
- Robust against extreme coordinate outliers.

Q: What is the limitation?
A: Median ignores magnitude averaging and can underuse good information in clean settings.

### `trimmed_mean_aggregate(global_model, updates, trim_ratio=0.2)`
What it does:
- Sorts each coordinate, removes top and bottom extremes, and averages the middle values.

Why needed:
- Balances robustness and information retention.

Cross-Q: Why check `2 * k >= n`?
Response: To avoid invalid slicing when the trim amount is too aggressive for the number of updates.

### `clipped_mean_aggregate(global_model, updates, clip_norm=1.0)`
What it does:
- Clips each update norm, then averages.

Why needed:
- Very practical defense against scaled poisoning.

### `krum_aggregate(global_model, updates, malicious_count=1)`
What it does:
- Selects the single update closest to its nearest neighbors.

Why needed:
- Classic Byzantine-robust aggregation idea.

Q: Why fallback to uniform aggregation for small `n`?
A: Krum requires enough clients to satisfy its neighbor-count assumptions.

Cross-Q: What is the downside of Krum?
Response: It keeps only one selected update, so useful information from other honest clients may be ignored.

### `aggregate(...)`
What it does:
- Dispatches to the configured aggregation method.
- Optionally simulates secure aggregation for mean-based methods.

Why needed:
- Central public API for server-side aggregation.

Q: Why is secure aggregation only applied to `reputation` and `uniform` here?
A: Because the masking/unmasking logic naturally fits mean-style aggregation, while robust methods rely on direct coordinate or distance comparisons.

Key notes:
- FedAvg = Federated Averaging.
- Krum = robust aggregation that selects one candidate based on neighbor distances.
- Trim ratio = fraction removed from both ends.

---

## `trust/evaluator.py`
Purpose:
- Computes trust scores and diagnostics from client updates.

### `_normalize(values)`
What it does:
- Maps values into `[0, 1]` using min-max normalization.

Why needed:
- Contribution values may be on different scales from other trust components.

Q: Why return `0.5` when all values are equal?
A: That is a neutral score that avoids artificial favoritism.

### `_cosine(a, b)`
What it does:
- Computes cosine similarity between two vectors.

Why needed:
- Measures directional alignment with the average update.

Q: Why use cosine similarity here?
A: It captures whether the update points in a similar optimization direction, independent of raw size.

### `compute_scores(...)`
What it does:
- Computes five trust components:
  1. Contribution.
  2. Deviation/alignment.
  3. Historical consistency.
  4. Variance penalty.
  5. Anomaly penalty.
- Combines them into a final bounded trust score.
- Returns diagnostics.

Why needed:
- Trust in FL is multi-dimensional. Good updates should help accuracy, align reasonably with peers, stay stable over time, and avoid suspicious outlier behavior.

Q: Why compute baseline accuracy first?
A: The system needs a reference point to estimate how much each update helps or hurts.

Q: Why deep copy the global model during contribution scoring?
A: Because each client's hypothetical impact must be evaluated independently.

Q: Why use average update direction as the alignment reference?
A: It acts as a simple proxy for group consensus.

Cross-Q: Could honest minority clients be penalized if the majority is wrong?
Response: Yes, that is a limitation of consensus-based scoring. The design reduces risk by combining several factors rather than using alignment alone.

Q: Why use history mean for consistency?
A: It rewards stable behavior and detects sudden unexplained shifts.

Q: Why use z-score on update norms for anomaly detection?
A: It is a lightweight way to identify unusually large or small updates relative to peers.

Cross-Q: Can anomaly penalty flag useful updates?
Response: Yes. Any thresholded anomaly detector can create false positives, which is why its weight is small.

Key formula:
- Final trust = `0.45 * contribution + 0.25 * deviation + 0.20 * consistency - 0.05 * variance - 0.05 * anomaly`

Key notes:
- Contribution is normalized after accuracy deltas are computed.
- Diagnostics are stored for interpretability, not just final score output.

---

## `trust/reputation.py`
Purpose:
- Maintains long-term client influence.

### `_normalize_scores(scores)`
What it does:
- Min-max normalizes trust scores before reputation update.

Why needed:
- Reputation update should work on a stable numeric scale.

### `update_reputation(...)`
What it does:
- Combines old reputation and new trust scores.
- Applies decay toward uniform.
- Applies a minimum floor.
- Optionally normalizes all scores to sum to 1.

Why needed:
- Converts short-term evidence into stable aggregation weights.

Q: Why use both `alpha` and `beta`?
A: `alpha` keeps memory of the past; `beta` injects new evidence.

Q: Why decay toward uniform?
A: To avoid permanent lock-in from old rounds.

Q: Why apply a floor?
A: To prevent total elimination and allow recovery.

Cross-Q: Why normalize to sum to 1?
Response: Because aggregation weights need a stable interpretation as relative influence.

Key notes:
- EMA = Exponential Moving Average.
- Reputation is slower-moving than trust by design.

---

## `blockchain/block.py`
Purpose:
- Defines the block object used in the audit chain.

### `Block.__init__(...)`
What it does:
- Stores payload fields and immediately computes hash and signature.

Why needed:
- Makes each block self-contained and tamper-evident from creation time.

### `Block._payload()`
What it does:
- Returns the canonical data used for hashing and signing.

Why needed:
- Ensures both hash and signature are computed over the exact same fields.

### `Block.compute_hash()`
What it does:
- Computes SHA-256 hash of the payload.

Why needed:
- Creates block identity and supports chain linkage.

### `Block.compute_signature(signature_key)`
What it does:
- Computes HMAC-SHA256 signature.

Why needed:
- Adds keyed integrity protection, not just plain hashing.

Q: Why is hash alone not enough?
A: A hash detects accidental or visible modification, but a keyed signature proves the block was produced by a trusted signer.

### `Block.__repr__()`
What it does:
- Returns a short readable debug string.

Why needed:
- Better debugging and logging readability.

Key notes:
- SHA = Secure Hash Algorithm.
- HMAC = Hash-based Message Authentication Code.

---

## `blockchain/chain.py`
Purpose:
- Manages the sequence of blocks and persistence.

### `Blockchain.__init__(signature_key='dev-secret')`
What it does:
- Stores the signature key, initializes the chain, and creates the genesis block.

Why needed:
- Every blockchain-style structure needs a known starting point.

### `create_genesis_block()`
What it does:
- Adds the first block with round 0 metadata.

Why needed:
- Avoids special-case logic later when new blocks reference a previous block.

Q: Why include a genesis block?
A: It gives the chain a valid anchor and consistent indexing.

### `add_block(data)`
What it does:
- Creates a new block linked to the last block and appends it.

Why needed:
- Records round events in immutable-style sequence.

### `get_latest_block()`
What it does:
- Returns the most recent block.

Why needed:
- Convenience method for chain operations.

### `get_chain_length()`
What it does:
- Returns total block count.

Why needed:
- Quick summary metric.

### `is_valid()`
What it does:
- Recomputes hashes and signatures and checks `previous_hash` links.

Why needed:
- Detects tampering or corruption.

Q: What does it verify exactly?
A: Payload integrity, chain linkage, and signature consistency.

Cross-Q: Does this guarantee decentralized trust?
Response: No. It guarantees local tamper evidence, not distributed consensus.

### `to_dict()`
What it does:
- Converts the whole chain into serializable dictionaries.

Why needed:
- Required for JSON export.

### `save_to_file(file_path)`
What it does:
- Saves the chain to JSON.

Why needed:
- Human-readable and portable persistence.

### `save_to_sqlite(db_path)`
What it does:
- Saves the chain into a SQLite table.

Why needed:
- Supports structured querying and analysis.

Q: Why save to both JSON and SQLite?
A: JSON is easy to inspect and share; SQLite is better for filtered queries and downstream analytics.

---

## `utils/config.py`
Purpose:
- Defines default experiment parameters.

Why this file matters:
- It centralizes baseline settings.
- It makes the project runnable without passing long CLI commands.

Likely viva questions:
- Q: Why keep defaults in code?
  A: For clarity and a working baseline. CLI still overrides them when needed.
- Q: Which defaults are most important?
  A: Client count, round count, split strategy, aggregation method, attack type, and trust/reputation hyperparameters.
- Cross-Q: Why is `ASYNC_MODE = True` by default?
  Response: Because the project emphasizes realism beyond ideal synchronous FL.

Key notes:
- `ALPHA`, `BETA` are reputation update weights.
- `REPUTATION_FLOOR` avoids zeroing clients out permanently.
- `BLOCKCHAIN_SIGNATURE_KEY` signs the local ledger.

---

## `utils/logger.py`
Purpose:
- Provides lightweight console logging utilities.

### `log(message, level='INFO')`
Why needed:
- Standardized readable logging.

### `log_round(round_num, accuracy, reputation)`
Why needed:
- Gives a quick round summary without printing the full round record.

### `log_table(headers, rows)`
Why needed:
- Prints final reputation history in table format for presentation readability.

Likely viva questions:
- Q: Why use a custom logger instead of Python `logging`?
  A: Simplicity. The project only needs lightweight console output.
- Cross-Q: Is this production-grade logging?
  Response: No. It is intentionally minimal for a teaching and experimentation project.

---

## `utils/tracker.py`
Purpose:
- Saves round-level experiment artifacts.

### `ExperimentTracker.__init__(output_dir)`
What it does:
- Creates the output directory, round JSONL path, and in-memory record list.

Why needed:
- Centralizes output handling.

### `log_round(record)`
What it does:
- Stores the record in memory and appends it to `rounds.jsonl`.

Why needed:
- JSONL is convenient for streaming append behavior and later parsing.

Q: Why JSONL instead of one giant JSON array during runtime?
A: JSONL supports easy append-per-round without rewriting the full file.

### `export_csv(file_name='round_metrics.csv', num_clients=0)`
What it does:
- Writes round accuracy, trust, and reputation fields into CSV.

Why needed:
- CSV is convenient for spreadsheets and plotting tools.

### `export_summary(summary, file_name='summary.json')`
What it does:
- Saves final run metadata and output paths.

Why needed:
- Produces one concise summary artifact for the full experiment.

Cross-Q: Why keep both in-memory records and files?
Response: In-memory records simplify final export, while files preserve progress as the run proceeds.

---

## 5. Files with Minimal Logic

## `data/__init__.py`, `ml/__init__.py`, `trust/__init__.py`, `blockchain/__init__.py`, `utils/__init__.py`
Why they exist:
- Mark directories as Python packages.
- Help imports stay organized.

Possible viva question:
- Q: Why mention them if they are empty?
  A: Because they are part of the module structure even though they do not contain algorithmic logic.

---

## 6. Cross-File Dependency Questions

Q: Which module decides if an update is trustworthy?
A: `trust/evaluator.py`.

Q: Which module decides how much long-term influence a client should have?
A: `trust/reputation.py`.

Q: Which module actually merges updates into the next global model?
A: `ml/aggregator.py`.

Q: Which module simulates real-world system instability like dropout and stragglers?
A: `ml/federated.py`.

Q: Which module handles malicious client behavior?
A: `ml/attacks.py` together with `ml/trainer.py`.

Q: Which modules make the system auditable and reproducible?
A: `blockchain/chain.py`, `blockchain/block.py`, and `utils/tracker.py`.

Cross-Q: Why not merge trust, reputation, and aggregation into one module?
Response: Because they represent different responsibilities: evaluation, memory, and decision execution.

---

## 7. Important Terms, Full Forms, and Short Explanations

| Term | Full Form | Short Explanation |
| --- | --- | --- |
| FL | Federated Learning | Training across many clients without sending raw data to a central server. |
| IID | Independent and Identically Distributed | Each client sees data drawn from the same distribution. |
| Non-IID | Non-Independent and Non-Identically Distributed | Clients hold biased or different data distributions. |
| DP | Differential Privacy | Privacy protection by adding noise before sharing information. |
| LDP | Local Differential Privacy | Noise is added at the client side before transmission. |
| HMAC | Hash-based Message Authentication Code | Keyed cryptographic signature for integrity and authenticity. |
| SHA-256 | Secure Hash Algorithm 256-bit | One-way hashing function used to fingerprint data. |
| EMA | Exponential Moving Average | Weighted update rule that mixes old and new values smoothly. |
| CSV | Comma-Separated Values | Simple tabular text format used for metrics export. |
| JSON | JavaScript Object Notation | Structured text format for data storage. |
| JSONL | JSON Lines | One JSON object per line, good for append-only logs. |
| SQL | Structured Query Language | Language for querying structured databases. |
| SQLite | - | Lightweight embedded relational database. |
| CLI | Command-Line Interface | Runtime configuration through terminal arguments. |
| FedAvg | Federated Averaging | Standard mean-based aggregation in FL. |
| Krum | - | Robust aggregation that selects the update closest to its neighbors. |
| Z-score | Standard Score | Number of standard deviations from the mean. |
| Norm | - | Size or magnitude of a vector. |
| Cosine Similarity | - | Measures angular similarity between two vectors. |
| Straggler | - | Client that responds late with stale updates. |
| Staleness | - | Degree to which an update is outdated. |
| Poisoning Attack | - | Malicious manipulation of data or model updates. |
| Targeted Poisoning | - | Attack focused on causing errors for a specific class mapping. |
| Label Flipping | - | Replacing labels with wrong labels to corrupt training. |
| Robust Aggregation | - | Aggregation designed to resist malicious or extreme updates. |
| Auditability | - | Ability to inspect and verify what happened in each round. |
| Reproducibility | - | Ability to run again and obtain comparable results. |
| Logistic Regression | - | Linear classification model used here as the base learner. |
| `coef_` | - | Learned weight matrix in sklearn linear models. |
| `intercept_` | - | Bias term in the model. |
| `classes_` | - | Class labels recognized by the trained model. |

---

## 8. Strong Viva Cross-Questions

Q: What is the central contribution of this project?
A: The integration of trust scoring, reputation-weighted aggregation, robust FL defenses, and blockchain-style auditability in one reproducible simulation framework.

Q: What is the difference between trust and reputation here?
A: Trust is short-term round-level evaluation; reputation is long-term accumulated influence.

Q: Why not directly ban malicious clients?
A: Hard banning is brittle and can wrongly remove honest but noisy clients. Reputation and robust aggregation provide softer, safer control.

Q: Why is blockchain included if this is not decentralized consensus?
A: For tamper-evident audit logging of round outcomes and trust history.

Q: What is the main limitation of the current implementation?
A: It is a simulation with small sklearn datasets and a bootstrap model-fit shortcut, so it demonstrates system behavior rather than production-scale FL deployment.

Q: What part is most security-relevant?
A: The combination of attack simulation, trust scoring, reputation control, robust aggregation, authentication checks, and tamper-evident logging.

Q: What part is most research-relevant?
A: The interaction between non-IID data, attack models, trust scoring, and different aggregation strategies.

---

## 9. Final Key Points to Remember

1. This project does not trust every client equally.
2. Trust is computed from behavior, not from raw data access.
3. Reputation is slower and more stable than round trust.
4. Aggregation is configurable because no single method is best in every threat setting.
5. Non-IID data is essential for realistic federated learning evaluation.
6. Blockchain here means audit chain, not full decentralized consensus.
7. Tracker outputs make the experiments reproducible and presentation-ready.
8. The code is modular so each layer can be studied or replaced independently.

---

## 10. 100 Possible Project Questions and Answers in Easy Language

These are short, clear Q&A notes you can learn quickly and explain easily to someone else.

### Project Basics

1. What real problem is this project trying to solve in federated learning?  
   **Answer:** This project solves the problem of unreliable and malicious clients in federated learning. It checks whether client updates are trustworthy before giving them strong influence on the global model.

2. Why is trust evaluation important when many clients train a model together?  
   **Answer:** In federated learning, every client does not behave equally well. Trust evaluation helps the server identify which updates are helpful, suspicious, or harmful.

3. How does this project reduce the effect of malicious or unreliable clients?  
   **Answer:** It scores client updates, updates long-term reputation, and uses robust aggregation methods. This reduces the chance that one bad client can damage the global model.

4. Why did you combine federated learning, trust scoring, reputation, and blockchain in one system?  
   **Answer:** Each part solves a different problem. Federated learning enables distributed training, trust scoring judges each round, reputation remembers past behavior, and blockchain keeps an audit record.

5. What is the main goal of this project in one simple sentence?  
   **Answer:** The goal is to make federated learning safer, more reliable, and easier to audit.

6. How is this project different from a normal federated learning project that uses only averaging?  
   **Answer:** A basic project usually averages all client updates equally. This project first evaluates update quality and then gives more weight to trusted clients.

7. Why can federated learning still be risky even when raw data never leaves the client devices?  
   **Answer:** Privacy of data does not guarantee honesty of updates. A malicious client can still send a poisoned model update without sharing raw data.

8. What kind of environments or industries could benefit from this trust-based federated learning system?  
   **Answer:** Healthcare, finance, IoT, smart devices, and mobile systems can benefit from it. These areas often need privacy, distributed learning, and strong accountability.

9. Why is this project called a simulation and not a full real-world distributed deployment?  
   **Answer:** All clients and the server run inside one controlled Python project. It models real behavior, but it is not running across real separate machines or networks.

10. What are the main parts of the project architecture and what does each part do?  
   **Answer:** The data layer splits the dataset, the ML layer trains and aggregates models, the trust layer scores behavior, the reputation layer stores long-term reliability, and the blockchain layer records each round.

11. How does this project connect machine learning with security and accountability?  
   **Answer:** It does not only train a model. It also checks update behavior, supports attacks and defenses, verifies authentication, and logs each round in a tamper-evident chain.

12. Why did you design the system in separate modules instead of writing everything in one file?  
   **Answer:** Modular design makes the code easier to understand, test, and extend. It also allows one part, like aggregation or attacks, to be changed without rewriting the full project.

13. What is the end-to-end flow of the project from dataset loading to final output files?  
   **Answer:** The system loads data, splits it across clients, creates clients, runs federated rounds, computes trust, updates reputation, aggregates updates, evaluates accuracy, and saves metrics, plots, and blockchain records.

14. What does the server do in this project and what do the clients do?  
   **Answer:** The server coordinates rounds, scores updates, updates reputation, aggregates the model, and stores results. The clients train locally and send model updates back to the server.

15. If you had to explain this project to a beginner, how would you describe it in simple words?  
   **Answer:** It is a system where many users help train one model, but the system first checks who is behaving well and keeps a secure record of every training round.

### Main Pipeline and Core Files

16. What is the role of `main.py` in the whole project?  
   **Answer:** `main.py` is the main controller of the project. It connects all modules and runs the full experiment from start to finish.

17. Why does the project use command-line arguments instead of hardcoded settings?  
   **Answer:** Command-line arguments make experiments flexible and repeatable. The user can change clients, rounds, attacks, or aggregation without editing the code.

18. How does `parse_int_list()` help when reading client IDs from the command line?  
   **Answer:** It converts text like `"1,3,5"` into a real list of integers. This is useful for attack client IDs and unauthenticated client IDs.

19. Why does `parse_args()` support so many options like attacks, aggregation, and split strategy?  
   **Answer:** The project is designed for experimentation. Many options are needed so different trust, attack, and training settings can be compared easily.

20. How does `load_dataset()` decide whether to use Iris or Digits?  
   **Answer:** It checks the dataset name provided by the user. Based on that value, it loads either `load_iris()` or `load_digits()` from sklearn.

21. Why were Iris and Digits chosen for this project instead of a larger dataset?  
   **Answer:** They are simple, built-in, fast to run, and good for a controlled simulation. This keeps the focus on trust and system behavior instead of heavy data processing.

22. What does `build_clients()` do before the training rounds start?  
   **Answer:** It creates all client objects and gives them their data, IDs, attack settings, privacy noise settings, and authentication tokens.

23. How does `build_clients()` decide which clients are malicious and which are normal?  
   **Answer:** It checks whether a client ID is present in the attack client list. If it is present, that client gets the chosen attack type; otherwise it remains normal.

24. Why are authentication tokens assigned while creating the clients?  
   **Answer:** Authentication is part of the security simulation. The token lets the server decide whether a client is allowed to submit an update.

25. Why is the global model initialized before the federated rounds begin?  
   **Answer:** The system needs one starting model that all clients can use as a common reference. Without that initial model, there is nothing to update or compare.

26. Why does the code fit the global model once before extracting model weights?  
   **Answer:** In sklearn logistic regression, some learned fields exist only after fitting. This one-time fit creates the model structure so weights can be read and updated later.

27. Why are all clients given equal reputation at the beginning of the experiment?  
   **Answer:** At the start, the system has no evidence about any client. Equal reputation is the fairest default when there is no past history.

28. What is stored in `trust_history`, and why is that history useful later?  
   **Answer:** `trust_history` stores past trust scores for every client. It helps the system measure consistency and detect unstable behavior across rounds.

29. How does the main training loop repeat the same set of steps every round?  
   **Answer:** For each round, it collects updates, computes trust, updates reputation, aggregates the model, evaluates accuracy, and logs the results. This repeated cycle forms the federated learning process.

30. Why are trust scores calculated before reputation is updated?  
   **Answer:** Trust is the short-term judgment for the current round. Reputation must use that fresh trust value, so trust has to be computed first.

31. Why is reputation updated before aggregation happens?  
   **Answer:** The project uses reputation as a weight during aggregation. So the latest reputation values must be ready before the model update is combined.

32. How does the project measure whether the global model improved after each round?  
   **Answer:** It evaluates the global model on the test set and checks the accuracy. This gives a simple round-by-round performance measure.

33. Why does the code save plots, CSV files, JSON files, and SQLite outputs at the end?  
   **Answer:** Different formats help with different tasks. Plots are useful for presentation, CSV is useful for analysis, JSON is readable and portable, and SQLite supports querying stored results.

34. What information is stored in the round record for each training round?  
   **Answer:** The round record stores round number, accuracy, trust scores, reputation values, participant list, dropped clients, staleness details, authentication details, and trust diagnostics.

35. Why is it useful that `main.py` controls the whole experiment from one place?  
   **Answer:** It makes the project easier to follow and explain. A reader can understand the full flow by starting from one entry point.

### Data Splitting, Clients, and Local Training

36. Why does the project split one dataset across multiple clients?  
   **Answer:** Federated learning is based on many clients training on their own local data. Splitting the dataset lets the project simulate that distributed setup.

37. What is the difference between IID and non-IID data in this project?  
   **Answer:** IID means all clients get a more balanced random share of data. Non-IID means clients get different class patterns, which is closer to real-world behavior.

38. Why is non-IID data important for making federated learning experiments more realistic?  
   **Answer:** In practice, users do not all collect the same kind of data. Non-IID data tests whether the system still works when clients are very different.

39. How does `split_data_with_strategy()` support multiple data distribution styles?  
   **Answer:** It checks the selected split strategy and then calls the correct split method. This allows the same project to test IID, class-skew, and Dirichlet setups.

40. What happens in the simple IID split used by the project?  
   **Answer:** The dataset is shuffled and divided into roughly equal client parts. This creates a simpler and more balanced training scenario.

41. What does the class-skew split try to simulate in real life?  
   **Answer:** It simulates users who see some classes more often than others. For example, one client may have more data from one category than the rest.

42. How does the Dirichlet split create stronger data imbalance across clients?  
   **Answer:** It uses Dirichlet proportions per class to assign class samples unevenly across clients. This can create strongly different class distributions from one client to another.

43. Why does the project include a `dirichlet_alpha` parameter?  
   **Answer:** This parameter controls how uneven the client data becomes. Lower alpha means more imbalance, while higher alpha moves closer to balanced data.

44. What kind of problem can happen if one client gets too little data, and how does the split logic help avoid that?  
   **Answer:** A client with no data or almost no data may fail to train properly. The code includes a safeguard in the Dirichlet split so empty clients receive at least some data.

45. Why does each client keep both training data and test data locally?  
   **Answer:** In this simulation, each client gets its local training data and also a test split for evaluation convenience. This helps compare model quality without needing a separate evaluation system for each client.

46. What is the purpose of the `Client` class in `ml/trainer.py`?  
   **Answer:** The `Client` class represents one participant in federated learning. It stores local data, attack settings, privacy options, and training behavior.

47. How does a client train its local model using the current global model?  
   **Answer:** The client copies the current global model, trains on its own local data, and then compares the trained result with the previous global weights.

48. What does `train_and_get_update()` return to the server after local training?  
   **Answer:** It returns the weight update, which is the difference between old global weights and new local model weights. That update is what the server later scores and aggregates.

49. Why does the client send a model update instead of sending the full raw dataset?  
   **Answer:** Sending only updates follows the federated learning idea of keeping raw data private at the client side. It reduces direct data sharing.

50. What is the meaning of a weight update in this project?  
   **Answer:** A weight update shows how much the local training changed the model parameters. It is the client’s contribution to the next global model.

51. Why does the code use logistic regression as the local model instead of a deep neural network?  
   **Answer:** Logistic regression is simple, fast, and easy to inspect. It is a good choice when the goal is to study trust, attacks, and aggregation logic clearly.

52. How does `compute_weight_update()` help compare the old model and the new local model?  
   **Answer:** It subtracts old weights from new weights to produce the update. It also aligns class dimensions if local and global class sets differ.

53. Why are `coef_` and `intercept_` important in this project’s model representation?  
   **Answer:** They are the main learned parameters of the logistic regression model. The project uses them to compute, store, and aggregate model updates.

54. What does `apply_update()` do when the server wants to test or merge an update?  
   **Answer:** It adds the update to the current model weights. This lets the server simulate what would happen if that update were applied.

55. How does the client’s `evaluate()` function help measure model quality on local data?  
   **Answer:** It runs the model on the client’s test split and returns an accuracy score. This gives a simple way to check local performance.

### Attack Models and Adversarial Behavior

56. Why does this project simulate malicious clients instead of assuming every client is honest?  
   **Answer:** Real federated systems may include attackers, buggy devices, or low-quality participants. Simulating malicious clients helps test whether the defense logic is strong enough.

57. What is the difference between a data poisoning attack and an update poisoning attack in this codebase?  
   **Answer:** Data poisoning changes the labels before local training. Update poisoning changes the model update after training is finished.

58. How does the `label_flip` attack change the client’s training labels?  
   **Answer:** It remaps each class label to a different class. This makes the client learn from intentionally wrong labels.

59. Why can label flipping damage the global model even though the client still trains normally?  
   **Answer:** The training process still runs, but it learns from corrupted labels. That means the update can push the global model in the wrong direction.

60. What does the `scaled_poison` attack try to achieve by making an update much larger?  
   **Answer:** It tries to make one client’s update dominate the final aggregation. A very large update can overpower honest client contributions.

61. Why can a large poisoned update be dangerous for simple averaging methods?  
   **Answer:** Simple averaging treats all updates as equally valid. If one update is extremely large, it can move the global model too far in a harmful direction.

62. How does `targeted_poison` differ from random label corruption?  
   **Answer:** Targeted poisoning changes only one chosen class into another chosen class. It is more focused and can create specific errors instead of general confusion.

63. Why is targeted poisoning especially risky when only a specific class is attacked?  
   **Answer:** A model can still look good overall while failing badly on one important class. That makes the attack harder to notice using only general accuracy.

64. What do `poison_source_class` and `poison_target_class` mean in the targeted attack setting?  
   **Answer:** `source_class` is the original label being attacked, and `target_class` is the wrong label it is changed into. For example, class 2 may be changed to class 7.

65. How does `_get_training_labels()` decide when to poison labels and when to keep them unchanged?  
   **Answer:** It checks the client’s attack type. If the attack type is `label_flip` or `targeted_poison`, it changes labels; otherwise it returns the original labels.

66. How does `_attack_update()` modify the client update after local training?  
   **Answer:** In the current project, it mainly handles `scaled_poison`. If that attack is active, it multiplies the update by a chosen factor.

67. Why is it useful that attack behavior is attached to selected client IDs only?  
   **Answer:** It makes experiments controlled and realistic. The system can compare honest and malicious clients within the same round.

68. How can this project compare system behavior with and without attackers in a controlled way?  
   **Answer:** The same code can be run with attack type set to `none` or with selected malicious client IDs. This makes comparison straightforward.

69. Why should a trust system not rely only on one round when judging whether a client is malicious?  
   **Answer:** One round can be noisy or unusual even for an honest client. Looking across multiple rounds gives a more stable and fair judgment.

70. What kinds of malicious behavior are not covered yet in this project?  
   **Answer:** It does not yet include more advanced attacks like collusion, backdoor insertion, adaptive attacks, or stealthy multi-round strategies. Those could be future improvements.

### Trust Scoring and Reputation Logic

71. What is the difference between a trust score and a reputation score in this project?  
   **Answer:** Trust is the short-term score for the current round. Reputation is the long-term value built from trust across many rounds.

72. Why does the trust evaluator use multiple factors instead of only checking accuracy?  
   **Answer:** Accuracy alone can be noisy or misleading. Multiple factors give a more balanced view of whether an update is useful, stable, and aligned with the group.

73. How does the project measure a client’s contribution score?  
   **Answer:** It applies the client update to a copy of the global model and checks how accuracy changes. If accuracy improves, the contribution score becomes better.

74. Why does the code compare model accuracy before and after applying a client update?  
   **Answer:** This shows the direct effect of that one update. It helps the server estimate whether the update is helpful or harmful.

75. What does the deviation or alignment score tell us about a client update?  
   **Answer:** It shows how similar that update is to the average direction of other valid updates. Strong alignment usually means the client is behaving more like the group.

76. Why is cosine similarity useful for checking whether an update is moving in a similar direction as others?  
   **Answer:** Cosine similarity focuses on direction instead of raw size. That makes it useful for checking whether an update follows the same learning trend as other updates.

77. What does historical consistency mean in the trust evaluator?  
   **Answer:** It means the client behaves in a steady way over time. A client whose current score stays close to its past pattern gets better consistency support.

78. Why can a client with unstable behavior receive a lower trust score over time?  
   **Answer:** Unstable behavior may indicate noise, poor quality, or suspicious actions. The trust system reduces confidence in clients that keep changing too much.

79. What is the variance penalty, and why is it included in the score?  
   **Answer:** The variance penalty reduces trust for clients with highly variable past scores. It helps the system avoid over-trusting unstable participants.

80. How does anomaly detection use update norm and z-score in this project?  
   **Answer:** The system measures the size of each update and compares it with others using a z-score. If an update is far from the group norm, it may get an anomaly penalty.

81. Why can an unusually large update be treated as suspicious even if it is not always malicious?  
   **Answer:** Very large updates often appear in poisoning attacks or unstable training. Even if not always malicious, they deserve extra caution.

82. What happens when all clients get very similar scores and normalization cannot separate them clearly?  
   **Answer:** The code gives a neutral value, such as 0.5, to everyone. This prevents unfair bias when no strong difference exists.

83. Why does the trust score stay in a fixed range between 0 and 1?  
   **Answer:** A fixed range makes the score easy to interpret and compare. It also prevents very large values from breaking later steps like reputation update.

84. What diagnostic values does `compute_scores()` return besides the final trust score?  
   **Answer:** It returns baseline accuracy, contribution scores, deviation scores, consistency scores, variance penalties, and anomaly penalties.

85. Why is it useful to store trust diagnostics for every round?  
   **Answer:** Diagnostics make the trust decision easier to explain and defend. They also help debugging if a score looks surprising.

86. How does `update_reputation()` convert short-term trust into long-term reputation?  
   **Answer:** It blends previous reputation with the new normalized trust score using weighted parameters. This keeps reputation smoother than round trust.

87. Why does the reputation formula use both old reputation and new trust score?  
   **Answer:** Old reputation provides memory, while new trust provides recent evidence. Using both creates a stable but responsive system.

88. What is the purpose of the reputation floor in this project?  
   **Answer:** The floor stops a client’s reputation from becoming exactly zero. This leaves a small chance for recovery in future rounds.

89. Why does the reputation update include decay toward a uniform distribution?  
   **Answer:** Decay prevents early winners from staying dominant forever. It slowly pulls all reputations a little back toward balance.

90. Why does the code normalize reputation so the total stays equal to 1?  
   **Answer:** This makes reputation behave like a clean weighting distribution. It keeps the scale stable for aggregation.

### Aggregation, Async Behavior, Security, and Outputs

91. Why is aggregation an important decision point in federated learning?  
   **Answer:** Aggregation decides how all client updates are combined into the next global model. A weak aggregation method can allow bad updates to damage the system.

92. How does reputation-weighted aggregation give more influence to trustworthy clients?  
   **Answer:** It multiplies each client update by that client’s reputation weight. Clients with better reputation contribute more strongly to the final merged update.

93. What is the difference between uniform aggregation and reputation-based aggregation?  
   **Answer:** Uniform aggregation treats all valid clients equally. Reputation-based aggregation gives more weight to clients with better long-term behavior.

94. Why does the project include median aggregation as a robust alternative?  
   **Answer:** Coordinate-wise median is less sensitive to extreme values. It can resist some outlier or poisoning attacks better than plain averaging.

95. How does trimmed mean reduce the effect of extreme client updates?  
   **Answer:** It sorts update values and removes the highest and lowest part before averaging. This reduces the influence of extreme outliers.

96. Why does clipped mean first limit update size before averaging?  
   **Answer:** Clipping prevents any one update from becoming too large. After that, averaging becomes safer because update magnitudes are controlled.

97. What is the idea behind Krum, and why does it select one update instead of averaging all of them?  
   **Answer:** Krum finds the update that is closest to many other updates and trusts that one most. It selects one candidate because that can be safer when several updates may be malicious.

98. Why does Krum fall back to simple averaging when there are too few clients?  
   **Answer:** Krum needs enough clients to compare neighborhoods properly. If there are too few clients, its assumptions do not hold, so the code uses a safer fallback.

99. What does secure aggregation try to simulate in this project?  
   **Answer:** It simulates masked updates that are hidden individually but still recoverable when combined. In this code, random masks are added and later canceled during aggregation.

100. How do async mode, client dropout, stragglers, authentication checks, blockchain logging, and tracker outputs together make the experiment more realistic and easier to defend in a presentation?  
   **Answer:** These features make the simulation closer to real federated systems, where clients may be late, absent, unauthorized, or unreliable. They also provide strong records and outputs, so the experiment is easier to explain, verify, and present.
