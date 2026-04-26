# Trust Evaluation in Federated Learning - Presentation Q&A Playbook

This document is designed for presentation defense and viva-style cross-questioning.
Each item includes:
- `Q`: Primary question
- `A`: Recommended answer
- `Cross-Q`: Likely follow-up challenge
- `Response`: Strong rebuttal/clarification

---

## 1) Problem, Motivation, and Value

### 1.1
Q: What exact problem are you solving?
A: We solve trust and robustness issues in federated learning where some clients may be unreliable, malicious, or statistically noisy. We combine trust scoring, reputation-based weighting, robust aggregation, and blockchain auditability to reduce harmful client impact and make training transparent.
Cross-Q: Why not just remove suspicious clients immediately?
Response: Hard removal is brittle and can wrongly exclude honest but noisy clients. Our reputation system is gradual with decay/floor, so we penalize risk while preserving recovery opportunities.

### 1.2
Q: Why is trust needed in FL if data never leaves devices?
A: Data privacy does not guarantee update integrity. Attackers can still send poisoned gradients/weights. Trust logic is needed to evaluate update behavior, not raw data.
Cross-Q: Isn’t secure aggregation enough?
Response: Secure aggregation protects privacy of individual updates but does not evaluate whether updates are good or malicious. Trust and robust aggregation address integrity; secure aggregation addresses confidentiality.

### 1.3
Q: What is the novelty compared to a baseline FL project?
A: Baseline FL typically uses simple averaging and no explicit trust model. We added: attack simulation, non-IID splits, robust aggregators, async behavior, historical trust diagnostics, normalized reputation, signed blockchain persistence, privacy/auth controls, and test coverage.
Cross-Q: Is this research novelty or engineering novelty?
Response: Primarily engineering integration novelty with strong experimental realism. The contribution is a unified, reproducible evaluation framework.

---

## 2) Architecture and Data Flow

### 2.1
Q: Explain your architecture in one minute.
A: Data is split across clients (IID/class-skew/Dirichlet). In each round, selected clients train locally and send updates. We compute trust scores, update reputations, aggregate updates via configurable methods, evaluate global accuracy, and record round metadata in a signed blockchain and experiment tracker.
Cross-Q: What are the core layers?
Response: Data split layer, client training/attack layer, trust/reputation layer, aggregation layer, audit/persistence layer, and experiment-tracking layer.

### 2.2
Q: Why keep everything modular?
A: Modularity lets us swap split strategy, attack type, trust method, aggregation policy, and security controls independently for fair comparisons.
Cross-Q: Did modularity increase complexity?
Response: Yes, but that is managed through CLI defaults, tests, and clearly isolated modules.

### 2.3
Q: How do you ensure reproducibility?
A: Controlled seeds, config/CLI parameters, persisted outputs (`summary.json`, `round_metrics.csv`, `rounds.jsonl`, blockchain JSON/DB), and repeatable tests.
Cross-Q: Is it fully deterministic?
Response: Not fully due to certain solver and floating-point behavior, but practically reproducible under same environment and seed.

---

## 3) Data Splitting and Non-IID Behavior

### 3.1
Q: Why did you add non-IID splits?
A: IID gives overly optimistic results. Real FL has client-specific distributions. Non-IID stress-tests robustness and trust mechanisms.
Cross-Q: Which non-IID methods did you implement?
Response: `class_skew` and `dirichlet`, with configurable Dirichlet alpha to tune heterogeneity strength.

### 3.2
Q: What does Dirichlet alpha control?
A: Lower alpha increases heterogeneity (more skewed class distribution per client). Higher alpha approaches IID.
Cross-Q: What alpha values are practical?
Response: Around 0.3 to 1.0 are useful test points; 0.5 is a reasonable default for moderate heterogeneity.

### 3.3
Q: Any edge-case handling in non-IID split?
A: Yes, we avoid empty clients in Dirichlet by reassigning minimal samples if required.
Cross-Q: Why is that important?
Response: Empty clients can break client training and bias round participation statistics.

---

## 4) Attack Models

### 4.1
Q: Which attacks are supported?
A: `label_flip`, `scaled_poison`, and `targeted_poison` on selected client IDs.
Cross-Q: Why these three?
Response: They cover broad adversarial patterns: random corruption, amplification/outlier attacks, and class-targeted misclassification pressure.

### 4.2
Q: How does scaled poisoning work?
A: It multiplies client update magnitude by a factor, creating high-norm outliers that can dominate simple averaging.
Cross-Q: Can robust aggregators resist this?
Response: Yes. Clipping, median, trimmed mean, and Krum reduce sensitivity to such outlier magnitudes.

### 4.3
Q: How is targeted poisoning configured?
A: We map `source_class -> target_class` for attacked clients during local label construction.
Cross-Q: Why is targeted poisoning dangerous?
Response: It can preserve overall accuracy while inducing critical class-level failures, making naive global metrics misleading.

---

## 5) Trust Scoring Design

### 5.1
Q: How is trust computed?
A: Final trust combines normalized contribution (accuracy delta), alignment/deviation score, historical consistency, variance penalty, and anomaly penalty.
Cross-Q: Why not only contribution?
Response: Contribution alone can be noisy and gameable; multi-factor trust is more robust against one-off lucky updates and unstable behavior.

### 5.2
Q: What is the anomaly penalty?
A: We compute update norm z-scores and penalize statistically extreme norms beyond threshold.
Cross-Q: Won’t that penalize genuinely useful large updates?
Response: It can if misconfigured, so thresholding and multi-factor blending reduce false penalties.

### 5.3
Q: Why use historical consistency?
A: It rewards stable behavior over time and discourages oscillatory or opportunistic updates.
Cross-Q: Could this punish adapting clients?
Response: Slightly, yes. That is why consistency is only one weighted component, not the sole criterion.

### 5.4
Q: What diagnostics do you keep?
A: Baseline accuracy, contribution scores, deviation scores, consistency scores, variance penalties, and anomaly penalties per round.
Cross-Q: Why keep diagnostics in outputs?
Response: For interpretability and debugging trust decisions during evaluation.

---

## 6) Reputation System

### 6.1
Q: How does reputation update work?
A: Exponential blending (`alpha`, `beta`) plus floor, decay toward uniform, and normalization to sum=1 every round.
Cross-Q: Why force sum=1?
Response: It yields a stable weighting distribution for aggregation and avoids uncontrolled drift.

### 6.2
Q: What is reputation floor for?
A: Prevents permanent zeroing, allowing clients to recover if future behavior improves.
Cross-Q: Isn’t that risky for malicious clients?
Response: Floor is small; robust aggregation and trust penalties still limit impact.

### 6.3
Q: Why include decay toward uniform?
A: To avoid long-term lock-in where early random advantage dominates forever.
Cross-Q: Could decay reduce security?
Response: Excessive decay can. We keep it low and pair with trust penalties for balance.

---

## 7) Aggregation Choices

### 7.1
Q: Why not use only FedAvg?
A: FedAvg is vulnerable to outliers and poisoning. Robust alternatives are essential in adversarial or highly heterogeneous setups.
Cross-Q: Which method is best overall?
Response: No universal best. It depends on attack level, heterogeneity, and client count. That’s why method selection is configurable.

### 7.2
Q: When should Krum be used?
A: In adversarial settings with enough clients to satisfy Krum assumptions (`n > 2f + 2`).
Cross-Q: What happens if assumptions fail?
Response: Our implementation safely falls back to mean-style behavior for small-n constraints.

### 7.3
Q: Why trimmed mean and median?
A: They are simple, strong baseline robust estimators that reduce coordinate-level outlier effects.
Cross-Q: Limitation?
Response: They can ignore potentially informative extremes and may underperform on clean homogeneous data.

### 7.4
Q: What does clipping aggregation do?
A: Caps update norm before averaging, limiting influence of high-magnitude malicious updates.
Cross-Q: Main risk?
Response: Too-aggressive clipping can suppress genuinely useful signal.

---

## 8) Async FL and Systems Realism

### 8.1
Q: How do you model asynchronous behavior?
A: Through partial participation, client dropouts, and straggler staleness decay.
Cross-Q: Why apply staleness decay?
Response: Older updates are less relevant to current model state; decay approximates this reduced utility.

### 8.2
Q: What is the impact of lower client fraction?
A: More realistic but potentially noisier convergence and higher variance in accuracy trajectories.
Cross-Q: Is that bad?
Response: It is a realistic trade-off, not inherently bad. It highlights robustness requirements.

### 8.3
Q: Why include dropout simulation?
A: To reflect intermittent connectivity and availability in real edge environments.
Cross-Q: Could dropout hide malicious behavior?
Response: It can reduce observability, which is precisely why trust needs historical and anomaly-aware mechanisms.

---

## 9) Blockchain, Integrity, and Auditability

### 9.1
Q: Why blockchain at all?
A: To provide immutable-style audit trail semantics for round trust/reputation events and model metrics.
Cross-Q: Is this a real distributed blockchain?
Response: It is a local, signed hash chain for auditability, not a decentralized consensus network.

### 9.2
Q: What is signed in each block?
A: Block payload (`index`, `timestamp`, `data`, `previous_hash`) is hashed and HMAC-signed.
Cross-Q: Why HMAC and not asymmetric signatures?
Response: HMAC is lightweight for this local prototype. Asymmetric signing is a future hardening step.

### 9.3
Q: Why save to both JSON and SQLite?
A: JSON is portable/human-readable; SQLite is query-efficient and suited for analytics pipelines.
Cross-Q: Any consistency risk between two stores?
Response: They are written from same in-memory chain state in the same run sequence.

### 9.4
Q: How do you validate chain integrity?
A: We verify each block hash recomputation, previous-hash linkage, and signature validity.
Cross-Q: If signature key leaks?
Response: Then integrity guarantees degrade; key management is critical and noted as a limitation.

---

## 10) Security and Privacy Layer

### 10.1
Q: What privacy mechanisms are included?
A: Local differential privacy noise on updates and optional secure aggregation simulation for linear aggregators.
Cross-Q: Is this formal DP with epsilon accounting?
Response: Not full formal accountant integration yet; this is an experimental DP noise control.

### 10.2
Q: How does authentication work?
A: Server checks expected token per client update request; invalid token clients are dropped.
Cross-Q: Isn’t token auth simplistic?
Response: Yes, it is intentionally lightweight for simulation; PKI or challenge-response would be stronger.

### 10.3
Q: What is secure aggregation in your implementation?
A: A simulated mask/unmask pipeline for compatible linear aggregation paths.
Cross-Q: Is it cryptographically production-safe?
Response: No. It models concept and behavior, not production cryptographic guarantees.

---

## 11) Experiment Tracking and Outputs

### 11.1
Q: What artifacts are generated per run?
A: `rounds.jsonl`, `round_metrics.csv`, `summary.json`, `blockchain.json`, `blockchain.db`, plus accuracy/reputation plots.
Cross-Q: Why multiple formats?
Response: Different consumers: humans, scripts, dashboards, and DB queries.

### 11.2
Q: How does tracking help in presentation?
A: You can show exact settings and outcomes, compare scenarios, and defend claims with stored evidence.
Cross-Q: How do you compare runs quickly?
Response: Use summary + metrics CSV side-by-side for key KPI trends and trust/reputation trajectories.

---

## 12) Testing and Quality Assurance

### 12.1
Q: What testing strategy did you use?
A: Unit tests for trust, reputation, aggregator, blockchain; integration test executes short main pipeline.
Cross-Q: Why not only integration tests?
Response: Unit tests isolate faults faster and verify logic boundaries.

### 12.2
Q: Did you test advanced scenarios?
A: Yes, advanced runs with attacks, auth drops, async behavior, and secure aggregation were executed successfully.
Cross-Q: Are stress tests included?
Response: Not exhaustive benchmark sweeps yet; the framework now supports them.

### 12.3
Q: What is still untested?
A: Large-scale performance, formal privacy guarantees, distributed deployment behavior.
Cross-Q: Is that acceptable?
Response: Yes for current scope; those are identified next-stage goals.

---

## 13) Key Metrics to Discuss in Presentation

### 13.1
Q: Which metrics should you present?
A: Global accuracy trajectory, trust score trends, reputation evolution, dropped/straggler counts, and chain validity.
Cross-Q: Why not accuracy alone?
Response: Accuracy alone can hide security and fairness failures; trust and system metrics complete the picture.

### 13.2
Q: How to prove defense effectiveness?
A: Compare baseline vs attacked vs defended scenarios using same seeds and report degradation gaps.
Cross-Q: What if defended accuracy is lower on clean data?
Response: That trade-off is expected; robustness methods often sacrifice some clean-data efficiency.

---

## 14) Limitations and Honest Disclosure

### 14.1
Q: What are your top limitations?
A: No real distributed transport, no formal DP accountant, secure aggregation is simulated, and limited model family.
Cross-Q: Then why is this still valuable?
Response: It is a robust experimental framework for controlled trust/robustness/security studies and future extension.

### 14.2
Q: Does blockchain ensure absolute trust?
A: No. It ensures tamper-evident logging, not correctness of source data itself.
Cross-Q: How do you improve source trust?
Response: Stronger authentication, attestations, and richer anomaly/consensus checks.

### 14.3
Q: Could trust scoring be biased against minority clients?
A: Possible under extreme heterogeneity. That is why diagnostics and tunable weights are important.
Cross-Q: How would you address fairness?
Response: Add per-client data-quality/context normalization and fairness-aware trust calibration.

---

## 15) Future Work (Strong Defense Answers)

### 15.1
Q: What is your immediate next upgrade?
A: Formal privacy accounting and stronger cryptographic secure aggregation.
Cross-Q: Why first?
Response: They directly improve security claims credibility.

### 15.2
Q: What is your scaling path?
A: Replace simulated clients with distributed workers and add orchestration (message queues/RPC).
Cross-Q: Biggest bottleneck?
Response: Communication/latency variability and robust synchronization semantics.

### 15.3
Q: Research direction from here?
A: Adaptive trust weighting via meta-learning or Bayesian uncertainty, and attack-aware aggregation policy switching.
Cross-Q: Why adaptive?
Response: Static weights may underperform when attack patterns shift over time.

---

## 16) Demo-Day Operational Questions

### 16.1
Q: Why is accuracy fluctuating now compared to old flat runs?
A: Harder dataset + non-IID + partial participation + async dynamics create realistic round variability.
Cross-Q: Is fluctuation bad?
Response: Not necessarily; in realistic FL it is normal and informative.

### 16.2
Q: Why do some rounds drop clients?
A: Dropout and authentication filtering are enabled, simulating real-world connectivity/security filters.
Cross-Q: Does this hurt performance?
Response: It can, but improves realism and security posture.

### 16.3
Q: Why does blockchain length equal rounds + 1?
A: Extra one is genesis block.
Cross-Q: What if chain invalid appears?
Response: Check signature key consistency and tamper status of persisted data.

### 16.4
Q: What if plots don’t render in environment?
A: Set `MPLCONFIGDIR` to writable temp path and rerun.
Cross-Q: Example command?
Response: `MPLCONFIGDIR=/tmp/mpl ./env/bin/python main.py ...`

---

## 17) High-Pressure Cross-Questions (Panel Style)

### 17.1
Q: If attacker controls many clients, do you still survive?
A: Robustness decreases as attacker fraction grows; no method is invincible. We can quantify breakpoints via controlled sweeps.
Cross-Q: Then what is your guarantee?
Response: Practical resilience under bounded adversarial assumptions, not absolute immunity.

### 17.2
Q: Are trust scores mathematically optimal?
A: No, they are engineered and tunable heuristics with interpretable components.
Cross-Q: Why acceptable?
Response: In applied FL, transparent and testable heuristics are valuable before full theoretical optimization.

### 17.3
Q: Could an attacker mimic normal norms to bypass anomaly checks?
A: Yes, single detector evasion is possible. That is why we combine contribution, consistency, and robust aggregation.
Cross-Q: Next defense?
Response: Temporal sequence modeling and ensemble anomaly detectors.

### 17.4
Q: Why logistic regression only?
A: It keeps update semantics interpretable and debugging simple for trust/aggregation experiments.
Cross-Q: Can this extend to deep models?
Response: Yes, same pipeline concepts apply; only model/update dimensionality and optimization cost increase.

### 17.5
Q: Why use reputation if robust aggregator exists?
A: They solve different parts. Robust aggregation handles outliers per round; reputation accumulates long-term reliability information.
Cross-Q: Could they conflict?
Response: Yes, which is why method selection is configurable and comparative evaluation is built in.

---

## 18) Short Answers (Rapid-Fire Round)

Q: Can your system run baseline mode?  
A: Yes, use IID + uniform/reputation + no attacks + full participation.

Q: Can it run attacked mode?  
A: Yes, configure attack type and attack client IDs.

Q: Can it run defended mode?  
A: Yes, choose robust aggregation + trust/reputation + optional auth.

Q: Is audit trail persistent?  
A: Yes, JSON and SQLite outputs are generated per run.

Q: Are experiments reproducible?  
A: Yes, seeded runs with config/CLI and structured outputs.

Q: Do you support security controls?  
A: Yes: token auth, DP noise, secure aggregation simulation, signed chain.

---

## 19) Suggested Presentation Narrative (If Asked “How would you explain this simply?”)

- Start with baseline FL: collaborative training without raw data sharing.
- Introduce real-world issues: malicious clients, non-IID data, asynchronous behavior.
- Show your solution stack: trust scoring + reputation + robust aggregation + audit chain.
- Demonstrate with three runs: baseline, attacked, defended.
- Conclude with evidence: improved robustness, transparent logs, and clear future roadmap.

---

## 20) Backup Appendix Questions (If Session Goes Deep)

Q: Why z-score for anomaly vs IQR/MAD?  
A: Simplicity and speed; MAD can be added for heavy-tailed robustness.

Q: Why HMAC in local chain?  
A: Lightweight integrity under shared secret assumption.

Q: Why not Byzantine-resilient consensus?  
A: Out-of-scope for current single-node audit design.

Q: Why not per-class metrics in trust?
A: Good next step, especially for targeted poisoning detection.

Q: Why track rounds JSONL and CSV both?
A: JSONL for rich nested metadata; CSV for quick plotting/tabular analysis.

Q: What is the minimum client count for meaningful Krum?
A: Must satisfy theoretical bound `n > 2f + 2`; otherwise fallback is used.

Q: How do you detect overfitting in this setup?
A: Track held-out global test trend across rounds and compare against train-side behavior.

Q: Could reputation create feedback loops?
A: Yes; floor/decay/normalization were added specifically to reduce lock-in loops.

Q: Does auth drop malicious but valid-token clients?
A: No, auth verifies identity, not behavior; trust/robust aggregation handles behavior.

Q: Can secure aggregation work with median/Krum?
A: Practical secure aggregation naturally aligns with linear combinations; non-linear robust rules require different protocols.

---

Use this playbook for rehearsal:
- First pass: read only `Q` and `A`.
- Second pass: include `Cross-Q` responses.
- Final pass: answer without reading using your own wording.

---

## 21) Blockchain Deep-Dive Q&A (Project-Title Focus)

Project Title Context:  
**Trust Evaluation in Decentralized Machine Learning Using Blockchain-Based Reputation Systems**

### 21.1 Why blockchain in this project?
Q: Why did you include blockchain in a machine learning system?
A: We use blockchain as an auditable, tamper-evident ledger for trust/reputation updates and round-level outcomes. It creates transparent history for who was trusted, how reputation changed, and what aggregation context existed.
Cross-Q: Couldn’t a normal database do this?
Response: A normal database can store data, but blockchain-style hash chaining + signatures adds integrity guarantees against silent history edits.

### 21.2 What does your blockchain store?
Q: What exactly goes into each block?
A: Round number, accuracy, trust scores, reputation vector, participant metadata (dropped/authenticated/staleness), previous hash link, block hash, and signature.
Cross-Q: Why store trust scores on-chain?
Response: To audit model-governance decisions later, not just model accuracy.

### 21.3 Is this a public blockchain?
Q: Is this Ethereum/Bitcoin style decentralized blockchain?
A: No. It is a local/private signed hash-chain ledger for auditability in this prototype.
Cross-Q: Then why call it blockchain?
Response: Because it follows core blockchain properties used here: chained hashes, immutable-style sequencing, and integrity verification.

### 21.4 What integrity guarantees do you provide?
Q: How do you detect tampering?
A: Chain validation checks hash recomputation, previous-hash linkage, and HMAC signature verification for each block.
Cross-Q: If one middle block is modified?
Response: Hash mismatch and/or signature mismatch will fail validation from that block onward.

### 21.5 Why HMAC signatures?
Q: Why symmetric HMAC instead of public-key signatures?
A: HMAC is lightweight and sufficient for this local prototype.
Cross-Q: What is the limitation?
Response: Shared secret management; asymmetric keys are stronger for multi-party non-repudiation.

### 21.6 Can signatures be forged?
Q: If someone gets the secret key, can they forge blocks?
A: Yes, key compromise weakens signature trust.
Cross-Q: Mitigation?
Response: Secure key storage, rotation, environment secret management, and migration to asymmetric signatures/HSM.

### 21.7 What is the genesis block role?
Q: Why do you need genesis block?
A: It initializes the chain root and provides deterministic start state.
Cross-Q: Why does chain length = rounds + 1?
Response: Extra one is genesis.

### 21.8 How does blockchain improve trust evaluation?
Q: Trust scores are already computed; what extra value does blockchain add?
A: It adds accountability and post-hoc verifiability of trust decisions across rounds.
Cross-Q: Does blockchain make trust score more accurate?
Response: No, it makes trust history auditable and tamper-evident.

### 21.9 Why both JSON and SQLite?
Q: Why two persistence formats?
A: JSON for portability/manual inspection; SQLite for efficient querying and analytics.
Cross-Q: Which one is source of truth?
Response: In-memory chain during run; both persisted outputs are derived from that same state.

### 21.10 Is your blockchain immutable?
Q: Can someone edit blockchain.json manually?
A: They can edit the file, but validation will fail due to hash/signature mismatch.
Cross-Q: If attacker re-signs after editing?
Response: Only possible with secret key compromise, which is a key-management threat, not a hash-chain weakness.

### 21.11 Why not full distributed consensus?
Q: Why no PoW/PoS/BFT consensus?
A: Out of scope for this phase; objective is governance traceability for ML rounds, not distributed cryptocurrency-grade consensus.
Cross-Q: Would consensus be useful in future?
Response: Yes, for multi-server trust without central authority.

### 21.12 Blockchain performance overhead?
Q: Does blockchain slow training?
A: Minimal in this setup; one block append per round is lightweight.
Cross-Q: What scales poorly?
Response: Very long histories and heavy cryptography; can be optimized with checkpointing/pruning.

### 21.13 Can blockchain store model weights?
Q: Why not store full global model each round?
A: Full weight storage increases size significantly and is unnecessary for current audit goals.
Cross-Q: What if forensic analysis needs weights?
Response: Add optional hashed model artifact pointers (or external object store references) in future.

### 21.14 Blockchain and privacy conflict?
Q: Isn’t storing trust/reputation metadata a privacy risk?
A: We store aggregate behavior metrics, not raw client data.
Cross-Q: Could metadata still leak patterns?
Response: Yes, possible; mitigation includes anonymized IDs, access control, and differential logging policies.

### 21.15 Can blockchain detect poisoned updates directly?
Q: Does on-chain data itself detect attacks?
A: No, detection is in trust/aggregation logic; blockchain records evidence of decisions and outcomes.
Cross-Q: Then why useful during attacks?
Response: It preserves tamper-evident incident timeline for analysis and accountability.

### 21.16 How does chain validation integrate with pipeline?
Q: When do you validate chain?
A: End-of-run summary checks full chain validity.
Cross-Q: Should validation run each round?
Response: Could be enabled for strict mode; end-of-run is sufficient for current performance/complexity balance.

### 21.17 What if SQLite and JSON disagree?
Q: How do you handle persistence mismatch?
A: Both are generated from the same chain state in one run; mismatch indicates write corruption or external tampering.
Cross-Q: How to detect?
Response: Compare block counts and hash/signature fields across both stores.

### 21.18 Can blocks be replayed from old runs?
Q: Could someone append old valid blocks to fake progress?
A: Replay can be detected by run metadata mismatch and sequence semantics.
Cross-Q: Stronger replay defense?
Response: Include run UUID, config fingerprint, and monotonic run timestamp in each block.

### 21.19 Why blockchain for decentralized ML specifically?
Q: How does blockchain align with decentralized ML conceptually?
A: Decentralized ML has multiple contributors with no fully trusted single contributor; blockchain-style logs provide shared accountability across parties.
Cross-Q: Is central server still a trust point here?
Response: Yes in this prototype; ledger is a step toward reducing opaque trust decisions, not full decentralization.

### 21.20 Panel “trap” question: Is this overengineering?
Q: Could this be solved by simpler logging?
A: Simpler logging is easier but weaker against tampering claims. For trust-sensitive workflows, integrity-protected logs are justified.
Cross-Q: When would you skip blockchain?
Response: Small internal experiments with low audit requirements and low adversarial risk.

### 21.21 Security-hardening roadmap (blockchain side)
Q: What are your blockchain-related future improvements?
A: Asymmetric signatures, key rotation, run-level Merkle commitments, append-only remote replicas, and optional consensus layer.
Cross-Q: Which one first?
Response: Asymmetric signing + key management because it most improves trust model clarity.

### 21.22 One-line defense answer (if interrupted)
Q: Summarize blockchain contribution in one line.
A: Blockchain in this project is a tamper-evident governance ledger for trust and reputation decisions across federated learning rounds.
