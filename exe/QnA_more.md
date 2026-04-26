# Trust Evaluation in Decentralized ML - Detailed Code & Concept Q&A

This document provides an in-depth explanation of every file, method, and design decision in the project. It is structured for comprehensive understanding and presentation preparation.

---

## 1. Project Overview & High-Level Design

**Q: What is the core innovation here?**  
**A:** The integration of a **multi-factor trust scoring engine** with a **blockchain-based reputation system** in a federated learning environment. Unlike standard FL (which uses simple averaging), this system actively evaluates and weighs participants based on their behavior and contribution quality.

**Q: Why "Decentralized" if there is a main.py?**  
**A:** This is a *simulation* of a decentralized system. In a real deployment, each "Client" would be on a separate physical device, and the "Blockchain" would be a distributed ledger.

---

## 2. File-by-File Breakdown

### 📂 `main.py` (The Orchestrator)
**Purpose:** Entry point that coordinates data splitting, client initialization, federated rounds, trust evaluation, and result logging.

| Method | Reasoning | Related Questions |
| :--- | :--- | :--- |
| `parse_args()` | Allows dynamic experiment configuration (rounds, attackers, etc.) without changing code. | **Q:** Why use CLI flags instead of a config file? **A:** For rapid experimentation and easy integration with automated scripts. |
| `build_clients()` | Factory method to create clients with specific traits (attacker, authenticated, etc.). | **Q:** How do you simulate an attacker? **A:** By passing an `attack_type` string that modifies local training logic. |
| `main()` | The core loop. Orchestrates the flow: Train -> Score -> Update Reputation -> Aggregate -> Log -> Block. | **Q:** What is the most critical step in the loop? **A:** The `compute_scores` call, as it feeds the reputation system that determines aggregation weights. |

---

### 📂 `trust/evaluator.py` (The Brain)
**Purpose:** Computes the multi-factor trust score for each client update.

| Method | Reasoning | Related Questions |
| :--- | :--- | :--- |
| `compute_scores()` | Combines 5 factors (Contribution, Deviation, Consistency, Variance, Anomaly). | **Q:** Why use 5 factors instead of just accuracy? **A:** To differentiate between a "lucky" good update and a consistently reliable participant. |
| `_normalize()` | Scalers scores to [0, 1] range. | **Q:** What happens if all clients perform identically? **A:** The system assigns a neutral 0.5 score to all to avoid bias. |
| `_cosine()` | Measures vector similarity between a client's update and the global consensus. | **Q:** Why use cosine similarity? **A:** It measures the *direction* of the update (the intent), which is less sensitive to magnitude than Euclidean distance. |

**Key Concept: The 5-Factor Formula**
- **Contribution (45%):** How much did accuracy increase?
- **Deviation (25%):** Is the update aligned with peers?
- **Consistency (20%):** Does this match the client's own history?
- **Variance Penalty (-5%):** Is the client's behavior erratic?
- **Anomaly Penalty (-5%):** Is the update norm statistically extreme (Z-score > 2.5)?

---

### 📂 `trust/reputation.py` (The Memory)
**Purpose:** Manages the long-term reputation scores of clients using Exponential Moving Averages (EMA).

**Q: Why use EMA for reputation?**  
**A:** EMA (`alpha * old + beta * new`) ensures that reputation changes smoothly. It prevents a single bad round from instantly destroying a client, while also requiring consistent good behavior to build trust.

**Q: What is the "Reputation Floor"?**  
**A:** A small value (e.g., 0.01) below which reputation cannot fall. This ensures even the worst clients have a path to recovery and never truly "disappear" from the system.

---

### 📂 `blockchain/block.py` & `chain.py` (The Ledger)
**Purpose:** Provides an immutable, signed record of every federated round.

| Method | Reasoning | Related Questions |
| :--- | :--- | :--- |
| `compute_hash()` | Generates a unique SHA-256 fingerprint for the block. Links to `previous_hash`. | **Q:** What is "hash chaining"? **A:** Each block contains the hash of the one before it. Changing any block breaks the chain. |
| `compute_signature()` | Uses HMAC (Hash-based Message Authentication Code) with a secret key. | **Q:** Why sign the blocks? **A:** To prove the record was created by the trusted server and hasn't been tampered with off-line. |
| `is_valid()` | Iterates through the chain to verify hashes and signatures. | **Q:** When do you run this? **A:** At the end of every simulation to ensure the audit trail is intact. |

---

### 📂 `ml/aggregator.py` (The Builder)
**Purpose:** Merges multiple client updates into a single global model update.

**Methods Explained:**
1. **`weighted_aggregate()`**: Uses client reputations as weights. **High Rep = High Influence.**
2. **`trimmed_mean_aggregate()`**: Ignores the top and bottom $k\%$ of updates. **Reason:** Removes extreme outliers (malicious updates).
3. **`krum_aggregate()`**: Selects the one update that is most similar to its $n-f-2$ neighbors. **Reason:** Theoretically Byzantine-fault tolerant.

---

### 📂 `ml/trainer.py` & `attacks.py` (The Workers & Rebels)
**Purpose:** `trainer.py` handles local model fitting. `attacks.py` contains the logic for malicious behavior.

**Attack Types Explained:**
- **Label Flip:** Swaps labels (e.g., all 1s become 7s). Simple but effective.
- **Scaled Poisoning:** Multiplies weights by a large factor (e.g., 5.0). Aims to "blow up" the global model.
- **Targeted Poisoning:** Only swaps specific labels (e.g., "Stop Sign" becomes "Speed Limit"). Harder to detect.

---

### 📂 `data/split_data.py` (The Foundation)
**Purpose:** Distributes a dataset among clients using different strategies.

**Strategies Explained:**
1. **IID (Independent & Identically Distributed):** Every client gets a random, representative slice of the data.
2. **Class Skew:** Clients get more of some classes than others. (More realistic).
3. **Dirichlet Split:** Uses a statistical distribution ($\alpha$) to create high heterogeneity. **Reason:** Models real-world scenarios where some users have very different data patterns.

---

## 3. Glossary & Terminology

| Term | Full Form | Explanation |
| :--- | :--- | :--- |
| **FL** | Federated Learning | Training AI on distributed data without moving the data. |
| **Non-IID** | Non-Identically Distributed | Data that varies significantly between users (the real-world case). |
| **EMA** | Exponential Moving Average | A weighted average that gives more importance to recent data. |
| **HMAC** | Hash-based Message Authentication Code | A cryptographic signature using a secret key. |
| **SHA-256** | Secure Hash Algorithm 256-bit | A one-way function that turns data into a unique fixed-length string. |
| **Z-Score** | Standard Score | Measures how many standard deviations a data point is from the mean. |
| **LDP** | Local Differential Privacy | Adding noise to data *before* it leaves the client to protect privacy. |
| **Byzantine Fault** | - | A condition where a node can provide inconsistent information or act maliciously. |

---

## 4. Key Takeaways for Presentation

1. **Robustness:** We don't just "average" models; we "evaluate" them first.
2. **Accountability:** The blockchain ensures no one can "cheat" the reputation history.
3. **Realism:** By using Non-IID data and various attack models, we show the system works in difficult, real-world conditions.
4. **Flexibility:** The modular design allows swapping any piece (aggregator, attack, dataset) for future research.
