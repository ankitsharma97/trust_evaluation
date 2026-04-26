# Trust Evaluation in Decentralized ML: Project Flow & Architecture

This document explains the technical flow of the project, detailing how the code is structured, how the machine learning components are implemented, and how the Trust Evaluation System (TES) and Blockchain are integrated. 

If someone asks you "How did you code this?" or "How does the ML part work?", you can use this as your guide.

---

## 1. High-Level Architecture & Entry Point (`main.py`)
The entire system is orchestrated by `main.py`. This is the entry point that ties all the modules together.

**How it works:**
1. **Configuration:** It parses command-line arguments and defaults from `utils/config.py` (e.g., number of clients, rounds, dataset type, attack strategies).
2. **Initialization:** 
   - Loads the dataset (e.g., Iris or Digits).
   - Splits the data using `data/split_data.py`.
   - Creates the Client objects and the Global Model.
   - Initializes the Blockchain and a uniform Reputation array (everyone starts equal, e.g., $0.20$ for 5 clients).
3. **The Simulation Loop:** It runs a `for` loop for `NUM_ROUNDS`. In each round, it calls the Federated, Trust, Reputation, and Blockchain modules sequentially.

---

## 2. Data Processing (`data/split_data.py`)
Before any training happens, the data must be distributed to simulate real-world clients.

**How it's coded:**
- The data is split into global training and validation/test sets.
- We implement three split strategies to simulate different network conditions:
  - **IID (Independent and Identically Distributed):** Data is shuffled and split evenly. Every client has roughly the same distribution of classes.
  - **Class Skew:** Artificial imbalance. Some clients only see certain classes (simulating a hospital that only sees specific diseases).
  - **Dirichlet Non-IID:** Uses a Dirichlet distribution to create highly statistically heterogeneous data splits, making the federated learning task much harder and more realistic.

---

## 3. The Machine Learning (ML) Module (`ml/`)
This module handles the core Federated Learning logic.

### A. The Model (`ml/model.py`)
- We use **Logistic Regression** (via `scikit-learn`) instead of deep neural networks.
- **Why?** Logistic regression provides a clear, convex optimization space where model weights (coefficients and intercepts) can be easily extracted as NumPy arrays. This makes calculating weight updates ($\Delta w$) and simulating attacks very mathematically transparent and fast for simulation.
- **Core logic:** Functions exist to extract weights `get_model_weights()`, set weights `set_model_weights()`, and compute the difference `compute_weight_update()`.

### B. Client Training (`ml/trainer.py`)
This defines the `Client` class.
- Each client receives a copy of the global model weights.
- **Training:** The client calls `.fit()` on their local subset of data. This minimizes the local empirical risk.
- **Delta Calculation:** Instead of sending the full model back, the client computes the update: $\Delta w = w_{local} - w_{global}$.
- **Attacks & Noise:** Before returning the update, the `Client` class can simulate malicious behavior:
  - **Label Flipping / Targeted Poisoning:** Changing labels in the training data to ruin the model.
  - **Scaled Poisoning:** Multiplying $\Delta w$ by a huge factor to dominate the global model.
  - **Differential Privacy:** Adding Gaussian noise to $\Delta w$ to simulate privacy-preserving clients.

### C. Federated Orchestration (`ml/federated.py`)
- Simulates the network. It selects a fraction of clients to participate in a given round.
- It can simulate **Stragglers** (clients that take too long and return stale updates) and **Dropouts** (clients that disconnect midway).

### D. The Aggregator (`ml/aggregator.py`)
- **Standard FL (FedAvg):** Simply takes the mean of all $\Delta w$ received.
- **Robust FL (Krum / Median):** Implemented for comparison. Uses geometric distances to throw away outliers.
- **Our Approach (Weighted Aggregate):** Takes the updates and performs a weighted average, where the weights are strictly defined by the **Reputation Scores** calculated by the Trust module.

---

## 4. The Trust Evaluation System (`trust/`)
This is the core novelty of the project. Once updates are received, they are not immediately aggregated. They are evaluated.

### A. Evaluator (`trust/evaluator.py`)
Calculates the Trust Score using 5 metrics:
1. **Contribution Score:** The server creates a temporary copy of the global model, applies *only* Client A's update, and evaluates it on the server's validation set. Did accuracy go up or down?
2. **Deviation Score:** Computes the Cosine Similarity between Client A's update and the average of all updates. Checks if Client A is moving in the consensus direction.
3. **Consistency Score:** Compares the current contribution to the client's historical mean.
4. **Variance Penalty:** Penalizes clients whose performance swings wildly from round to round.
5. **Anomaly Penalty:** Uses a statistical Z-score on the mathematical norm ($\|\Delta w\|_2$) of the update to penalize massive, unrealistic updates (catching scaled-poisoning attacks).

The final Trust Score is a weighted mathematical combination of these 5 metrics, mapped to a $[0, 1]$ scale.

### B. Reputation (`trust/reputation.py`)
- Trust Scores represent behavior in *one specific round*. Reputation is long-term.
- We use an **Exponential Moving Average (EMA)**: `New_Rep = (0.8 * Old_Rep) + (0.2 * Current_Trust)`.
- This ensures reputation builds slowly and degrades smoothly. We also add a tiny decay factor pushing scores toward uniformity to ensure no client gets permanently locked at 0 or 1.

---

## 5. Blockchain Integration (`blockchain/`)
To ensure the reputation system is auditable and tamper-proof.

### A. Block & Chain (`blockchain/block.py`, `chain.py`)
- At the end of every round, the system collects: `Round Number`, `Reputation Array`, `Global Accuracy`, and `Trust Scores`.
- This data payload is converted to JSON.
- We compute a **SHA-256 Hash** of the payload + the previous block's hash.
- We also compute an **HMAC Signature** using a secret key to prove the server authored the block.
- The block is appended to the chain. The chain provides an immutable audit trail: if anyone changes a reputation score from Round 2, the hash for Round 2 changes, breaking Round 3, Round 4, etc.
- The ledger is saved to a SQLite database (`blockchain.db`) and a JSON file.

---

## 6. The Complete Execution Flow (A Single Round)

If asked to explain exactly what happens in code when `main.py` runs, trace this path:

1. **Start Round $K$**
2. **Broadcast:** Server sends Global Model to Clients 1 through $N$.
3. **Local Train (`trainer.py`):** Clients run Logistic Regression on local data $\rightarrow$ calculate $\Delta w_i$.
4. **Evaluate (`evaluator.py`):** Server isolates each $\Delta w_i$, tests its impact on accuracy, checks its geometric deviation, and computes a Trust Score.
5. **Update Rep (`reputation.py`):** Server applies EMA to update historical Reputation Scores.
6. **Ledger (`chain.py`):** Server hashes the round data and adds Block $K$ to the Blockchain.
7. **Aggregate (`aggregator.py`):** Server weights each $\Delta w_i$ by its Reputation Score, sums them up, and updates the Global Model.
8. **End Round:** Server evaluates new Global Model accuracy and loops to Round $K+1$.
