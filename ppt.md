# Presentation: Trust Evaluation in Decentralized Machine Learning using Blockchain-Based Reputation Systems

---

## Slide 1: Title Slide
**Title:** Trust Evaluation in Decentralized Machine Learning using Blockchain-Based Reputation Systems
**Subtitle:** A comprehensive framework for secure and reliable Federated Learning
**Presenter:** [Your Name]
**Date:** [Date]

---

## Slide 2: Objective of Topic
**What we are doing:**
- Implementing a robust Federated Learning (FL) system where multiple clients collaboratively train a machine learning model without sharing raw data.
- Addressing the critical vulnerability of standard FL: susceptibility to malicious participants (model poisoning) and low-quality data contributors.

**Main Goal:**
- To develop and integrate a **Trust Evaluation System (TES)** that dynamically assesses the quality and reliability of each client's updates.
- To maintain an immutable, transparent **Blockchain-based Reputation System** that tracks client behavior over time and uses this reputation to weight their influence on the global model, ensuring a secure and highly accurate decentralized learning process.

---

## Slide 3: Methodology Overview
Our methodology is divided into two core pipelines that work iteratively in every communication round:
1.  **Machine Learning (ML) Pipeline:** Handles the decentralized training process.
2.  **Trust Evaluation System (TES) Pipeline:** Analyzes updates, assigns scores, and securely aggregates the model.

---

## Slide 4: Methodology - Machine Learning
**Federated Learning Paradigm:**
- **Data Distribution:** A global dataset (e.g., MNIST/Iris) is partitioned among $N$ clients using various strategies (IID, Class-Skew, Dirichlet non-IID) to simulate real-world data heterogeneity.
- **Global Model Initialization:** A central server initializes a global model (Logistic Regression).
- **Local Training (Client-Side):** 
  - Each selected client downloads the global model.
  - Clients train the model on their local, private datasets.
  - Clients compute the difference between the updated local weights and the global weights (the "Update").
- **Transmission:** Clients send only the weight updates back to the central server, preserving data privacy.

---

## Slide 5: Methodology - Trust Evaluation System (TES)
**Evaluating and Aggregating Contributions:**
- **Update Collection:** The server collects updates from all participating clients.
- **Trust Evaluation:** Each update is individually scrutinized based on:
  - **Contribution:** Does it improve global accuracy?
  - **Deviation:** Is the update aligned with the consensus of other clients?
  - **Historical Consistency:** Is the client behaving consistently compared to their past?
  - **Anomalies:** Is the update statistically abnormal in magnitude?
- **Reputation Update:** Trust scores are fed into an Exponential Moving Average (EMA) to update each client's long-term reputation score.
- **Blockchain Ledger:** The round's metadata (reputation scores, accuracy) is hashed and stored in a blockchain for immutable auditing.
- **Weighted Aggregation:** The global model is updated by aggregating client updates, weighted strictly by their newly calculated reputation scores.

---

## Slide 6: Mathematical Formulation - Machine Learning
**Step 1: Global Model State**
Let the global model weights at communication round $t$ be $w^t$.

**Step 2: Local Model Copy**
Each client $i$ receives the global model: 
$w_{i, start}^t = w^t$

**Step 3: Local Empirical Risk Minimization**
Client $i$ minimizes the loss function $L$ over their local dataset $D_i$:
$w_{i, final}^t = \arg\min_{w} \frac{1}{|D_i|} \sum_{(x,y) \in D_i} L(w; x, y)$
*(For Logistic Regression, this is optimized using solvers like L-BFGS over local data).*

**Step 4: Computing the Model Update**
Instead of sending the raw weights, the client computes the update delta:
$\Delta w_i^t = w_{i, final}^t - w^t$

*(Optional Privacy Step)*: Addition of Differential Privacy noise:
$\Delta \tilde{w}_i^t = \Delta w_i^t + \mathcal{N}(0, \sigma^2_{DP})$

---

## Slide 7: Mathematical Formulation - Trust Evaluation System (TES)
Let $\Delta w_i$ be the update from client $i$. The server computes the Trust Score $T_i$.

**1. Contribution Score ($S_{contrib}$):** 
Tests the update in isolation on a server validation set $D_{val}$.
$S_{contrib, i} = \text{Accuracy}(w^t + \Delta w_i; D_{val}) - \text{Accuracy}(w^t; D_{val})$
Normalized to $[0,1]$: $S'_{contrib, i} = \frac{S_{contrib, i} - \min(S_{contrib})}{\max(S_{contrib}) - \min(S_{contrib})}$

**2. Deviation Score ($S_{dev}$):**
Cosine similarity against the average update direction $\Delta w_{avg} = \frac{1}{N}\sum \Delta w_j$.
$S_{dev, i} = \frac{\Delta w_i \cdot \Delta w_{avg}}{\|\Delta w_i\|_2 \|\Delta w_{avg}\|_2}$

**3. Historical Consistency ($S_{consist}$) & Variance Penalty ($P_{var}$):**
Comparing current contribution to historical mean $\mu_{past, i}$ and variance $\sigma^2_{past, i}$.
$S_{consist, i} = \max(0, 1 - |S'_{contrib, i} - \mu_{past, i}|)$
$P_{var, i} = \min(1, \sigma^2_{past, i})$

**4. Anomaly Penalty ($P_{anom}$):**
Using Z-score of update norm $\|\Delta w_i\|_2$ across all clients.
$Z_i = \frac{\|\Delta w_i\|_2 - \mu_{norm}}{\sigma_{norm}}$
$P_{anom, i} = 1 \text{ if } Z_i > 2.5 \text{ else } 0$

**5. Final Combined Trust Score ($T_i$):**
$T_i = \max(0, \min(1, \ 0.45 S'_{contrib} + 0.25 S_{dev} + 0.20 S_{consist} - 0.05 P_{var} - 0.05 P_{anom} ))$

---

## Slide 8: Mathematical Formulation - Reputation & Aggregation
**1. Reputation Update (EMA):**
Trust scores $T_i$ are normalized to $T'_{i}$. Old reputation is $R_i^{t-1}$.
$R_i^t = \alpha R_i^{t-1} + \beta T'_{i}$
Where $\alpha$ (e.g., 0.8) is historical decay, and $\beta$ (e.g., 0.2) is the new score weight. 
*A decay factor is applied to prevent lock-in, pulling scores slightly towards $1/N$.*

**2. Global Model Aggregation:**
Reputations are normalized to sum to 1: $w_i = \frac{R_i^t}{\sum_j R_j^t}$
The global model is updated using the reputation-weighted average:
$w^{t+1} = w^t + \sum_{i=1}^{N} w_i \Delta w_i$

---

## Slide 9: Flowchart - Local Model Training (In-Depth)
*(Use this structure to create a block diagram/flowchart in your PPT)*

```mermaid
graph TD
    A[Start Local Training Round t] --> B[Receive Global Model w^t from Server]
    B --> C[Initialize Local Model Copy: w_local = w^t]
    C --> D[Load Local Private Dataset D_i]
    D --> E{Is Client Malicious?}
    E -- Yes: Label Flip --> F[Tamper with local labels y -> y_poisoned]
    E -- Yes: Targeted Poisoning --> G[Change specific source class to target class]
    E -- No --> H[Keep original clean data]
    F --> I
    G --> I
    H --> I[Perform Local Optimization e.g., fit model]
    I --> J[Obtain Optimized Weights w_final]
    J --> K[Calculate Delta: \Delta w = w_final - w^t]
    K --> L{Apply Attack/Defense on Update?}
    L -- Scaled Poison Attack --> M[Scale \Delta w by massive factor]
    L -- Differential Privacy --> N[Add Gaussian Noise to \Delta w]
    L -- None --> O[\Delta w remains unchanged]
    M --> P
    N --> P
    O --> P[Transmit \Delta w back to Server]
```

---

## Slide 10: Flowchart - Trust Evaluation System (TES)
*(Use this structure to create a block diagram/flowchart in your PPT)*

```mermaid
graph TD
    A[Server Receives Updates \Delta w_1 ... \Delta w_N] --> B[Calculate \Delta w_{avg}]
    B --> C[For each client i]
    
    C --> D(1. Compute Deviation Score)
    D --> |Cosine Sim| D1[\Delta w_i vs \Delta w_{avg}]
    
    C --> E(2. Compute Contribution Score)
    E --> |Apply to Temp Model| E1[Test on Server Validation Data]
    
    C --> F(3. Calculate Penalties)
    F --> F1[Variance from History]
    F --> F2[Anomaly Detection via Z-Score of Norms]
    
    D1 --> G
    E1 --> G
    F1 --> G
    F2 --> G
    
    G[Combine factors into Trust Score T_i] --> H[Normalize Trust Scores]
    H --> I[Update Reputation R_i = \alpha R_{old} + \beta T_{norm}]
    I --> J[Store R_i, T_i, Accuracy in Blockchain Block]
    J --> K[Calculate Weights w_i = R_i / \sum R]
    K --> L[Aggregate: w^{t+1} = w^t + \sum w_i \Delta w_i]
    L --> M[End Round]
```

---

## Slide 11: Statistical & Complexity Analysis
**Complexity of the TES Framework per Round:**
- Let $N$ be the number of participating clients.
- Let $d$ be the number of model parameters (features $\times$ classes).
- Let $V$ be the size of the server's validation dataset.

1. **Standard FedAvg (Baseline):**
   - Aggregation: $O(N \cdot d)$
2. **Our Trust Evaluation System:**
   - Deviation Score (Cosine Similarity): $O(N \cdot d)$
   - Contribution Score (Inference on $V$): $O(N \cdot d \cdot V)$
   - Statistical Penalties (Z-score, Variance): $O(N)$
   - Blockchain Hashing (SHA256): $O(1)$ block creation per round.
   - **Total TES Time Complexity:** $O(N \cdot d \cdot V)$. 
   *Conclusion: The overhead is strictly linear with respect to the number of clients and validation set size, making it highly scalable.*

---

## Slide 12: Comparison with Existing Work
*(A structured comparison for statistical validation)*

| Feature / Defense Mechanism | Standard FedAvg | Krum / Median (Robust Aggregation) | **Our Proposed TES Framework** |
| :--- | :--- | :--- | :--- |
| **Primary Method** | Uniform Averaging | Distance-based removal / Coordinate median | Multi-factor Trust & Reputation (Contribution + Deviation) |
| **Handles Model Poisoning?** | No | Yes, but discards data (wasteful) | **Yes**, down-weights dynamically, uses soft-penalties |
| **Handles Data Heterogeneity (Non-IID)?** | Yes | Struggles (often rejects valid minority updates) | **Yes**, historical consistency rewards valid distinct updates |
| **Auditability / Accountability** | None | None | **High**, via Immutable Blockchain Ledger |
| **Time Complexity** | $O(N \cdot d)$ | $O(N^2 \cdot d)$ | $O(N \cdot d \cdot V)$ (Scales better than Krum for large $N$) |
| **Adaptability** | Static | Static thresholds | **Dynamic**, Exponential Moving Average adapts over time |

**Statistical Advantage:**
By utilizing an $O(N \cdot d \cdot V)$ approach, our methodology scales linearly compared to the $O(N^2 \cdot d)$ pairwise distance calculations required by Krum, while simultaneously providing a superior defense against scaled-poisoning and targeted label-flipping by actually evaluating the empirical risk reduction (Contribution Score) rather than relying solely on geometric properties.
