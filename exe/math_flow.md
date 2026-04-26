# 🔄 Mathematical Workflow — Simplified Step-by-Step

> A simple, plain-English breakdown of the math that happens in exactly one round of the Federated Learning system, from start to finish.

---

## 1. Before You Start (Phase 0: Distribution)

Before the learning begins, the data is split among clients. 

Instead of equal sharing, we use the **Dirichlet Distribution**. This randomly decides what percentage of "dogs" vs "cats" go to each client. Imagine cutting an uneven pie:
- **Client A** gets 70% of Class 1 and 10% of Class 2
- **Client B** gets 10% of Class 1 and 80% of Class 2

The server also creates the very first "blank" AI model.

---

## 2. Pushing the Model (Phase 1: Client Selection)

The server picks 60% of the clients at random.
It sends them the exact same starting Model Weights (we'll call it `W_old`).

---

## 3. Client Training (Phase 2: Local Optimization)

Each selected client looks at their own data. They try to improve `W_old` to make better predictions. 

**The Math (Logistic Regression):** The client adjusts the weights to minimize "Cross-Entropy" exactly like turning a dial until the error gets as close to zero as possible. We call this new dialed-in model `W_new`.

Instead of sending the massive model back to the server, the client just sends the **difference** (the "Update"):
`Client Update = W_new - W_old`

**Attacker Interference:**
If a client is a bad actor, they might lie here:
- **Scaled Poisoning:** Multiply their Update by 5 to hijack the model. (`Bad Update = Update × 5.0`)
- **Label Flipping:** Swap "dogs" and "cats" in their dataset before training.

---

## 4. Arrival at Server (Phase 3: Async Staleness)

If a client's computer is slow and their Update arrives a round late, the server shrinks it so outdated information doesn't ruin the model:
`Shrunk Update = Update / (1 + delay)`

---

## 5. Judging the Clients (Phase 4: Trust Score)

Before mixing everyone's Updates together, the Server scores them from 0 to 1 based on 5 tests:

1. **Contribution (45% weight):** Does adding this Update to the master model actually increase accuracy on test data?
2. **Alignment (25% weight) (Cosine Similarity):** Does this Update point in the same general direction as everyone else's? 
3. **Consistency (20% weight):** Is this client acting the way they normally act? (Compared to their historical average).
4. **Variance Penalty (-5% penalty):** Does this client flip-flop erratically round-to-round?
5. **Anomaly Penalty (-5% penalty) (Z-Score):** Is this Update suspiciously massive? (Flagged if the size is > 2.5 standard deviations above the average).

**Trust Score** = Add the 5 tests together and clamp between 0 and 1. 

---

## 6. Updating Reputations (Phase 5: The Ledger)

The Trust Score from this round is blended into the client's permanent Reputation profile.

We use **Exponential Moving Average (EMA)**:
`New Reputation = (Historic Reputation × 0.8) + (Today's Trust Score × 0.2)`

*Safety Checks:*
- **Floor:** We never let reputation fall below 0.01 (nobody is permanently banned).
- **Decay:** Everyone loses 2% toward the baseline every round so early high-performers don't become untouchable dictators.

Finally, we ensure all Reputations add up to exactly 1.0 (like percentages of a pie).

---

## 7. Mixing the Updates (Phase 6: Aggregation)

Now we build the new Master Model.

Instead of a simple average (FedAvg), we do a **Reputation-Weighted Average**:
1. Take everyone's Update.
2. Multiply it by their Reputation percentage.
3. Add them all together.

`Master Update = (Client A Update × Rep A) + (Client B Update × Rep B) ...`

The Server then applies this single Master Update to the global model.
`W_final = W_old + Master Update`

---

## 8. Sealing the Records (Phase 7: Blockchain)

The server measures the final Accuracy of `W_final`. 

It bundles the Accuracy, the Reputations, and the Trust Scores into a text block, and applies two cryptographic locks:

1. **SHA-256 Hash:** Compresses the whole block into a unique 64-character text string. If someone alters a single comma in the history, the hash completely changes.
2. **HMAC Signature:** Signs the block with a secret password to guarantee it was authored by the official server.

The round is glued to the blockchain, and Round 2 begins!
