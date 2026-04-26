# Logistic Regression in Federated Learning Simulation

This document outlines every single step, intermediary process, and the underlying mathematical formulas used to evaluate and train the **Logistic Regression** model in our federated learning (FL) simulation pipeline. It perfectly traces the code found in `ml/model.py` and the surrounding FL steps.

---

## Step 1: Global Model Initialization
Before any learning happens, the server initializes an "empty" global Logistic Regression model.

**Working:** 
The server uses `sklearn` to instantiate a model using the `init_model()` function. Setting `solver='lbfgs'` guarantees efficient convergence on convex problems. At this stage, the actual parameters (`coef_` and `intercept_`) might exist natively only after a 'dummy fit' or when clients return their first results.
* *Code Mapping:* `LogisticRegression(max_iter=200, random_state=42, solver='lbfgs')`

**Mathematics:**
We define the global model parameters as:
$$ W_{global} = \{ \text{coef\_}, \text{intercept\_} \} $$
Where initially:
$$ W_{global}^{(0)} = 0 $$

---

## Step 2: Global Dispatch (Broadcasting)
The central server takes the current state of $W_{global}$ and broadcasts the exact same weights to all $N$ participating clients.

**Working:**
In `model.py`, the `set_model_weights(model, weights)` function takes the client's local Logistic Regression model and forcibly overwrites its internal `coef_` and `intercept_` with the global copies retrieved from the server.

---

## Step 3: Local Training (Client Optimization)
Each client trains their local model utilizing their private dataset.

**Why Logistic Regression?**
Before going into the steps, it is important to understand why Logistic Regression is used instead of a Deep Neural Network (DNN) or other algorithms:
1. **Linear Weight Structure**: It produces straightforward attributes (`coef_`, `intercept_`) making mathematical weight aggregation (like FedAvg) mathematically perfect and easy to visualize.
2. **Speed and Convexity**: The loss function is strictly convex, meaning the solver guarantees finding the optimal global minimum efficiently without requiring heavy tuning (learning rates, epochs, etc.), making it ideal for simulation environments.
3. **Interpretability**: In a simulated trust/attack environment, it is much easier to inspect how a "poisoned" dataset affected the model, as we can trace the exact weight changes directly back to the inputs, something very opaque in deep learning block-boxes.

**Working:**
Using scikit-learn's `.fit(X_local, y_local)` method, the client adjusts the downloaded weights. Since this is a classification problem, the logistic regression behaves as a **Multinomial Logistic Regression** (Softmax Regression). 

The local training process under the hood iteratively loops through these intermediary steps:
1. **Forward Pass Calculation**: The model processes the local data ($X$), applying the current weights to calculate raw scores (logits).
2. **Probability Mapping**: It applies the Softmax function to convert logits into probability curves bounded between $0$ and $1$.
3. **Loss Computation**: It computes the discrepancy between the prediction curve and the actual true labels via Categorical Cross-Entropy.
4. **Gradient Calculation**: The L-BFGS optimization routine mathematically calculates the exact gradient of the error with respect to the parameters.
5. **Parameter Update**: The solver nudges the parameter matrices (`coef_` and `intercept_`) in the opposite direction of the gradient to reduce the loss. 
*This process repeats efficiently in memory until the loss function converges to its global minimum (or hits the constraint `max_iter=200`).*

**Mathematics:**
1. **Prediction (Softmax):** Given an input sample $x$, the model predicts the probability of it belonging to class $k$ among $K$ total classes.
$$ P(y=k | x, W) = \frac{e^{(w_k \cdot x + b_k)}}{\sum_{j=1}^{K} e^{(w_j \cdot x + b_j)}} $$
*Where $w$ is `coef_` and $b$ is `intercept_`.*

2. **Error / Loss Function (Categorical Cross-Entropy):**
The client minimizes the loss $L$ over all $M$ local samples:
$$ L(W) = - \frac{1}{M} \sum_{i=1}^{M} \sum_{k=1}^{K} y_{i,k} \log(P(y_i=k | x_i, W)) $$
*Where $y_{i,k}$ is 1 if the true class of sample $i$ is $k$, and 0 otherwise.*

3. **Optimization:** 
The L-BFGS explicitly calculates and follows the gradients $\nabla W L(W)$:
$$ \nabla_{w_k} L(W) = \frac{1}{M} \sum_{i=1}^M x_i (P(y_i=k | x_i, W) - y_{i,k}) $$
$$ \nabla_{b_k} L(W) = \frac{1}{M} \sum_{i=1}^M (P(y_i=k | x_i, W) - y_{i,k}) $$
It continuously uses these precisely calculated gradients to update $W_{local}$ optimally.

---

## Step 4: Weight Extraction and Dimensionality Alignment
Once the local client finishes training, its updated weights must be sent to the server. But first, we must extract and align them. 

**Working:**
In non-uniform data distribution (Non-IID), a client might not have samples for every single class (e.g., Client A only has images of dogs, not cats). Scikit-learn will locally generate a smaller `coef_` matrix (e.g., 2 classes instead of 10). 

The `compute_weight_update(old_weights, new_weights)` function extracts the local weights using `get_model_weights()` and **aligns** them to the global class indices via a dimension mapping mechanism. If the local client lacks a class, its weights for that missing class update are mapped to $0$.

**Mathematics:**
Let $C_{global}$ be the set of global classes and $C_{client}$ be the local classes.
For every class $k \in C_{global}$:
$$ 
\text{If } k \in C_{client}: (w_k, b_k)_{aligned} = (w_k, b_k)_{local} 
$$
$$
\text{If } k \notin C_{client}: (w_k, b_k)_{aligned} = (w_k, b_k)_{global}
$$

---

## Step 5: Computing the Weight Delta (Update Vector)
Instead of sending back the raw weights, clients send back the **difference** (the delta update) between the newly trained weights and the old global weights.

**Working:**
Inside `compute_weight_update()`, after alignment, we subtract the old global weights from the aligned local new weights.

**Mathematics:**
For client $i$:
$$ \Delta W_i = W_{local\_aligned} - W_{global\_old} $$
$$ \Delta w_i = w_{local\_aligned} - w_{global\_old} $$
$$ \Delta b_i = b_{local\_aligned} - b_{global\_old} $$

---

## Step 6: Trust-Weighted Server Aggregation
The server receives the updates $\Delta W_i$ from all selected clients. Normally, FedAvg takes a strict average. However, the simulation incorporates **Trust evaluation**.

**Working:**
Updates from clients with high trust/reputation are weighted heavily, while updates from malicious or penalised clients are diminished.

**Mathematics:**
Let $T_i$ be the trust score or normalized weight allocated to client $i$, where $\sum_i T_i = 1$ (or a scale factor). 
The server aggregates a global update $\Delta W_{global}$:
$$ \Delta W_{global} = \sum_{i=1}^{N} (T_i \cdot \Delta W_i) $$

*(If multiple metrics like data size + trust are used, $T_i$ is a function of both)*

---

## Step 7: Applying the Global Update
Finally, the server applies this aggregated delta directly to its global model.

**Working:**
The `apply_update(weights, update, scale=1.0)` function adds the synthesized update vector back into the global model state, successfully completing one communication round.

**Mathematics:**
$$ W_{global}^{(new)} = W_{global}^{(old)} + \Delta W_{global} $$

And the simulation loops back to **Step 2** for the next round!
