# Trust Evaluation in Federated Learning — High-Level Description

This document explains **what** the project is, **why** it is structured as it is, and **how** the major pieces fit together at a conceptual level. It avoids implementation minutiae; see `low.md` for module-level detail.

---

## 1. Purpose and positioning

The project is a **research and teaching simulation** of federated learning (FL) where many clients train a shared classifier without centralizing raw data. On top of standard FL, it adds:

- **Trust assessment** — scoring how helpful each client’s update appears to be.
- **Reputation** — a running belief about each client’s reliability, updated every round.
- **Aggregation policy** — merging updates in ways that can depend on reputation or on robust statistics.
- **An append-only ledger** — a blockchain-style chain that records each round’s metrics and reputation for auditability.

The goal is not production deployment but a **transparent, runnable pipeline** for experimenting with trust-weighted FL, attacks, non-IID data, and simple accountability mechanisms.

---

## 2. Problem the system addresses

In real federated settings, not every participant is equally trustworthy: some may have noisy data, some may be malicious, and data may be **non-IID** across clients. Uniform averaging (FedAvg) treats every update equally, which can hurt accuracy or stability when some updates are harmful.

This project studies a **defense-in-depth story**:

1. **Measure** behavior (trust scores from observable signals).
2. **Remember** behavior over time (reputation).
3. **Act** at aggregation time (weight by reputation or use robust aggregators).
4. **Record** what happened (blocks linked by hashes and signed for tamper detection).

That narrative matches how many papers discuss trustworthy FL, even though this codebase uses a small model and toy datasets for clarity.

---

## 3. Actors and data flow (conceptual)

- **Server (simulated)** — Holds the global model, runs rounds, aggregates updates, evaluates trust, updates reputation, and appends ledger blocks. In code this logic lives mainly in `main.py`.
- **Clients** — Each holds a local training split. They receive the global model, train locally, and send back a **weight update** (not raw data).
- **Shared evaluation** — The simulation uses a common holdout set for global accuracy and for trust signals (see `low.md` for caveats).
- **Ledger** — Not a distributed network; it is a **single-process hash chain** with HMAC-style signatures, exported to JSON and SQLite for inspection.

---

## 4. End-to-end round (what happens each iteration)

At a high level, one **round** is:

1. **Participant selection** — Only a fraction of clients may be selected; optional async behavior can drop or delay updates.
2. **Local training** — Selected clients fit a logistic regression model on their local data starting from the global weights.
3. **Trust computation** — The server scores each slot (including absent updates) using multiple factors: whether the update improves test accuracy, alignment with the average update, consistency with the client’s own past scores, and simple norm-based anomaly flags.
4. **Reputation update** — Past reputation is blended with normalized trust scores, with decay toward a uniform prior and optional renormalization so reputations form a distribution.
5. **Aggregation** — The global model is updated using the chosen rule: reputation-weighted mean, plain mean, coordinate-wise median, trimmed mean, norm clipping + mean, Krum, or a simplified masked aggregation path when “secure aggregation” is enabled for compatible methods.
6. **Logging and ledger** — Round metrics go to CSV/JSONL; a new block is appended with hashes and signature; plots can summarize accuracy and reputation over time.

The **order** matters conceptually: trust is computed from the updates; reputation incorporates this round’s trust; aggregation uses the **updated** reputation for that round when using reputation-weighted methods.

---

## 5. Trust and reputation (conceptual)

**Trust** is a **per-round, per-client score** in \([0, 1]\) derived from:

- **Impact** — Does applying this client’s update improve or hurt a reference accuracy? (contribution signal.)
- **Agreement** — Is the update direction similar to the average of others? (mitigates isolated outliers.)
- **Stability** — Is this client’s behavior consistent with their own history?
- **Penalties** — High variance in past scores and extreme update norms can reduce trust.

**Reputation** is **smoother and longer-lived**: it mixes previous reputation with the latest trust, applies a small drift toward equal weighting (so no client is locked in forever), enforces floors, and can normalize to sum to one. The intent is to reward sustained good behavior without reacting chaotically to one noisy round.

---

## 6. Blockchain in this project (what it is and is not)

**What it is:** A **tamper-evident log**. Each block stores round metadata (accuracy, trust, reputation, participants, diagnostics). Blocks are chained via cryptographic hashes; each block is also **signed** with a keyed HMAC so that local edits break verification.

**What it is not:** A public blockchain with miners, consensus, or smart contracts. There is a single writer (the simulation). The value is **auditability and reproducibility** of recorded rounds, not decentralized consensus.

---

## 7. Experimental dimensions (what you can vary)

The system is designed to compare **scenarios**:

- **Data** — IID vs. class-skew vs. Dirichlet non-IID splits; Iris vs. Digits.
- **Aggregation** — Trust-based vs. robust statistics vs. Byzantine-oriented (Krum).
- **Threat model** — Label flips, targeted poisoning, scaled updates; optional bad authentication tokens.
- **Realism knobs** — Partial participation, stragglers, staleness decay, DP noise on updates.

These are exposed through `utils/config.py` and the `main.py` CLI so runs are reproducible and comparable.

---

## 8. Outputs and who they serve

- **Plots** (`plots/`) — Quick visual trends for accuracy and per-client reputation.
- **Structured logs** (`outputs/` by default) — Per-round JSONL, CSV matrices of trust and reputation, and a **summary JSON** with the full hyperparameter snapshot.
- **Ledger exports** — JSON for human reading; SQLite for simple querying.

Together they support **papers, slides, and lab reports** that need both figures and tables traceable to a single command line.

---

## 9. Limitations (honest scope)

- **Model** — Logistic regression on small sklearn datasets; not a substitute for deep FL benchmarks.
- **Evaluation** — The global model is initialized with a fit that touches the shared test set in `main.py`; trust also uses that set. Results illustrate **mechanisms**, not clean generalization claims without changing that protocol.
- **Security** — “Secure aggregation” in code is a **masking teaching stub**, not cryptographic secure multiparty computation.

Understanding these boundaries keeps expectations aligned with a **simulation platform**, not a deployed FL product.

---

## 10. Summary

At a high level, this project is a **modular federated-learning simulator** that ties together **multi-signal trust**, **EMA reputation with decay**, **flexible aggregation**, **attack and async options**, and a **hash-linked signed ledger**. It is meant for **experimentation and exposition** on how reputation and robust aggregation can interact in FL, with clear extension points documented in `low.md`.
