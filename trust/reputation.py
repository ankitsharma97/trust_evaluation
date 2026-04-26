"""Reputation update logic with normalization and stability controls."""
import numpy as np


def _normalize_scores(scores):
    scores_array = np.array(scores, dtype=float)
    min_score = np.min(scores_array)
    max_score = np.max(scores_array)
    if max_score > min_score:
        return (scores_array - min_score) / (max_score - min_score)
    return np.ones_like(scores_array) * 0.5


def update_reputation(
    old_reputation,
    scores,
    alpha=0.8,
    beta=0.2,
    floor=0.01,
    decay=0.02,
    normalize=True,
):
    """Update reputation scores and keep them stable/normalized."""
    if len(old_reputation) != len(scores):
        raise ValueError('Reputation and scores must have same length')

    n = len(old_reputation)
    normalized_scores = _normalize_scores(scores)
    uniform = 1.0 / n if n > 0 else 0.0

    new_reputation = []
    diagnostics = []
    
    for i in range(n):
        alpha_term = alpha * old_reputation[i]
        beta_term = beta * normalized_scores[i]
        updated = alpha_term + beta_term
        # Decay drifts all reputations slightly toward uniform to avoid lock-in.
        decay_effect = decay * uniform - decay * updated
        updated = (1.0 - decay) * updated + decay * uniform
        updated = max(floor, min(1.0, float(updated)))
        new_reputation.append(updated)
        
        diagnostics.append({
            'normalized_score': float(normalized_scores[i]),
            'alpha_term': float(alpha_term),
            'beta_term': float(beta_term),
            'decay_effect': float(decay_effect)
        })

    if normalize:
        total = float(np.sum(new_reputation))
        if total > 0:
            new_reputation = [r / total for r in new_reputation]
            for i in range(n):
                diagnostics[i]['final_normalized_reputation'] = new_reputation[i]
        else:
            new_reputation = [uniform for _ in range(n)]
            for i in range(n):
                diagnostics[i]['final_normalized_reputation'] = uniform
    else:
        for i in range(n):
            diagnostics[i]['final_normalized_reputation'] = new_reputation[i]

    return new_reputation, diagnostics
