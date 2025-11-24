"""Reputation update logic"""
import numpy as np


def update_reputation(old_reputation, scores, alpha=0.8, beta=0.2):
    """
    Update reputation scores based on trust evaluation scores.
    
    Formula: new_rep[i] = α * old_rep[i] + β * score[i]
    
    Args:
        old_reputation: List of current reputation scores
        scores: List of trust evaluation scores
        alpha: Weight for old reputation (default 0.8)
        beta: Weight for new score (default 0.2)
        
    Returns:
        List of updated reputation scores
    """
    if len(old_reputation) != len(scores):
        raise ValueError("Reputation and scores must have same length")
    
    # Normalize scores to [0, 1] if needed
    scores_array = np.array(scores)
    min_score = np.min(scores_array)
    max_score = np.max(scores_array)
    
    if max_score > min_score:
        normalized_scores = (scores_array - min_score) / (max_score - min_score)
    else:
        normalized_scores = np.ones_like(scores_array) * 0.5
    
    # Update reputation
    new_reputation = []
    for i in range(len(old_reputation)):
        new_rep = alpha * old_reputation[i] + beta * normalized_scores[i]
        # Ensure reputation stays in [0, 1]
        new_rep = max(0.0, min(1.0, new_rep))
        new_reputation.append(new_rep)
    
    return new_reputation
