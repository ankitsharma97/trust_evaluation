"""Weighted aggregation using reputation scores"""
from ml.model import get_model_weights, set_model_weights, apply_update
import numpy as np


def weighted_aggregate(global_model, updates, reputation_scores):
    """
    Perform weighted aggregation of client updates based on reputation.
    
    Args:
        global_model: Current global model
        updates: List of weight updates from clients
        reputation_scores: List of reputation scores for each client
        
    Returns:
        Updated global model
    """
    if not updates or not reputation_scores:
        return global_model
    
    # Normalize reputation scores to sum to 1
    rep_array = np.array(reputation_scores)
    rep_array = np.maximum(rep_array, 0)  # Ensure non-negative
    rep_sum = np.sum(rep_array)
    
    if rep_sum == 0:
        # If all reputations are zero, use uniform weights
        weights = np.ones(len(reputation_scores)) / len(reputation_scores)
    else:
        weights = rep_array / rep_sum
    
    # Get current global weights
    global_weights = get_model_weights(global_model)
    
    # Initialize aggregated update
    aggregated_update = None
    
    # Weighted sum of updates
    for i, update in enumerate(updates):
        if update is None:
            continue
        
        weight = weights[i]
        
        if aggregated_update is None:
            # Initialize with first update
            aggregated_update = {
                'coef_': weight * update['coef_'],
                'intercept_': None
            }
            if update['intercept_'] is not None:
                aggregated_update['intercept_'] = weight * update['intercept_']
        else:
            # Add weighted update
            aggregated_update['coef_'] += weight * update['coef_']
            if update['intercept_'] is not None and aggregated_update['intercept_'] is not None:
                aggregated_update['intercept_'] += weight * update['intercept_']
    
    # Apply aggregated update to global model
    if aggregated_update is not None:
        new_weights = apply_update(global_weights, aggregated_update, scale=1.0)
        global_model = set_model_weights(global_model, new_weights)
    
    return global_model
