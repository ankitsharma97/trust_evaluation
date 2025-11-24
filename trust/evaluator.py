"""Trust evaluation module"""
from ml.model import get_model_weights, set_model_weights, apply_update
import numpy as np
import copy


def compute_scores(client_updates, global_model, clients, test_data):
    """
    Compute trust scores for each client update.
    
    Scores are based on:
    1. Contribution score: Does accuracy improve when only this update is applied?
    2. Deviation score: How much does the update deviate from others?
    
    Args:
        client_updates: List of weight updates from clients
        global_model: Current global model
        clients: List of Client objects
        test_data: (X_test, y_test) tuple for evaluation
        
    Returns:
        List of trust scores for each client
    """
    X_test, y_test = test_data
    scores = []
    
    if not client_updates:
        return scores
    
    # Get baseline accuracy
    baseline_accuracy = global_model.score(X_test, y_test)
    
    # Compute contribution scores
    contribution_scores = []
    for i, update in enumerate(client_updates):
        if update is None:
            contribution_scores.append(0.0)
            continue
        
        # Apply only this update
        test_model = copy.deepcopy(global_model)
        global_weights = get_model_weights(global_model)
        new_weights = apply_update(global_weights, update, scale=1.0)
        test_model = set_model_weights(test_model, new_weights)
        
        # Evaluate accuracy
        test_accuracy = test_model.score(X_test, y_test)
        contribution = test_accuracy - baseline_accuracy
        contribution_scores.append(contribution)
    
    # Compute deviation scores (cosine similarity with average update)
    deviation_scores = []
    if len(client_updates) > 1:
        # Compute average update direction
        avg_update = None
        valid_updates = [u for u in client_updates if u is not None]
        
        if valid_updates:
            for update in valid_updates:
                if avg_update is None:
                    avg_update = {
                        'coef_': update['coef_'].copy(),
                        'intercept_': update['intercept_'].copy() if update['intercept_'] is not None else None
                    }
                else:
                    avg_update['coef_'] += update['coef_']
                    if update['intercept_'] is not None and avg_update['intercept_'] is not None:
                        avg_update['intercept_'] += update['intercept_']
            
            # Normalize average
            n = len(valid_updates)
            avg_update['coef_'] /= n
            if avg_update['intercept_'] is not None:
                avg_update['intercept_'] /= n
            
            # Compute cosine similarity for each update
            for update in client_updates:
                if update is None:
                    deviation_scores.append(0.0)
                    continue
                
                # Flatten and compute cosine similarity
                update_vec = update['coef_'].flatten()
                avg_vec = avg_update['coef_'].flatten()
                
                dot_product = np.dot(update_vec, avg_vec)
                norm_update = np.linalg.norm(update_vec)
                norm_avg = np.linalg.norm(avg_vec)
                
                if norm_update > 0 and norm_avg > 0:
                    cosine_sim = dot_product / (norm_update * norm_avg)
                    deviation_scores.append(cosine_sim)
                else:
                    deviation_scores.append(0.0)
        else:
            deviation_scores = [0.0] * len(client_updates)
    else:
        deviation_scores = [1.0] * len(client_updates)
    
    # Combine contribution and deviation scores
    # Normalize contribution scores to [0, 1]
    if contribution_scores:
        min_contrib = min(contribution_scores)
        max_contrib = max(contribution_scores)
        if max_contrib > min_contrib:
            normalized_contrib = [(c - min_contrib) / (max_contrib - min_contrib) 
                                for c in contribution_scores]
        else:
            normalized_contrib = [0.5] * len(contribution_scores)
    else:
        normalized_contrib = [0.5] * len(client_updates)
    
    # Final score: weighted combination
    # Higher contribution and higher alignment (deviation) = better score
    for i in range(len(client_updates)):
        # Contribution weight: 0.6, Deviation weight: 0.4
        final_score = 0.6 * normalized_contrib[i] + 0.4 * deviation_scores[i]
        scores.append(final_score)
    
    return scores
