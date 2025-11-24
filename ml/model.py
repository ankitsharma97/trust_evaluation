"""Initialize ML model"""
from sklearn.linear_model import LogisticRegression
import numpy as np


def init_model(n_features=None, n_classes=None):
    """
    Initialize sklearn Logistic Regression model.
    
    Args:
        n_features: Number of features (optional)
        n_classes: Number of classes (optional)
        
    Returns:
        sklearn LogisticRegression model
    """
    return LogisticRegression(
        max_iter=200,
        random_state=42,
        solver='lbfgs',
        multi_class='auto'
    )


def get_model_weights(model):
    """Extract model weights as numpy array"""
    if hasattr(model, 'coef_') and model.coef_ is not None:
        return {
            'coef_': model.coef_.copy(),
            'intercept_': model.intercept_.copy() if hasattr(model, 'intercept_') else None
        }
    return None


def set_model_weights(model, weights):
    """Set model weights from dictionary"""
    if weights is not None:
        if 'coef_' in weights:
            model.coef_ = weights['coef_'].copy()
        if 'intercept_' in weights and weights['intercept_'] is not None:
            model.intercept_ = weights['intercept_'].copy()
    return model


def compute_weight_update(old_weights, new_weights):
    """Compute weight difference (update)"""
    if old_weights is None or new_weights is None:
        return None
    
    update = {
        'coef_': new_weights['coef_'] - old_weights['coef_'],
        'intercept_': None
    }
    
    if old_weights['intercept_'] is not None and new_weights['intercept_'] is not None:
        update['intercept_'] = new_weights['intercept_'] - old_weights['intercept_']
    
    return update


def apply_update(weights, update, scale=1.0):
    """Apply update to weights with scaling"""
    if weights is None or update is None:
        return weights
    
    new_weights = {
        'coef_': weights['coef_'] + scale * update['coef_'],
        'intercept_': None
    }
    
    if weights['intercept_'] is not None and update['intercept_'] is not None:
        new_weights['intercept_'] = weights['intercept_'] + scale * update['intercept_']
    
    return new_weights
