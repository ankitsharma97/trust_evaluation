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
        solver='lbfgs'
    )


def get_model_weights(model):
    """Extract model weights as numpy array"""
    if hasattr(model, 'coef_') and model.coef_ is not None:
        return {
            'coef_': model.coef_.copy(),
            'intercept_': model.intercept_.copy() if hasattr(model, 'intercept_') else None,
            'classes_': model.classes_.copy() if hasattr(model, 'classes_') else None
        }
    return None


def set_model_weights(model, weights):
    """Set model weights from dictionary"""
    if weights is not None:
        if 'coef_' in weights:
            model.coef_ = weights['coef_'].copy()
        if 'intercept_' in weights and weights['intercept_'] is not None:
            model.intercept_ = weights['intercept_'].copy()
        if 'classes_' in weights and weights['classes_'] is not None:
            model.classes_ = weights['classes_'].copy()
    return model


def compute_weight_update(old_weights, new_weights):
    """Compute weight difference (update)"""
    if old_weights is None or new_weights is None:
        return None
    
    old_classes = old_weights.get('classes_')
    new_classes = new_weights.get('classes_')

    aligned_new_coef = new_weights['coef_']
    aligned_new_intercept = new_weights['intercept_']

    # Align local class dimensions to global classes if they differ.
    if old_classes is not None and new_classes is not None and not np.array_equal(old_classes, new_classes):
        aligned_new_coef = np.zeros_like(old_weights['coef_'])
        aligned_new_intercept = np.zeros_like(old_weights['intercept_']) if old_weights['intercept_'] is not None else None
        class_to_old_index = {cls: idx for idx, cls in enumerate(old_classes)}
        class_to_new_index = {cls: idx for idx, cls in enumerate(new_classes)}

        for cls, old_idx in class_to_old_index.items():
            if cls in class_to_new_index:
                new_idx = class_to_new_index[cls]
                aligned_new_coef[old_idx] = new_weights['coef_'][new_idx]
                if aligned_new_intercept is not None and new_weights['intercept_'] is not None:
                    aligned_new_intercept[old_idx] = new_weights['intercept_'][new_idx]

    update = {
        'coef_': aligned_new_coef - old_weights['coef_'],
        'intercept_': None
    }

    if old_weights['intercept_'] is not None and aligned_new_intercept is not None:
        update['intercept_'] = aligned_new_intercept - old_weights['intercept_']
    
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
