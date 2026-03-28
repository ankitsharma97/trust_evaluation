"""Attack and privacy utilities for federated client updates."""
import numpy as np


def flip_labels(y, classes, random_state=None):
    """Randomly remap each class label to a different class."""
    rng = np.random.default_rng(random_state)
    classes = np.array(sorted(classes))
    if len(classes) < 2:
        return y.copy()

    perm = classes.copy()
    while np.any(perm == classes):
        rng.shuffle(perm)

    mapping = {src: dst for src, dst in zip(classes, perm)}
    return np.array([mapping[val] for val in y])


def targeted_label_poison(y, source_class, target_class):
    """Change labels from source_class to target_class."""
    poisoned = y.copy()
    poisoned[poisoned == source_class] = target_class
    return poisoned


def scale_update(update, factor):
    """Scale model update vectors."""
    if update is None:
        return None
    scaled = {
        'coef_': update['coef_'] * factor,
        'intercept_': None,
    }
    if update.get('intercept_') is not None:
        scaled['intercept_'] = update['intercept_'] * factor
    return scaled


def add_dp_noise(update, noise_std, random_state=None):
    """Add Gaussian noise for local differential privacy."""
    if update is None or noise_std <= 0:
        return update

    rng = np.random.default_rng(random_state)
    noisy = {
        'coef_': update['coef_'] + rng.normal(0.0, noise_std, size=update['coef_'].shape),
        'intercept_': None,
    }
    if update.get('intercept_') is not None:
        noisy['intercept_'] = update['intercept_'] + rng.normal(
            0.0, noise_std, size=update['intercept_'].shape
        )
    return noisy
