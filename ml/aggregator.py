"""Aggregation algorithms for federated learning."""
from ml.model import apply_update, get_model_weights, set_model_weights
import numpy as np


def _valid_indexed_updates(updates):
    return [(idx, update) for idx, update in enumerate(updates) if update is not None]


def _flatten_update(update):
    if update is None:
        return None
    parts = [update['coef_'].reshape(-1)]
    if update.get('intercept_') is not None:
        parts.append(update['intercept_'].reshape(-1))
    return np.concatenate(parts)


def _clip_update(update, max_norm):
    if update is None or max_norm <= 0:
        return update
    vec = _flatten_update(update)
    norm = np.linalg.norm(vec)
    if norm <= max_norm or norm == 0:
        return update
    scale = max_norm / norm
    clipped = {'coef_': update['coef_'] * scale, 'intercept_': None}
    if update.get('intercept_') is not None:
        clipped['intercept_'] = update['intercept_'] * scale
    return clipped


def _add_updates(a, b, scale=1.0):
    merged = {'coef_': a['coef_'] + scale * b['coef_'], 'intercept_': None}
    if a.get('intercept_') is not None and b.get('intercept_') is not None:
        merged['intercept_'] = a['intercept_'] + scale * b['intercept_']
    return merged


def _random_mask_like(update, rng):
    mask = {'coef_': rng.normal(0.0, 1.0, size=update['coef_'].shape), 'intercept_': None}
    if update.get('intercept_') is not None:
        mask['intercept_'] = rng.normal(0.0, 1.0, size=update['intercept_'].shape)
    return mask


def _aggregate_mean(valid_updates, weights=None):
    if not valid_updates:
        return None

    n = len(valid_updates)
    if weights is None:
        weights = np.ones(n, dtype=float) / n
    else:
        weights = np.array(weights, dtype=float)
        s = np.sum(weights)
        weights = (weights / s) if s > 0 else np.ones(n, dtype=float) / n

    agg = None
    for w, (_, update) in zip(weights, valid_updates):
        if agg is None:
            agg = {
                'coef_': w * update['coef_'],
                'intercept_': w * update['intercept_'] if update.get('intercept_') is not None else None,
            }
        else:
            agg['coef_'] += w * update['coef_']
            if agg['intercept_'] is not None and update.get('intercept_') is not None:
                agg['intercept_'] += w * update['intercept_']
    return agg


def weighted_aggregate(global_model, updates, reputation_scores):
    """Weighted mean aggregation using reputation scores."""
    if not updates or not reputation_scores:
        return global_model

    valid = _valid_indexed_updates(updates)
    if not valid:
        return global_model

    rep = np.maximum(np.array(reputation_scores, dtype=float), 0.0)
    weights = np.array([rep[idx] for idx, _ in valid], dtype=float)
    agg_update = _aggregate_mean(valid, weights=weights)

    if agg_update is None:
        return global_model
    new_weights = apply_update(get_model_weights(global_model), agg_update, scale=1.0)
    return set_model_weights(global_model, new_weights)


def uniform_aggregate(global_model, updates):
    """Uniform (FedAvg) aggregation."""
    valid = _valid_indexed_updates(updates)
    agg_update = _aggregate_mean(valid)
    if agg_update is None:
        return global_model
    new_weights = apply_update(get_model_weights(global_model), agg_update, scale=1.0)
    return set_model_weights(global_model, new_weights)


def median_aggregate(global_model, updates):
    """Coordinate-wise median aggregation."""
    valid = _valid_indexed_updates(updates)
    if not valid:
        return global_model

    coef_stack = np.stack([u['coef_'] for _, u in valid], axis=0)
    med_coef = np.median(coef_stack, axis=0)

    med_intercept = None
    if valid[0][1].get('intercept_') is not None:
        intercept_stack = np.stack([u['intercept_'] for _, u in valid], axis=0)
        med_intercept = np.median(intercept_stack, axis=0)

    agg_update = {'coef_': med_coef, 'intercept_': med_intercept}
    new_weights = apply_update(get_model_weights(global_model), agg_update, scale=1.0)
    return set_model_weights(global_model, new_weights)


def trimmed_mean_aggregate(global_model, updates, trim_ratio=0.2):
    """Coordinate-wise trimmed mean aggregation."""
    valid = _valid_indexed_updates(updates)
    if not valid:
        return global_model

    coef_stack = np.stack([u['coef_'] for _, u in valid], axis=0)
    n = coef_stack.shape[0]
    k = int(np.floor(trim_ratio * n))

    sorted_coef = np.sort(coef_stack, axis=0)
    if 2 * k >= n:
        trimmed_coef = sorted_coef
    else:
        trimmed_coef = sorted_coef[k:n - k]
    mean_coef = np.mean(trimmed_coef, axis=0)

    mean_intercept = None
    if valid[0][1].get('intercept_') is not None:
        intercept_stack = np.stack([u['intercept_'] for _, u in valid], axis=0)
        sorted_intercept = np.sort(intercept_stack, axis=0)
        if 2 * k >= n:
            trimmed_intercept = sorted_intercept
        else:
            trimmed_intercept = sorted_intercept[k:n - k]
        mean_intercept = np.mean(trimmed_intercept, axis=0)

    agg_update = {'coef_': mean_coef, 'intercept_': mean_intercept}
    new_weights = apply_update(get_model_weights(global_model), agg_update, scale=1.0)
    return set_model_weights(global_model, new_weights)


def clipped_mean_aggregate(global_model, updates, clip_norm=1.0):
    """Norm clipping followed by mean aggregation."""
    clipped = [None if u is None else _clip_update(u, clip_norm) for u in updates]
    return uniform_aggregate(global_model, clipped)


def krum_aggregate(global_model, updates, malicious_count=1):
    """Krum robust aggregation (selects one candidate update)."""
    valid = _valid_indexed_updates(updates)
    n = len(valid)
    if n == 0:
        return global_model
    if n <= (2 * malicious_count + 2):
        return uniform_aggregate(global_model, updates)

    vectors = [(_idx, _flatten_update(update), update) for _idx, update in valid]
    scores = []
    neighbors = n - malicious_count - 2

    for i in range(n):
        dists = []
        vi = vectors[i][1]
        for j in range(n):
            if i == j:
                continue
            vj = vectors[j][1]
            dists.append(np.linalg.norm(vi - vj) ** 2)
        dists = sorted(dists)
        score = float(np.sum(dists[:neighbors]))
        scores.append((score, vectors[i][2]))

    _, selected_update = min(scores, key=lambda x: x[0])
    new_weights = apply_update(
        get_model_weights(global_model),
        {'coef_': selected_update['coef_'], 'intercept_': selected_update.get('intercept_')},
        scale=1.0,
    )
    return set_model_weights(global_model, new_weights)


def aggregate(
    global_model,
    updates,
    reputation_scores,
    method='reputation',
    trim_ratio=0.2,
    clip_norm=1.0,
    malicious_count=1,
    secure_aggregation=False,
    secure_seed=None,
):
    """Dispatch aggregation by configured method."""
    if secure_aggregation and method in {'reputation', 'uniform'}:
        valid = _valid_indexed_updates(updates)
        if not valid:
            return global_model

        if method == 'reputation':
            rep = np.maximum(np.array(reputation_scores, dtype=float), 0.0)
            weights = np.array([rep[idx] for idx, _ in valid], dtype=float)
        else:
            weights = np.ones(len(valid), dtype=float) / len(valid)

        rng = np.random.default_rng(secure_seed)
        masked_valid = []
        mask_valid = []
        for idx, update in valid:
            mask = _random_mask_like(update, rng)
            masked_update = _add_updates(update, mask, scale=1.0)
            masked_valid.append((idx, masked_update))
            mask_valid.append((idx, mask))

        agg_masked = _aggregate_mean(masked_valid, weights=weights)
        agg_mask = _aggregate_mean(mask_valid, weights=weights)
        agg_update = _add_updates(agg_masked, agg_mask, scale=-1.0)
        new_weights = apply_update(get_model_weights(global_model), agg_update, scale=1.0)
        return set_model_weights(global_model, new_weights)

    if method == 'reputation':
        return weighted_aggregate(global_model, updates, reputation_scores)
    if method == 'uniform':
        return uniform_aggregate(global_model, updates)
    if method == 'median':
        return median_aggregate(global_model, updates)
    if method == 'trimmed_mean':
        return trimmed_mean_aggregate(global_model, updates, trim_ratio=trim_ratio)
    if method == 'clipping':
        return clipped_mean_aggregate(global_model, updates, clip_norm=clip_norm)
    if method == 'krum':
        return krum_aggregate(global_model, updates, malicious_count=malicious_count)
    raise ValueError(f'Unknown aggregation method: {method}')
