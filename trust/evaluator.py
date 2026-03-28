"""Trust evaluation module with historical consistency and anomaly penalties."""
from ml.model import apply_update, get_model_weights, set_model_weights
import copy
import numpy as np


def _normalize(values):
    arr = np.array(values, dtype=float)
    if arr.size == 0:
        return []
    vmin = np.min(arr)
    vmax = np.max(arr)
    if vmax > vmin:
        return ((arr - vmin) / (vmax - vmin)).tolist()
    return [0.5] * len(arr)


def _cosine(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_scores(
    client_updates,
    global_model,
    clients,
    test_data,
    history_scores=None,
    anomaly_z_threshold=2.5,
):
    """Compute trust scores and diagnostics for client updates."""
    del clients
    X_test, y_test = test_data
    n = len(client_updates)
    if n == 0:
        return [], {}

    history_scores = history_scores or {}

    baseline_accuracy = global_model.score(X_test, y_test)
    contribution_scores = []
    deviation_scores = []
    update_norms = []

    valid_updates = [u for u in client_updates if u is not None]
    avg_update_vec = None
    if valid_updates:
        avg_coef = np.mean([u['coef_'] for u in valid_updates], axis=0)
        avg_update_vec = avg_coef.reshape(-1)

    for idx, update in enumerate(client_updates):
        if update is None:
            contribution_scores.append(0.0)
            deviation_scores.append(0.0)
            update_norms.append(0.0)
            continue

        # Contribution score
        test_model = copy.deepcopy(global_model)
        new_weights = apply_update(get_model_weights(global_model), update, scale=1.0)
        test_model = set_model_weights(test_model, new_weights)
        test_accuracy = test_model.score(X_test, y_test)
        contribution_scores.append(float(test_accuracy - baseline_accuracy))

        # Deviation/alignment score
        vec = update['coef_'].reshape(-1)
        update_norms.append(float(np.linalg.norm(vec)))
        deviation_scores.append(_cosine(vec, avg_update_vec) if avg_update_vec is not None else 0.0)

    normalized_contrib = _normalize(contribution_scores)

    # Historical consistency: closer to own history mean gets higher score.
    consistency_scores = []
    for idx in range(n):
        past = history_scores.get(idx, [])
        if not past:
            consistency_scores.append(0.5)
            continue
        mean_past = float(np.mean(past))
        current = normalized_contrib[idx]
        consistency_scores.append(max(0.0, 1.0 - abs(current - mean_past)))

    # Variance penalty from history
    variance_penalties = []
    for idx in range(n):
        past = history_scores.get(idx, [])
        if len(past) < 2:
            variance_penalties.append(0.0)
            continue
        variance_penalties.append(min(1.0, float(np.var(past))))

    # Anomaly detection by z-score of update norms
    norm_arr = np.array(update_norms, dtype=float)
    norm_mean = float(np.mean(norm_arr))
    norm_std = float(np.std(norm_arr))
    anomaly_penalties = []
    for norm in norm_arr:
        if norm_std == 0:
            anomaly_penalties.append(0.0)
            continue
        z = abs((norm - norm_mean) / norm_std)
        anomaly_penalties.append(1.0 if z > anomaly_z_threshold else 0.0)

    final_scores = []
    for i in range(n):
        score = (
            0.45 * normalized_contrib[i]
            + 0.25 * deviation_scores[i]
            + 0.20 * consistency_scores[i]
            - 0.05 * variance_penalties[i]
            - 0.05 * anomaly_penalties[i]
        )
        final_scores.append(float(max(0.0, min(1.0, score))))

    diagnostics = {
        'baseline_accuracy': baseline_accuracy,
        'contribution_scores': contribution_scores,
        'deviation_scores': deviation_scores,
        'consistency_scores': consistency_scores,
        'variance_penalties': variance_penalties,
        'anomaly_penalties': anomaly_penalties,
    }
    return final_scores, diagnostics
