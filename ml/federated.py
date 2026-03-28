"""Federated learning round simulation with partial participation and stragglers."""
import numpy as np


def _apply_staleness_decay(update, staleness):
    """Down-weight stale updates to simulate asynchronous delivery."""
    if update is None or staleness <= 0:
        return update
    decay = 1.0 / (1.0 + staleness)
    decayed = {
        'coef_': update['coef_'] * decay,
        'intercept_': None,
    }
    if update.get('intercept_') is not None:
        decayed['intercept_'] = update['intercept_'] * decay
    return decayed


def run_federated_round(
    clients,
    global_model,
    client_fraction=1.0,
    random_state=None,
    round_num=0,
    async_mode=False,
    straggler_prob=0.0,
    max_staleness=0,
    dropout_prob=0.0,
    require_auth=False,
    server_auth_token=None,
):
    """Run one federated learning round and return updates + metadata."""
    n_clients = len(clients)
    if n_clients == 0:
        return [], [], {'dropped_clients': [], 'staleness': {}, 'authenticated': []}

    fraction = min(max(client_fraction, 0.0), 1.0)
    num_selected = max(1, int(round(fraction * n_clients)))

    rng = np.random.default_rng(random_state)
    selected_indices = sorted(rng.choice(n_clients, size=num_selected, replace=False).tolist())

    updates = [None] * n_clients
    dropped_clients = []
    staleness = {}
    authenticated = []

    for idx in selected_indices:
        if async_mode and rng.random() < dropout_prob:
            dropped_clients.append(idx)
            continue

        expected_token = server_auth_token if require_auth else None
        try:
            update = clients[idx].train_and_get_update(
                global_model,
                expected_auth_token=expected_token,
                random_state=(random_state or 0) + round_num + idx,
            )
            authenticated.append(idx)
        except PermissionError:
            dropped_clients.append(idx)
            continue

        if async_mode and max_staleness > 0 and rng.random() < straggler_prob:
            stale = int(rng.integers(1, max_staleness + 1))
            staleness[idx] = stale
            update = _apply_staleness_decay(update, stale)

        updates[idx] = update

    metadata = {
        'dropped_clients': dropped_clients,
        'staleness': staleness,
        'authenticated': authenticated,
    }
    return updates, selected_indices, metadata
