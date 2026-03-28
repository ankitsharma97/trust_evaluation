"""Split dataset among N clients for federated learning."""
import numpy as np
from sklearn.model_selection import train_test_split


def split_data(X, y, num_clients, test_size=0.2, random_state=42):
    """IID split across clients."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    client_data = []
    indices = np.arange(len(X_train))
    rng = np.random.default_rng(random_state)
    rng.shuffle(indices)

    chunk_size = len(indices) // num_clients
    for i in range(num_clients):
        start_idx = i * chunk_size
        end_idx = (i + 1) * chunk_size if i < num_clients - 1 else len(indices)
        client_indices = indices[start_idx:end_idx]
        client_data.append((X_train[client_indices], y_train[client_indices], X_test, y_test))

    return client_data


def _class_skew_split(X_train, y_train, num_clients, random_state=42):
    """Class-imbalanced split that still exposes all classes to each client."""
    rng = np.random.default_rng(random_state)
    classes = np.unique(y_train)
    client_indices_list = [[] for _ in range(num_clients)]

    for cls in classes:
        cls_indices = np.where(y_train == cls)[0]
        rng.shuffle(cls_indices)
        n = len(cls_indices)

        base_counts = np.ones(num_clients, dtype=int)
        remaining = n - num_clients
        if remaining > 0:
            proportions = rng.dirichlet(alpha=np.ones(num_clients) * 0.3)
            extra = np.floor(proportions * remaining).astype(int)
            leftover = remaining - int(np.sum(extra))
            if leftover > 0:
                order = np.argsort(-proportions)
                extra[order[:leftover]] += 1
            counts = base_counts + extra
        else:
            counts = np.zeros(num_clients, dtype=int)
            counts[:n] = 1

        start = 0
        for client_id, count in enumerate(counts):
            end = start + count
            if count > 0:
                client_indices_list[client_id].extend(cls_indices[start:end].tolist())
            start = end

    return client_indices_list


def _dirichlet_split(X_train, y_train, num_clients, random_state=42, dirichlet_alpha=0.5):
    """Non-IID split using per-class Dirichlet proportions."""
    rng = np.random.default_rng(random_state)
    classes = np.unique(y_train)
    client_indices_list = [[] for _ in range(num_clients)]

    for cls in classes:
        cls_indices = np.where(y_train == cls)[0]
        rng.shuffle(cls_indices)
        proportions = rng.dirichlet([dirichlet_alpha] * num_clients)
        counts = np.floor(proportions * len(cls_indices)).astype(int)

        deficit = len(cls_indices) - int(np.sum(counts))
        if deficit > 0:
            order = np.argsort(-proportions)
            counts[order[:deficit]] += 1

        start = 0
        for client_id, count in enumerate(counts):
            end = start + count
            if count > 0:
                client_indices_list[client_id].extend(cls_indices[start:end].tolist())
            start = end

    # Ensure no empty client by moving a few examples if needed.
    for client_id, idxs in enumerate(client_indices_list):
        if idxs:
            continue
        donor = int(np.argmax([len(v) for v in client_indices_list]))
        moved = client_indices_list[donor][:1]
        client_indices_list[donor] = client_indices_list[donor][1:]
        client_indices_list[client_id].extend(moved)

    return client_indices_list


def split_data_with_strategy(
    X,
    y,
    num_clients,
    split_strategy='iid',
    test_size=0.2,
    random_state=42,
    dirichlet_alpha=0.5,
):
    """Split dataset using IID, class-skew, or Dirichlet non-IID strategy."""
    if split_strategy == 'iid':
        return split_data(X, y, num_clients, test_size=test_size, random_state=random_state)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if split_strategy == 'class_skew':
        client_indices_list = _class_skew_split(
            X_train, y_train, num_clients=num_clients, random_state=random_state
        )
    elif split_strategy == 'dirichlet':
        client_indices_list = _dirichlet_split(
            X_train,
            y_train,
            num_clients=num_clients,
            random_state=random_state,
            dirichlet_alpha=dirichlet_alpha,
        )
    else:
        raise ValueError(f'Unknown split strategy: {split_strategy}')

    rng = np.random.default_rng(random_state)
    client_data = []
    for client_indices in client_indices_list:
        client_indices = np.array(client_indices, dtype=int)
        rng.shuffle(client_indices)
        X_client = X_train[client_indices]
        y_client = y_train[client_indices]
        client_data.append((X_client, y_client, X_test, y_test))

    return client_data
