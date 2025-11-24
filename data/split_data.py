"""Split dataset among N clients for federated learning"""
import numpy as np
from sklearn.model_selection import train_test_split


def split_data(X, y, num_clients, test_size=0.2, random_state=42):
    """
    Split dataset into N client datasets.
    
    Args:
        X: Features
        y: Labels
        num_clients: Number of clients
        test_size: Test split ratio
        random_state: Random seed
        
    Returns:
        List of (X_train, y_train, X_test, y_test) tuples for each client
    """
    # First split into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Split training data among clients
    client_data = []
    indices = np.arange(len(X_train))
    np.random.seed(random_state)
    np.random.shuffle(indices)
    
    # Divide indices among clients
    chunk_size = len(indices) // num_clients
    for i in range(num_clients):
        start_idx = i * chunk_size
        end_idx = (i + 1) * chunk_size if i < num_clients - 1 else len(indices)
        client_indices = indices[start_idx:end_idx]
        
        X_client = X_train[client_indices]
        y_client = y_train[client_indices]
        
        client_data.append((X_client, y_client, X_test, y_test))
    
    return client_data
