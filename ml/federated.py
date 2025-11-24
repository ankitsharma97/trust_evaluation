"""Federated learning round simulation"""
from ml.model import set_model_weights, get_model_weights, apply_update


def run_federated_round(clients, global_model):
    """
    Run one federated learning round.
    
    Args:
        clients: List of Client objects
        global_model: Current global model
        
    Returns:
        List of weight updates from each client
    """
    updates = []
    for client in clients:
        update = client.train_and_get_update(global_model)
        updates.append(update)
    
    return updates
