"""Client training logic"""
from ml.model import get_model_weights, set_model_weights, init_model, compute_weight_update
import copy


class Client:
    """Represents a federated learning client"""
    
    def __init__(self, X_train, y_train, X_test, y_test, client_id=0):
        """
        Initialize client with local data.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            client_id: Client identifier
        """
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.client_id = client_id
    
    def train_and_get_update(self, global_model):
        """
        Train local model and return weight update.
        
        Args:
            global_model: Global model to start from
            
        Returns:
            Dictionary with weight update (difference)
        """
        # Get global weights
        global_weights = get_model_weights(global_model)
        
        # Create local copy of model
        local_model = copy.deepcopy(global_model)
        
        # Train on local data
        local_model.fit(self.X_train, self.y_train)
        
        # Get new weights
        new_weights = get_model_weights(local_model)
        
        # Compute update (difference)
        update = compute_weight_update(global_weights, new_weights)
        
        return update
    
    def evaluate(self, model):
        """Evaluate model on local test set"""
        return model.score(self.X_test, self.y_test)
