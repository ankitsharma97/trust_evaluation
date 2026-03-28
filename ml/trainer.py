"""Client training logic"""
from ml.attacks import add_dp_noise, flip_labels, scale_update, targeted_label_poison
from ml.model import compute_weight_update, get_model_weights
import copy
import numpy as np


class Client:
    """Represents a federated learning client"""

    def __init__(
        self,
        X_train,
        y_train,
        X_test,
        y_test,
        client_id=0,
        attack_type='none',
        scale_factor=5.0,
        poison_source_class=None,
        poison_target_class=None,
        auth_token=None,
        dp_noise_std=0.0,
    ):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.client_id = client_id
        self.attack_type = attack_type
        self.scale_factor = scale_factor
        self.poison_source_class = poison_source_class
        self.poison_target_class = poison_target_class
        self.auth_token = auth_token
        self.dp_noise_std = dp_noise_std

    def _get_training_labels(self, random_state=None):
        """Apply data poisoning attacks if configured."""
        if self.attack_type == 'label_flip':
            return flip_labels(self.y_train, np.unique(self.y_train), random_state=random_state)

        if self.attack_type == 'targeted_poison':
            if self.poison_source_class is None or self.poison_target_class is None:
                return self.y_train
            return targeted_label_poison(
                self.y_train,
                source_class=self.poison_source_class,
                target_class=self.poison_target_class,
            )

        return self.y_train

    def _attack_update(self, update):
        """Apply update-space attacks if configured."""
        if self.attack_type == 'scaled_poison':
            return scale_update(update, self.scale_factor)
        return update

    def train_and_get_update(self, global_model, expected_auth_token=None, random_state=None):
        """Train local model and return update with optional attacks/noise."""
        if expected_auth_token is not None and self.auth_token != expected_auth_token:
            raise PermissionError(f'Client {self.client_id} authentication failed')

        global_weights = get_model_weights(global_model)
        local_model = copy.deepcopy(global_model)

        local_y = self._get_training_labels(random_state=random_state)
        local_model.fit(self.X_train, local_y)

        new_weights = get_model_weights(local_model)
        update = compute_weight_update(global_weights, new_weights)

        update = self._attack_update(update)
        update = add_dp_noise(update, self.dp_noise_std, random_state=random_state)
        return update

    def evaluate(self, model):
        """Evaluate model on local test set"""
        return model.score(self.X_test, self.y_test)
