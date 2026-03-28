"""Block class for blockchain."""
import hashlib
import hmac
import json


class Block:
    """Represents a single block in the blockchain."""

    def __init__(self, index, timestamp, data, previous_hash, signature_key=''):
        self.index = index
        self.timestamp = timestamp
        self.data = data
        self.previous_hash = previous_hash
        self.hash = self.compute_hash()
        self.signature = self.compute_signature(signature_key)

    def _payload(self):
        return {
            'index': self.index,
            'timestamp': self.timestamp,
            'data': self.data,
            'previous_hash': self.previous_hash,
        }

    def compute_hash(self):
        """Compute SHA256 hash of block payload."""
        block_string = json.dumps(self._payload(), sort_keys=True).encode()
        return hashlib.sha256(block_string).hexdigest()

    def compute_signature(self, signature_key):
        """Compute HMAC signature for tamper-evident auditability."""
        key = (signature_key or '').encode('utf-8')
        msg = json.dumps(self._payload(), sort_keys=True).encode('utf-8')
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def __repr__(self):
        return f'Block(index={self.index}, hash={self.hash[:16]}...)'
