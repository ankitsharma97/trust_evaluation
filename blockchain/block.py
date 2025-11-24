"""Block class for blockchain"""
import hashlib
import json
import time


class Block:
    """Represents a single block in the blockchain"""
    
    def __init__(self, index, timestamp, data, previous_hash):
        """
        Initialize a block.
        
        Args:
            index: Block index
            timestamp: Block creation timestamp
            data: Block data (dict)
            previous_hash: Hash of previous block
        """
        self.index = index
        self.timestamp = timestamp
        self.data = data
        self.previous_hash = previous_hash
        self.hash = self.compute_hash()
    
    def compute_hash(self):
        """Compute SHA256 hash of the block"""
        block_string = json.dumps({
            'index': self.index,
            'timestamp': self.timestamp,
            'data': self.data,
            'previous_hash': self.previous_hash
        }, sort_keys=True).encode()
        return hashlib.sha256(block_string).hexdigest()
    
    def __repr__(self):
        return f"Block(index={self.index}, hash={self.hash[:16]}...)"
