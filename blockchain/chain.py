"""Blockchain class for reputation ledger"""
from blockchain.block import Block
import time


class Blockchain:
    """Blockchain for storing reputation history"""
    
    def __init__(self):
        """Initialize blockchain with genesis block"""
        self.chain = []
        self.create_genesis_block()
    
    def create_genesis_block(self):
        """Create the first block in the chain"""
        genesis = Block(
            index=0,
            timestamp=time.time(),
            data={'round': 0, 'reputation': [], 'message': 'Genesis block'},
            previous_hash='0'
        )
        self.chain.append(genesis)
    
    def add_block(self, data):
        """
        Add a new block to the chain.
        
        Args:
            data: Dictionary containing block data (should include 'round' and 'reputation')
            
        Returns:
            The newly created block
        """
        previous_block = self.chain[-1]
        new_block = Block(
            index=previous_block.index + 1,
            timestamp=time.time(),
            data=data,
            previous_hash=previous_block.hash
        )
        self.chain.append(new_block)
        return new_block
    
    def get_latest_block(self):
        """Get the most recent block"""
        return self.chain[-1]
    
    def get_chain_length(self):
        """Get the length of the chain"""
        return len(self.chain)
    
    def is_valid(self):
        """Validate the blockchain integrity"""
        for i in range(1, len(self.chain)):
            current = self.chain[i]
            previous = self.chain[i - 1]
            
            # Check if current block's hash is valid
            if current.hash != current.compute_hash():
                return False
            
            # Check if previous hash matches
            if current.previous_hash != previous.hash:
                return False
        
        return True
