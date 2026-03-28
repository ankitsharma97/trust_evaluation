"""Blockchain class for reputation ledger with JSON/SQLite persistence."""
from blockchain.block import Block
import json
import sqlite3
import time


class Blockchain:
    """Blockchain for storing reputation history."""

    def __init__(self, signature_key='dev-secret'):
        self.signature_key = signature_key
        self.chain = []
        self.create_genesis_block()

    def create_genesis_block(self):
        genesis = Block(
            index=0,
            timestamp=time.time(),
            data={'round': 0, 'reputation': [], 'message': 'Genesis block'},
            previous_hash='0',
            signature_key=self.signature_key,
        )
        self.chain.append(genesis)

    def add_block(self, data):
        previous_block = self.chain[-1]
        new_block = Block(
            index=previous_block.index + 1,
            timestamp=time.time(),
            data=data,
            previous_hash=previous_block.hash,
            signature_key=self.signature_key,
        )
        self.chain.append(new_block)
        return new_block

    def get_latest_block(self):
        return self.chain[-1]

    def get_chain_length(self):
        return len(self.chain)

    def is_valid(self):
        for i in range(1, len(self.chain)):
            current = self.chain[i]
            previous = self.chain[i - 1]
            if current.hash != current.compute_hash():
                return False
            if current.previous_hash != previous.hash:
                return False
            if current.signature != current.compute_signature(self.signature_key):
                return False
        return True

    def to_dict(self):
        return [
            {
                'index': block.index,
                'timestamp': block.timestamp,
                'data': block.data,
                'previous_hash': block.previous_hash,
                'hash': block.hash,
                'signature': block.signature,
            }
            for block in self.chain
        ]

    def save_to_file(self, file_path):
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2)

    def save_to_sqlite(self, db_path):
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute(
            '''
            CREATE TABLE IF NOT EXISTS blocks (
                idx INTEGER PRIMARY KEY,
                timestamp REAL NOT NULL,
                data_json TEXT NOT NULL,
                previous_hash TEXT NOT NULL,
                hash TEXT NOT NULL,
                signature TEXT NOT NULL
            )
            '''
        )
        cur.execute('DELETE FROM blocks')

        rows = [
            (
                block.index,
                block.timestamp,
                json.dumps(block.data, sort_keys=True),
                block.previous_hash,
                block.hash,
                block.signature,
            )
            for block in self.chain
        ]
        cur.executemany(
            'INSERT INTO blocks (idx, timestamp, data_json, previous_hash, hash, signature) '
            'VALUES (?, ?, ?, ?, ?, ?)',
            rows,
        )
        conn.commit()
        conn.close()
