"""Configuration parameters."""
NUM_CLIENTS = 5
NUM_ROUNDS = 10
DATASET_NAME = 'digits'  # Options: 'iris' or 'digits'
RANDOM_STATE = 42

# Reputation updates
ALPHA = 0.8
BETA = 0.2
REPUTATION_FLOOR = 0.01
REPUTATION_DECAY = 0.02

# Data and aggregation
SPLIT_STRATEGY = 'class_skew'  # Options: 'iid', 'class_skew', 'dirichlet'
DIRICHLET_ALPHA = 0.5
AGGREGATION_METHOD = 'reputation'  # reputation, uniform, median, trimmed_mean, clipping, krum
TRIM_RATIO = 0.2
CLIP_NORM = 1.0
KRUM_MALICIOUS_COUNT = 1

# FL scheduling
CLIENT_FRACTION = 0.6
ASYNC_MODE = True
STRAGGLER_PROB = 0.3
MAX_STALENESS = 2
DROPOUT_PROB = 0.1

# Security/privacy
ENABLE_AUTH = False
SERVER_AUTH_TOKEN = 'trusted-server-token'
DP_NOISE_STD = 0.0
BLOCKCHAIN_SIGNATURE_KEY = 'local-demo-sign-key'

# Attack simulation
ATTACK_TYPE = 'none'  # none, label_flip, scaled_poison, targeted_poison
ATTACK_CLIENT_IDS = []
SCALE_FACTOR = 5.0
POISON_SOURCE_CLASS = 1
POISON_TARGET_CLASS = 7

OUTPUT_DIR = 'outputs'
