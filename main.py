"""Main entry point for federated learning with trust evaluation"""
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.datasets import load_iris, load_digits
from sklearn.metrics import accuracy_score

from utils.config import NUM_CLIENTS, NUM_ROUNDS, DATASET_NAME, RANDOM_STATE, ALPHA, BETA
from utils.logger import log, log_round, log_table
from data.split_data import split_data
from ml.model import init_model
from ml.trainer import Client
from ml.federated import run_federated_round
from ml.aggregator import weighted_aggregate
from trust.evaluator import compute_scores
from trust.reputation import update_reputation
from blockchain.chain import Blockchain


def load_dataset(dataset_name):
    """Load sklearn dataset"""
    if dataset_name == 'iris':
        dataset = load_iris()
    elif dataset_name == 'digits':
        dataset = load_digits()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return dataset.data, dataset.target


def evaluate_global_model(model, X_test, y_test):
    """Evaluate global model on test set"""
    return model.score(X_test, y_test)


def main():
    """Main simulation pipeline"""
    log("Starting Federated Learning with Trust Evaluation Simulation")
    log(f"Configuration: {NUM_CLIENTS} clients, {NUM_ROUNDS} rounds, dataset: {DATASET_NAME}")
    
    # Load dataset
    log("Loading dataset...")
    X, y = load_dataset(DATASET_NAME)
    log(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    
    # Split data among clients
    log("Splitting data among clients...")
    client_data = split_data(X, y, NUM_CLIENTS, random_state=RANDOM_STATE)
    log(f"Data split into {len(client_data)} client datasets")
    
    # Create clients
    clients = []
    for i, (X_train, y_train, X_test, y_test) in enumerate(client_data):
        client = Client(X_train, y_train, X_test, y_test, client_id=i)
        clients.append(client)
    
    # Get test data (use first client's test set)
    X_test, y_test = client_data[0][2], client_data[0][3]
    
    # Initialize global model
    log("Initializing global model...")
    global_model = init_model()
    # Fit once to initialize weights
    global_model.fit(X_test[:10], y_test[:10])
    
    # Initialize reputation (all clients start with equal reputation)
    reputation = [1.0 / NUM_CLIENTS] * NUM_CLIENTS
    
    # Initialize blockchain
    blockchain = Blockchain()
    
    # Storage for plotting
    round_accuracies = []
    round_reputations = []
    
    log("\n" + "="*60)
    log("Starting Federated Learning Rounds")
    log("="*60)
    
    # Federated learning rounds
    for round_num in range(1, NUM_ROUNDS + 1):
        log(f"\n--- Round {round_num}/{NUM_ROUNDS} ---")
        
        # Run federated round: collect updates from clients
        client_updates = run_federated_round(clients, global_model)
        log(f"Collected {len(client_updates)} client updates")
        
        # Evaluate trust scores
        trust_scores = compute_scores(client_updates, global_model, clients, (X_test, y_test))
        log(f"Trust scores: {[f'{s:.3f}' for s in trust_scores]}")
        
        # Update reputation
        reputation = update_reputation(reputation, trust_scores, alpha=ALPHA, beta=BETA)
        log(f"Reputation: {[f'{r:.3f}' for r in reputation]}")
        
        # Weighted aggregation
        global_model = weighted_aggregate(global_model, client_updates, reputation)
        
        # Evaluate global model
        accuracy = evaluate_global_model(global_model, X_test, y_test)
        log(f"Global model accuracy: {accuracy:.4f}")
        
        # Store for plotting
        round_accuracies.append(accuracy)
        round_reputations.append(reputation.copy())
        
        # Add block to blockchain
        block_data = {
            'round': round_num,
            'reputation': reputation,
            'accuracy': accuracy,
            'trust_scores': trust_scores
        }
        blockchain.add_block(block_data)
        
        # Print round summary
        log_round(round_num, accuracy, reputation)
    
    # Final summary
    log("\n" + "="*60)
    log("Simulation Complete")
    log("="*60)
    log(f"Final accuracy: {round_accuracies[-1]:.4f}")
    log(f"Blockchain length: {blockchain.get_chain_length()} blocks")
    log(f"Blockchain valid: {blockchain.is_valid()}")
    
    # Print reputation table
    log("\nFinal Reputation Table:")
    headers = ['Client'] + [f'Round {i+1}' for i in range(NUM_ROUNDS)]
    rows = []
    for client_id in range(NUM_CLIENTS):
        row = [f'Client {client_id}'] + [f'{round_reputations[r][client_id]:.3f}' 
                                         for r in range(NUM_ROUNDS)]
        rows.append(row)
    log_table(headers, rows)
    
    # Create plots directory
    os.makedirs('plots', exist_ok=True)
    
    # Plot accuracy over rounds
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, NUM_ROUNDS + 1), round_accuracies, marker='o', linewidth=2, markersize=8)
    plt.xlabel('Round', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Global Model Accuracy Over Federated Learning Rounds', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1])
    plt.tight_layout()
    plt.savefig('plots/accuracy.png', dpi=300, bbox_inches='tight')
    log("\nSaved accuracy plot to plots/accuracy.png")
    
    # Plot reputation over rounds
    plt.figure(figsize=(12, 6))
    for client_id in range(NUM_CLIENTS):
        client_reps = [round_reputations[r][client_id] for r in range(NUM_ROUNDS)]
        plt.plot(range(1, NUM_ROUNDS + 1), client_reps, 
                marker='o', linewidth=2, markersize=6, label=f'Client {client_id}')
    plt.xlabel('Round', fontsize=12)
    plt.ylabel('Reputation Score', fontsize=12)
    plt.title('Client Reputation Scores Over Federated Learning Rounds', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1])
    plt.tight_layout()
    plt.savefig('plots/reputation.png', dpi=300, bbox_inches='tight')
    log("Saved reputation plot to plots/reputation.png")
    
    log("\n" + "="*60)
    log("All outputs generated successfully!")
    log("="*60)


if __name__ == '__main__':
    main()
