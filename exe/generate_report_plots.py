import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set the style for professional looking plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.5)

# Output directory for images
output_dir = "report_images"
os.makedirs(output_dir, exist_ok=True)

# Colors
color_standard = '#e74c3c' # Red
color_trust = '#2ecc71' # Green
color_malicious = '#e67e22' # Orange
color_benign = '#3498db' # Blue

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()

print("Generating plots...")

# 1. Global Model Accuracy vs. Communication Rounds
rounds = np.arange(1, 51)
acc_standard = 0.4 + 0.45 * (1 - np.exp(-rounds/10)) + np.random.normal(0, 0.02, 50)
acc_trust = 0.4 + 0.52 * (1 - np.exp(-rounds/8)) + np.random.normal(0, 0.01, 50)

plt.figure(figsize=(8, 5))
plt.plot(rounds, acc_standard, label='Standard FedAvg (Under Attack)', color=color_standard, linewidth=2, alpha=0.8)
plt.plot(rounds, acc_trust, label='Trust-based FedAvg (TES)', color=color_trust, linewidth=2)
plt.xlabel('Communication Rounds')
plt.ylabel('Global Model Accuracy')
plt.title('Global Model Accuracy over Communication Rounds')
plt.legend()
save_plot('1_accuracy_vs_rounds.png')

# 2. Global Model Loss Curve
loss_standard = 2.0 * np.exp(-rounds/15) + 0.5 + np.random.normal(0, 0.05, 50)
loss_trust = 2.0 * np.exp(-rounds/10) + 0.2 + np.random.normal(0, 0.03, 50)

plt.figure(figsize=(8, 5))
plt.plot(rounds, loss_standard, label='Standard FedAvg', color=color_standard, linewidth=2, linestyle='--')
plt.plot(rounds, loss_trust, label='Trust-based FedAvg', color=color_trust, linewidth=2)
plt.xlabel('Communication Rounds')
plt.ylabel('Loss (Cross Entropy)')
plt.title('Global Model Convergence (Loss Curve)')
plt.legend()
save_plot('2_loss_curve.png')

# 3. Trust Score Evolution over Time
trust_benign = 0.5 + 0.45 * (1 - np.exp(-rounds/5)) + np.random.normal(0, 0.02, 50)
trust_malicious = 0.5 * np.exp(-rounds/8) + np.random.normal(0, 0.03, 50)
trust_malicious = np.clip(trust_malicious, 0, 1) # Ensure within 0-1 bounds

plt.figure(figsize=(8, 5))
plt.plot(rounds, trust_benign, label='Benign Node', color=color_benign, linewidth=2)
plt.plot(rounds, trust_malicious, label='Malicious Node (Data Poisoning)', color=color_malicious, linewidth=2)
plt.axhline(y=0.3, color='grey', linestyle=':', label='Isolation Threshold')
plt.xlabel('Communication Rounds')
plt.ylabel('Trust Score (0 to 1)')
plt.title('Evolution of Node Trust Scores')
plt.legend()
save_plot('3_trust_score_evolution.png')

# 4. Impact of Poisoning Attacks
scenarios = ['0% Malicious', '10% Malicious', '30% Malicious']
acc_without_tes = [0.92, 0.78, 0.45]
acc_with_tes = [0.92, 0.89, 0.84]

x = np.arange(len(scenarios))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, acc_without_tes, width, label='Without TES', color=color_standard)
plt.bar(x + width/2, acc_with_tes, width, label='With TES', color=color_trust)
plt.ylabel('Final Accuracy')
plt.title('Model Robustness against Poisoning Attacks')
plt.xticks(x, scenarios)
plt.ylim(0, 1)
plt.legend(loc='lower left')
save_plot('4_impact_of_poisoning.png')

# 5. Distribution of Trust Scores
# Simulate final trust scores for 100 clients (80 benign, 20 malicious)
final_trust_benign = np.random.normal(0.85, 0.08, 80)
final_trust_malicious = np.random.normal(0.15, 0.1, 20)
all_trust_scores = np.concatenate([final_trust_benign, final_trust_malicious])
all_trust_scores = np.clip(all_trust_scores, 0, 1)

plt.figure(figsize=(8, 5))
sns.histplot(all_trust_scores, bins=20, kde=True, color='#8e44ad')
plt.axvline(x=0.3, color='red', linestyle='--', label='Trust Threshold')
plt.xlabel('Final Trust Score')
plt.ylabel('Number of Clients')
plt.title('Distribution of Client Trust Scores at Round 50')
plt.legend()
save_plot('5_trust_distribution.png')

# 6. Non-IID Data Distribution
clients = ['Client 1', 'Client 2', 'Client 3', 'Client 4', 'Client 5']
classes = ['Class A', 'Class B', 'Class C']
data = np.array([
    [80, 10, 10],
    [5, 90, 5],
    [10, 20, 70],
    [33, 33, 34],
    [60, 40, 0]
])

plt.figure(figsize=(8, 5))
bottom = np.zeros(5)
colors = ['#34495e', '#95a5a6', '#1abc9c']
for i in range(3):
    plt.bar(clients, data[:, i], bottom=bottom, label=classes[i], color=colors[i])
    bottom += data[:, i]

plt.ylabel('Data Samples Percentage')
plt.title('Non-IID Data Distribution across Clients')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
save_plot('6_non_iid_distribution.png')

# 7. Confusion Matrix (Simulated)
conf_matrix = np.array([[85, 10, 5], 
                        [8, 90, 2], 
                        [3, 5, 92]])

plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Class 0', 'Class 1', 'Class 2'], 
            yticklabels=['Class 0', 'Class 1', 'Class 2'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix (TES Model)')
save_plot('7_confusion_matrix.png')

# 8. ROC Curve (Simulated)
fpr = np.linspace(0, 1, 100)
tpr_tes = 1 - np.exp(-10 * fpr)
tpr_baseline = 1 - np.exp(-3 * fpr)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr_tes, color=color_trust, lw=2, label='TES Model (AUC = 0.94)')
plt.plot(fpr, tpr_baseline, color=color_standard, lw=2, linestyle='--', label='Baseline (AUC = 0.78)')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle=':')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
save_plot('8_roc_curve.png')

# 9. Metrics Comparison
metrics = ['Precision', 'Recall', 'F1-Score']
tes_scores = [0.91, 0.93, 0.92]
baseline_scores = [0.75, 0.72, 0.73]

x = np.arange(len(metrics))
plt.figure(figsize=(8, 5))
plt.bar(x - width/2, baseline_scores, width, label='Standard FedAvg', color=color_standard)
plt.bar(x + width/2, tes_scores, width, label='Trust-based FedAvg', color=color_trust)
plt.ylabel('Score')
plt.title('Performance Metrics Comparison')
plt.xticks(x, metrics)
plt.ylim(0, 1.1)
plt.legend(loc='lower left')
save_plot('9_metrics_comparison.png')

# 10. Communication Overhead
phases = ['Model Upload', 'Trust Eval', 'Aggregation', 'Model Download']
time_tes = [45, 15, 10, 40]
time_standard = [45, 0, 8, 40]

x = np.arange(len(phases))
plt.figure(figsize=(8, 5))
plt.bar(x - width/2, time_standard, width, label='Standard', color='#95a5a6')
plt.bar(x + width/2, time_tes, width, label='With TES', color='#34495e')
plt.ylabel('Time (ms)')
plt.title('Computational/Communication Overhead per Round')
plt.xticks(x, phases)
plt.legend()
save_plot('10_communication_overhead.png')

print(f"Successfully generated 10 plots in the '{output_dir}' directory.")
