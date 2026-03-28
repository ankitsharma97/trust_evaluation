"""Simple experiment tracker for CSV/JSONL output."""
import csv
import json
import os


class ExperimentTracker:
    """Persist round metrics and optional provider logs."""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.round_jsonl_path = os.path.join(output_dir, 'rounds.jsonl')
        self.round_records = []

    def log_round(self, record):
        self.round_records.append(record)
        with open(self.round_jsonl_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record) + '\n')

    def export_csv(self, file_name='round_metrics.csv', num_clients=0):
        path = os.path.join(self.output_dir, file_name)
        headers = ['round', 'accuracy']
        headers += [f'trust_client_{i}' for i in range(num_clients)]
        headers += [f'reputation_client_{i}' for i in range(num_clients)]

        with open(path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(headers)
            for rec in self.round_records:
                row = [rec['round'], f"{rec['accuracy']:.6f}"]
                row.extend(f"{val:.6f}" for val in rec['trust_scores'])
                row.extend(f"{val:.6f}" for val in rec['reputation'])
                writer.writerow(row)
        return path

    def export_summary(self, summary, file_name='summary.json'):
        path = os.path.join(self.output_dir, file_name)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        return path
