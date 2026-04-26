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
        
        # Additional columns for terms
        term_keys = ['contrib', 'dev', 'cons', 'var_pen', 'anom_pen', 'norm_score', 'alpha_term', 'beta_term', 'decay']
        for key in term_keys:
            headers += [f'{key}_c{i}' for i in range(num_clients)]

        with open(path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(headers)
            for rec in self.round_records:
                row = [rec['round'], f"{rec['accuracy']:.6f}"]
                row.extend(f"{val:.6f}" for val in rec['trust_scores'])
                row.extend(f"{val:.6f}" for val in rec['reputation'])
                
                # Extract detailed
                td = rec.get('trust_diagnostics', {})
                rd = rec.get('reputation_diagnostics', [])
                
                for key, orig_key, source in [
                    ('contrib', 'contribution_scores', td),
                    ('dev', 'deviation_scores', td),
                    ('cons', 'consistency_scores', td),
                    ('var_pen', 'variance_penalties', td),
                    ('anom_pen', 'anomaly_penalties', td),
                ]:
                    vals = source.get(orig_key, [0]*num_clients)
                    row.extend(f"{vals[i]:.6f}" if i < len(vals) else "0.000000" for i in range(num_clients))
                    
                for key, rd_key in [
                    ('norm_score', 'normalized_score'),
                    ('alpha_term', 'alpha_term'),
                    ('beta_term', 'beta_term'),
                    ('decay', 'decay_effect'),
                ]:
                    row.extend(f"{rd[i].get(rd_key, 0.0):.6f}" if i < len(rd) else "0.000000" for i in range(num_clients))

                writer.writerow(row)
        return path

    def export_summary(self, summary, file_name='summary.json'):
        path = os.path.join(self.output_dir, file_name)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        return path
