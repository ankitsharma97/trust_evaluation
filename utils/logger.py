"""Simple logging utility"""


def log(message, level='INFO'):
    """
    Print log message with level prefix.
    
    Args:
        message: Message to log
        level: Log level (INFO, WARNING, ERROR)
    """
    print(f'[{level}] {message}')


def log_round(round_num, accuracy, reputation):
    """
    Log federated learning round information.
    
    Args:
        round_num: Round number
        accuracy: Current accuracy
        reputation: List of reputation scores
    """
    print(f'\n--- Round {round_num} ---')
    print(f'Accuracy: {accuracy:.4f}')
    print('Reputation:', [f'{r:.3f}' for r in reputation])


def log_table(headers, rows):
    """
    Print a simple table.
    
    Args:
        headers: List of column headers
        rows: List of rows (each row is a list of values)
    """
    # Calculate column widths
    col_widths = [len(str(h)) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            if i < len(col_widths):
                col_widths[i] = max(col_widths[i], len(str(val)))
    
    # Print header
    header_str = ' | '.join(str(h).ljust(col_widths[i]) for i, h in enumerate(headers))
    print(header_str)
    print('-' * len(header_str))
    
    # Print rows
    for row in rows:
        row_str = ' | '.join(str(val).ljust(col_widths[i]) for i, val in enumerate(row))
        print(row_str)


def log_client_diagnostics(round_num, num_clients, trust_diag, rep_diag):
    """
    Print detailed intermediate values and terms for each client.
    
    Args:
        round_num: Current round.
        num_clients: Total number of clients.
        trust_diag: Dictionary of trust evaluation intermediate lists.
        rep_diag: List of reputation diagnostic dictionaries per client.
    """
    print(f'\n[DETAILS] Round {round_num} Client Diagnostics:')
    headers = [
        'Client', 'Contrib', 'Deviation', 'Consistency', 
        'Var_Penalty', 'Anom_Penalty', 'Norm_Score', 
        'Alpha_Term', 'Beta_Term', 'Decay_Eff'
    ]
    rows = []
    
    for i in range(num_clients):
        # Extract trust diagnostics safely (some might not have all depending on setup)
        contrib = trust_diag.get('contribution_scores', [0]*num_clients)[i]
        dev = trust_diag.get('deviation_scores', [0]*num_clients)[i]
        cons = trust_diag.get('consistency_scores', [0]*num_clients)[i]
        var_pen = trust_diag.get('variance_penalties', [0]*num_clients)[i]
        anom_pen = trust_diag.get('anomaly_penalties', [0]*num_clients)[i]
        
        # Extract rep diagnostics
        r_diag = rep_diag[i] if i < len(rep_diag) else {}
        norm_score = r_diag.get('normalized_score', 0.0)
        a_term = r_diag.get('alpha_term', 0.0)
        b_term = r_diag.get('beta_term', 0.0)
        decay = r_diag.get('decay_effect', 0.0)
        
        row = [
            f'C{i}',
            f'{contrib:+.4f}',
            f'{dev:.4f}',
            f'{cons:.4f}',
            f'{var_pen:.4f}',
            f'{anom_pen:.4f}',
            f'{norm_score:.4f}',
            f'{a_term:.4f}',
            f'{b_term:.4f}',
            f'{decay:+.4f}'
        ]
        rows.append(row)
        
    log_table(headers, rows)

