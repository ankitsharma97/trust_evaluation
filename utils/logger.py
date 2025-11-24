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
