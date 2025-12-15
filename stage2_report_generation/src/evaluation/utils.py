import pandas as pd

def find_report_id(data, report_id):
    if data is None:
        return False
    else:
        for row in data:
            if report_id == row['GT_report']:
                return row
        return False


def format_metrics_log(metrics, comparison_name):
    """
    Format evaluation metrics into a readable table for terminal/logging output.
    
    Parameters:
        metrics (dict): The dictionary output of evaluate_features().
        comparison_name (str): Title shown above the table.

    Returns:
        str: Formatted string containing the comparison name and table.
    """
    df = pd.DataFrame(metrics).T  # Transpose to get features as rows
    df.index.name = "Feature"
    df.reset_index(inplace=True)
    
    table_str = df.to_string(index=False, justify='left', float_format="%.4f")
    header = f"\n===== {comparison_name} ====="
    return f"{header}\n{table_str}"


def format_average_log(avg_metrics, comparison_name):
    """Format average metrics for logging"""
    log_lines = [f"\n===== Average {comparison_name} ====="]
    
    for feature, values in avg_metrics.items():
        log_lines.append(f"{feature}:")
        for metric, val in values.items():
            if metric.endswith('_std'):
                continue
            std = values.get(f"{metric}_std", 0)
            log_lines.append(f"  {metric}: {val:.4f} ± {std:.4f}")
    
    return "\n".join(log_lines)