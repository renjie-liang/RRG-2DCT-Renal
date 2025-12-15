import numpy as np
from collections import defaultdict

def calculate_average_metrics(metrics_list):
    """Calculate average metrics across all folds"""
    avg_metrics = defaultdict(dict)
    feature_metrics = defaultdict(list)
    
    # Collect all metrics by feature
    for fold_metrics in metrics_list:
        for feature, metrics in fold_metrics.items():
            feature_metrics[feature].append(metrics)
    
    # Calculate averages
    for feature, all_metrics in feature_metrics.items():
        for metric_name in all_metrics[0].keys():
            values = [m[metric_name] for m in all_metrics]
            avg_metrics[feature][metric_name] = np.mean(values)
            avg_metrics[feature][f"{metric_name}_std"] = np.std(values)
    
    return avg_metrics

def compare_feature_sets(gt_data, compare_data, gt_prefix, compare_prefix, features_list):
    """Wrapper for evaluate_features with proper prefixes"""
    return evaluate_features(gt_data, compare_data, gt_prefix, compare_prefix, features_list)