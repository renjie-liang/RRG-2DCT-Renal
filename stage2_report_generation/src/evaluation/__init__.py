"""
Evaluation module for renal CT report generation.

This module provides tools for extracting features from generated reports
and evaluating their accuracy against ground truth annotations.
"""

from .extract import extract_features
from .evaluate import evaluate_features
from .metrics import calculate_average_metrics
from .utils import find_report_id, format_metrics_log, format_average_log

__all__ = [
    'extract_features',
    'evaluate_features',
    'calculate_average_metrics',
    'find_report_id',
    'format_metrics_log',
    'format_average_log',
]
