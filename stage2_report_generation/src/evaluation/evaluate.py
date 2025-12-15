from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error
)
from src.evaluation.utils import find_report_id


FEATURE_LABELS = {
    "Position": ["left", "right"],
    "Exophytic": ["exophytic", "endophytic"],
    "Enhancement": ["enhancement", "non-enhancement"],
    "Cyst": [True, False],
    "Mass": [True, False],
    "Tumor": [True, False],
    "Attenuation": ["hyperattenuating", "isoattenuating", "hypoattenuating"],
    # "Size_cm": 不需要 labels，用于 MSE
}

def evaluate_features(data1, data2, suffix1, suffix2, features_list):
    '''
    Compare predicted features (data2) against ground truth annotations (data1),
    which serve as the reference for evaluation.
    '''

    results = {}
    for feat in features_list:
        yy1, yy2 = [], []
        for row1 in data1:
            report_id = row1['GT_report']
            row2 = find_report_id(data2, report_id)
            if row2:
                y1 = row1[f'{suffix1}{feat}']
                y2 = row2[f'{suffix2}{feat}']
                if y1 != 'unknown':
                    yy1.append(y1)
                    yy2.append(y2)

        if feat == "Size_cm":
            yy1_float = [float(v) for v in yy1]
            
            yy2_float = []
            for v in yy2:
                if isinstance(v, float):
                    yy2_float.append(float(v))
                else:
                    yy2_float.append(0)
            results[feat] = {
                'mse': mean_squared_error(yy1_float, yy2_float),
                'support': len(yy1_float)
            }
        else:
            valid_labels = FEATURE_LABELS[feat]
            # print(yy1)
            # print(yy2)
            # breakpoint()
            yy1 = [str(x) for x in yy1]
            yy2 = [str(x) for x in yy2]
            results[feat] = {
                'accuracy': accuracy_score(yy1, yy2),
                'precision': precision_score(yy1, yy2, average='macro', labels=valid_labels, zero_division=0),
                'recall': recall_score(yy1, yy2, average='macro', labels=valid_labels, zero_division=0),
                'f1': f1_score(yy1, yy2, average='macro', labels=valid_labels, zero_division=0),
                'support': len(yy1)
            }
    return results
        