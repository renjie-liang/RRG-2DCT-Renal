import sys
import pandas as pd
from pathlib import Path
from src.utils import load_jsonl, save_jsonl, load_json
from src.evaluation.utils import find_report_id

features_list = ['Position', 'Size_cm', 'Exophytic', 'Attenuation', 'Enhancement',  'Cyst', 'Mass', 'Tumor']
exp_name = sys.argv[1] 


for fold in range(0, 5):
    extracted_feature_path = Path(f"data/generated_features/{exp_name}/fold_{fold}.jsonl")
    mannual_feature_path = Path(f"data/mannual_features/{exp_name}/fold_{fold}.xlsx")
    gt_feature_path = Path(f'data/val_map/fold_{fold}.jsonl')

    # Load records
    records = load_jsonl(extracted_feature_path)
    gt_feature_data = load_jsonl(gt_feature_path)

    # Update records with DETECT_ features
    for row in records:
        report_id = row.get("GT_report")
        matched_gt = find_report_id(gt_feature_data, report_id)
        if matched_gt:
            for feat in features_list:
                row[f"DETECT_{feat}"] = matched_gt.get(f"DETECT_{feat}", "unknown")
                row[f"GT_{feat}"] = matched_gt.get(f"GT_{feat}", "unknown")

    # Convert to DataFrame and save as Excel
    df = pd.DataFrame(records)
    mannual_feature_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(mannual_feature_path, index=False)
    df.to_csv(mannual_feature_path.with_suffix(".csv"), index=False)

    print(f"Saved: {mannual_feature_path}")