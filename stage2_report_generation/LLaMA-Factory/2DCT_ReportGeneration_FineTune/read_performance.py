import json
from pathlib import Path
import pandas as pd
import json
from pathlib import Path
import pandas as pd

import json
from pathlib import Path
import pandas as pd

def extract_cv_performance(model_name: str, base_dir: str = "saves", folds: int = 5):
    """
    Extract CV metrics from trainer_state.json, group by fold, append avg row per step,
    and save to saves/performances/{model_name}.csv
    """
    model_dir = Path(base_dir) / model_name
    all_records = []

    # Step 1: Read all folds
    for fold in range(folds):
        state_path = model_dir / f"fold{fold}" / "trainer_state.json"
        if not state_path.exists():
            print(f"Warning: Missing {state_path}")
            continue

        with open(state_path, 'r') as f:
            trainer_state = json.load(f)

        for log in trainer_state.get("log_history", []):
            if any(k.startswith("eval_") for k in log):
                record = {
                    "fold": str(fold),
                    "step": log.get("step")
                }
                for k, v in log.items():
                    if k.startswith("eval_"):
                        record[k] = v
                all_records.append(record)

    if not all_records:
        print("No evaluation records found.")
        return

    # Step 2: Create dataframe
    df = pd.DataFrame(all_records)
    metric_cols = [col for col in df.columns if col.startswith("eval_")]
    df["step"] = df["step"].astype(int)

    # Step 3: Compute avg across folds per step
    avg_df = df.groupby("step")[metric_cols].mean().reset_index()
    avg_df.insert(0, "fold", "avg")

    # # Step 4: Combine and sort: fold first, then step
    # full_df = pd.concat([df, avg_df], ignore_index=True)
    # full_df["fold_sort"] = full_df["fold"].apply(lambda x: int(x) if x != "avg" else 999)
    # full_df = full_df.sort_values(by=["fold_sort", "step"]).drop(columns="fold_sort")

    
    avg_df = avg_df[['fold','step','eval_bleu-1-hf-dataset', 'eval_bleu-4-hf-dataset', 'eval_meteor-hf-dataset',
                     'eval_rouge-1-hf-dataset', 'eval_rouge-2-hf-dataset', 'eval_rouge-l-hf-dataset']]
    avg_df = avg_df.sort_values(by=["eval_meteor-hf-dataset"], ascending=False)
    full_df = avg_df
    
    # Step 5: Save to CSV
    output_dir = Path(base_dir) / "_performances"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{model_name}.csv"
    full_df.to_csv(output_path, index=False)
    print(f"Saved performance summary to: {output_path}")




# extract_cv_performance("llama3_11b", folds=5)
# extract_cv_performance("llama3_90b", folds=5)
# extract_cv_performance("qwen25_7b_onlyfeature", folds=5)
# extract_cv_performance("qwen25_7b_onlyimage", folds=5)
# extract_cv_performance("qwen25_32b_onlyfeature", folds=5)
# extract_cv_performance("qwen25_32b_onlyimage", folds=5)
extract_cv_performance("qwen25_32b_zero_onlyfeature", folds=5)
# extract_cv_performance("qwen25_32b_zero_onlyimage", folds=5)
# extract_cv_performance("qwen25_vl_7b", folds=5)
# extract_cv_performance("qwen25_vl_7b_zero", folds=5)
# extract_cv_performance("qwen25_vl_32b", folds=5)
# extract_cv_performance("qwen25_vl_32b_zero", folds=5)
