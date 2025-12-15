import os, sys, json, shutil
import torch
from tqdm import tqdm
from pathlib import Path
from src.utils import load_jsonl, save_jsonl, load_json
from src.utils import get_logger
from transformers import AutoModelForCausalLM, AutoTokenizer


from src.evaluation.extract import extract_features
from src.evaluation.evaluate import evaluate_features
from src.evaluation.utils import format_metrics_log, format_average_log
from src.evaluation.metrics import calculate_average_metrics

### Step 1: Extract clinical features from generated report
### Step 2: Standard the features
### Step 3: Evaluate the features

### GT Feature: GT_
### Detect Feature: DETECT_
### Generated Feature LLM: GEN_LLM_
### Generated Feature Mannual: GEN_MAN_

exp_name = sys.argv[1]   
logger = get_logger("log", exp_name)

features_list = ['Position', 'Size_cm', 'Exophytic', 'Attenuation', 'Enhancement',  'Cyst', 'Mass', 'Tumor']
all_metrics_GT_DETECT, all_metrics_GT_GEN_LLM = [], []
all_metrics_GT_GEN_MAN, all_metrics_GEN_MAN_GEN_LLM = [], []


MODEL_PATH = "/path/to/model_weights"  # Update with your model path (e.g., Qwen/Qwen2.5-32B-Instruct)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)


for fold in range(0,5):
    
    generated_report_path = Path(f"LLaMA-Factory/2DCT_ReportGeneration_FineTune/saves/{exp_name}/fold{fold}/generated_predictions.jsonl")
    extracted_feature_path = Path(f"data/generated_features/{exp_name}/fold_{fold}.jsonl") # output to GEN_LLM_
    
    gt_feature_path = Path(f'data/val_map/fold_{fold}.jsonl') # inlcude GT_ and DETECT_
    mannual_feature_path = Path(f"tmp.json")


    generated_report_data = load_jsonl(generated_report_path)
    gt_feature_data = load_jsonl(gt_feature_path)
    all_report_id = set([i['GT_report'] for i in gt_feature_data])
    
    if extracted_feature_path.exists():
        extracted_feature = load_jsonl(extracted_feature_path)
    else:
        extracted_feature = None
    
    extracted_feature_data = extract_features(generated_report_data, extracted_feature, features_list, model, tokenizer, exp_name, fold)
    extracted_feature_path.parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(extracted_feature_data, extracted_feature_path)        
    extracted_report_id = set([i['GT_report'] for i in extracted_feature_data])
    logger.info(f"{exp_name} Fold {fold} | Extracted {len(extracted_report_id)}, Failed  {len(all_report_id) - len(extracted_report_id)}")
    
    
    metrics_GT_DETECT =  evaluate_features(gt_feature_data, gt_feature_data, "GT_", "DETECT_", features_list)
    logger.info(format_metrics_log(metrics_GT_DETECT, f"{exp_name} Fold {fold} GT vs DETECT"))
    metrics_GT_GEN_LLM = evaluate_features(gt_feature_data, extracted_feature_data, "GT_", "GEN_LLM_", features_list)
    logger.info(format_metrics_log(metrics_GT_GEN_LLM, f"{exp_name} Fold {fold} GT vs GEN_LLM"))
    all_metrics_GT_DETECT.append(metrics_GT_DETECT)
    all_metrics_GT_GEN_LLM.append(metrics_GT_GEN_LLM)

    # Handle manual features
    if mannual_feature_path.exists():
        mannual_feature_data = load_jsonl(mannual_feature_path)
        metrics_GT_GEN_MAN = evaluate_features(gt_feature_data, mannual_feature_data, "GT_", "GEN_MAN_", features_list)
        metrics_GEN_MAN_GEN_LLM = evaluate_features(mannual_feature_data, extracted_feature_data, "GEN_MAN_", "GEN_LLM_", features_list)
        
        all_metrics_GT_GEN_MAN.append(metrics_GT_GEN_MAN)
        all_metrics_GEN_MAN_GEN_LLM.append(metrics_GEN_MAN_GEN_LLM)
        
        logger.info(format_metrics_log(metrics_GT_GEN_MAN, f"{exp_name} Fold {fold} GT vs GEN_MAN"))
        logger.info(format_metrics_log(metrics_GEN_MAN_GEN_LLM, f"{exp_name} Fold {fold} GEN_MAN vs GEN_LLM"))

avg_GT_DETECT = calculate_average_metrics(all_metrics_GT_DETECT)
logger.info(format_metrics_log(avg_GT_DETECT, f"{exp_name} Average GT vs DETECT"))
avg_GT_GEN_LLM = calculate_average_metrics(all_metrics_GT_GEN_LLM)
logger.info(format_metrics_log(avg_GT_GEN_LLM, f"{exp_name} Average GT vs GEN_LLM"))

if all_metrics_GT_GEN_MAN:
    avg_GT_GEN_MAN = calculate_average_metrics(all_metrics_GT_GEN_MAN)
    logger.info(format_metrics_log(avg_GT_GEN_MAN, f"{exp_name} Average GT vs GEN_MAN"))

if all_metrics_GEN_MAN_GEN_LLM:
    avg_GEN_MAN_GEN_LLM = calculate_average_metrics(all_metrics_GEN_MAN_GEN_LLM)
    logger.info(format_metrics_log(avg_GEN_MAN_GEN_LLM, f"{exp_name} Average GEN_MAN vs GEN_LLM"))

        