import sys
import torch
import torch.optim as optim
from tqdm import tqdm
from pathlib import Path
from sklearn.model_selection import KFold
import numpy as np

from src.config import load_config
from src.model import MultiTaskResNet
from src.model_vit import MultiTaskViT
from src.model_clip import MultiTaskCLIP
from src.metrics import MultiTaskMetrics
from src.dataset import CTDataset
from src.utils import compute_loss, get_logger, save_json
from src.utils_cuda import set_seed
from src.model_transforms import CTTransforms
from src.infer import get_predict_size
from tabulate import tabulate
import itertools
from typing import Dict, Any, List
from copy import deepcopy

import itertools
from copy import deepcopy
from omegaconf import DictConfig, OmegaConf
from typing import List

  
logger = get_logger("logs", "infer_size")

def train_infer_single_fold(config, fold_id, outpath):
    """Main training function with k-fold cross-validation"""
    # Initialize configuration
    
    task_name = next(iter(config.tasks.keys()))
    
    # Create full dataset (we'll split it in k-fold CV)
    train_dataset = CTDataset(config=config, split="train")
    val_dataset = CTDataset(config=config, split='val')
    
    ct_transforms = CTTransforms(config)
    train_transform = ct_transforms.get_train_transforms()
    val_transform = ct_transforms.get_val_transforms()

    # Store results for each fold

    train_dataset.transform = train_transform
    val_dataset.transform = val_transform
    # breakpoint()
    # Create data loaders for this fold

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.base.num_workers
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.base.num_workers
    )
    
    # Initialize model for this fold
    model = MultiTaskResNet(config)
    # model = MultiTaskViT(config)
    # model = MultiTaskCLIP(config)
    model = model.to(config.base.device)
    
    # Initialize optimizer
    optimizer = optim.Adam(model.parameters(), 
                            lr=config.training.learning_rate, 
                            weight_decay=config.training.weight_decay)
    
    # Training loop
    best_val_metric = float(1000.0)
    val_prediction = {}
        
    for epoch in range(config.training.epochs):
        print(f"\n📂 Fold {fold_id}/{5} Epoch {epoch+1}/{config.training.epochs}")
        
        # Training phase
        model.train()
        train_metrics = MultiTaskMetrics(config)
        epoch_train_loss = 0
        # outputss, labelss, maskss = defaultdict(list), defaultdict(list), defaultdict(list)

        for order_keys, images_name, images, labels, masks in tqdm(train_loader, desc="Training"):
            images = images.to(config.base.device)
            labels = {k: v.to(config.base.device) for k, v in labels.items()}
            masks = {k: v.to(config.base.device) for k, v in masks.items()}
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            
            # Compute loss
            loss, task_losses = compute_loss(outputs, labels, masks, config)
            
            if isinstance(loss, torch.Tensor):
                loss.backward()
                optimizer.step()
                epoch_train_loss += loss.item()
                train_metrics.update(outputs, labels, masks, images_name)

        # Validation phase
        model.eval()
        val_metrics = MultiTaskMetrics(config)
        epoch_val_loss = 0
        
        with torch.no_grad():
            # outputss, labelss, maskss = defaultdict(list), defaultdict(list), defaultdict(list)
            for order_keys, images_name, images, labels, masks in tqdm(val_loader, desc="Validation"):
                # print(images_name)
                images = images.to(config.base.device)
                labels = {k: v.to(config.base.device) for k, v in labels.items()}
                masks = {k: v.to(config.base.device) for k, v in masks.items()}
                
                outputs = model(images)
                loss, _ = compute_loss(outputs, labels, masks, config)
                epoch_val_loss += loss.item()
                val_metrics.update(outputs, labels, masks, images_name)
                val_prediction.update(get_predict_size(config, val_dataset, task_name, order_keys, outputs, labels))

        # Compute metrics
        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_val_loss = epoch_val_loss / len(val_loader)
        train_metrics_dict = train_metrics.compute()
        val_metrics_dict = val_metrics.compute(print_mismatch=True)
        
        
        # Print metrics
        table_data = [  ["Flod", f"{fold_id}", f"{fold_id}"],
                        ["Epoch", f"{epoch}", f"{epoch}"], 
                        ["Loss", f"{avg_train_loss}", f"{avg_val_loss}"]]
        for k in train_metrics_dict.keys():
            table_data.append([k, f"{train_metrics_dict[k]}", f"{val_metrics_dict[k]}"])

        print(tabulate(table_data, headers=["Metric", "Train", "Val"], tablefmt="simple", floatfmt=(".4f")))
        # print()

        # breakpoint()
        if val_metrics_dict[f'{task_name}/mse'] < best_val_metric:
            best_val_metric = val_metrics_dict[f'{task_name}/mse']
            best_metrics_table = table_data

            predict_outpath = outpath / f'prediction_fold_{fold_id}.json'
            save_json(val_prediction, predict_outpath)
        
    logger.info(tabulate(best_metrics_table, headers=["Metric", "Train", "Val"], tablefmt="simple", floatfmt=(".4f")))
    logger.info('')

    return best_val_metric, best_metrics_table




def infer_model_cv(config, outpath):
    """Train using cross-validation based on JSON files in a directory"""
    config = deepcopy(config)
    anno_dir = Path(config.data.data_anno_dir)

    anno_list = list(anno_dir.iterdir())
    anno_list = sorted(anno_list)
    num_folds = len(anno_list)
    fold_metrics = []
    fold_metrics_table = []


    for fold_id in range(num_folds):
        config.data.data_anno = anno_list[fold_id]
        metric, best_metrics_table = train_infer_single_fold(config, fold_id, outpath)
        fold_metrics.append(metric)
        fold_metrics_table.extend(best_metrics_table)
    avg_metric = np.mean(fold_metrics)
    return avg_metric, fold_metrics_table



if __name__ == "__main__":
    config_path = Path(sys.argv[1])
    config = load_config(config_path=config_path)
    set_seed(config.base.seed)
    outpath = config_path.parent

    avg_val_metric, fold_metric_table = infer_model_cv(config, outpath)
    logger.info("--------------------")
    logger.info(f"\n✅ Average F1: {avg_val_metric:.4f}")
    logger.info(tabulate(fold_metric_table, headers=["Metric", "Train", "Val"], tablefmt="simple", floatfmt=(".4f")))
    logger.info("====================")
    
