import sys
import torch
import torch.optim as optim
from tqdm import tqdm
from pathlib import Path
from sklearn.model_selection import KFold
import numpy as np

from src.config import load_config, save_config
from src.model import MultiTaskResNet
from src.model_vit import MultiTaskViT
from src.model_clip import MultiTaskCLIP
from src.metrics import MultiTaskMetrics
from src.dataset import CTDataset
from src.utils import compute_loss, get_logger
from src.utils_cuda import set_seed
from src.model_transforms import CTTransforms
from tabulate import tabulate
import itertools
from typing import Dict, Any, List
from copy import deepcopy
import itertools
from copy import deepcopy
from omegaconf import DictConfig, OmegaConf
from typing import List
  

GLOBAL_BEST = 0.0

def train_single_fold(config, fold_id, logger):
    set_seed(base_config.base.seed)

    """Main training function with k-fold cross-validation"""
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
    # model = MultiTaskResNet(config)
    model = MultiTaskResNet(config)
    # model = MultiTaskCLIP(config)
    model = model.to(config.base.device)
    
    # Initialize optimizer
    optimizer = optim.Adam(model.parameters(), 
                            lr=config.training.learning_rate, 
                            weight_decay=config.training.weight_decay)
    
    # Training loop
    best_val_metric = float(0.0)
        
    for epoch in range(config.training.epochs):
        print(f"\n📂 Fold {fold_id}/{5} Epoch {epoch+1}/{config.training.epochs}")
        
        # Training phase
        model.train()
        train_metrics = MultiTaskMetrics(config)
        epoch_train_loss = 0
        # outputss, labelss, maskss = defaultdict(list), defaultdict(list), defaultdict(list)

        for order_keys, images_name, images, labels, masks in tqdm(train_loader, desc="Training"):
            # Move data to device
            # print(images.min(), images.max())
            # breakpoint()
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
                if isinstance(loss, torch.Tensor):
                    epoch_val_loss += loss.item()
                val_metrics.update(outputs, labels, masks, images_name)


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

        if val_metrics_dict[f'{task_name}/f1'] > best_val_metric:
            best_val_metric = val_metrics_dict[f'{task_name}/f1']
            best_metrics_table = table_data
            # torch.save(model.state_dict(), os.path.join(config.CHECKPOINT_DIR, f'best_model_fold_{fold}.pth'))
        
    logger.info(tabulate(best_metrics_table, headers=["Metric", "Train", "Val"], tablefmt="simple", floatfmt=(".4f")))
    logger.info('')

    return best_val_metric, best_metrics_table




def generate_search_grid(base_config: DictConfig) -> List[DictConfig]:
    """Generate a grid of hyperparameter configurations for searching.
    
    Args:
        base_config: Base configuration (OmegaConf DictConfig)
        
    Returns:
        List of OmegaConf configurations covering the search space
        # 'model.name': ["resnet18", "resnet34", "resnet50", "resnet101", "resnet152"],
    """
    # Define search space with structured options
    search_space = {
        'data.data_anno_dir': [
                            "data/coronal/adjacent_0", "data/coronal/adjacent_1", "data/coronal/adjacent_2",
                            ],
        'model.name': ["resnet18", "resnet50", "resnet101" ],
        "augmentation.value_clipping": [{'min':-4000, 'max':4000},
                                         {'min':-1000, 'max':1000},
                                        {'min':-400, 'max':400},
                                        {'min':-200, 'max':400},
                                        {'min':-150, 'max':250},
                                        ],

        # 'data.batch_size': [8, 16, 32],

        "augmentation.normalize": [
            {'mean': 0.0, 'std': 0.5},
            {'mean': 0.0, 'std': 0.25},
            {'mean': 0.0, 'std': 1.0},
            {'mean': 0.25, 'std': 0.25},
            {'mean': 0.5, 'std': 0.5},
            {'mean': 0.5, 'std': 1.0},
            ]
    }
    
    search_space["augmentation.value_clipping"] = [
        OmegaConf.create(opt) for opt in search_space["augmentation.value_clipping"]
    ]
    search_space["augmentation.normalize"] = [
        OmegaConf.create(opt) for opt in search_space["augmentation.normalize"]
    ]

    # Generate all combinations
    configs = []
    keys = list(search_space.keys())
    for values in itertools.product(*search_space.values()):
        # Create new config for each combination
        new_config = deepcopy(base_config)
        
        # Apply each parameter change
        for key, value in zip(keys, values):
            OmegaConf.update(new_config, key, value, merge=True)
        configs.append(new_config)
    return configs




def train_model_cv(config, logger):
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
        metric, best_metrics_table = train_single_fold(config, fold_id, logger)
        fold_metrics.append(metric)
        fold_metrics_table.extend(best_metrics_table)
    avg_metric = np.mean(fold_metrics)
    return avg_metric, fold_metrics_table



if __name__ == "__main__":
    config_path = sys.argv[1]
    base_config = load_config(config_path=config_path)
    search_configs = generate_search_grid(base_config)
    task_name = next(iter(base_config.tasks.keys()))
    logger = get_logger("logs", f"Grid_Search_{task_name}")

    all_results = []
    for i, config in enumerate(search_configs):
        # if i < 167: 
        #     continue

        logger.info(f"\n🔍 Grid Search Config {i+1}/{len(search_configs)}")
        logger.info("====== CONFIG ======")
        logger.info(config)

        avg_val_metric, fold_metric_table = train_model_cv(config, logger)
        all_results.append({
            "config": config,
            "avg_metric": avg_val_metric,
            'metric_table': fold_metric_table,
        })
        # breakpoint()
        logger.info("--------------------")
        logger.info(f"\n✅ Average F1: {avg_val_metric:.4f}")
        logger.info(tabulate(fold_metric_table, headers=["Metric", "Train", "Val"], tablefmt="simple", floatfmt=(".4f")))
        logger.info("====================")

        # Assuming avg_val_metric and GLOBAL_BEST are defined
        if avg_val_metric > GLOBAL_BEST:
            GLOBAL_BEST = avg_val_metric
            task_name = next(iter(config.tasks.keys()))
            save_path = f"{config.base.saves}/{task_name}_{avg_val_metric:.4f}/config.yaml"
            save_config(config, save_path)

    best_result = max(all_results, key=lambda x: x["avg_metric"])
    logger.info(f"\n🏆Best Avg Validation F1: {best_result['avg_metric']:.4f}")
    logger.info("\n🏆 Best configuration:")
    logger.info(config)
    logger.info(tabulate(best_result['metric_table'], headers=["Metric", "Train", "Val"], tablefmt="simple", floatfmt=(".4f")))