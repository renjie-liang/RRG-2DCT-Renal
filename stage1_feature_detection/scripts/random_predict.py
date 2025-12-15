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
from tabulate import tabulate
import itertools
from typing import Dict, Any, List
from copy import deepcopy

import itertools
from copy import deepcopy
from omegaconf import DictConfig, OmegaConf
from typing import List

logger = get_logger("logs", "random")
def random_single_fold(config, fold_id, outpath):
    """Main training function with k-fold cross-validation"""
    
    task_name = next(iter(config.tasks.keys()))
    val_dataset = CTDataset(config=config, split='val')
    ct_transforms = CTTransforms(config)
    val_transform = ct_transforms.get_val_transforms()
    val_dataset.transform = val_transform
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.base.num_workers
    )
    model = MultiTaskResNet(config)
    model = model.to(config.base.device)

    model.eval()
    val_metrics = MultiTaskMetrics(config)
    with torch.no_grad():
        # outputss, labelss, maskss = defaultdict(list), defaultdict(list), defaultdict(list)
        for order_keys, images_name, images, labels, masks in tqdm(val_loader, desc="Validation"):
            # print(images_name)
            images = images.to(config.base.device)
            labels = {k: v.to(config.base.device) for k, v in labels.items()}
            masks = {k: v.to(config.base.device) for k, v in masks.items()}
            outputs = model(images)
            random_output = {task_name: torch.rand_like(outputs[task_name])}
            val_metrics.update(random_output, labels, masks, images_name)

        val_metrics_dict = val_metrics.compute(print_mismatch=True)
        
        table_data = [  ["Flod", f"{fold_id}"] ]
        for k in val_metrics_dict.keys():
            table_data.append([k, f"{val_metrics_dict[k]}"])

        best_val_metric = val_metrics_dict[f'{task_name}/f1']
        best_metrics_table = table_data

    return best_val_metric, best_metrics_table


def random_model_cv(config, outpath):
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
        metric, best_metrics_table = random_single_fold(config, fold_id, outpath)
        fold_metrics.append(metric)
        fold_metrics_table.extend(best_metrics_table)
    avg_metric = np.mean(fold_metrics)
    return avg_metric, fold_metrics_table



if __name__ == "__main__":
    config_path = Path(sys.argv[1])
    config = load_config(config_path=config_path)
    set_seed(config.base.seed)
    outpath = config_path.parent

    avg_val_metric, fold_metric_table = random_model_cv(config, outpath)
    logger.info("--------------------")
    logger.info(f"\n✅ Average F1: {avg_val_metric:.4f}")
    logger.info(tabulate(fold_metric_table, headers=["Metric", "Val"], tablefmt="simple", floatfmt=(".4f")))
    logger.info("====================")
    
