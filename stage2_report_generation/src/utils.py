import torch
import numpy as np
from collections import defaultdict

def get_loss_function(task_type):
    """Get appropriate loss function for task type
    
    Args:
        task_type (str): Type of task ('regression', 'binary', or 'multiclass')
        
    Returns:
        torch.nn.Module: Loss function
    """
    if task_type == 'regression':
        return torch.nn.MSELoss(reduction='none')
    elif task_type == 'binary':
        return torch.nn.BCELoss(reduction='none')
    else:  # multiclass
        return torch.nn.NLLLoss(reduction='none')

def compute_loss(outputs, labels, masks, config):
    """Compute multi-task loss with masking
    
    Args:
        outputs (dict): Model outputs for all tasks
        labels (dict): Ground truth labels for all tasks
        masks (dict): Masks indicating valid samples for all tasks
        config (Config): Configuration object
        
    Returns:
        tuple: (total_loss, task_losses) where task_losses is a dict of individual task losses
    """
    total_loss = 0
    task_losses = defaultdict(float)
    
    for task_name in outputs:
        task_type = config.tasks[task_name]['type']
        loss_fn = get_loss_function(task_type)
        
        # Compute loss only for samples where mask == 1
        mask = masks[task_name]
        if mask.sum() == 0:
            continue  # Skip if no valid samples for this task
        
        if task_type == 'multiclass':
            # For NLLLoss, target should be class indices
            loss = loss_fn(outputs[task_name], labels[task_name])
        else:
            # breakpoint()
            loss = loss_fn(outputs[task_name].view(-1), labels[task_name].float())
        
        # Apply mask and average over valid samples
        masked_loss = (loss * mask).sum() / mask.sum()
        weighted_loss = masked_loss * config.tasks[task_name].loss_weight
        

        total_loss += weighted_loss
        task_losses[task_name] = masked_loss.item()
    
    return total_loss, task_losses

def create_data_loaders(config):
    """Create training and validation data loaders
    
    Args:
        config (Config): Configuration object
        
    Returns:
        tuple: (train_loader, val_loader)
    """
    from torch.utils.data import DataLoader
    from .model_transforms import CTTransforms
    from .dataset import CTDataset
    
    # Initialize transforms
    ct_transforms = CTTransforms(config)
    
    # Create datasets
    train_dataset = CTDataset(
        config,
        split=config.TRAIN_SPLIT,
        transform=ct_transforms.get_train_transforms()
    )
    
    val_dataset = CTDataset(
        config,
        split=config.VAL_SPLIT,
        transform=ct_transforms.get_val_transforms()
    )
    
    test_dataset = CTDataset(
        config,
        split=config.TEST_SPLIT,
        transform=ct_transforms.get_val_transforms()
    )
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS
    )
    
    return train_loader, val_loader, test_loader



import time
import logging
import os
from collections import defaultdict
import json

def load_jsonl(filename):
    with open(filename, "r") as f:
        return [json.loads(l.strip("\n")) for l in f.readlines()]


def save_jsonl(data, filename):
    """data is a list"""
    with open(filename, "w") as f:
        f.write("\n".join([json.dumps(e) for e in data]))



def load_json(filename):
    with open(filename, "r") as f:
        return json.load(f)


def save_json(data, filename, save_pretty=True, sort_keys=False):
    with open(filename, "w") as f:
        if save_pretty:
            f.write(json.dumps(data, indent=4, sort_keys=sort_keys))
        else:
            json.dump(data, f)


def get_logger(dir, tile, level='INFO'):
    os.makedirs(dir, exist_ok=True)
    log_file = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_file = os.path.join(dir, "{}_{}.log".format(log_file, tile))

    logger = logging.getLogger()
    logger.setLevel(level)
    BASIC_FORMAT = "%(message)s"
    # DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
    formatter = logging.Formatter(BASIC_FORMAT)
    chlr = logging.StreamHandler()
    chlr.setFormatter(formatter)

    fhlr = logging.FileHandler(log_file) 
    fhlr.setFormatter(formatter)
    fhlr.setLevel(level) 

    logger.addHandler(chlr)
    logger.addHandler(fhlr)

    return logger


def get_logger_file():
    import __main__
    log_name = os.path.splitext(os.path.basename(__main__.__file__))[0]
    logger = get_logger('log', log_name)
    return logger