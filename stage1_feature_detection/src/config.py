import yaml
import os
from pathlib import Path
import torch

from omegaconf import OmegaConf, DictConfig
import torch
from pathlib import Path
from pathlib import Path
from omegaconf import OmegaConf
import torch

def load_config(config_path="config.yaml"):
    """Load and process configuration using OmegaConf
    
    Args:
        config_path (str): Path to YAML configuration file
        
    Returns:
        OmegaConf.DictConfig: Processed configuration
    """
    # Load base config
    cfg = OmegaConf.load(config_path)
    
    # Create default config structure
    default_config = {
        'base': {
            'seed': 42,
            'num_workers': 4,
            'log_dir': 'logs',
            'checkpoint_dir': 'checkpoints',
            'device': 'cuda' if torch.cuda.is_available() else 'cpu'
        },
        'data': {
            'data_anno': 'annotations.json',
            'image_dir': 'images',
            'image_size': [224, 224],
            'batch_size': 32,
            'mask_holder': 'masks',
        },
        'training': {
            'epochs': 50,
            'learning_rate': 1e-4,
            'weight_decay': 1e-5,
            'early_stopping_patience': 5
        },
        'model': {
            'name': 'resnet50',
            'pretrained': True,
            'unfreeze_layers': 4,
            'dropout': 0.2,
            'patch_size': 16,
            'attention_dropout': 0.1,
            'hidden_dim': None,
            'mlp_dim': None,
            'num_heads': None,
            'clip_type': 'ViT-B/32',
            'freeze_visual': True,
            'gradient_checkpointing': False,
            'feature_dim': None,
            'projection_dim': 256,
            'task_heads': {
                'hidden_size': 256,
                'activation': 'relu',
                'dropout': 0.1
            }
        },
        'tasks': {},
        'augmentation': {},
    }
    
    # Merge with default config
    default_cfg = OmegaConf.create(default_config)
    cfg = OmegaConf.merge(default_cfg, cfg)
    
    # Set ViT-specific defaults if using ViT model
    if 'vit' in cfg.model.name.lower():
        cfg.model.hidden_dim = 768
        cfg.model.mlp_dim = 3072
        cfg.model.num_heads = 12
        cfg.model.task_heads.activation = 'gelu'
    
    # Set CLIP feature dimensions based on type
    if cfg.model.feature_dim is None:
        if 'ViT-B/32' in cfg.model.clip_type:
            cfg.model.feature_dim = 512
        elif 'ViT-B/16' in cfg.model.clip_type:
            cfg.model.feature_dim = 768
        elif 'RN50' in cfg.model.clip_type:
            cfg.model.feature_dim = 1024
        else:
            cfg.model.feature_dim = 512
    
    # Process tasks
    for task_name, task_config in cfg.tasks.items():
        if 'output_size' not in task_config:
            task_config.output_size = 1
        if 'type' not in task_config:
            task_config.type = 'classification'
        if 'class_names' not in task_config:
            task_config.class_names = []
        if 'loss_weight' not in task_config:
            task_config.loss_weight = 1.0
    
    # Convert to structured config
    OmegaConf.set_struct(cfg, True)
    
    # Create directories if they don't exist
    Path(cfg.base.log_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.base.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    return cfg



def save_config(config, path):
    """Save configuration to file

    Args:
        config (OmegaConf.DictConfig): Configuration to save
        path (str): Path to save the configuration file
    """
    # Ensure the directory exists
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # Save the config to the specified path
    OmegaConf.save(config, path)
