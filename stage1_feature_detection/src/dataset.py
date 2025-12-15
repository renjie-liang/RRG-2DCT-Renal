import torch
from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
import json
from torchvision import transforms
import torch

class CTDataset(Dataset):
    """CT image dataset with multi-task labels"""
    
    def __init__(self, config, split=None, transform=None):
        """Initialize dataset
        
        Args:
            config (Config): Configuration object
            split (str): Data split ('train', 'val', or 'test')
            transform (callable, optional): Optional transform to apply
        """
        self.config = config
        # self.split = split  # 保存split信息
        self.transform = transform
        self.mode = None  # 初始化为None，后续通过set_mode设置

        # Load metadata file
        with open(config.data.data_anno, 'r') as f:
            annos = json.load(f)

        if split is None:
            self.metadata = annos
        else:
            self.metadata = annos[split]

        # with open(os.path.join(config.DATA_DIR, f'{split}_metadata.json'), 'r') as f:
        #     self.metadata = json.load(f)
        # Get all image paths
        self.image_paths = [os.path.join(config.data.image_dir, x['2D_IMAGE_NPY']) for x in self.metadata]
        # breakpoint()
        # Load all labels
        self.labels = []
        for item in self.metadata:
            label = {}
            for task in config.tasks:
                # Handle missing labels
                if task in item:
                    label[task] = item[task]
                else:
                    label[task] = None  # Mark as missing
            self.labels.append(label)
    
        self.label_mappings = {}
        for task_name, task_config in config.tasks.items():
            if task_config['type'] in ['multiclass', 'binary', 'anomaly_detection'] and task_config['class_names'] is not None:
                # 为每个分类任务创建 {label: index} 的映射
                self.label_mappings[task_name] = {
                    label: idx for idx, label in enumerate(task_config['class_names'])
                }


    def __len__(self):
        """Get number of samples in dataset"""
        return len(self.metadata)
    
    def __getitem__(self, idx):
        """Get single sample by index
        
        Args:
            idx (int): Sample index
            
        Returns:
            tuple: (image, labels, masks) where masks indicate valid labels
        """
        # Load image

        row = self.metadata[idx]

        image_path = self.image_paths[idx]
        image = np.load(image_path)  # Assuming numpy array format
        
        order_keys = row['DEID_ORDER_KEY']
        # Apply transforms
        # print(self.transform)
        # print(image.min(), image.max())
        if self.transform:
            image = self.transform(image)
        # print(image.min(), image.max())
        # print(np.array(image).min(), np.array(image).max())
        
        # Get labels and create masks for missing labels
        original_labels = self.labels[idx]  # 例如 {'position': 'left', 'vertical_plan': 'interpolar'}
        labels = {}
        masks = {}
        
        for task_name, task_config in self.config.tasks.items():
            task_type = task_config['type']
            # raw_value = original_labels.get(task_name, None)
            raw_value = original_labels[task_name]

            # 处理缺失标签
            if raw_value == self.config.data.mask_holder:
                masks[task_name] = 0
                # 填充虚拟值 (不会被计算loss)
                labels[task_name] = torch.tensor(0, dtype=torch.long if task_type != 'regression' else torch.float32)
                continue
                
            masks[task_name] = 1
            
            # 处理回归任务
            # print(self.label_mappings)

            if task_type == 'regression':
                labels[task_name] = torch.tensor(float(raw_value), dtype=torch.float32)
            # 处理分类任务
            elif task_type == 'binary':
                class_idx = self.label_mappings[task_name][raw_value]
                labels[task_name] = torch.tensor(class_idx, dtype=torch.long)
            elif task_type == 'multiclass':
                class_idx = self.label_mappings[task_name][raw_value]
                labels[task_name] = torch.tensor(class_idx, dtype=torch.long)
            elif task_type == 'anomaly_detection':
                class_idx = self.label_mappings[task_name][raw_value]
                labels[task_name] = torch.tensor(class_idx, dtype=torch.long)
            else:
                raise

        return order_keys, image_path, image, labels, masks
    


def create_dataset_cv(config):
    """Create dataset for a specific split
    
    Args:
        config (Config): Configuration object
        
    Returns:
        CTDataset: Configured dataset for the specified split
    """
    # Initialize augmentation transforms


    # Initialize transforms
    # from .model_transforms import CTTransforms
    # ct_transforms = CTTransforms(config)

    # transform = {'train': ct_transforms.get_train_transforms(),
    #              'val': ct_transforms.get_val_transforms()}
    # Create dataset instance
    dataset = CTDataset(config=config)
    return dataset


