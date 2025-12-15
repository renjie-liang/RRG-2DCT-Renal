import torch
from torchvision import transforms
import numpy as np
import random
import torchvision.transforms.functional as F



class CTTransforms:
    """CT image transformations and augmentations"""
    
    def __init__(self, config):
        """Initialize with configuration
        
        Args:
            config (Config): Configuration object
        """
        self.config = config


    def get_train_transforms(self):
        aug_config = self.config.augmentation
        transform_list = []
        
        # 1. 转换为 Tensor（如果输入是 numpy 或 PIL）
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Lambda(lambda x: x.to(torch.float32)))  # 显式指定 float32

        # 2. 值裁剪（Clipping）
        if 'value_clipping' in aug_config:
            min_val = aug_config['value_clipping'].get('min', -500)
            max_val = aug_config['value_clipping'].get('max', 500)
            transform_list.append(transforms.Lambda(lambda x: x.clamp(min_val, max_val)))
        

        image_size = self.config.data.image_size

        # 3. 处理图像大小
        def resize_or_crop(img):
            padding_value = img.min()
            _, h, w = img.shape  # img shape is (C, H, W)
            target_h, target_w = image_size
            
            # Padding if smaller
            pad_h = max(target_h - h, 0)
            pad_w = max(target_w - w, 0)
            if pad_h > 0 or pad_w > 0:
                padding = [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2]  # [left, right, top, bottom]
                image = F.pad(image, padding, value=padding_value)
            elif h > target_h or w > target_w:
                img = F.center_crop(img, (target_h, target_w))
            return img
        transform_list.append(transforms.Lambda(lambda x: resize_or_crop(x)))



        # 4. 缩放到 [0,1] 或 [-1,1]（推荐）
        # transform_list.append(transforms.Lambda(lambda x: (x - min_val) / (max_val - min_val)))  # [0,1]
        # 或
        transform_list.append(transforms.Lambda(lambda x: 2 * ((x - min_val) / (max_val - min_val)) - 1))  # [-1,1]
        

        # 4. 标准化（可选）
        if 'normalize' in aug_config:
            norm = aug_config['normalize']
            transform_list.append(transforms.Normalize(
                mean=norm.get('mean', [0.5]),  # 如果之前缩放到 [0,1]，这里 mean=0.5 可能更合适
                std=norm.get('std', [0.5])
            ))
        return transforms.Compose(transform_list)
    

    def get_val_transforms(self):
        """Get validation transformations
        
        Returns:
            torchvision.transforms.Compose: Composition of transforms
        """
        aug_config = self.config.augmentation
        transform_list = []
        
        # 1. 转换为 Tensor（如果输入是 numpy 或 PIL）
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Lambda(lambda x: x.to(torch.float32)))  # 显式指定 float32

        # 2. 值裁剪（Clipping）
        if 'value_clipping' in aug_config:
            min_val = aug_config['value_clipping'].get('min', -500)
            max_val = aug_config['value_clipping'].get('max', 500)
            transform_list.append(transforms.Lambda(lambda x: x.clamp(min_val, max_val)))
        

        image_size = self.config.data.image_size

        # 3. 处理图像大小
        def resize_or_crop(img):
            _, h, w = img.shape  # img shape is (C, H, W)
            target_h, target_w = image_size
            if h < target_h or w < target_w:
                # 放大
                img = F.resize(img, (target_h, target_w))
            elif h > target_h or w > target_w:
                # 从中心裁剪
                img = F.center_crop(img, (target_h, target_w))
            return img
        transform_list.append(transforms.Lambda(lambda x: resize_or_crop(x)))


        # 3. 缩放到 [0,1] 或 [-1,1]（推荐）
        # transform_list.append(transforms.Lambda(lambda x: (x - min_val) / (max_val - min_val)))  # [0,1]
        # 或
        transform_list.append(transforms.Lambda(lambda x: 2 * ((x - min_val) / (max_val - min_val)) - 1))  # [-1,1]
        
        
        # 4. 标准化（可选）
        if 'normalize' in aug_config:
            norm = aug_config['normalize']
            transform_list.append(transforms.Normalize(
                mean=norm.get('mean', [0.5]),  # 如果之前缩放到 [0,1]，这里 mean=0.5 可能更合适
                std=norm.get('std', [0.5])
            ))
        
        
        return transforms.Compose(transform_list)
    
    @staticmethod
    def random_window(image, min_win=-100, max_win=400):
        """Randomly adjust CT window level/width
        
        Args:
            image (np.ndarray): Input CT image
            min_win (int): Minimum window level
            max_win (int): Maximum window level
            
        Returns:
            np.ndarray: Window-adjusted image
        """
        if random.random() > 0.5:
            return image
        level = random.uniform(min_win, max_win)
        width = random.uniform(50, max_win - min_win)
        min_val = level - width / 2
        max_val = level + width / 2
        image = np.clip(image, min_val, max_val)
        image = (image - min_val) / (max_val - min_val)
        return image