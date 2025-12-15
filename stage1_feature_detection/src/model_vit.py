import torch
import torch.nn as nn
from torchvision.models.vision_transformer import VisionTransformer
from torchvision.models import vit_b_16, ViT_B_16_Weights

class MultiTaskViT(nn.Module):
    """Multi-task Vision Transformer model for CT image analysis"""
    
    def __init__(self, config):
        super(MultiTaskViT, self).__init__()
        self.config = config
        
        # Load base Vision Transformer model
        if config.PRETRAINED:
            base_model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
        else:
            base_model = vit_b_16(weights=None)
        
        # Modify the model to accept 1-channel input
        original_first_conv = base_model.conv_proj
        
        # Use the entire base model as feature extractor
        self.feature_extractor = base_model
        
        # Replace the first convolutional layer to accept 1-channel input
        self.feature_extractor.conv_proj = nn.Conv2d(
            1,  # single channel input
            original_first_conv.out_channels,
            kernel_size=original_first_conv.kernel_size,
            stride=original_first_conv.stride,
            padding=original_first_conv.padding,
            bias=(original_first_conv.bias is not None)
        )
        
        # Initialize new first layer weights
        if config.PRETRAINED:
            with torch.no_grad():
                # Average RGB channel weights to initialize single channel input
                self.feature_extractor.conv_proj.weight.data = original_first_conv.weight.data.mean(dim=1, keepdim=True)
                if original_first_conv.bias is not None:
                    self.feature_extractor.conv_proj.bias.data = original_first_conv.bias.data
        
        # Remove the original classification head
        self.feature_extractor.heads = nn.Identity()
        
        # Create task-specific heads
        self._create_task_heads(base_model.hidden_dim)
    
    def _create_task_heads(self, num_features):
        """Create multi-task output heads"""
        self.task_heads = nn.ModuleDict()
        for task_name, task_config in self.config.TASKS.items():
            output_size = task_config['output_size']
            
            if task_config['type'] == 'regression':
                head = nn.Sequential(
                    nn.Linear(num_features, self.config.TASK_HEADS_HIDDEN_SIZE),
                    nn.GELU(),
                    nn.Linear(self.config.TASK_HEADS_HIDDEN_SIZE, output_size)
                )
            elif task_config['type'] == 'binary':
                head = nn.Sequential(
                    nn.Linear(num_features, self.config.TASK_HEADS_HIDDEN_SIZE),
                    nn.GELU(),
                    nn.Linear(self.config.TASK_HEADS_HIDDEN_SIZE, output_size),
                    nn.Sigmoid()
                )
            else:  # multi-class
                head = nn.Sequential(
                    nn.Linear(num_features, self.config.TASK_HEADS_HIDDEN_SIZE),
                    nn.GELU(),
                    nn.Linear(self.config.TASK_HEADS_HIDDEN_SIZE, output_size),
                    nn.LogSoftmax(dim=1)
                )
            self.task_heads[task_name] = head
    
    def forward(self, x):
        """Forward pass"""
        # Get features from ViT
        features = self.feature_extractor(x)
        
        # Apply each task head
        return {task: head(features) for task, head in self.task_heads.items()}