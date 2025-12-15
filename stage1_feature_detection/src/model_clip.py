import torch
import torch.nn as nn
from clip import load as load_clip

class MultiTaskCLIP(nn.Module):
    """Multi-task CLIP model for CT image analysis"""
    
    def __init__(self, config):
        super(MultiTaskCLIP, self).__init__()
        self.config = config
        
        # Load base CLIP model
        self.clip_model, _ = load_clip("ViT-B/32" if config.CLIP_TYPE is None else config.CLIP_TYPE, 
                                     device="cpu", jit=False)
        
        # Modify input processing for single-channel images
        self.input_conv = nn.Conv2d(1, 3, kernel_size=1)  # Simple 1->3 channel conversion
        nn.init.constant_(self.input_conv.weight, 1.0/3)  # Equal weighting
        nn.init.zeros_(self.input_conv.bias)
        
        # Freeze CLIP parameters if needed
        if config.FREEZE_VISUAL:
            for param in self.clip_model.visual.parameters():
                param.requires_grad = False
        
        # Get feature dimension
        if hasattr(self.clip_model.visual, 'output_dim'):
            self.num_features = self.clip_model.visual.output_dim
        else:
            self.num_features = self.clip_model.visual.transformer.width
        
        # Create task-specific heads
        self.task_heads = nn.ModuleDict()
        for task_name, task_config in config.TASKS.items():
            task_type = task_config['type']
            output_size = task_config['output_size']
            
            if task_type == 'regression':
                head = nn.Sequential(
                    nn.Linear(self.num_features, 256),
                    nn.ReLU(),
                    nn.Dropout(config.TASK_DROPOUT),
                    nn.Linear(256, output_size)
                )
            elif task_type == 'binary':
                head = nn.Sequential(
                    nn.Linear(self.num_features, 256),
                    nn.ReLU(),
                    nn.Dropout(config.TASK_DROPOUT),
                    nn.Linear(256, output_size),
                    nn.Sigmoid()
                )
            else:  # multiclass
                head = nn.Sequential(
                    nn.Linear(self.num_features, 256),
                    nn.ReLU(),
                    nn.Dropout(config.TASK_DROPOUT),
                    nn.Linear(256, output_size),
                    nn.LogSoftmax(dim=1)
                )
            self.task_heads[task_name] = head
    
    def forward(self, x):
        """Forward pass for single-channel CT images"""
        # Input shape: [batch, 1, height, width]
        
        # Convert 1-channel to 3-channel
        x = self.input_conv(x)
        
        # Get visual features from CLIP
        x = self.clip_model.visual(x)
        
        # If features are 2D (for CNN-based CLIP), flatten
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        
        # Get task-specific outputs
        outputs = {}
        for task_name in self.task_heads:
            outputs[task_name] = self.task_heads[task_name](x)
        
        return outputs