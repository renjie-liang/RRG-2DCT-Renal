import torch
import torch.nn as nn
import torchvision.models as models

class MultiTaskResNet(nn.Module):
    """Multi-task ResNet model for CT image analysis"""
    
    def __init__(self, config):
        super(MultiTaskResNet, self).__init__()
        self.config = config
        
        # Load base ResNet model
        if config.model.name == 'resnet18':
            base_model = models.resnet18(weights='DEFAULT' if config.model.pretrained else None)
            num_features = 512
        elif config.model.name == 'resnet34':
            base_model = models.resnet34(weights='DEFAULT' if config.model.pretrained else None)
            num_features = 512
        elif config.model.name == 'resnet50':
            base_model = models.resnet50(weights='DEFAULT' if config.model.pretrained else None)
            num_features = 2048
        elif config.model.name == 'resnet101':
            base_model = models.resnet101(weights='DEFAULT' if config.model.pretrained else None)
            num_features = 2048
        elif config.model.name == 'resnet152':
            base_model = models.resnet152(weights='DEFAULT' if config.model.pretrained else None)
            num_features = 2048
        else:
            raise ValueError(f"Unsupported model: {config.model.name}")


        # Modify first conv layer to accept 1-channel input
        original_first_conv = base_model.conv1
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, original_first_conv.out_channels,
                      kernel_size=original_first_conv.kernel_size,
                      stride=original_first_conv.stride,
                      padding=original_first_conv.padding,
                      bias=original_first_conv.bias),
            *list(base_model.children())[1:-2],  # Take all layers except first and last two (avgpool and fc)
            nn.AdaptiveAvgPool2d(output_size=(1,1))  # Add avg_pool back
        )
        
        # Initialize new first layer weights
        if config.model.pretrained:
            # Copy weights from original by averaging RGB channels
            with torch.no_grad():
                self.feature_extractor[0].weight.data = original_first_conv.weight.data.mean(dim=1, keepdim=True)
        
        # Create task-specific heads
        self.task_heads = nn.ModuleDict()
        for task_name, task_config in config.tasks.items():
            task_type = task_config['type']
            output_size = task_config['output_size']
            
            if task_type == 'regression':
                head = nn.Sequential(
                    nn.Linear(num_features, 256),
                    nn.ReLU(),
                    nn.Linear(256, output_size)
                )
            elif task_type == 'binary':
                head = nn.Sequential(
                    nn.Linear(num_features, 256),
                    nn.ReLU(),
                    nn.Linear(256, output_size),
                    nn.Sigmoid()
                )
            else:  # multiclass
                head = nn.Sequential(
                    nn.Linear(num_features, 256),
                    nn.ReLU(),
                    nn.Linear(256, output_size),
                    nn.LogSoftmax(dim=1)
                )
            self.task_heads[task_name] = head
    
    def forward(self, x):
        """Forward pass for single-channel CT images"""
        # Input shape: [batch, 1, height, width]
        features = self.feature_extractor(x)  # Now accepts 1-channel input
        features = features.view(features.size(0), -1)  # Flatten
        
        outputs = {}
        for task_name in self.task_heads:
            outputs[task_name] = self.task_heads[task_name](features)
        
        return outputs