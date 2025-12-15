import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
    auc
)


class AnomalyDetectionResNet(nn.Module):
    """ResNet-based anomaly detection model"""
    
    def __init__(self, config):
        super(AnomalyDetectionResNet, self).__init__()
        self.config = config
        
        # Load base ResNet model (same as before)
        if config.model.name == 'resnet18':
            base_model = models.resnet18(weights='DEFAULT' if config.model.pretrained else None)
            num_features = 512
        elif config.model.name == 'resnet34':
            base_model = models.resnet34(weights='DEFAULT' if config.model.pretrained else None)
            num_features = 512
        elif config.model.name == 'resnet50':
            base_model = models.resnet50(weights='DEFAULT' if config.model.pretrained else None)
            num_features = 2048
        else:
            raise ValueError(f"Unsupported model: {config.model.name}")

        # Modify first conv layer to accept 1-channel input
        original_first_conv = base_model.conv1
        self.encoder = nn.Sequential(
            nn.Conv2d(1, original_first_conv.out_channels,
                      kernel_size=original_first_conv.kernel_size,
                      stride=original_first_conv.stride,
                      padding=original_first_conv.padding,
                      bias=original_first_conv.bias),
            *list(base_model.children())[1:-2],
            nn.AdaptiveAvgPool2d(output_size=(1,1)))
        
        # Initialize new first layer weights
        if config.model.pretrained:
            with torch.no_grad():
                self.encoder[0].weight.data = original_first_conv.weight.data.mean(dim=1, keepdim=True)
        
        self.decoder = nn.Sequential(
            nn.Linear(num_features, 4096),
            nn.ReLU(),
            nn.Linear(4096, 8192),
            nn.ReLU(),
            nn.Linear(8192, 128 * 128 * 1),  # 明确输出通道数=1（可调整）
            nn.ReLU(),
            nn.Unflatten(1, (1, 128, 128)),  # 形状转为 [B, 1, 128, 128]
            
            # 转置卷积上采样路径
            nn.ConvTranspose2d(1, 64, kernel_size=4, stride=2, padding=1),  # [B, 64, 256, 256]
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # [B, 32, 512, 512]
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),                     # [B, 1, 512, 512]
            nn.Sigmoid()
        )
        # Anomaly scoring head
        self.anomaly_scorer = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """Forward pass with reconstruction and anomaly score"""
        # Encode
        features = self.encoder(x)
        features = features.view(features.size(0), -1)
        
        # Reconstruct
        reconstruction = self.decoder(features)
        reconstruction = reconstruction.view(x.size(0), 1, x.size(2), x.size(3))
        
        # Anomaly score
        anomaly_score = self.anomaly_scorer(features)
        
        outputs = {}
        for task_name in self.config.tasks:
            outputs[task_name] = {
            'reconstruction': reconstruction,
            'anomaly_score': anomaly_score
        }
        
        return outputs

import torch
import numpy as np
from sklearn.metrics import precision_score, recall_score, roc_auc_score, average_precision_score, f1_score


import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import torch.nn.functional as F

class AnomalyDetectionMetrics:
    def __init__(self, config):
        self.config = config
        self.anomaly_scores = []
        self.true_labels = []
        # Store per-pixel reconstruction errors for valid regions only
        self.valid_reconstruction_errors = []
        
    def update(self, outputs, images, labels, masks, image_names):
        # Convert masks to binary (1=valid, 0=invalid)
        valid_masks = masks['Exophytic'].float()  # Assuming mask is 1 for valid, 0 for invalid

        # --- Anomaly Scores (image-level) ---
        # Only consider samples where at least some region is valid
        batch_mask = valid_masks.view(valid_masks.size(0), -1).mean(dim=1) > 0  # [B]
        
        # Store anomaly scores and labels only for valid samples
        valid_scores = outputs['anomaly_score'][batch_mask].cpu().detach().numpy()
        valid_labels = labels['Exophytic'][batch_mask].cpu().detach().numpy()
        
        self.anomaly_scores.extend(valid_scores)
        self.true_labels.extend(valid_labels)
        
        # --- Reconstruction Error (pixel-level) ---
        # Calculate per-pixel error
        rec_err = F.mse_loss(
            outputs['reconstruction'],
            images,
            reduction='none'
        )  # Shape: [B, C, H, W]
        
        # Apply mask and compute mean error per valid pixel
        for i in range(rec_err.shape[0]):
            if batch_mask[i]:  # Only process valid samples
                # Flatten spatial dimensions
                sample_err = rec_err[i].mean(dim=0)  # Average over channels -> [H, W]
                sample_mask = valid_masks[i].squeeze()  # [H, W]
                
                # Only consider pixels where mask=1
                masked_err = sample_err[sample_mask > 0]
                if len(masked_err) > 0:
                    self.valid_reconstruction_errors.append(masked_err.mean().item())
    
    def compute(self, print_mismatch=False):
        metrics = {}
        
        # Reconstruction error (only valid pixels)
        if self.valid_reconstruction_errors:
            metrics['reconstruction_error'] = np.mean(self.valid_reconstruction_errors)
        else:
            metrics['reconstruction_error'] = np.nan
        
        # Classification metrics (only if we have both classes)
        if len(self.true_labels) > 0 and len(np.unique(self.true_labels)) > 1:
            try:
                # Convert anomaly scores to binary predictions using 0.5 as threshold (you can adjust this)
                binary_preds = (np.array(self.anomaly_scores) >= 0.08).astype(int)
                true_labels = np.array(self.true_labels)
                
                print(true_labels)
                print(binary_preds.flatten())
                print(np.array(self.anomaly_scores).round(2).flatten())

                # breakpoint()
                # AUC-ROC
                metrics['auroc'] = roc_auc_score(true_labels, self.anomaly_scores)
                
                # Average Precision (AP)
                metrics['ap'] = average_precision_score(true_labels, self.anomaly_scores)
                
                # Precision, Recall, F1
                metrics['precision'] = precision_score(true_labels, binary_preds)
                metrics['recall'] = recall_score(true_labels, binary_preds)
                metrics['f1'] = f1_score(true_labels, binary_preds)
                
                # Confusion Matrix (optional, can be logged separately)
                tn, fp, fn, tp = confusion_matrix(true_labels, binary_preds).ravel()
                # metrics['confusion_matrix'] = {
                #     'true_negative': tn,
                #     'false_positive': fp,
                #     'false_negative': fn,
                #     'true_positive': tp
                # }
                
                # PR-AUC (Precision-Recall AUC, alternative to AP)
                precision, recall, _ = precision_recall_curve(true_labels, self.anomaly_scores)
                metrics['pr_auc'] = auc(recall, precision)
                
            except ValueError as e:
                print(f"Error computing metrics: {e}")
                # Set all metrics to NaN if error occurs
                for metric in ['auroc', 'ap', 'precision', 'recall', 'f1', 'pr_auc']:
                    metrics[metric] = np.nan
                # metrics['confusion_matrix'] = None
        else:
            # Set all metrics to NaN if not enough classes
            for metric in ['auroc', 'ap', 'precision', 'recall', 'f1', 'pr_auc']:
                metrics[metric] = np.nan
            # metrics['confusion_matrix'] = None
        
        return metrics


def compute_loss(outputs, images, labels, masks, config):
    """Compute anomaly detection loss with masking"""
    # Apply mask to filter out invalid regions
    valid_mask = masks.float()  # Assuming mask is 1 for valid, 0 for invalid
    
    # Reconstruction loss (MSE) with masking
    reconstruction_error = F.mse_loss(
        outputs['reconstruction'], 
        images,
        reduction='none'
    ).mean(dim=(1, 2, 3))  # Shape: [B, C, H, W]
    
    # Apply mask to reconstruction error
    reconstruction_loss = (reconstruction_error * valid_mask).sum() / valid_mask.sum()
    
    # Anomaly score loss with masking
    # Assuming labels is per-image label (not per-pixel)
    # We only mask if the sample is valid (mask is not all zeros)
    batch_mask = (valid_mask.view(valid_mask.size(0), -1).mean(dim=1) > 0) # [B]
    
    # Only compute loss for valid samples
    # print(outputs['anomaly_score'][batch_mask])
    # print(labels.float().unsqueeze(1)[batch_mask])
    if batch_mask.any():
        anomaly_loss = F.binary_cross_entropy(
            outputs['anomaly_score'][batch_mask],
            labels.float().unsqueeze(1)[batch_mask]
        )
    else:
        anomaly_loss = torch.tensor(0.0, device=images.device)
    
    # Combine losses
    task_name = next(iter(config.tasks.keys()))

    total_loss = config.tasks[task_name].reconstruction_weight * reconstruction_loss + \
                 config.tasks[task_name].anomaly_weight * anomaly_loss
    
    # print(reconstruction_loss)
    # print(anomaly_loss)
    return total_loss, {
        'reconstruction_loss': reconstruction_loss.item(),
        'anomaly_loss': anomaly_loss.item()
    }