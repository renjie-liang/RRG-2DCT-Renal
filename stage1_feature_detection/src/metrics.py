import torch
import numpy as np
from sklearn.metrics import precision_score, recall_score, roc_auc_score, mean_squared_error, f1_score, accuracy_score
np.set_printoptions(suppress=True, precision=4)

class TaskMetrics:
    """Metrics calculator for a single task"""
    
    def __init__(self, task_name, task_type, config):
        """Initialize metrics tracker
        
        Args:
            task_name (str): Name of the task
            task_type (str): Type of task ('regression', 'binary', or 'multiclass')
        """
        self.task_name = task_name
        self.task_type = task_type
        self.reset()
        self.config = config
        # self.confidence_threshold 
    
    def reset(self):
        """Reset accumulated metrics"""
        self.predictions = []
        self.targets = []
        self.masks = []
        self.image_names = []
    
    def update(self, preds, targets, masks, image_name):
        """Update with new batch of predictions
        
        Args:
            preds (torch.Tensor): Model predictions
            targets (torch.Tensor): Ground truth labels
            masks (torch.Tensor): Mask indicating valid samples
        """
        # Only consider samples where mask == 1
        valid_idx = masks == 1
        if valid_idx.sum() > 0:
            self.predictions.append(preds[valid_idx])
            self.targets.append(targets[valid_idx])
            self.masks.append(masks[valid_idx])
            self.image_names.extend([name for name, mask in zip(image_name, valid_idx) if mask])
    
    def compute(self, print_mismatch=False):
        """Compute metrics for accumulated predictions
        
        Returns:
            dict: Dictionary of computed metrics
        """
        if len(self.predictions) == 0:
            return {}  # No valid samples
        
        # Concatenate all predictions and targets
        preds = torch.cat(self.predictions).cpu().numpy()
        targets = torch.cat(self.targets).cpu().numpy()
        masks = torch.cat(self.masks).cpu().numpy()
        image_names = self.image_names
        
        metrics = {}
        
        if self.task_type == 'regression':
            # Regression metrics
            mse = mean_squared_error(targets, preds)
            metrics[f'{self.task_name}/mse'] = mse


            # print(' '.join(map(str, targets)))
            # print(' '.join(map(str, preds.flatten().round(1))))

            # print(targets)
            # print(preds.flatten().round(1))

        elif self.task_type == 'binary':
            # breakpoint()
            threshold = self.config.tasks[self.task_name].probability_threshold
            pred_classes = (preds > threshold).astype(int)

            accuracy = accuracy_score(targets, pred_classes)
            precision = precision_score(targets, pred_classes, average='macro', zero_division=0)
            recall = recall_score(targets, pred_classes, average='macro', zero_division=0)
            f1 = f1_score(targets, pred_classes, average='macro', zero_division=0)
            auc = roc_auc_score(targets, preds)

            metrics[f'{self.task_name}/auc'] = auc
            metrics[f'{self.task_name}/accuracy'] = accuracy
            metrics[f'{self.task_name}/precision'] = precision
            metrics[f'{self.task_name}/recall'] = recall
            metrics[f'{self.task_name}/f1'] = f1

            indices = np.where(pred_classes.flatten()!=targets)[0] 
            error_images = [image_names[i] for i in indices]
            # breakpoint()

            # print('Ground  Truth:', targets)
            # print('Predict Label:', pred_classes.flatten())
            # print('Error  Images:', error_images)


        elif self.task_type == 'multiclass':

            pred_classes = np.argmax(preds, axis=1)
            # Compute precision and recall
            accuracy = accuracy_score(targets, pred_classes)
            precision = precision_score(targets, pred_classes, average='macro', zero_division=0)
            recall = recall_score(targets, pred_classes, average='macro', zero_division=0)
            f1 = f1_score(targets, pred_classes, average='macro', zero_division=0)
            
            metrics[f'{self.task_name}/accuracy'] = accuracy
            metrics[f'{self.task_name}/precision'] = precision
            metrics[f'{self.task_name}/recall'] = recall
            metrics[f'{self.task_name}/f1'] = f1

            # print('Ground  Truth:', targets)
            # print('Predict Label:', pred_classes.flatten())
            # print('Predict Proba:', preds.round(2))


        elif self.task_type == 'anomaly_detection':
            # breakpoint()
            threshold = self.config.tasks[self.task_name].probability_threshold
            pred_classes = (preds > threshold).astype(int)

            accuracy = accuracy_score(targets, pred_classes)
            precision = precision_score(targets, pred_classes, average='macro', zero_division=0)
            recall = recall_score(targets, pred_classes, average='macro', zero_division=0)
            f1 = f1_score(targets, pred_classes, average='macro', zero_division=0)
            auc = roc_auc_score(targets, preds)

            metrics[f'{self.task_name}/accuracy'] = accuracy
            metrics[f'{self.task_name}/precision'] = precision
            metrics[f'{self.task_name}/recall'] = recall
            metrics[f'{self.task_name}/f1'] = f1
            metrics[f'{self.task_name}/auc'] = auc

            indices = np.where(pred_classes!=targets)[0] 
            error_images = [image_names[i] for i in indices]
            # breakpoint()

            print('Ground  Truth:', targets)
            print('Predict Label:', pred_classes.flatten())
            print('Predict Proba:', preds.flatten().round(4))
            # print('Error  Images:', error_images)

        return metrics

class MultiTaskMetrics:
    """Metrics aggregator for all tasks"""
    
    def __init__(self, config):
        """Initialize with configuration
        
        Args:
            config (Config): Configuration object
        """

        self.metrics = {
            task_name: TaskMetrics(task_name, task_config['type'], config)
            for task_name, task_config in config.tasks.items()
        }
    
    def update(self, outputs, labels, masks, images_name):
        """Update metrics for all tasks
        
        Args:
            outputs (dict): Model outputs for all tasks
            labels (dict): Ground truth labels for all tasks
            masks (dict): Masks indicating valid samples for all tasks
        """
        # breakpoint()
        for task_name in outputs:
            self.metrics[task_name].update(
                outputs[task_name].detach(),
                labels[task_name],
                masks[task_name], 
                images_name, 
            )
    
    def compute(self, print_mismatch=False):
        """Compute metrics for all tasks
        
        Returns:
            dict: Dictionary of all computed metrics
        """
        all_metrics = {}
        for task_name, metric in self.metrics.items():
            task_metrics = metric.compute(print_mismatch)
            all_metrics.update(task_metrics)
            metric.reset()  # Reset after computation
        return all_metrics