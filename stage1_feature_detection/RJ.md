cd .; CUDA_VISIBLE_DEVICES=2 python train.py configs/train_resnet_Tumor.yaml


python train.py configs/train_resnet_Exophytic.yaml

python train.py configs/train_resnet_Position.yaml
python train.py configs/train_resnet_Attenuation.yaml
python train.py configs/train_resnet_Enhencement.yaml
python train.py configs/train_resnet_Cyst.yaml
python train.py configs/train_resnet_Mass.yaml
python train.py configs/train_resnet_Tumor.yaml



CUDA_VISIBLE_DEVICES=0 python train_Size.py configs/train_resnet_Size.yaml

python train_Exophytic_ab.py configs/train_resnet_Exophytic_ab.yaml
python train_Tumor_ab.py configs/train_resnet_Tumor_ab.yaml

./saves/Position_0.7170

python infer.py saves/Position_0.7132/config.yaml
python infer.py saves/Attenuation_0.6167/config.yaml
python infer.py saves/Enhancement_0.8859/config.yaml
python infer.py saves/Mass_0.6649/config.yaml
python infer.py saves/Tumor_0.7400/config.yaml
python infer.py saves/Exophytic_1.0000/config.yaml
python infer_Size.py saves/Size_cm_0.9959/config.yaml


python train.py ./saves/Position_0.7170/config.yaml

python random_predict.py configs/train_resnet_Position.yaml
python random_predict.py configs/train_resnet_Exophytic.yaml
python random_predict.py configs/train_resnet_Attenuation.yaml
python random_predict.py configs/train_resnet_Enhencement.yaml
python random_predict.py  configs/train_resnet_Cyst.yaml
python random_predict.py  configs/train_resnet_Mass.yaml
python random_predict.py  configs/train_resnet_Tumor.yaml

srun --partition=hpg-b200 --gres=gpu:1 --nodes=1 --cpus-per-task=4 --mem=20gb --time=24:00:00 --account=xujie --qos=xujie   --pty bash -i 
srun --partition=hpg-turin --gres=gpu:1 --nodes=1 --cpus-per-task=4 --mem=20gb --time=24:00:00 --account=xujie --qos=xujie   --pty bash -i 
srun --partition=gpu --gres=gpu:1 --nodes=1 --cpus-per-task=4 --mem=20gb --time=24:00:00 --account=xujie --qos=xujie   --pty bash -i 

slurminfo -g xujie -u
sbatch run.slurm
squeue -u $USER
scancel 2851957

Todo:
1. Code the process that generate report
2. How to make a clinical evaluate







Position_0.7170
{'base': {'seed': 2025, 'num_workers': 2, 'log_dir': 'logs', 'checkpoint_dir': 'checkpoints', 'device': 'cuda', 'saves': 'saves'}, 'data': {'data_anno': 'annotations.json', 'image_dir': '/orange/xujie/liang.renjie/CTRG/OMOP/saves/Slice_SliceLocation', 'image_size': [512, 512], 'batch_size': 32, 'mask_holder': 'unknown', 'data_anno_dir': 'data/coronal/adjacent_0'}, 'training': {'epochs': 30, 'learning_rate': 0.0001, 'weight_decay': 1e-05, 'early_stopping_patience': 10, 'optimizer': 'adam', 'scheduler': {'name': 'reduce_on_plateau', 'factor': 0.1, 'patience': 5, 'mode': 'min'}}, 'model': {'name': 'resnet50', 'pretrained': True, 'unfreeze_layers': 4, 'dropout': 0.2, 'patch_size': 16, 'attention_dropout': 0.1, 'hidden_dim': None, 'mlp_dim': None, 'num_heads': None, 'clip_type': 'ViT-B/32', 'freeze_visual': True, 'gradient_checkpointing': False, 'feature_dim': 512, 'projection_dim': 256, 'task_heads': {'hidden_size': 256, 'activation': 'relu', 'dropout': 0.1}}, 'tasks': {'Position': {'type': 'binary', 'output_size': 1, 'class_names': ['left', 'right'], 'loss': 'bce_with_logits', 'loss_weight': 1.0, 'probability_threshold': 0.5}}, 'augmentation': {'value_clipping': {'min': -400, 'max': 400}, 'normalize': {'mean': 0.0, 'std': 1.0}}}

Size
{'base': {'seed': 2025, 'num_workers': 2, 'log_dir': './logs', 'checkpoint_dir': './checkpoints', 'device': 'cuda', 'saves': 'saves'}, 'data': {'data_anno': 'annotations.json', 'image_dir': '/orange/xujie/liang.renjie/CTRG/OMOP/saves/Slice_SliceLocation', 'image_size': [512, 512], 'batch_size': 16, 'mask_holder': 'unknown', 'data_anno_dir': 'data/coronal/adjacent_0'}, 'training': {'epochs': 30, 'learning_rate': 0.0001, 'weight_decay': 1e-05, 'early_stopping_patience': 10, 'optimizer': 'adam', 'scheduler': {'name': 'reduce_on_plateau', 'factor': 0.1, 'patience': 5, 'mode': 'min'}}, 'model': {'name': 'resnet18', 'pretrained': True, 'unfreeze_layers': 4, 'dropout': 0.2, 'patch_size': 16, 'attention_dropout': 0.1, 'hidden_dim': None, 'mlp_dim': None, 'num_heads': None, 'clip_type': 'ViT-B/32', 'freeze_visual': True, 'gradient_checkpointing': False, 'feature_dim': 512, 'projection_dim': 256, 'task_heads': {'hidden_size': 256, 'activation': 'relu', 'dropout': 0.1}}, 'tasks': {'Size_cm': {'type': 'regression', 'output_size': 1, 'loss': 'mse', 'loss_weight': 1.0, 'class_names': []}}, 'augmentation': {'value_clipping': {'min': -150, 'max': 200}, 'normalize': {'mean': 0.5, 'std': 0.5}}}

Exophytic
Attenuation


Enhancement
{'base': {'seed': 2025, 'num_workers': 2, 'log_dir': 'logs', 'checkpoint_dir': 'checkpoints', 'device': 'cuda', 'saves': 'saves'}, 'data': {'data_anno': 'annotations.json', 'image_dir': '/orange/xujie/liang.renjie/CTRG/OMOP/saves/Slice_SliceLocation', 'image_size': [512, 512], 'batch_size': 16, 'mask_holder': 'unknown', 'data_anno_dir': 'data/coronal/adjacent_2'}, 'training': {'epochs': 30, 'learning_rate': 0.0001, 'weight_decay': 1e-05, 'early_stopping_patience': 10, 'optimizer': 'adam', 'scheduler': {'name': 'reduce_on_plateau', 'factor': 0.1, 'patience': 5, 'mode': 'min'}}, 'model': {'name': 'resnet50', 'pretrained': True, 'unfreeze_layers': 4, 'dropout': 0.2, 'patch_size': 16, 'attention_dropout': 0.1, 'hidden_dim': None, 'mlp_dim': None, 'num_heads': None, 'clip_type': 'ViT-B/32', 'freeze_visual': True, 'gradient_checkpointing': False, 'feature_dim': 512, 'projection_dim': 256, 'task_heads': {'hidden_size': 256, 'activation': 'relu', 'dropout': 0.1}}, 'tasks': {'Enhancement': {'type': 'binary', 'output_size': 1, 'class_names': ['enhancement', 'non-enhancement'], 'loss': 'bce_with_logits', 'loss_weight': 1.0, 'probability_threshold': 0.5}}, 'augmentation': {'value_clipping': {'min': -200, 'max': 400}, 'normalize': {'mean': 0.0, 'std': 1.0}}}

Cyst
{'base': {'seed': 2025, 'num_workers': 2, 'log_dir': 'logs', 'checkpoint_dir': 'checkpoints', 'device': 'cuda', 'saves': 'saves'}, 'data': {'data_anno': 'annotations.json', 'image_dir': '/orange/xujie/liang.renjie/CTRG/OMOP/saves/Slice_SliceLocation', 'image_size': [512, 512], 'batch_size': 16, 'mask_holder': 'unknown', 'data_anno_dir': 'data/coronal/adjacent_1'}, 'training': {'epochs': 30, 'learning_rate': 0.0001, 'weight_decay': 1e-05, 'early_stopping_patience': 10, 'optimizer': 'adam', 'scheduler': {'name': 'reduce_on_plateau', 'factor': 0.1, 'patience': 5, 'mode': 'min'}}, 'model': {'name': 'resnet50', 'pretrained': True, 'unfreeze_layers': 4, 'dropout': 0.2, 'patch_size': 16, 'attention_dropout': 0.1, 'hidden_dim': None, 'mlp_dim': None, 'num_heads': None, 'clip_type': 'ViT-B/32', 'freeze_visual': True, 'gradient_checkpointing': False, 'feature_dim': 512, 'projection_dim': 256, 'task_heads': {'hidden_size': 256, 'activation': 'relu', 'dropout': 0.1}}, 'tasks': {'Cyst': {'type': 'binary', 'output_size': 1, 'class_names': [True, False], 'loss': 'bce_with_logits', 'loss_weight': 1.0, 'probability_threshold': 0.5}}, 'augmentation': {'value_clipping': {'min': -4000, 'max': 4000}, 'normalize': {'mean': 0.0, 'std': 1.0}}}

Mass
{'base': {'seed': 2025, 'num_workers': 2, 'log_dir': 'logs', 'checkpoint_dir': 'checkpoints', 'device': 'cuda', 'saves': 'saves'}, 'data': {'data_anno': 'annotations.json', 'image_dir': '/orange/xujie/liang.renjie/CTRG/OMOP/saves/Slice_SliceLocation', 'image_size': [512, 512], 'batch_size': 16, 'mask_holder': 'unknown', 'data_anno_dir': 'data/coronal/adjacent_1'}, 'training': {'epochs': 30, 'learning_rate': 0.0001, 'weight_decay': 1e-05, 'early_stopping_patience': 10, 'optimizer': 'adam', 'scheduler': {'name': 'reduce_on_plateau', 'factor': 0.1, 'patience': 5, 'mode': 'min'}}, 'model': {'name': 'resnet101', 'pretrained': True, 'unfreeze_layers': 4, 'dropout': 0.2, 'patch_size': 16, 'attention_dropout': 0.1, 'hidden_dim': None, 'mlp_dim': None, 'num_heads': None, 'clip_type': 'ViT-B/32', 'freeze_visual': True, 'gradient_checkpointing': False, 'feature_dim': 512, 'projection_dim': 256, 'task_heads': {'hidden_size': 256, 'activation': 'relu', 'dropout': 0.1}}, 'tasks': {'Mass': {'type': 'binary', 'output_size': 1, 'class_names': [True, False], 'loss': 'bce_with_logits', 'loss_weight': 1.0, 'probability_threshold': 0.5}}, 'augmentation': {'value_clipping': {'min': -150, 'max': 200}, 'normalize': {'mean': 0.0, 'std': 0.5}}}

Tumor
{'base': {'seed': 2025, 'num_workers': 2, 'log_dir': 'logs', 'checkpoint_dir': 'checkpoints', 'device': 'cuda', 'saves': 'saves'}, 'data': {'data_anno': 'annotations.json', 'image_dir': '/orange/xujie/liang.renjie/CTRG/OMOP/saves/Slice_SliceLocation', 'image_size': [512, 512], 'batch_size': 16, 'mask_holder': 'unknown', 'data_anno_dir': 'data/coronal/adjacent_2'}, 'training': {'epochs': 30, 'learning_rate': 0.0001, 'weight_decay': 1e-05, 'early_stopping_patience': 10, 'optimizer': 'adam', 'scheduler': {'name': 'reduce_on_plateau', 'factor': 0.1, 'patience': 5, 'mode': 'min'}}, 'model': {'name': 'resnet101', 'pretrained': True, 'unfreeze_layers': 4, 'dropout': 0.2, 'patch_size': 16, 'attention_dropout': 0.1, 'hidden_dim': None, 'mlp_dim': None, 'num_heads': None, 'clip_type': 'ViT-B/32', 'freeze_visual': True, 'gradient_checkpointing': False, 'feature_dim': 512, 'projection_dim': 256, 'task_heads': {'hidden_size': 256, 'activation': 'relu', 'dropout': 0.1}}, 'tasks': {'Tumor': {'type': 'binary', 'output_size': 1, 'class_names': [True, False], 'loss': 'bce_with_logits', 'loss_weight': 1.0, 'probability_threshold': 0.5}}, 'augmentation': {'value_clipping': {'min': -400, 'max': 400}, 'normalize': {'mean': 0.5, 'std': 0.5}}}




| Column      | Train                                                                            | Validation                                                |
|:------------|:---------------------------------------------------------------------------------|:----------------------------------------------------------|
| Abnormality | True (104)                                                                       | True (26)                                                 |
| Position    | right (53) / left (50) / unknown (1)                                             | right (15) / left (11)                                    |
| Exophytic   | unknown (82) / exophytic (21) / endophytic (1)                                   | unknown (20) / exophytic (5) / endophytic (1)             |
| Attenuation | hypoattenuating (39) / unknown (35) / hyperattenuating (24) / isoattenuating (6) | unknown (16) / hyperattenuating (6) / hypoattenuating (4) |
| Enhancement | unknown (73) / enhancement (21) / non-enhancement (10)                           | unknown (21) / enhancement (5)                            |
| Lesion      | True (104)                                                                       | True (26)                                                 |
| Cyst        | True (65) / False (39)                                                           | True (13) / False (13)                                    |
| Mass        | False (94) / True (10)                                                           | False (21) / True (5)                                     |
| Tumor       | False (99) / True (5)                                                            | False (24) / True (2)                                     |
| Size_cm     | Mean: 1.66 ± 0.94 | Unknown: 17                                                  | Mean: 1.85 ± 1.87 | Unknown: 1                            |

| Column      | Train                                                                            | Validation                                                                     |
|:------------|:---------------------------------------------------------------------------------|:-------------------------------------------------------------------------------|
| Abnormality | True (102)                                                                       | True (28)                                                                      |
| Position    | right (55) / left (47)                                                           | left (14) / right (13) / unknown (1)                                           |
| Exophytic   | unknown (80) / exophytic (21) / endophytic (1)                                   | unknown (22) / exophytic (5) / endophytic (1)                                  |
| Attenuation | unknown (41) / hypoattenuating (34) / hyperattenuating (22) / isoattenuating (5) | unknown (10) / hypoattenuating (9) / hyperattenuating (8) / isoattenuating (1) |
| Enhancement | unknown (75) / enhancement (19) / non-enhancement (8)                            | unknown (19) / enhancement (7) / non-enhancement (2)                           |
| Lesion      | True (102)                                                                       | True (28)                                                                      |
| Cyst        | True (61) / False (41)                                                           | True (17) / False (11)                                                         |
| Mass        | False (89) / True (13)                                                           | False (26) / True (2)                                                          |
| Tumor       | False (96) / True (6)                                                            | False (27) / True (1)                                                          |
| Size_cm     | Mean: 1.70 ± 1.26 | Unknown: 13                                                  | Mean: 1.72 ± 0.99 | Unknown: 5                                                 |

| Column      | Train                                                                            | Validation                                                                     |
|:------------|:---------------------------------------------------------------------------------|:-------------------------------------------------------------------------------|
| Abnormality | True (103)                                                                       | True (27)                                                                      |
| Position    | right (55) / left (47) / unknown (1)                                             | left (14) / right (13)                                                         |
| Exophytic   | unknown (83) / exophytic (19) / endophytic (1)                                   | unknown (19) / exophytic (7) / endophytic (1)                                  |
| Attenuation | unknown (43) / hypoattenuating (33) / hyperattenuating (23) / isoattenuating (4) | hypoattenuating (10) / unknown (8) / hyperattenuating (7) / isoattenuating (2) |
| Enhancement | unknown (72) / enhancement (21) / non-enhancement (10)                           | unknown (22) / enhancement (5)                                                 |
| Lesion      | True (103)                                                                       | True (27)                                                                      |
| Cyst        | True (61) / False (42)                                                           | True (17) / False (10)                                                         |
| Mass        | False (91) / True (12)                                                           | False (24) / True (3)                                                          |
| Tumor       | False (98) / True (5)                                                            | False (25) / True (2)                                                          |
| Size_cm     | Mean: 1.75 ± 1.29 | Unknown: 14                                                  | Mean: 1.55 ± 0.81 | Unknown: 4                                                 |

| Column      | Train                                                                            | Validation                                                                     |
|:------------|:---------------------------------------------------------------------------------|:-------------------------------------------------------------------------------|
| Abnormality | True (104)                                                                       | True (26)                                                                      |
| Position    | right (55) / left (48) / unknown (1)                                             | left (13) / right (13)                                                         |
| Exophytic   | unknown (81) / exophytic (22) / endophytic (1)                                   | unknown (21) / exophytic (4) / endophytic (1)                                  |
| Attenuation | unknown (44) / hypoattenuating (32) / hyperattenuating (24) / isoattenuating (4) | hypoattenuating (11) / unknown (7) / hyperattenuating (6) / isoattenuating (2) |
| Enhancement | unknown (77) / enhancement (22) / non-enhancement (5)                            | unknown (17) / non-enhancement (5) / enhancement (4)                           |
| Lesion      | True (104)                                                                       | True (26)                                                                      |
| Cyst        | True (59) / False (45)                                                           | True (19) / False (7)                                                          |
| Mass        | False (91) / True (13)                                                           | False (24) / True (2)                                                          |
| Tumor       | False (98) / True (6)                                                            | False (25) / True (1)                                                          |
| Size_cm     | Mean: 1.75 ± 1.28 | Unknown: 15                                                  | Mean: 1.53 ± 0.83 | Unknown: 3                                                 |

| Column      | Train                                                                            | Validation                                                                     |
|:------------|:---------------------------------------------------------------------------------|:-------------------------------------------------------------------------------|
| Abnormality | True (104)                                                                       | True (26)                                                                      |
| Position    | left (52) / right (51) / unknown (1)                                             | right (17) / left (9)                                                          |
| Exophytic   | unknown (82) / exophytic (21) / endophytic (1)                                   | unknown (20) / exophytic (5) / endophytic (1)                                  |
| Attenuation | unknown (41) / hypoattenuating (34) / hyperattenuating (24) / isoattenuating (5) | unknown (10) / hypoattenuating (9) / hyperattenuating (6) / isoattenuating (1) |
| Enhancement | unknown (76) / enhancement (21) / non-enhancement (7)                            | unknown (18) / enhancement (5) / non-enhancement (3)                           |
| Lesion      | True (104)                                                                       | True (26)                                                                      |
| Cyst        | True (63) / False (41)                                                           | True (15) / False (11)                                                         |
| Mass        | False (92) / True (12)                                                           | False (23) / True (3)                                                          |
| Tumor       | False (98) / True (6)                                                            | False (25) / True (1)                                                          |
| Size_cm     | Mean: 1.69 ± 1.22 | Unknown: 13                                                  | Mean: 1.76 ± 1.14 | Unknown: 5                                                 |