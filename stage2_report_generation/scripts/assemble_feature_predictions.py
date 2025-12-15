from src.utils import load_json, save_json
from pathlib import Path
from tqdm import tqdm

# Define annotation directory and prediction results dictionary
# Update these paths with your actual data locations
gt_anno_dir = Path('/path/to/annotation_data')

res_dict = {'Position': Path('/path/to/feature_predictions/Position'),
            'Size_cm': Path('/path/to/feature_predictions/Size_cm'),
            'Exophytic': Path('/path/to/feature_predictions/Exophytic'),
            'Attenuation': Path('/path/to/feature_predictions/Attenuation'),
            'Enhancement': Path('/path/to/feature_predictions/Enhancement'),
            'Cyst': Path('/path/to/feature_predictions/Cyst'),
            'Mass': Path('/path/to/feature_predictions/Mass'),
            'Tumor': Path('/path/to/feature_predictions/Tumor'),
            }

    
# 遍历所有fold
for n in range(0, 5):
    gt_anno_fold = gt_anno_dir / f'annotation_coronal_fold_{n}.json'
    anno = load_json(gt_anno_fold)

    # 遍历预测结果字典
    for k in res_dict:
        pred_path = res_dict[k] / f'prediction_fold_{n}.json'
        predictions = load_json(pred_path)

        # 更新注释数据中的预测字段
        for row in anno['val']:
            order_key = row['DEID_ORDER_KEY']
            pred = predictions[str(order_key)][f'Predict_{k}']
            row.update({f'Predict_{k}': pred})

    # 将更新后的注释数据保存到新的文件中
    output_path = Path('data/detection_results') / f'annotation_fold_{n}.json'
    save_json(anno, output_path)