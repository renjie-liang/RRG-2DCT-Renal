import re
import pandas as pd
from src.utils import save_json
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from skmultilearn.model_selection import iterative_train_test_split, IterativeStratification
from statistic_dataset import statistic_dataset

# 统计函数
def report_stats(name, df, k='DEID_ORDER_KEY' ):
    print(f"{name}:")
    print(f"  Number of samples (DEID_ORDER_KEY): {df[k].nunique()}")
    print(f"  Number of annotation (DEID_ORDER_KEY): {len(df[k])}")
    if 'deid_patient_key' in df.columns:
        print(f"  Number of patients (deid_patient_key): {df['deid_patient_key'].nunique()}")
    print("")


def adjacent_filename(filename, offset):
    """生成增强文件名（如 184 → 185, 186）"""
    match = re.search(r'(\d+)\.(npy|png)$', filename)
    if match:
        num = int(match.group(1))
        ext = match.group(2)
        new_num = num + offset
        return filename.replace(f"{num}.{ext}", f"{new_num}.{ext}")
    return filename

def augment_adjacent(df, offset):
    augment_df = []
    for _, row in df.iterrows():
        for i in range(-offset, offset+1):
            # print(i)
            new_row = row.copy()
            new_row["2D_IMAGE_NPY"] = adjacent_filename(row["2D_IMAGE_NPY"], i)
            new_row["2D_IMAGE_PNG"] = adjacent_filename(row["2D_IMAGE_PNG"], i)
            augment_df.append(new_row)
            
    df = pd.DataFrame(augment_df)
    return df



adjacent = 0
seed = 2025

np.random.seed(seed)
# Read the Excel file
pairs_df = pd.read_excel("data/P2_raw_notes.xlsx", sheet_name='Mannual_147')

# add the patient id
note_map = pd.read_parquet('/orange/xujie/data/2024_IRB202400720_Renal_EHR/IRB202400720/Renal_Cancer_Data/Unstructured_Data/Deidentified Metadata/IRB202400720_ORDER_NARRATIVE.parquet')
pairs_df = pd.merge(pairs_df, note_map[['DEID_ORDER_KEY', 'deid_patient_key']], on='DEID_ORDER_KEY', how='left')


# Select specific columns
pairs_df = pairs_df[['DEID_ORDER_KEY', 'deid_patient_key', 'Renal_Report', 'Key_CT_Slice', 'Related_Sentences_for_Key_CT_Slice', 
            'Abnormality', 'Position', 'Size_cm', 'Exophytic', 'Attenuation',
            'Enhancement', 'Lesion', 'Cyst', 'Mass', 'Tumor',
            '2D_IMAGE_NPY', '2D_IMAGE_PNG', 'StudyDescription', 'SeriesDescription', 
            'SeriesInstanceUID', 'RescaleSlope', 'RescaleType', 'ImageOrientationPatient']]
pairs_df = pairs_df.fillna('unkown')  # Fill with string



pairs_df['Size_cm'] = pairs_df['Size_cm'].apply(lambda x: x.strip() if isinstance(x, str) else x)

# Clean the data - convert string columns to lowercase and strip whitespace
labels_columns = ['Position',  'Exophytic', 'Attenuation', 'Enhancement']
for col in labels_columns:
    pairs_df[col] = pairs_df[col].str.lower().str.strip()


def convert_to_bool(value):
    if isinstance(value, bool):
        return value  # 已经是布尔值，保持不变
    elif isinstance(value, str):
        if "false" in value.lower():
            return False
        elif "true" in value.lower():
            return True
        else:
            raise
    else:
        raise
labels_columns = ['Abnormality', 'Lesion', 'Cyst', 'Mass', 'Tumor']
for column in labels_columns:
    pairs_df[column] = pairs_df[column].apply(convert_to_bool)
    


# mask = (
#     (pairs_df['Cyst'] == False) & 
#     (pairs_df['Mass'] == False) & 
#     (pairs_df['Tumor'] == False)
# )
# pairs_df.loc[~mask, 'Lesion'] = False



pairs_df['ImageOrientationPatient'] = pairs_df['ImageOrientationPatient'].apply(lambda x: eval(x))
mask = pairs_df['ImageOrientationPatient'].apply(lambda x: x ==  [1, 0, 0, 0, 1, 0])

# print(mask)
# tmp = pairs_df[~mask]
# report_stats("annotation in no coroal view", tmp)

pairs_df = pairs_df[mask]

# keep 1 sample on both training and validation set
# Separate majority and minority classes
exophytic_minority = pairs_df[pairs_df['Exophytic'] == 'endophytic']
exophytic_majority = pairs_df[pairs_df['Exophytic'] != 'endophytic']

exophytic_majority = exophytic_majority.reset_index(drop=True) 

stratification_matrix = np.hstack([
    exophytic_majority[['Cyst', 'Mass', 'Tumor']].values,          # Multi-labels
    exophytic_majority['Attenuation'].astype('category').cat.codes.values.reshape(-1, 1),
    exophytic_majority['Enhancement'].astype('category').cat.codes.values.reshape(-1, 1)
])


k_fold = IterativeStratification(
    n_splits=5,  # Creates train/test split
    order=1,     # Importance order (1=balanced, 2=more aggressive stratification)
    random_state=seed,
    shuffle=True,
)


for idx, (train_indices, val_indices) in enumerate(k_fold.split(exophytic_majority.index.values, stratification_matrix)):
    train_df = exophytic_majority.iloc[train_indices].copy()
    val_df = exophytic_majority.iloc[val_indices].copy()

    train_df = pd.concat([train_df, exophytic_minority])
    val_df = pd.concat([val_df, exophytic_minority])

    train_df = augment_adjacent(train_df, adjacent)

    split_dict = {
        'train': train_df.to_dict(orient='records'),
        'val': val_df.to_dict(orient='records'),
    }

    # out_path = f'data/coronal_sagittal/adjacent_{adjacent}/annotation_fold_{idx}.json'
    # save_json(split_dict, out_path)
    # statistic_dataset(data_path=out_path)
    # print()




# out_path = 'data/basic/annotation_coronal.json'
# out_path = f'data/adjacent_{adjacent}/annotation_coronal_split_{seed}.json'
# out_path = 'tmp.json'


# print(len(split_dict['train']), len(split_dict['val']))

# print(f"Out Path -> {out_path}")
# print(f"Raw Samples: {len(pairs_df)} -> Train Set: {len(train_df)} and  Train Set: {len(val_df)}")



# save_json(split_dict, 'data/basic/annotation_coronal_sagittal.json')
    
# save_json(split_dict, 'data/neighbor/annotation_coronal.json')
# save_json(split_dict, 'data/neighbor/annotation_coronal_sagittal.json')

