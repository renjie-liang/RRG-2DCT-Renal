import os 
import json
import pandas as pd


import pandas as pd
import json

# Read the Excel file
pairs_df = pd.read_excel("data/P2_raw_notes.xlsx", sheet_name='Mannual_147')

# Select specific columns
pairs_df = pairs_df[['DEID_ORDER_KEY', 'Renal_Report', 'Key_CT_Slice', 'Related_Sentences_for_Key_CT_Slice', 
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
    



mask = (
    (pairs_df['Cyst'] == False) & 
    (pairs_df['Mass'] == False) & 
    (pairs_df['Tumor'] == False)
)
pairs_df.loc[~mask, 'Lesion'] = False

pairs_df['ImageOrientationPatient'] = pairs_df['ImageOrientationPatient'].apply(lambda x: eval(x))
mask = pairs_df['ImageOrientationPatient'].apply(lambda x: x ==  [1, 0, 0, 0, 1, 0])
pairs_df = pairs_df[mask]


print(len(pairs_df))
# Save to JSON file
with open('data/2DCT_annotations.json', 'w') as f:
    json.dump(pairs_df.to_dict(orient='records'), f, indent=4)
    
