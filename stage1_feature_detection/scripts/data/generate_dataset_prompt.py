import os 
import json
from sklearn.model_selection import train_test_split
import pandas as pd


import pandas as pd
import json

# Read the Excel file
pairs_df = pd.read_excel("data/P2_raw_notes.xlsx", sheet_name='Prompt4')
# pairs_df = pd.read_excel("data/P2_raw_notes_mannual.xlsx", sheet_name='Mannual')
pairs_df = pairs_df[:49]

# Select specific columns
pairs_df = pairs_df[['DEID_ORDER_KEY', 'Renal_Report', 'Key_CT_Slice', 'Related_Sentences_for_Key_CT_Slice', 
            'Abnormality', 'Position', 'Size_cm', 'Exophytic', 'Attenuation',
            'Enhancement', 'Lesion', 'Cyst', 'Mass', 'Tumor', 'ImageOrientationPatient']]
# pairs_df = pairs_df.fillna('unkown')  # Fill with string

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
            raise ValueError(f"Cannot convert string '{value}' to boolean")
    elif isinstance(value, (int, float)):
        if value == 1 or value == 1.0:
            return True
        elif value == 0 or value == 0.0:
            return False
        else:
            raise ValueError(f"Cannot convert number '{value}' to boolean")
    else:
        raise TypeError(f"Unsupported type for conversion to boolean: {type(value)}")
    

labels_columns = ['Abnormality', 'Lesion', 'Cyst', 'Mass', 'Tumor']
for column in labels_columns:
    pairs_df[column] = pairs_df[column].apply(convert_to_bool)
    


mask = (
    (pairs_df['Cyst'] == False) & 
    (pairs_df['Mass'] == False) & 
    (pairs_df['Tumor'] == False)
)
pairs_df.loc[~mask, 'Lesion'] = False



desired_orientation = [1, 0, 0, 0, 1, 0]
mask = pairs_df['ImageOrientationPatient'].apply(lambda x: eval(x) != desired_orientation)
pairs_df = pairs_df[mask]


print(len(pairs_df))

# Save to JSON file
with open('data/2DCT_annotations_prompt3.json', 'w') as f:
    json.dump(pairs_df.to_dict(orient='records'), f, indent=4)
    



# # First split into train (80%) and temp (20%)
# train_df, temp_df = train_test_split(pairs_ori, test_size=0.2, random_state=2025)

# # Then split temp into val (50%) and test (50%) → 10% each of total
# val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=2025)

# # Convert DataFrames to dictionaries
# split_dict = {
#     'train': train_df.to_dict(orient='records'),
#     'val': val_df.to_dict(orient='records'),
#     'test': test_df.to_dict(orient='records')
# }

# Save to JSON


# dir_list = os.listdir("saves/2d_HU_array")
# dir_list = [int(i) for i in dir_list]
# pairs_ori = pairs_ori[pairs_ori['DEID_ORDER_KEY'].isin(dir_list)]
# pairs_ori = pairs_ori.fillna('-')  # Fill with string
# pairs_ori['size'] = pairs_ori['size'].replace('subcentimeter', 0.5)
# pairs_ori['exophytic'] = pairs_ori['exophytic'].replace('exophytic', 'T')

# column_rename_dict = {
#     'Coronal plane': 'coronal_plane',
#     'Vertical Plan': 'vertical_plan',
#     'Lesion': 'lesion',
#     'Cyst': 'cyst',
#     'Mass': 'mass'  
# }

# Apply the renaming
# pairs_ori.rename(columns=column_rename_dict, inplace=True)


# print(pairs_ori.columns)
# breakpoint()

# For all columns
# for column in ['position', 'size', 'exophytic',  'coronal_plane', 'vertical_plan', 'lesion', 'cyst', 'mass']:
#     print(f"\nColumn: {column}")
#     print(pairs_ori[column].value_counts(dropna=False))  # Includes NaN if any remain
# For specific columns
# print(pairs_ori['your_column_name'].value_counts(dropna=False))


# breakpoint()
# # First split into train (80%) and temp (20%)
# train_df, temp_df = train_test_split(pairs_ori, test_size=0.2, random_state=2025)

# # Then split temp into val (50%) and test (50%) → 10% each of total
# val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=2025)
