import os 
import json
from sklearn.model_selection import train_test_split
import pandas as pd



import pandas as pd
import json
from src.utils import load_json, save_json




# Read the JSON file


# Convert to DataFrame
def statistic_dataset(data_path):
    data = load_json(data_path)

    # Define columns of interest
    labels_columns = ['Abnormality', 'Position', 'Exophytic', 'Attenuation',
                     'Enhancement', 'Lesion', 'Cyst', 'Mass', 'Tumor']
    train_set = pd.DataFrame(data['train'])
    val_set = pd.DataFrame(data['val'])

    # Create a summary table
    summary = []
    for column in labels_columns:
        train_counts = train_set[column].value_counts(dropna=False).to_dict()
        val_counts = val_set[column].value_counts(dropna=False).to_dict()
        summary.append({
            'Column': column,
            'Train': " / ".join([f"{k} ({v})" for k, v in train_counts.items()]),
            'Validation': " / ".join([f"{k} ({v})" for k, v in val_counts.items()])
        })

    # Handle Size_cm statistics
    def get_size_stats(df, col_name='Size_cm'):
        if col_name not in df.columns:
            return "N/A"
        
        # Count unknown values (either string 'unknown' or NaN/None)
        unknown_count = df[col_name].apply(lambda x: str(x).lower() == 'unknown' if pd.notna(x) else True).sum()
        
        # Filter numeric values (excluding unknown/NaN)
        numeric_values = pd.to_numeric(df[col_name], errors='coerce')
        numeric_values = numeric_values.dropna()

        if len(numeric_values) == 0:
            return f"Unknown: {unknown_count}"
        
        mean_val = numeric_values.mean()
        std_val = numeric_values.std()
        return f"Mean: {mean_val:.2f} ± {std_val:.2f} | Unknown: {unknown_count}"

    summary.append({
        'Column': 'Size_cm',
        'Train': get_size_stats(train_set),
        'Validation': get_size_stats(val_set)
    })

    # Add unique patient count
    summary.append({
        'Column': 'Unique Patients',
        'Train': train_set['deid_patient_key'].nunique(),
        'Validation': val_set['deid_patient_key'].nunique()
    })

    # Convert to DataFrame and print
    summary_df = pd.DataFrame(summary)
    print(summary_df.to_markdown(index=False))

if __name__ == '__main__':
    data_path = 'data/coronal/adjacent_0/annotation_coronal_fold_0.json'


    data = load_json(data_path)
    data['train'].extend(data['val'])
    save_json(data, 'tmp.json')
    statistic_dataset(data_path='tmp.json')








    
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



# # # First split into train (80%) and temp (20%)
# # train_df, temp_df = train_test_split(pairs_ori, test_size=0.2, random_state=2025)

# # # Then split temp into val (50%) and test (50%) → 10% each of total
# # val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=2025)

# # # Convert DataFrames to dictionaries
# # split_dict = {
# #     'train': train_df.to_dict(orient='records'),
# #     'val': val_df.to_dict(orient='records'),
# #     'test': test_df.to_dict(orient='records')
# # }

# # Save to JSON
# with open('saves/2d_pairs/2DCT_annotations.json', 'w') as f:
#     json.dump(split_dict, f, indent=4)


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
