import pandas as pd
from tqdm import tqdm
from datetime import datetime, timedelta
import os
import sys
import numpy as np
import re
import warnings
from src.utils import load_json, get_logger
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import upsetplot



def plot_kidney_lesion_upset(df, cols, save_path, index='Patients'):
    plt.figure(figsize=(12, 8))
    counts = df.groupby(list(cols)).size()
    upsetplot.plot(counts, show_counts=True, include_empty_subsets=True, sort_by='degree', sort_categories_by='-input')
    plt.ylabel('Number of {index}]', fontsize=12)
    plt.title(f'Kidney Lesion Type for {len(df)} {index}')
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()

def check_and_log_nan_dates(logger, df, column_name):
    
    # 查找 NaN 值
    nan_dates = df[df[column_name].isna()]
    
    # 打印 NaN 值数量
    nan_count = nan_dates.shape[0]
    logger.info(f"Number of NaN dates in '{column_name}': {nan_count}")
    
    # 如果有 NaN 值，打印具体位置
    if nan_count > 0:
        logger.info(nan_dates)

# 使用示例



def get_person_demographic(logger, patients_df, REFERENCE_YEAR):
        
    # calcuate the age: use REFERENCE_YEAR - year_of_birth
    check_and_log_nan_dates(logger, patients_df, 'year_of_birth')
    patients_df['age'] = REFERENCE_YEAR - patients_df['year_of_birth'] 


    patients_df['ethnicity_source_value'] = patients_df['ethnicity_source_value'].replace(['PATIENT REFUSED', '?'], 'UNKNOWN')
    counts_race = patients_df['race_source_value'].value_counts().sort_index()
    counts_ethnicity = patients_df['ethnicity_source_value'].value_counts().sort_index()
    counts_gender = patients_df['gender_source_value'].value_counts().sort_index()

    logger.info("------Demographic-----")
    logger.info(f"Age: {patients_df['age'].mean():.2f} ± {patients_df['age'].std():.2f}")
    logger.info(f"\nRace : \n{counts_race}")
    logger.info(f"\nEthnicity : \n{counts_ethnicity}")
    logger.info(f"\nGender : \n{counts_gender}")

logger = get_logger('logs', '')

REFERENCE_DATE = '2025-06-15'
REFERENCE_YEAR = 2025
# NEPHRECTOMY_CODE = ['50220', '50225', '50230', '50234', '50236', '50240', '50543', '50545', '50546', '50548', '55.4', '55.5', '0TT0', '0TT1', '0TT2', '0TB0', '0TB1']
NEPHRECTOMY_CODE = ['50220', '50225', '50230', '50234', '50236', '50240', '50543', '50545', '50546', '50548', '55.4', '55.5', '0TT0', '0TT1', '0TT2', '0TB0', '0TB1', '50280', '50290']

MALIGNANT_NEOPLASM = ['C64', 'C7A.093', 'C79.0', '189.0', '198.0']
BENIGN_NEOPLASM = ['D17.71', 'D30.0', 'D3A.093', '223.0', '236.91', '239.5', 'D41.0', 'D49.51']
CYST = ['N28.1', 'Q61', '593.2', '753.1']
OTHER = ['N28.8', 'N28.9', '593']



# Load data
data = load_json('data/coronal/adjacent_0/annotation_coronal_fold_0.json')
data = data['train'] + data['val']
paris_df = pd.DataFrame(data)
patients_list = set(paris_df['deid_patient_key'].to_list())
# breakpoint()

### count the demographic for patients
person_df = pd.read_parquet("/orange/xujie/data/2024_IRB202400720_Renal_EHR/IRB202400720/Renal_Cancer_Data/Structure_Data/2024-09-16/OMOP/person.parquet")
patients_df = person_df[person_df['person_id'].isin(patients_list)]
get_person_demographic(logger, patients_df, REFERENCE_YEAR)


### count the nephrectomy
procedure_df = pd.read_parquet("/orange/xujie/data/2024_IRB202400720_Renal_EHR/IRB202400720/Renal_Cancer_Data/Structure_Data/2024-09-16/OMOP/procedure_occurrence.parquet")
procedure_df = procedure_df.rename(columns={'person_id': 'deid_patient_key'})
procedure_df = procedure_df[procedure_df['deid_patient_key'].isin(patients_list)]
procedure_df['procedure_source_value'] = procedure_df['procedure_source_value'].astype(str)


nephrectomy_status = procedure_df.groupby('deid_patient_key')['procedure_source_value'].apply(lambda x: x.str.startswith(tuple(NEPHRECTOMY_CODE)).any())
nephrectomy_status = nephrectomy_status.rename('nephrectomy').reset_index()
logger.info(nephrectomy_status['nephrectomy'].value_counts())


### count the kidney lesion type
condition_df = pd.read_parquet("/orange/xujie/data/2024_IRB202400720_Renal_EHR/IRB202400720/Renal_Cancer_Data/Structure_Data/2024-09-16/OMOP/condition_occurrence.parquet")
condition_df = condition_df.rename(columns={'person_id': 'deid_patient_key'})
condition_df = condition_df[condition_df['deid_patient_key'].isin(patients_list)]


cancer_status = condition_df.groupby('deid_patient_key')['condition_source_value'].apply(lambda x: x.str.startswith(tuple(MALIGNANT_NEOPLASM)).any())
tumor_status = condition_df.groupby('deid_patient_key')['condition_source_value'].apply(lambda x: x.str.startswith(tuple(BENIGN_NEOPLASM)).any())
cyst_status = condition_df.groupby('deid_patient_key')['condition_source_value'].apply(lambda x: x.str.startswith(tuple(CYST)).any())
other_status = condition_df.groupby('deid_patient_key')['condition_source_value'].apply(lambda x: x.str.startswith(tuple(OTHER)).any())



kidney_lesion_status = pd.concat(
    [
        cancer_status.rename("cancer"),
        tumor_status.rename("tumor"),
        cyst_status.rename("cyst"),
        other_status.rename("other")
    ],
    axis=1  # Concatenate columns (not rows)
)
kidney_lesion_status = kidney_lesion_status.reset_index()



### merge the minium condition date
# 1. Define function to get earliest date for each condition type
def get_earliest_date(df, code_list, status_name):
    """
    Returns earliest condition date per patient for specific condition codes
    
    Args:
        df: DataFrame containing condition records
        code_list: List of condition codes to filter by
        status_name: Name to use for the output date column
        
    Returns:
        DataFrame with deid_patient_key and earliest date column
    """
    # Filter records matching the condition codes
    records = df[df['condition_source_value'].str.startswith(tuple(code_list), na=False)]
    
    # Group by patient and find minimum (earliest) date
    earliest_dates = records.groupby('deid_patient_key')['condition_start_date'].min().reset_index()
    
    # Rename date column to reflect condition type
    earliest_dates = earliest_dates.rename(columns={'condition_start_date': f'{status_name}'})
    
    return earliest_dates



# 2. Calculate earliest dates for each condition type
earliest_malignant = get_earliest_date(condition_df, MALIGNANT_NEOPLASM, 'earliest_malignant_date')
earliest_benign = get_earliest_date(condition_df, BENIGN_NEOPLASM, 'earliest_benign_date')
earliest_cyst = get_earliest_date(condition_df, CYST, 'earliest_cyst_date')
earliest_other = get_earliest_date(condition_df, OTHER, 'earliest_other_date')

# 3. Merge all earliest dates into main status table
# Using left join to preserve all patients even without conditions
kidney_lesion_status = kidney_lesion_status.merge(earliest_malignant, on='deid_patient_key', how='left')
kidney_lesion_status = kidney_lesion_status.merge(earliest_benign, on='deid_patient_key', how='left')
kidney_lesion_status = kidney_lesion_status.merge(earliest_cyst, on='deid_patient_key', how='left')
kidney_lesion_status = kidney_lesion_status.merge(earliest_other, on='deid_patient_key', how='left')

# 4. Optional: Handle missing dates (NaT = Not a Time, pandas' missing datetime value)
date_columns = ['earliest_malignant_date', 'earliest_benign_date', 'earliest_cyst_date', 'earliest_other_date']
kidney_lesion_status[date_columns] = kidney_lesion_status[date_columns].fillna(pd.NaT)  
# Alternative: fillna('No Record') for more readable output



patients_with_neoplasm = kidney_lesion_status[kidney_lesion_status['cancer'] | kidney_lesion_status['tumor']]['deid_patient_key']
patients_with_neoplasm = kidney_lesion_status[kidney_lesion_status['cancer']]['deid_patient_key']

plot_kidney_lesion_upset(kidney_lesion_status, ['cancer', 'tumor', 'cyst', 'other'], 'figures/upset_kidney_disease.png')
