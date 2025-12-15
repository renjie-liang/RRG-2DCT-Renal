import pandas as pd
from tqdm import tqdm
from datetime import datetime, timedelta
import os
import sys
import numpy as np
import re
import warnings
from pathlib import Path
from src.utils import load_json, save_json



# 统计函数
def report_stats(name, df, k='DEID_ORDER_KEY' ):
    print(f"{name}:")
    print(f"  Number of samples (DEID_ORDER_KEY): {df[k].nunique()}")
    print(f"  Number of annotation (DEID_ORDER_KEY): {len(df[k])}")
    if 'deid_patient_key' in df.columns:
        print(f"  Number of patients (deid_patient_key): {df['deid_patient_key'].nunique()}")
    print("")

# 读取数据
notes_raw = pd.read_parquet('/path/to/data/order_narrative.parquet')
cpt_map = pd.read_csv('/path/to/data/cpt_codes.csv')
ct_map = pd.read_csv("/path/to/data/ct_metadata.csv")
ct_file_list = os.listdir('/path/to/ct_files')


notes_final = pd.read_csv("/path/to/annotations/pairs.csv")

raw_anno = pd.read_excel("data/P2_raw_notes.xlsx", sheet_name='Mannual_147')
raw_anno = raw_anno.merge(notes_raw[['DEID_ORDER_KEY', 'deid_patient_key']], on='DEID_ORDER_KEY', how='left')

final_anno = load_json( 'data/coronal/adjacent_0/annotation_coronal_fold_0.json')
final_anno = pd.DataFrame(final_anno['train'] + final_anno['val'])



report_stats("notes_raw", notes_raw)
report_stats("ct_map", ct_map, k='DEID_ORDER_NUMBER')
report_stats("raw_anno", raw_anno)
report_stats("final_anno", final_anno)


# 与 CT 映射表连接
notes_ct = notes_raw.merge(ct_map[['DEID_ORDER_NUMBER', 'Deid SIUID']], how='inner', on='DEID_ORDER_NUMBER')
report_stats("notes_ct (matched with CT map)", notes_ct)

# 找出没有匹配上 CT 映射的那部分
notes_non_ct = notes_raw[~notes_raw['DEID_ORDER_NUMBER'].isin(ct_map['DEID_ORDER_NUMBER'])]
report_stats("notes_non_ct (can NOT match with CT map)", notes_non_ct)

# 判断哪些 CT 实际文件存在
notes_ct['has_ct_file'] = notes_ct['Deid SIUID'].astype(str).isin(ct_file_list)
notes_ct_exist = notes_ct[notes_ct['has_ct_file']]
notes_ct_missing = notes_ct[~notes_ct['has_ct_file']]
report_stats("notes_ct_exist (CT file exists in folder)", notes_ct_exist)
report_stats("notes_ct_missing (CT file MISSING in folder)", notes_ct_missing)


# 合并 CPT 信息
notes_cpt = notes_ct_exist.merge(cpt_map[['DEID_ORDER_KEY', 'Billed_CPT']], how='inner', on='DEID_ORDER_KEY')
# 差集：notes_raw 中没有 CPT 匹配的记录
notes_diff = notes_ct_exist[~notes_ct_exist['DEID_ORDER_KEY'].isin(notes_cpt['DEID_ORDER_KEY'])]

# 匹配 targeted CPT codes
targeted_codes = ["74160", "74170", "74175", "74177", "74178"]
pattern = r'\b(' + '|'.join(targeted_codes) + r')\b'
mask = notes_cpt['Billed_CPT'].astype(str).str.contains(pattern, regex=True)
notes_targeted_cpt = notes_cpt[mask]
notes_non_targeted_cpt = notes_cpt[~mask]

# 输出前面几部分统计
report_stats("notes_cpt (matched with any CPT)", notes_cpt)
report_stats("notes_diff (not matched with any CPT)", notes_diff)
report_stats("notes_targeted_cpt (matched with targeted CPT codes)", notes_targeted_cpt)
report_stats("notes_non_targeted_cpt (can NOT match targeted CPT codes)", notes_non_targeted_cpt)

notes_renal = notes_cpt.merge(raw_anno[['DEID_ORDER_KEY', 'deid_patient_key']],  how='left', on='DEID_ORDER_KEY' )
report_stats("notes_renal (select by cpt and mannual)", notes_renal)

notes_not_abnorm = notes_final[~notes_final['DEID_ORDER_KEY'].isin(raw_anno['DEID_ORDER_KEY'])]
report_stats("notes_not_abnorm", notes_not_abnorm)

notes_final

# # 匹配 annotation 的部分
# notes_anno = notes_ct_exist.merge(raw_anno[['DEID_ORDER_KEY']], how='inner', on='DEID_ORDER_KEY')
# report_stats("notes_anno (CT + targeted CPT + exists + annotated)", notes_anno)

# # notes_ct_exist 中没有 annotation 的部分
# notes_not_anno = notes_ct_exist[~notes_ct_exist['DEID_ORDER_KEY'].isin(notes_anno['DEID_ORDER_KEY'])]
# report_stats("notes_not_anno (CT + targeted CPT + exists but NOT annotated)", notes_not_anno)
