from src.utils import load_json, save_json
from pathlib import Path
from tqdm import tqdm
import re

# 构建用户提示

PROMPT = '''
You will be provided with a renal CT slice image and a set of imaging features. Analyze the image based on the given features and generate a comprehensive radiology report. 

**Features:**
{features}

**Image(CT scan slice):**
    <image>
'''

manuall_clean = {
    '711680128133_[4, 89]': 'Minimal increased size of the anterior inferior pole cyst measuring 3.3 x 2.8 cm.',
    '711586878837_[2, 338]': 'there is a similar but larger low attenuated circumscribed lesion in the interpolar region lateral aspect of the left kidney measuring 2.5 x 2.5 cm.',
    '711512836962_[6, 102]': 'There is a stable 5 mm hypodense lesion exophytic from the interpolar left kidney.',
    '711644760199_[2, 24]': 'There is a stable small cyst within the right kidney which measures 5 mm',
    '711366327283_[305, 197]': 'Calcification is noted within the superior pole of the left kidney associated with exophytic cyst measuring 1.7 cm.',
    '711639191206_[4, 59]': 'Likely a mildly complex cyst with possible small nonenhancing septations Additional tiny bilateral renal cysts largest is in the left renal upper pole laterally situated 7.5 mm',
    '711748671711_[6, 70]': 'There is additional 6 mm hypodensities hypodensity noted in the posteromedial mid pole as well as in the medial lower pole which is too small to characterize.',
    '711694737503_[2, 110]': 'There is a stable 5 mm cyst in the right kidney.',
    '711584198195_[2, 130]': 'Left Kidney: Subcentimeter low-attenuation lesions, also similar to the prior exam, for example 3 lesions seen in the mid to upper pole, likely small cysts',
    '711620613731_[5, 69]': 'Right kidney: There is homogeneous enhancement without hydronephrosis. Noted is 2.0cm hypodense lesion with internal septation within the inferior pole, increased in size since prior examination dated.',
    '711620613731_[5, 46]': 'Right kidney: There is homogeneous enhancement without hydronephrosis. Noted is 2.0cm hypodense lesion with internal septation within the inferior pole, increased in size since prior examination dated.',
    '711377017141_[7, 174]': 'Further rapidly contrast-enhancing lesions are also seen within the superior left renal pole, however, difficult to measure approximately measures 0.7 cm.',
    '711332819291_[8, 164]': 'Subtle hypodensity in the left kidney at junction of upper and mid thirds measuring up to 2.1, poorly evaluated.',
    '711763868359_[3, 43]': 'A subtle area of hypodensity is seen in the medial aspect of the mid left kidney which is incompletely characterized on a noncontrast exam.',
    '711575961630_[6, 172]': 'There is a third lesion in the inferior posterior right kidney, measuring 8.4 mm.',
    '711512836962_[5, 133]': 'There is a stable 5 mm hypodense lesion exophytic from the interpolar right kidney',
    '711748671711_[6, 65]': 'There is additional 6 mm hypodensities hypodensity noted in the posteromedial mid pole as well as in the medial lower pole which is too small to characterize',
    '711315382730_[5, 174]': 'Heterogeneously enhancing 1.5 cm mass of the right mid kidney',
    '711543002906_[3, 195]': "There is also a small cortical abnormality which appears mildly complicated on the posterior aspect of the left kidney and measures 17 mm. It is slightly more prominent on today's study and likely has internal complexity.",
    '711345403533_[3, 307]': '1.3 cm nodule within the medial upper pole of the left kidney,',
    '711515218906_[3, 230]': 'There is a large unchanged left upper pole cyst which extends into the renal pelvis measuring approximately 4.6 x 6.1 x 7.4 cm (AP x TRV x CC).',
}




def build_prompt(row, features_list):
    features = ''
    for f in features_list:
        features += f"{f}: {row[f]}\n"
    prompt = PROMPT.format(features=features)
    prompt = prompt.replace('Size_cm', 'Largest size for the lesion in cm')
    return prompt


def clean_report(raw_report, order_key_image):

    if order_key_image in manuall_clean:
        raw_report = manuall_clean[order_key_image]

    patterns = [
        r'\[[*]+\w+[*]+\]',  # 匹配 [**DATE**], [**NAME**] 等标记
        r'\(?\b[Ss]eries\b \d+[\s,]*[Ii]mage?\b \d+\)?',  # series X image Y
        r'\(?\b[Ss]eries\b \d+[\s,]*IMA?\b \d+\)?',  # series X IMA Y
        r'\(?\b[Ii]mage?\b \d+[\s,]*[Ss]eries\b \d+\)?',  # image X series Y
        r'\([Ii]mage?\b \d+ of [Ss]eries \d+\)',          # (image X of series Y)
        r'\(?\b[Ss]eries\b \d+[\s,]*[Ss]lice\b \d+\)?',   # series X slice Y
        r'\(?\b[Ss]lice\b \d+[\s,]*[Ss]eries\b \d+\)?',  # slice X series Y
        r'\([Ss]lice\b \d+ of [Ss]eries \d+\)'           # (slice X of series Y)
    ]

    cleaned_report = raw_report
    for pattern in patterns:
        cleaned_report = re.sub(pattern, '', cleaned_report)

    # 统一清理格式
    cleaned_report = re.sub(r'\s+', ' ', cleaned_report).strip()
    cleaned_report = re.sub(r'\s([,.)])', r'\1', cleaned_report)  # 标点前空格
    cleaned_report = re.sub(r'([(])\s', r'\1', cleaned_report)     # 括号后空格
    cleaned_report = re.sub(r'\s\.$', '.', cleaned_report)         # 句尾空格
    
    return cleaned_report




# 转换为ShareGPT格式的数据
def convert_to_sharegpt_format(prompt, report, image_path):
    conversation = {
        "messages": [
            {
                "role": "system",
                "content": "This system generates CT radiology reports specifically for the diagnosis of renal abnormalities (lesion, cyst, mass, tumor)."
            },
            {
                "role": "user",
                "content": prompt
            },
            {
                "role": "assistant",
                "content": report
            }
        ],
        "images": [image_path]
    }
    
    return conversation

features_list = ['Position', 'Size_cm', 'Exophytic', 'Attenuation', 'Enhancement',  'Cyst', 'Mass', 'Tumor']

for n in range(0, 5):
    anno_path = Path('data/detection_results') / f'annotation_fold_{n}.json'
    anno = load_json(anno_path)['val']
    
    generation_data = []
    
    for row in tqdm(anno):

        for f in features_list:
            row[f] = row[f'Predict_{f}']

        features_list = ['Position', 'Size_cm', 'Exophytic', 'Attenuation', 'Enhancement',  'Cyst', 'Mass', 'Tumor']

        prompt = build_prompt(row, features_list)

        order_key_image = str(row['DEID_ORDER_KEY']) + '_' + row['Key_CT_Slice']
        raw_report = row['Related_Sentences_for_Key_CT_Slice']
        report = clean_report(raw_report, order_key_image)

        # print(order_key_image)
        # print(raw_report)
        # print(report)
        # breakpoint()

        image_path = row['2D_IMAGE_PNG']
        
        sharegpt_row = convert_to_sharegpt_format(prompt, report, image_path)
        generation_data.append(sharegpt_row)
    
    save_path = Path('data/generation/val') / f'generation_fold_{n}.json'
    save_json(generation_data, save_path)