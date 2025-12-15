
import json
from tqdm import tqdm
from src.evaluation.utils import find_report_id


FEATURE_CONFIG = {
    'Position': ['left', 'right', 'unknown'],
    'Exophytic': ['exophytic', 'endophytic', 'unknown'],
    'Enhancement': ['enhancement', 'non-enhancement', 'unknown'],
    'Attenuation': ['hypoattenuating', 'isoattenuating', 'hyperattenuating', 'unknown'],
    'Cyst': [True, False, 'unknown'],
    'Mass': [True, False, 'unknown'],
    'Tumor': [True, False, 'unknown'],
}





prompt_extract_features = '''
### **Task**: 
Extract and classify kidney/renal abnormalities (masses, cysts, and tumors only) from radiology CT reports, excluding kidney stones and hydronephrosis. Only return the json content.

### **Output Requirements**:
- Return exactly one JSON object per abnormality found
- Include both raw text extracts and normalized classifications

### **Processing Instructions**:

1. **Identify Abnormalities**:
   - Scan the report for any mention of renal/kidney:
     - Masses
     - Cysts (simple or complex)
     - Tumors (including suspicious lesions)
   - Treat each distinct finding as a separate abnormality


### **2. Field Extraction Guidelines**

| **Field**       | **Extraction Rules**                                                                                                                                                                                                                                                                     | **Examples**                                                                                                                                              |
| --------------- | ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Position**    | One of: `left`, `right`, or `unknown`. Normalize directional terms.                              | "right renal mass" → `right`                                                                                                                              |
| **Raw_Size_cm** | Extract the exact measurement text as-is.                                                        | "3.2 × 2.8 cm", "24 mm"                                                                                                                                   |
| **Size_cm**     | Convert to centimeters (float). Use the longest dimension if multiple.                           | "24 mm" → `2.4` <br> "3.2 × 2.8 cm" → `3.2`                                                                                                               |
| **Exophytic**   | One of: `exophytic`, `endophytic`, or `unknown`. Normalize phrasing.                             | "exophytic component" → `exophytic`                                                                                                                       |
| **Attenuation** | One of: `hyperattenuating`, `isoattenuating`, `hypoattenuating`, or `unknown`                    |
|                 |  - **Hyperattenuating**: "high density", "solid attenuation"                                     | "denser than simple cyst" → `hyperattenuating` 
|                 |  - **Hypoattenuating**: "fluid attenuation", "low density"                                       | "fluid-attenuation lesion" → `hypoattenuating`
|                 |  - **Isoattenuating**: "soft tissue density", "similar to parenchyma"                            | "isodense to renal parenchyma" → `isoattenuating`
| **Enhancement** | One of: `enhancement`, `non-enhancement`, or `unknown`.                                          | "no significant enhancement" → `non-enhancement`                                                                                                          |
| **Cyst**        | Boolean `true` / `false`. Fluid-filled lesion, simple or complex.                                | "3 cm renal cyst" → `true` <br> "Bosniak IIF complex cyst" → `true` <br> "cyst with septations" → `true`                                                  |
| **Mass**        | Boolean `true` / `false`. Solid or partially solid lesion without clear malignancy suspicion.    | "2 cm solid renal mass" → `true` <br> "mixed cystic-solid lesion" → `true` <br> "non-enhancing renal lesion" → `true`                                     |
| **Tumor**       | Boolean `true` / `false`. Indicates malignancy or uses explicit tumor-related terms.             | "lesion suspicious for RCC" → `true` <br> "renal cell carcinoma" → `true` <br> "enhancing tumor nodule" → `true`                                          |




3. **Classification Standards**:

**Attenuation Examples**:
- "density of 25 HU" → hypoattenuating
- "51 Hounsfield units" → hyperattenuating
- "near water density" → hypoattenuating

**Abnormality Examples**:
| Report Text                          | Cyst  | Mass  | Tumor |
|--------------------------------------|-------|-------|-------|
| "simple renal cyst"                  | true  | false | false |
| "complex cystic mass"                | true  | true  | false |
| "solid enhancing mass"               | false | true  | false |
| "lesion suspicious for RCC"          | false | false | true  |


### **Output Format Example**:
```json
{{
  "raw_Position": "right kidney",
  "Position": "right",
  "raw_Size": "3.2 × 2.8 cm", 
  "Size_cm": 3.2,
  "raw_Exophytic": "exophytic growth pattern",
  "Exophytic": "exophytic",
  "raw_Attenuation": "denser than simple cyst",
  "Attenuation": "hyperattenuating",
  "raw_Enhancement": "mild enhancement noted",
  "Enhancement": "enhancement",
  "Cyst": false,
  "Mass": true,
  "Tumor": false
}}
```

#### **Input**  
  ```
  {note}
  ```

'''
  



def extract_features(generated_report, extracted_feature, features_list, model, tokenizer, exp_name, fold):

    '''
    Output include GT_LLM
    '''
    all_res = []
        
    for row in tqdm(generated_report, desc=f"{exp_name} Fold {fold}"):
        report_id = row['label'].strip()
        
        if find_report_id(extracted_feature, report_id):
            features_row = find_report_id(extracted_feature, report_id)
        else:
            features_row = extract_and_format_by_llm(row, features_list, model, tokenizer)
        if features_row is None:
            continue
        else:
            all_res.append(features_row)
    return all_res

def extract_and_format_by_llm(row, features_list, model, tokenizer):
    for i in range(10):
        try:
            report_gt =  row['label'].strip()
            predict_report =  row['predict']
            predict_report = predict_report.replace('"', "'")
            prompt = prompt_extract_features.format(note=predict_report)
            
            
            inputs = tokenizer(prompt, return_tensors="pt")
            outputs = model.generate(**inputs.to(model.device),
                                      max_length=4000, 
                                      temperature=0.7,
                                      pad_token_id=tokenizer.pad_token_id)
            
            raw_content = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            respond = raw_content.split('</think>')[1]
            respond_format = respond.strip("\n").strip("`").strip("json")
            respond_format = respond_format.replace('True', 'true')
            respond_format = respond_format.replace('False', 'false')
            # breakpoint()
            # if respond_format == '':
            #     extract_row = {}
            #     for fname in features_list:
            #         extract_row[f'GEN_LLM_{fname}'] =  'unknown'
            #     return  extract_row
            extract_respond = json.loads(respond_format)
            print(extract_respond)
                
            extract_row = {}
            extract_row['GT_report'] = report_gt
            extract_row['PRED_report'] = predict_report
            
            for fname in features_list:
                if fname == "Size_cm":
                    feat = extract_respond[fname]
                    try: 
                        feat = float(feat)
                    except:
                        feat = 'unknown'

                    # if feat in [None, "", 'unknown']:
                    #     feat = 'unknown'
                    # else:
                    #     feat =  float(feat)
                    extract_row[f'GEN_LLM_{fname}'] =  feat
                else:
                    feat = extract_respond[fname]
                    feat = 'unknown' if feat in [None, ""] else feat
                    assert feat in FEATURE_CONFIG[fname]
                    extract_row[f'GEN_LLM_{fname}'] = feat
            return extract_row
            
        except:
            pass         
    return None