import json
from collections import defaultdict

# Load the annotation files
with open('data/2DCT_annotations.json') as f:
    anno_man = json.load(f)
    
with open('data/2DCT_annotations_prompt3.json') as f:
    anno_prompt3 = json.load(f)

# Create dictionaries for quick lookup by DEID_ORDER_KEY
man_dict = {item['DEID_ORDER_KEY']: item for item in anno_man}
prompt3_dict = {item['DEID_ORDER_KEY']: item for item in anno_prompt3}

# Find common DEID_ORDER_KEYs
common_keys = set(man_dict.keys()) & set(prompt3_dict.keys())

# Fields to compare
fields_to_compare = [
    'Abnormality', 'Position', 'Size_cm', 'Exophytic', 
    'Attenuation', 'Enhancement', 'Lesion', 'Cyst', 'Mass', 'Tumor'
]

# Initialize comparison results
results = {
    'total_samples': len(common_keys),
    'field_accuracy': defaultdict(lambda: {'correct': 0, 'total': 0}),
    'sample_accuracy': []
}

# Compare each common sample
for key in common_keys:
    man_entry = man_dict[key]
    prompt3_entry = prompt3_dict[key]
    
    sample_correct = 0
    sample_total = 0
    
    for field in fields_to_compare:
        # Skip if field doesn't exist in both
        if field not in man_entry or field not in prompt3_entry:
            continue
            
        man_value = man_entry[field]
        prompt3_value = prompt3_entry[field]
        
        # Special handling for Size_cm (numeric comparison with tolerance)
        # if field == 'Size_cm':
        #     match = abs(float(man_value) - float(prompt3_value)) < 0.1  # 1mm tolerance
        # else:
        match = man_value == prompt3_value
            
        results['field_accuracy'][field]['total'] += 1
        if match:
            results['field_accuracy'][field]['correct'] += 1
            sample_correct += 1
        sample_total += 1
    
    results['sample_accuracy'].append(sample_correct / sample_total if sample_total > 0 else 0)

# Calculate overall accuracy metrics
for field in results['field_accuracy']:
    correct = results['field_accuracy'][field]['correct']
    total = results['field_accuracy'][field]['total']
    results['field_accuracy'][field]['accuracy'] = correct / total if total > 0 else 0

results['overall_field_accuracy'] = sum(
    v['correct'] for v in results['field_accuracy'].values()
) / sum(
    v['total'] for v in results['field_accuracy'].values()
) if sum(v['total'] for v in results['field_accuracy'].values()) > 0 else 0

results['average_sample_accuracy'] = sum(results['sample_accuracy']) / len(results['sample_accuracy']) if results['sample_accuracy'] else 0

# Print results
print(f"Comparison Results (based on {results['total_samples']} common samples):")
print(f"\nOverall Field Accuracy: {results['overall_field_accuracy']:.2%}")
print(f"Average Sample Accuracy: {results['average_sample_accuracy']:.2%}")

print("\nField-by-Field Accuracy:")
for field, stats in results['field_accuracy'].items():
    print(f"{field}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.2%})")