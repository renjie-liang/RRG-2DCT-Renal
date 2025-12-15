import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from src.utils import load_json

# Load data
data = load_json('data/basic/annotation_coronal.json')
data = data['train'] + data['val']
df_target = pd.DataFrame(data)
# Calculate the value counts of 'deid_patient_key'
patient_counts = df_target['deid_patient_key'].value_counts()



# Print the patient counts
print(patient_counts)

# Calculate statistics
stats = {
    'Min': patient_counts.min(),
    'Max': patient_counts.max(),
    'Mean': round(patient_counts.mean(), 2),
    'Total Participants': len(patient_counts),
    'Total CT scans': patient_counts.sum()
}

# Create bar plot
scan_counts = patient_counts.value_counts().sort_index()  # Count how many participants have 1, 2, 3, ... scans

# Plot the data
fig, ax = plt.subplots(figsize=(4, 3.5))  # Smaller dimensions
bars = ax.bar(scan_counts.index.astype(str), scan_counts.values,  width=0.5, color='royalblue', edgecolor='black')

# Add numeric labels on top of each bar
ax.bar_label(bars, fmt='%d', fontsize=8, padding=3)

# Add statistics text
stats_text = "\n".join([f"{key}: {value}" for key, value in stats.items()])
plt.text(0.9, 0.85, stats_text, 
         transform=plt.gca().transAxes,
         verticalalignment='top', horizontalalignment='right', 
         fontsize=8, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Customize plot
plt.xlabel('Number of CT scans', fontsize=10)
plt.ylabel('Number of Participants', fontsize=10)
ax.grid(visible=True, linestyle='--', alpha=0.8)
ax.set_axisbelow(True)  # Ensure grid is below other plot elements
plt.xticks(fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.ylim(0,75)
# Save the figure with adjusted size
plt.savefig('figures/ct_distribution.png', dpi=600)
plt.savefig('figures/ct_distribution.pdf')

# Print counts for each number of CT scans
for scans, participants in scan_counts.items():
    print(f'{participants} participants have {scans} CT scans')