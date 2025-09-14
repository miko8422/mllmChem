# import json
# from rdkit import Chem
# from rdkit.Chem import Descriptors

# from utils.gen_images import selfies2smiles

# mol = Chem.MolFromSmiles('CCO')
# bertz_complexity = Descriptors.BertzCT(mol)

# tasks = [
#     "test_forward_reaction_prediction.json",
#     "test_molecular_description_generation.json",
#     "test_OCSR.json",
#     "test_property_prediction.json",
#     "test_reagent_prediction.json",
#     "test_retrosynthesis.json"
# ]

# bertz = 0

# with open(f"./datasets/testset/testset/test_forward_reaction_prediction.json", 'r', encoding='utf-8') as f:
#     datasets = json.loads(f.read())
#     for line in datasets:
#         smiles = selfies2smiles(line['messages'][1]['content'])
#         mol = Chem.MolFromSmiles(smiles)
#         bertz += Descriptors.BertzCT(mol)
#     print(f"Avg bertz: {bertz / len(datasets)}")

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Descriptors
from collections import defaultdict
import pandas as pd

from utils.gen_images import selfies2smiles

def calculate_bertz_distribution(file_path, task_name):
    """Calculate Bertz complexity for all molecules in a dataset file"""
    bertz_values = []
    invalid_smiles = 0
    
    with open(file_path, 'r', encoding='utf-8') as f:
        datasets = json.loads(f.read())
        
        for line in datasets:
            try:
                smiles = selfies2smiles(line['messages'][1]['content'])
                mol = Chem.MolFromSmiles(smiles)
                
                if mol is not None:
                    bertz_complexity = Descriptors.BertzCT(mol)
                    bertz_values.append(bertz_complexity)
                else:
                    invalid_smiles += 1
            except Exception as e:
                invalid_smiles += 1
                print(f"Error processing molecule in {task_name}: {e}")
    
    return bertz_values, invalid_smiles

def analyze_distribution(bertz_values, task_name):
    """Analyze statistical properties of Bertz distribution"""
    if not bertz_values:
        return None
    
    stats = {
        'task': task_name,
        'count': len(bertz_values),
        'mean': np.mean(bertz_values),
        'median': np.median(bertz_values),
        'std': np.std(bertz_values),
        'min': np.min(bertz_values),
        'max': np.max(bertz_values),
        'q25': np.percentile(bertz_values, 25),
        'q75': np.percentile(bertz_values, 75)
    }
    
    return stats

def categorize_complexity(bertz_value):
    """Categorize molecules based on Bertz complexity"""
    if bertz_value < 100:
        return 'Simple'
    elif bertz_value < 300:
        return 'Low'
    elif bertz_value < 600:
        return 'Medium'
    elif bertz_value < 1000:
        return 'High'
    else:
        return 'Very High'

# Define all tasks
tasks = [
    "test_forward_reaction_prediction.json",
    "test_molecular_description_generation.json",
    "test_OCSR.json",
    "test_property_prediction.json",
    "test_reagent_prediction.json",
    "test_retrosynthesis.json"
]

# Collect all bertz values and statistics
all_bertz_values = {}
all_stats = []
combined_bertz = []

print("Processing datasets...")
for task in tasks:
    file_path = f"./datasets/testset/testset/{task}"
    task_name = task.replace("test_", "").replace(".json", "")
    
    bertz_values, invalid_count = calculate_bertz_distribution(file_path, task_name)
    
    if bertz_values:
        all_bertz_values[task_name] = bertz_values
        combined_bertz.extend(bertz_values)
        
        stats = analyze_distribution(bertz_values, task_name)
        all_stats.append(stats)
        
        print(f"{task_name}:")
        print(f"  Valid molecules: {len(bertz_values)}")
        print(f"  Invalid SMILES: {invalid_count}")
        print(f"  Average Bertz: {stats['mean']:.2f}")
        print(f"  Range: {stats['min']:.1f} - {stats['max']:.1f}")
        print()

# Create comprehensive visualizations
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Bertz Complexity Distribution Analysis', fontsize=16)

# 1. Overall distribution histogram
ax1 = axes[0, 0]
ax1.hist(combined_bertz, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
ax1.set_xlabel('Bertz Complexity')
ax1.set_ylabel('Frequency')
ax1.set_title('Overall Bertz Distribution')
ax1.axvline(np.mean(combined_bertz), color='red', linestyle='--', label=f'Mean: {np.mean(combined_bertz):.1f}')
ax1.axvline(np.median(combined_bertz), color='green', linestyle='--', label=f'Median: {np.median(combined_bertz):.1f}')
ax1.legend()

# 2. Box plot by task
ax2 = axes[0, 1]
bertz_data = []
task_labels = []
for task_name, values in all_bertz_values.items():
    bertz_data.extend(values)
    task_labels.extend([task_name] * len(values))

df = pd.DataFrame({'Bertz': bertz_data, 'Task': task_labels})
sns.boxplot(data=df, x='Task', y='Bertz', ax=ax2)
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
ax2.set_title('Bertz Distribution by Task')

# 3. Density plot comparison
ax3 = axes[0, 2]
for task_name, values in all_bertz_values.items():
    if len(values) > 1:  # Need at least 2 points for density
        sns.kdeplot(values, label=task_name, ax=ax3)
ax3.set_xlabel('Bertz Complexity')
ax3.set_ylabel('Density')
ax3.set_title('Density Distributions by Task')
ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

# 4. Complexity categories pie chart
ax4 = axes[1, 0]
category_counts = defaultdict(int)
for bertz_val in combined_bertz:
    category = categorize_complexity(bertz_val)
    category_counts[category] += 1

categories = list(category_counts.keys())
counts = list(category_counts.values())
colors = ['lightblue', 'lightgreen', 'gold', 'orange', 'red']
ax4.pie(counts, labels=categories, autopct='%1.1f%%', colors=colors[:len(categories)])
ax4.set_title('Complexity Category Distribution')

# 5. Statistical summary table
ax5 = axes[1, 1]
ax5.axis('tight')
ax5.axis('off')

# Create summary statistics table
stats_df = pd.DataFrame(all_stats)
stats_df = stats_df.round(2)
table_data = stats_df[['task', 'count', 'mean', 'median', 'std', 'min', 'max']].values
column_labels = ['Task', 'Count', 'Mean', 'Median', 'Std', 'Min', 'Max']

table = ax5.table(cellText=table_data, colLabels=column_labels, 
                  cellLoc='center', loc='center')
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.2, 1.5)
ax5.set_title('Statistical Summary by Task')

# 6. Cumulative distribution
ax6 = axes[1, 2]
sorted_bertz = np.sort(combined_bertz)
y_values = np.arange(1, len(sorted_bertz) + 1) / len(sorted_bertz)
ax6.plot(sorted_bertz, y_values, linewidth=2)
ax6.set_xlabel('Bertz Complexity')
ax6.set_ylabel('Cumulative Probability')
ax6.set_title('Cumulative Distribution Function')
ax6.grid(True, alpha=0.3)

# Add percentile lines
percentiles = [25, 50, 75, 90, 95]
for p in percentiles:
    val = np.percentile(combined_bertz, p)
    ax6.axvline(val, color='red', linestyle='--', alpha=0.5)
    ax6.text(val, p/100, f'{p}%', rotation=90, va='bottom')

plt.tight_layout()
plt.show()

# Print detailed analysis
print("\n" + "="*50)
print("BERTZ COMPLEXITY ANALYSIS SUMMARY")
print("="*50)

print(f"\nOverall Statistics (All Tasks Combined):")
print(f"Total molecules: {len(combined_bertz)}")
print(f"Mean Bertz: {np.mean(combined_bertz):.2f}")
print(f"Median Bertz: {np.median(combined_bertz):.2f}")
print(f"Standard Deviation: {np.std(combined_bertz):.2f}")
print(f"Min-Max Range: {np.min(combined_bertz):.1f} - {np.max(combined_bertz):.1f}")

print(f"\nComplexity Distribution:")
for category in ['Simple', 'Low', 'Medium', 'High', 'Very High']:
    count = category_counts[category]
    percentage = (count / len(combined_bertz)) * 100
    print(f"{category:>10}: {count:>5} molecules ({percentage:>5.1f}%)")

print(f"\nPercentile Analysis:")
for p in [10, 25, 50, 75, 90, 95, 99]:
    val = np.percentile(combined_bertz, p)
    print(f"{p:>2}th percentile: {val:>6.1f}")

# Save summary to file
with open('bertz_complexity_summary.txt', 'w') as f:
    f.write("Bertz Complexity Analysis Summary\n")
    f.write("="*40 + "\n\n")
    f.write(f"Total molecules analyzed: {len(combined_bertz)}\n")
    f.write(f"Mean Bertz complexity: {np.mean(combined_bertz):.2f}\n")
    f.write(f"Median Bertz complexity: {np.median(combined_bertz):.2f}\n")
    f.write(f"Standard deviation: {np.std(combined_bertz):.2f}\n\n")
    
    f.write("Task-specific statistics:\n")
    for stats in all_stats:
        f.write(f"\n{stats['task']}:\n")
        f.write(f"  Count: {stats['count']}\n")
        f.write(f"  Mean: {stats['mean']:.2f}\n")
        f.write(f"  Median: {stats['median']:.2f}\n")
        f.write(f"  Range: {stats['min']:.1f} - {stats['max']:.1f}\n")

print("\nAnalysis complete! Summary saved to 'bertz_complexity_summary.txt'")