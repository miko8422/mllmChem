
import json
import os
import random

# TODO: This is a script that extracts instructions from all 5 tasks in the Mol-Instructions dataset.
def get_train_files():
    # Path to the mol-instruction directory
    source_dir = "./datasets/source/mol-instruction"
    
    # Get all JSON files that start with "train_"
    train_files = [f for f in os.listdir(source_dir) 
                   if f.endswith('.json') and f.startswith('train_')]
    
    return train_files

def extract_instructions(file_name):
    # Initialize an empty set to store unique instructions
    instruction_set = set()

    if file_name == "all_datasets.json":
        return {
            "What is the SELFIES formula of this molecule?",
            "Please convert this molecular structure to its SELFIES representation.",
            "Can you provide the SELFIES formula for the displayed molecule?",
            "Translate this chemical structure into its SELFIES notation.",
            "Generate the SELFIES string for the molecule shown in this image.",
            "What would be the correct SELFIES representation of this chemical compound?",
            "Please identify and provide the SELFIES formula for this molecular structure.",
            "Convert this molecular diagram to its equivalent SELFIES notation.",
            "Based on the molecular structure shown, what is its SELFIES formula?",
            "Derive the SELFIES representation from this chemical structure image.",
            "What SELFIES string corresponds to this molecular diagram?",
            "Please analyze this structure and output its SELFIES formula.",
            "Determine the SELFIES notation for the molecule in this image."
        }
    else: 
        file_path = os.path.join("./datasets/source/mol-instruction", file_name)
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # Extract instructions from each entry and add to set
        for entry in data:
            if 'instruction' in entry:
                instruction_set.add(entry['instruction'])
        
        return instruction_set




if __name__ == "__main__":
    train_files = get_train_files()
    train_files = [i for i in train_files if i != 'train_description_guided_molecule_design.json']
    print(train_files)
    length = []
    for i in train_files:
        instructions = extract_instructions(i)
        # print(instructions)
        length.append(len(instructions))
        # print(random.sample(list(instructions), 1)s)
        print(random.choice(list(instructions)))
    
    
    # Try to figure out the best mid value to build our OCSR version.
    if length:
        # Basic statistics
        mean_length = sum(length) / len(length)
        median_length = sorted(length)[len(length) // 2]
        
        # Calculate trimmed mean (removing outliers)
        sorted_lengths = sorted(length)
        trim_percent = 0.2  # Remove 20% from both ends
        trim_size = int(len(length) * trim_percent)
        trimmed_lengths = sorted_lengths[trim_size:len(length)-trim_size]
        trimmed_mean = sum(trimmed_lengths) / len(trimmed_lengths) if trimmed_lengths else mean_length
        
        # Calculate a weighted average of mean and median
        weighted_value = 0.6 * median_length + 0.4 * trimmed_mean
        
        print(f"Length statistics:")
        print(f"  - Raw lengths: {length}")
        print(f"  - Mean: {mean_length:.2f}")
        print(f"  - Median: {median_length}")
        print(f"  - Trimmed mean: {trimmed_mean:.2f}")
        print(f"  - Reliable value (weighted): {weighted_value:.2f}")
    else:
        print("Length list is empty, no statistics to calculate.")