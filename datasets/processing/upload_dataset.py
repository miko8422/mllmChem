import json
import os
from datasets import Dataset, DatasetDict, Features, Image, Sequence, Value
from huggingface_hub import login

# Login to Hugging Face
login(token="")
# login(token="")      # Neroism

train_file = "OCSR10_MDG10_FRP10_RT10_RP10_PP10_add_info_202505291441"

# Define paths
train_path = f"./datasets/trainingset/trainingset/{train_file}/{train_file}.json"
test_dir = "./datasets/testset/testset"

# Load data
print("Loading training data...")
with open(train_path, 'r', encoding='utf-8') as f:
    train_data = json.load(f)

# Define features structure
features = Features({
    'messages': [
        {
            'role': Value(dtype='string'),
            'content': Value(dtype='string'),
        }
    ],
    'images': Sequence(feature=Image(decode=True), length=-1),
})

# Create dataset dictionary
dataset_dict = {}

# Generator function for training data
def train_gen():
    for item in train_data:
        yield {
            "messages": item["messages"],
            "images": [f"./datasets/trainingset/images/{img_path}" for img_path in item["images"]]
        }

# Create training dataset using generator
train_dataset = Dataset.from_generator(train_gen, features=features)
dataset_dict["train"] = train_dataset
print(f"Added {len(train_data)} samples to training split")

# Process test files
test_files = [f for f in os.listdir(test_dir) if f.endswith('.json')]
for test_file in test_files:
    test_name = test_file.replace('.json', '')
    split_name = f"test_{test_name}"
    
    print(f"Processing test task: {test_file}")
    
    # Load test data
    with open(os.path.join(test_dir, test_file), 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    # Generator function for test data
    def test_gen():
        for item in test_data:
            yield {
                "messages": item["messages"],
                "images": [f"./datasets/testset/{img_path}" for img_path in item["images"]]
            }
    
    # Create test dataset
    test_dataset = Dataset.from_generator(test_gen, features=features)
    dataset_dict[split_name] = test_dataset
    print(f"Added {len(test_data)} samples to {split_name}")

# Create combined dataset
combined_dataset = DatasetDict(dataset_dict)

# Print summary
print("\nDataset Summary:")
for split_name, split_dataset in combined_dataset.items():
    print(f"{split_name}: {len(split_dataset)} samples")

# Push to Hugging Face Hub as private repository
print("\nUploading dataset to Hugging Face Hub...")
combined_dataset.push_to_hub(f"Neroism8422/{train_file}", private=True)
print("Successfully uploaded dataset as a private repository")