# import requests
# import json
# import os
# from tqdm import tqdm
# from typing import List

# def get_model_prediction_text(prompt: str, url: str = "http://47.129.40.235:7860/predict_text"):
#     """Get model prediction for text-only input"""
#     headers = {'Content-Type': 'application/json'}
#     data = {'prompt': prompt}
    
#     response = requests.post(url, json=data, headers=headers)
#     result = response.json()
    
#     return result['model_prediction']

# def generate_model_prediction_text(task_name, save_prediction_path, task_prompt, url="http://47.129.40.235:7860/predict_text", print_result=False):
#     """Generate predictions for a dataset of text prompts"""
#     os.makedirs(os.path.dirname(save_prediction_path), exist_ok=True)
    
#     with open(task_name, 'r', encoding='utf-8') as f:
#         dataset = json.loads(f.read())

#     prediction_dataset = []
#     for idx, line in tqdm(enumerate(dataset), desc=f"Processing {os.path.basename(task_name)}"):
#         # Combine the task prompt with the instruction and input
#         # Format: [Task-specific prompt] + [Instruction] + [Input]
#         full_prompt = f"{task_prompt}\n\nInstruction: {line['instruction']}\n\nInput: {line['input']}"
        
#         # Get prediction from the model
#         prediction = get_model_prediction_text(full_prompt, url)
        
#         if print_result:
#             print(f"\n--- Example {idx} ---")
#             print(f"Instruction: {line['instruction']}")
#             print(f"Input: {line['input'][:100]}...")  # Show first 100 chars
#             print(f"Expected Output: {line['output'][:100]}...")
#             print(f"Model Prediction: {prediction[:100]}...")
            
#         # Add prediction to the dataset entry
#         line['prediction'] = prediction
#         prediction_dataset.append(line)

#     # Save predictions
#     with open(save_prediction_path, 'w', encoding='utf-8') as f:
#         f.write(json.dumps(prediction_dataset, indent=2))
    
#     print(f"\nPredictions saved to: {save_prediction_path}")

import requests
import json
import os
from tqdm import tqdm
from typing import List

def get_model_prediction_text(prompt: str, url: str = "http://47.129.40.235:7860/predict_text"):
    """Get model prediction for text-only input"""
    headers = {'Content-Type': 'application/json'}
    data = {'prompt': prompt}
    
    response = requests.post(url, json=data, headers=headers)
    result = response.json()
    
    return result['model_prediction']

def generate_model_prediction_text(task_file_path, save_prediction_path, url="http://47.129.40.235:7860/predict_text", print_result=False):
    """Generate predictions for a dataset of text prompts"""
    os.makedirs(os.path.dirname(save_prediction_path), exist_ok=True)
    
    with open(task_file_path, 'r', encoding='utf-8') as f:
        dataset = json.loads(f.read())

    prediction_dataset = []
    for idx, line in tqdm(enumerate(dataset), desc=f"Processing {os.path.basename(task_file_path)}"):
        if line.get('input', '').strip():
            full_prompt = f"{line['instruction']} {line['input']}"
        else:
            full_prompt = line['instruction']

        prediction = get_model_prediction_text(full_prompt, url)
        
        if print_result and idx < 3:
            print(f"\n--- Example {idx} ---")
            print(f"Prompt: {full_prompt[:150]}...")
            print(f"Expected: {line['output']}...")
            print(f"Predicted: {prediction}...")
            
        line['prediction'] = prediction
        prediction_dataset.append(line)

    # Save predictions
    with open(save_prediction_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps(prediction_dataset, indent=2))
    
    print(f"\nPredictions saved to: {save_prediction_path}")
    return save_prediction_path 

if __name__ == "__main__":
    tasks = [
        # {'task_name': 'test_OCSR.json', 'prompt': 'You are a chemical assistant that outputs SELFIES notation for molecular graphs. When shown a molecular graph image, respond ONLY with the correct SELFIES formula string - no explanations or additional text. <image> What is the SELFIES formula of this molecule?'},
        {'task_name': 'test_molecular_description_generation.json', 'prompt': 'You are a chemical assistant that understands molecular structures, properties, and applications. Analyze the provided  to describe this molecule concisely, including its key structural features, physical/chemical traits, uses, and safety considerations. <image> Describe this molecule.'},
        {'task_name': 'test_forward_reaction_prediction.json', 'prompt': 'You are a chemical assistant that outputs SELFIES notation for molecular graphs. When shown a molecular graph image, respond ONLY with the correct SELFIES formula string - no explanations or additional text. <image> Given the reactants and reagents provided, what is a possible product that can be formed?'},
        {'task_name': 'test_retrosynthesis.json', 'prompt': 'You are a chemical assistant that understands synthesis pathways. Analyze the input to suggest reactants for this product, including reaction types, reagents, conditions, and feasibility.  <image> Please suggest possible reactants for the given product.'},
        # {'task_name': 'test_reagent_prediction.json', 'prompt': 'You are a chemical assistant that understands synthesis pathways. Analyze the input to suggest reactants for this product, including reaction types, reagents, conditions, and feasibility. <image> Given the reactants and reagents provided, what is a possible product that can be formed?'},
        # {'task_name': 'test_property_prediction.json', 'prompt': 'You are a chemical assistant that analyzes molecular structures and provides precise calculations for HOMO-LUMO gap energy. <image> I need to know the HOMO-LUMO gap energy of this molecule, could you please provide it?'}
    ]

    task_name = 'mol-instruct-llava3-checkpoint-6000'

    for task in tasks:
        print(f"\n{'='*60}")
        print(f"Processing: {task['task_name']}")
        print(f"{'='*60}")

        save_prediction_path = f'./datasets/predictions/{task_name}/prediction_{task["task_name"]}'
        os.makedirs(os.path.dirname(save_prediction_path), exist_ok=True)
        
        generate_model_prediction_text(
            f"./datasets/source/mol-instruction/{task['task_name']}", 
            save_prediction_path,
            print_result=True  # Set to False if you don't want to see examples
        )