import torch
import json
from transformers import LlavaForConditionalGeneration, AutoTokenizer, AutoProcessor
from tqdm import tqdm

def get_max_token_count(string_list, processor):
    """
    Calculate the maximum token count from a list of strings using the Qwen2-VL processor.
    
    Args:
        string_list (list): List of strings
        processor: AutoProcessor for Qwen2-VL-7B-Instruct
    
    Returns:
        int: Maximum token count among all strings
    """
    if not string_list:
        return 0
    
    max_token_count = 0
    
    for text in string_list:
        # Explicitly set images=None to indicate text-only processing
        encoding = processor(text=text, images=None, return_tensors="pt")
        token_count = encoding['input_ids'].shape[1]
        max_token_count = max(max_token_count, token_count)
    
    return max_token_count

if __name__ == "__main__":
    image_path = './dataset/subimg1/1.png'
    prompt = "What is the SMILES formula?"
    tasks = [
        'test_OCSR.json',
        'test_molecular_description_generation.json',
        'test_forward_reaction_prediction.json',
        'test_retrosynthesis.json',
        'test_reagent_prediction.json',
        'test_property_prediction.json'
    ]

    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct")

    all_data = []
    # TODO: all prediction
    for task in tasks:
        task_path = f"./datasets/testset/testset/{task}"
        with open(task_path, 'r', encoding='utf-8') as f:
            testset = json.loads(f.read())
        for line in tqdm(testset):
            all_data.append(line['messages'][1]['content'])

    
    max_len = get_max_token_count(all_data, processor)
    print(max_len)